#!/usr/bin/env python3
import importlib.util
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packaging/windows"))
specification = importlib.util.spec_from_file_location(
    "check_windows_target", ROOT / "packaging/windows/check-target.py")
checker = importlib.util.module_from_spec(specification)
specification.loader.exec_module(checker)


class PEImage:
    def __init__(self, bits=64, subsystem=(10, 0), flags=0x900, cookie=False):
        self.data = bytearray(0x600)
        self.optional = 0x98
        self.pointer = "<Q" if bits == 64 else "<I"
        self.image_base = 0x140000000 if bits == 64 else 0x400000
        self.optional_size = 240 if bits == 64 else 224
        self.directories = self.optional + (112 if bits == 64 else 96)
        self.cookie_offset = 88 if bits == 64 else 60
        self.flags_offset = 144 if bits == 64 else 88
        self.section_table = self.optional + self.optional_size
        self.config = 0x200
        self.data[:2] = b"MZ"
        self.write("<I", 0x3c, 0x80)
        self.data[0x80:0x84] = b"PE\0\0"
        self.write("<HH", 0x84, 0x8664 if bits == 64 else 0x14c, 2)
        self.write("<H", 0x94, self.optional_size)
        self.write("<H", self.optional, 0x20b if bits == 64 else 0x10b)
        self.write(self.pointer, self.optional + (24 if bits == 64 else 28), self.image_base)
        self.write("<HH", self.optional + 48, *subsystem)
        self.write("<II", self.optional + 56, 0x3000, 0x200)
        self.write("<I", self.directories - 4, 16)
        self.write("<II", self.directories + 10 * 8, 0x1000, 0x138)
        self.write("<IIII", self.section_table + 8, 0x200, 0x1000, 0x200, 0x200)
        self.write("<IIII", self.section_table + 48, 0x400, 0x2000, 0x200, 0x400)
        self.write("<I", self.config, 0x138)
        self.write(self.pointer, self.config + self.cookie_offset,
                   self.image_base + 0x2010 if cookie else 0)
        self.write("<I", self.config + self.flags_offset, flags)

    def write(self, format, offset, *values):
        struct.pack_into(format, self.data, offset, *values)


class LoadConfiguration(unittest.TestCase):
    def check(self, image, error=None):
        details, errors = checker.check_load_config(image.data)
        if error is None:
            self.assertEqual(errors, [])
        else:
            self.assertEqual(len(errors), 1)
            self.assertIn(error, errors[0])
        return details

    def test_cookie_unused_preserves_other_guard_flags(self):
        for bits in (32, 64):
            with self.subTest(bits=bits):
                details = self.check(PEImage(bits=bits))
                self.assertEqual(details["guard_flags"], 0x900)
                self.assertEqual(details["security_cookie"], 0)
                self.assertTrue(details["cookie_unused"])

    def test_real_cookie_does_not_require_unused_flag(self):
        for bits in (32, 64):
            with self.subTest(bits=bits):
                image = PEImage(bits=bits, flags=0x100, cookie=True)
                details = self.check(image)
                self.assertEqual(details["security_cookie"], image.image_base + 0x2010)
                self.assertFalse(details["cookie_unused"])

    def test_zero_filled_cookie_storage_is_mapped(self):
        image = PEImage(flags=0, cookie=True)
        image.write("<Q", image.config + image.cookie_offset, image.image_base + 0x2300)
        self.check(image)

    def test_arm64_uses_pe32_plus_layout(self):
        image = PEImage()
        image.write("<H", 0x84, 0xaa64)
        self.check(image)

    def test_modern_images_without_cookie_contract_are_rejected(self):
        for bits in (32, 64):
            for flags in (0, 0x100, 0x1000):
                with self.subTest(bits=bits, flags=flags):
                    self.check(PEImage(bits=bits, flags=flags), "0xc000007b")

    def test_requirement_starts_at_subsystem_6_3(self):
        old = PEImage(subsystem=(6, 2), flags=0)
        old.write("<II", old.directories + 10 * 8, 0, 0)
        self.assertFalse(self.check(old)["required"])
        self.check(PEImage(subsystem=(6, 3), flags=0), "requires SecurityCookie")

    def test_missing_directory_is_rejected(self):
        for rva, size in ((0, 0x138), (0x1000, 0), (0, 0)):
            with self.subTest(rva=rva, size=size):
                image = PEImage()
                image.write("<II", image.directories + 10 * 8, rva, size)
                self.check(image, "missing load-configuration directory")
        image = PEImage()
        image.write("<I", image.directories - 4, 10)
        self.check(image, "missing load-configuration directory")

    def test_optional_header_must_contain_directory_entry(self):
        image = PEImage()
        image.write("<H", 0x94, 112 + 10 * 8)
        self.check(image, "truncated load-configuration directory entry")

    def test_directory_must_be_inside_file_backed_image_storage(self):
        for rva, size, error in (
            (0x2f00, 0x138, "outside the image"),
            (0x1800, 0x138, "does not map to one image section"),
            (0x2300, 0x100, "not backed by file data"),
            (0x1000, 3, "too short for Size"),
        ):
            with self.subTest(rva=rva, size=size):
                image = PEImage()
                image.write("<II", image.directories + 10 * 8, rva, size)
                self.check(image, error)

    def test_structure_size_limits_field_reads(self):
        image = PEImage()
        image.write("<I", image.config, 0x139)
        self.check(image, "Size exceeds its directory")
        image.write("<I", image.config, image.cookie_offset)
        self.check(image, "too short for SecurityCookie")
        image.write("<I", image.config, image.cookie_offset + 8)
        self.check(image, "requires SecurityCookie")
        image.write("<Q", image.config + image.cookie_offset, image.image_base + 0x2010)
        details = self.check(image)
        self.assertEqual(details["guard_flags"], 0)

    def test_cookie_pointer_must_reference_image_storage(self):
        for address, error in (
            (0x100, "outside the image"),
            (0x140003000, "outside the image"),
            (0x140001800, "does not map to one image section"),
        ):
            with self.subTest(address=address):
                image = PEImage(flags=0)
                image.write("<Q", image.config + image.cookie_offset, address)
                self.check(image, error)

    def test_truncation_reports_a_violation_instead_of_throwing(self):
        for length in (0, 2, 0x3f, 0x83, 0x97, 0x100, 0x1df, 0x220):
            with self.subTest(length=length):
                image = PEImage()
                del image.data[length:]
                _, errors = checker.check_load_config(image.data)
                self.assertEqual(len(errors), 1)

    def test_ambiguous_section_mapping_is_rejected(self):
        image = PEImage()
        image.write("<I", image.section_table + 52, 0x1000)
        self.check(image, "does not map to one image section")


class TargetIntegration(unittest.TestCase):
    REPORT = """fixture.exe: file format coff-x86-64
MajorOSystemVersion 10
MinorOSystemVersion 0
MajorSubsystemVersion 10
MinorSubsystemVersion 0
The Import Tables
    DLL Name: KERNEL32.dll
    0 GetCurrentProcessId
The Delay Import Tables
    DLL Name: api-ms-win-crt-runtime-l1-1-0.dll
    0 _exit
"""

    def executable(self, image, report):
        with tempfile.TemporaryDirectory(prefix="dewarper-pe-check-") as temporary:
            path = Path(temporary) / "fixture.exe"
            path.write_bytes(image.data)
            with patch.object(checker.subprocess, "check_output", return_value=report):
                return checker.check_executable(path, "amd64", "fixture-objdump")

    def test_existing_import_and_delay_import_reporting_is_preserved(self):
        result = self.executable(PEImage(), self.REPORT)
        self.assertEqual(result["violations"], [])
        self.assertEqual(result["imports"]["KERNEL32.dll"], ["GetCurrentProcessId"])
        self.assertEqual(result["delay_imports"], ["api-ms-win-crt-runtime-l1-1-0.dll"])
        self.assertTrue(result["notes"])
        self.assertTrue(result["load_config"]["cookie_unused"])

    def test_raw_contract_check_does_not_replace_existing_violations(self):
        report = self.REPORT.replace("coff-x86-64", "coff-arm64").replace(
            "MinorOSystemVersion 0", "MinorOSystemVersion 1").replace(
            "GetCurrentProcessId", "GetTempPath2W")
        report += "SecurityCookie 0x140002010\nGuardFlags 0x900\n"
        result = self.executable(PEImage(flags=0x100), report)
        errors = "\n".join(result["violations"])
        for message in ("0xc000007b", "PE machine", "PE OS version", "GetTempPath2W"):
            self.assertIn(message, errors)
        self.assertEqual(len(result["violations"]), 4)


if __name__ == "__main__":
    unittest.main()
