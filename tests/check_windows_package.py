#!/usr/bin/env python3
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings
import zipfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packaging"))
sys.path.insert(0, str(ROOT / "packaging/windows"))
from codec_fixtures import FORMATS, check_format, materialize


def load(name, filename):
    specification = importlib.util.spec_from_file_location(name, ROOT / "packaging/windows" / filename)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


package = load("package_cross", "package-cross.py")
verify = load("verify_windows", "verify.py")


class CodecFixtures(unittest.TestCase):
    def test_pinned_inputs_need_no_host_encoder(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch("subprocess.run", side_effect=AssertionError("host encoder invoked")):
            paths = materialize(Path(folder), stem="白紙")
            self.assertEqual([path.suffix[1:] for path in paths], list(FORMATS))
            for path in paths:
                check_format(path.read_bytes(), path.suffix[1:])
            self.assertNotEqual(paths[0].read_bytes(), paths[3].read_bytes())

    def test_renamed_png_cannot_pass_as_jpeg2000_or_exr(self):
        with tempfile.TemporaryDirectory() as folder:
            png = materialize(Path(folder), ("png",))[0].read_bytes()
            for extension in ("jp2", "exr"):
                with self.subTest(format=extension), self.assertRaisesRegex(ValueError, "not"):
                    check_format(png, extension)

    def test_unknown_format_is_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "Unknown"):
                materialize(Path(folder), ("png", "unknown"))
            self.assertEqual(list(Path(folder).iterdir()), [])


class WindowsPayload(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="dewarper-windows-package-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()

    def archive(self, members=None):
        path = self.root / "release.zip"
        if members is None:
            members = [(name, ("archive:" + name).encode())
                       for name in sorted(verify.ARCHIVE_MEMBERS)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(path, "w") as output:
                for name, data in members:
                    output.writestr(name, data)
        return path

    def test_release_check_reads_archive_and_never_build_directory(self):
        archive = self.archive()
        work = self.root / "check"
        checked = []

        def check(path, architecture, objdump):
            self.assertEqual(path.parent, work / "portable 日本語 é")
            self.assertEqual(path.read_bytes(), ("archive:" + path.name).encode())
            checked.append(path.name)
            return {"file": str(path), "target": "Windows 10", "violations": []}

        checker = SimpleNamespace(check_executable=check)
        with patch.object(verify, "build_directory", side_effect=AssertionError("build consulted")), \
                patch.object(verify, "load_target_check", return_value=checker), \
                patch.object(verify, "verify_runtime", side_effect=AssertionError("Wine invoked")):
            verify.main(["--archive", str(archive), "--work", str(work),
                         "--objdump", "fixture", "--target-check-only"])
        self.assertEqual(checked, list(verify.EXECUTABLES))
        report = json.loads((work / "report.json").read_text())
        self.assertEqual(report["source"], {"kind": "archive", "path": str(archive),
                                          "sha256": verify.sha256(archive)})
        self.assertEqual(set(report["payload"]), verify.ARCHIVE_MEMBERS)
        self.assertEqual(report["payload"]["dewarper.exe"],
                         hashlib.sha256(b"archive:dewarper.exe").hexdigest())
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["runtime_checks"], "not_run")

    def test_archive_runtime_uses_the_same_extracted_executables(self):
        archive = self.archive()
        work = self.root / "runtime-check"
        checker = SimpleNamespace(check_executable=lambda path, *args: {
            "file": str(path), "target": "Windows 10", "violations": []})

        def runtime(args, payload, actual_work, root, report):
            self.assertEqual(actual_work, work)
            self.assertEqual(payload, work / "portable 日本語 é")
            for name in verify.EXECUTABLES:
                self.assertEqual((payload / name).read_bytes(), ("archive:" + name).encode())
            raise RuntimeError("injected runtime failure")

        with patch.object(verify, "load_target_check", return_value=checker), \
                patch.object(verify, "verify_runtime", side_effect=runtime):
            with self.assertRaisesRegex(RuntimeError, "injected runtime failure"):
                verify.main(["--archive", str(archive), "--work", str(work), "--objdump", "fixture"])
        report = json.loads((work / "report.json").read_text())
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["runtime_checks"], "failed")
        self.assertEqual(report["error"], "injected runtime failure")
        self.assertEqual(report["source"]["sha256"], verify.sha256(archive))

    def test_archive_refuses_ambiguous_or_unsafe_members_before_extraction(self):
        members = [(name, b"fixture") for name in sorted(verify.ARCHIVE_MEMBERS)]
        link = zipfile.ZipInfo("dewarper.exe")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        variants = {
            "duplicate": members + [("dewarper.exe", b"other")],
            "extra": members + [("unexpected.dll", b"other")],
            "missing": members[:-1],
            "traversal": [("../dewarper.exe" if name == "dewarper.exe" else name, data)
                          for name, data in members],
            "symlink": [(link if name == "dewarper.exe" else name, data)
                        for name, data in members],
        }
        for label, entries in variants.items():
            with self.subTest(label=label):
                payload = self.root / label
                with self.assertRaises(RuntimeError):
                    verify.prepare_payload(payload, ROOT, archive=self.archive(entries))
                self.assertFalse(payload.exists())

    def test_development_build_mode_is_retained(self):
        build = self.root / "build"
        build.mkdir()
        for name in verify.EXECUTABLES:
            (build / name).write_bytes(("build:" + name).encode())
        (self.root / "COPYING").write_text("license")
        payload = self.root / "development-payload"
        source = verify.prepare_payload(payload, self.root, build=build)
        self.assertEqual(source, {"kind": "build", "path": str(build)})
        self.assertEqual({p.name for p in payload.iterdir()}, {*verify.EXECUTABLES, "COPYING"})
        self.assertEqual((payload / "dewarper.exe").read_bytes(), b"build:dewarper.exe")

    def test_existing_work_directory_is_never_reused(self):
        archive = self.archive()
        work = self.root / "old-check"
        work.mkdir()
        sentinel = work / "keep"
        sentinel.write_text("old evidence")
        with patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            verify.main(["--archive", str(archive), "--work", str(work), "--target-check-only"])
        self.assertEqual(sentinel.read_text(), "old evidence")

    def test_post_strip_bytes_are_checked_and_bad_output_is_rejected(self):
        source = self.root / "build.exe"
        source.write_bytes(b"unstripped <activeCodePage")
        staged = self.root / "staged" / "dewarper.exe"
        checked = []

        def strip(command, **kwargs):
            self.assertEqual(command[-1], staged)
            staged.write_bytes(b"corrupted strip output <activeCodePage")

        def check(path, architecture, objdump):
            self.assertEqual(path, staged)
            self.assertTrue(path.read_bytes().startswith(b"corrupted strip output"))
            checked.append(path)
            return {"file": str(path), "target": "Windows 10",
                    "violations": ["damaged post-strip PE fixture"]}

        with patch.object(package.subprocess, "run", side_effect=strip), \
                patch.object(package.subprocess, "check_output",
                             return_value="IMAGE_FILE_MACHINE_AMD64\n  Name: KERNEL32.dll\n") as headers, \
                patch.object(package.target_check, "check_executable", side_effect=check):
            with self.assertRaisesRegex(RuntimeError, "damaged post-strip PE fixture"):
                package.stage_executable(source, staged, "amd64", self.root / "tools")
        self.assertEqual(checked, [staged])
        self.assertEqual(headers.call_args.args[0][-1], staged)
        self.assertEqual(source.read_bytes(), b"unstripped <activeCodePage")

    def test_target_report_identifies_staged_file(self):
        source = self.root / "build.exe"
        source.write_bytes(b"unstripped <activeCodePage")
        staged = self.root / "staged" / "dewarper.exe"
        target = {"file": str(staged), "target": "Windows 10", "violations": []}
        with patch.object(package.subprocess, "run"), \
                patch.object(package.subprocess, "check_output",
                             return_value="IMAGE_FILE_MACHINE_AMD64\n  Name: KERNEL32.dll\n"), \
                patch.object(package.target_check, "check_executable", return_value=target) as check:
            _, result = package.stage_executable(source, staged, "amd64", self.root / "tools")
        self.assertEqual(result["file"], str(staged))
        self.assertEqual(check.call_args.args[0], staged)

    def test_archive_keeps_a_dotted_version_in_its_name(self):
        package_folder = self.root / "dewarper-1.0.1-windows-amd64-portable"
        package_folder.mkdir()
        (package_folder / "COPYING").write_text("license")
        archive = package.write_zip(package_folder)
        self.assertEqual(archive, self.root / "dewarper-1.0.1-windows-amd64-portable.zip")
        with zipfile.ZipFile(archive) as contents:
            self.assertEqual(contents.namelist(), ["COPYING"])

    def test_the_installer_records_its_files_then_their_folders_deepest_first(self):
        stage = self.root / "dewarper-1.0.1-windows-amd64-setup"
        for name in ("dewarper.exe", "libc++.dll", "models/a.onnx", "models/tiles/b.bin"):
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            (stage / name).write_bytes(b"x")
        script = package.installed_files(stage)
        self.assertEqual(script, self.root / "dewarper-1.0.1-windows-amd64-setup-files.nsh")
        self.assertEqual(script.read_text().splitlines(), [
            "!macro INSTALLED_FILES HANDLE",
            '  FileWrite ${HANDLE} "dewarper.exe$\\r$\\n"',
            '  FileWrite ${HANDLE} "libc++.dll$\\r$\\n"',
            '  FileWrite ${HANDLE} "models\\a.onnx$\\r$\\n"',
            '  FileWrite ${HANDLE} "models\\tiles\\b.bin$\\r$\\n"',
            '  FileWrite ${HANDLE} "models\\tiles\\$\\r$\\n"',
            '  FileWrite ${HANDLE} "models\\$\\r$\\n"',
            "!macroend"])
        (stage / "odd $name.dll").write_bytes(b"x")
        with self.assertRaises(RuntimeError):
            package.installed_files(stage)

    def test_the_installer_waits_for_each_program_and_never_removes_a_whole_folder(self):
        script = (ROOT / "packaging/windows/installer.nsi").read_text()
        self.assertNotIn("RMDir /r", script)
        for program in ('"${PROGRAM}"', "autodewarp.exe", "autodewarp-batch.exe"):
            self.assertIn(f"Push {program}\n    Call ${{PREFIX}}WaitFor\n", script)
        self.assertIn("Call WaitForPrograms", script)
        self.assertIn("Call un.WaitForPrograms", script)

    def test_installer_versions_are_four_numbers_without_the_prerelease(self):
        self.assertEqual(package.numeric_version("1.2.3"), "1.2.3.0")
        self.assertEqual(package.numeric_version("1.3.0-beta.2"), "1.3.0.0")

    def test_the_installed_programs_carry_every_dll_they_load_but_windows_own(self):
        sdk, winsparkle = self.root / "sdk", self.root / "winsparkle"
        for library in (sdk / "bin/libopencv_core500.dll", sdk / "bin/libtbb12.dll",
                        winsparkle / "WinSparkle.dll"):
            library.parent.mkdir(parents=True, exist_ok=True)
            library.write_bytes(b"dll")
        imports = {"dewarper.exe": ["KERNEL32.dll", "libopencv_core500.dll", "WinSparkle.dll"],
                   "autodewarp.exe": ["libopencv_core500.dll"], "autodewarp-batch.exe": [],
                   "libopencv_core500.dll": ["libtbb12.dll", "api-ms-win-crt-heap-l1-1-0.dll"],
                   "libtbb12.dll": [], "WinSparkle.dll": ["WININET.dll", "CRYPT32.dll"]}
        staged = self.root / "staged"
        staged.mkdir()
        with patch.object(package, "SDK", sdk), patch.object(package, "WINSPARKLE", winsparkle), \
                patch.object(package.subprocess, "run"), \
                patch.object(package, "imported_libraries", lambda binary, _: imports[binary.name]):
            bundled = package.bundle_libraries(staged, self.root / "toolchain")
            self.assertEqual([path.name for path in bundled],
                             ["WinSparkle.dll", "libopencv_core500.dll", "libtbb12.dll"])
            imports["libtbb12.dll"] = ["libunknown.dll"]
            with self.assertRaisesRegex(RuntimeError, "No libunknown.dll"):
                package.bundle_libraries(self.root / "staged", self.root / "toolchain")


if __name__ == "__main__":
    unittest.main()
