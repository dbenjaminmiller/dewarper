#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from windows_targets import TARGETS, target  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

WIN8 = (6, 2, 9200)
WIN81 = (6, 3, 9600)
WIN10 = (10, 0, 10240)
WIN10_1511 = (10, 0, 10586)
WIN10_1607 = (10, 0, 14393)
WIN10_1703 = (10, 0, 15063)
WIN10_1709 = (10, 0, 16299)
WIN10_1803 = (10, 0, 17134)
WIN10_1809 = (10, 0, 17763)
WIN11 = (10, 0, 22000)
RELEASE_NAMES = {
    WIN8: "Windows 8", WIN81: "Windows 8.1", WIN10: "Windows 10",
    WIN10_1511: "Windows 10 1511", WIN10_1607: "Windows 10 1607",
    WIN10_1703: "Windows 10 1703", WIN10_1709: "Windows 10 1709",
    WIN10_1803: "Windows 10 1803", WIN10_1809: "Windows 10 1809", WIN11: "Windows 11",
}
TARGET_RELEASE = {"amd64": WIN10, "arm64": WIN10_1709}

NEWER_DLLS = {
    "combase.dll": WIN8,
    "shcore.dll": WIN81,
    "pathcch.dll": WIN8,
    "dcomp.dll": WIN8,
    "wintypes.dll": WIN8,
    "coremessaging.dll": WIN8,
    "windows.storage.dll": WIN8,
    "d3d12.dll": WIN10,
    "dxcore.dll": WIN10_1809,
    "icu.dll": WIN10_1703,
    "icuuc.dll": WIN10_1703,
    "icuin.dll": WIN10_1703,
}

_FUNCTIONS = {
    WIN8: """
        GetSystemTimePreciseAsFileTime WaitOnAddress WakeByAddressSingle WakeByAddressAll
        CreateFile2 CopyFile2 GetOverlappedResultEx PrefetchVirtualMemory
        AddDllDirectory RemoveDllDirectory SetDefaultDllDirectories
        GetCurrentThreadStackLimits CreateFileMappingFromApp MapViewOfFileFromApp
        GetProcessMitigationPolicy SetProcessMitigationPolicy GetFirmwareType
        InitializeSynchronizationBarrier EnterSynchronizationBarrier DeleteSynchronizationBarrier
        GetProcessInformation SetProcessInformation GetThreadInformation SetThreadInformation
        GetCurrentPackageId GetCurrentPackageFullName GetCurrentPackageFamilyName
        GetPackageFamilyName GetPackageFullName GetCurrentApplicationUserModelId
        LoadPackagedLibrary RtlAddGrowableFunctionTable RtlDeleteGrowableFunctionTable
        PathCchCombine PathCchCombineEx PathCchCanonicalize PathCchCanonicalizeEx
        PathCchAppend PathCchAppendEx PathCchRemoveFileSpec PathCchAddBackslash
        PathAllocCombine PathAllocCanonicalize
        RoInitialize RoUninitialize RoGetActivationFactory RoActivateInstance
        WindowsCreateString WindowsCreateStringReference WindowsDeleteString
        WindowsGetStringRawBuffer CoIncrementMTAUsage CoDecrementMTAUsage
        GetPointerType GetPointerInfo GetPointerFrameInfo GetPointerTouchInfo
        GetPointerPenInfo EnableMouseInPointer IsMouseInPointerEnabled
        RegisterPointerDeviceNotifications GetPointerDevices InjectTouchInput
        InitializeTouchInjection SetDisplayAutoRotationPreferences
        GetDisplayAutoRotationPreferences SetCoalescableTimer EventSetInformation
    """,
    WIN81: """
        DiscardVirtualMemory OfferVirtualMemory ReclaimVirtualMemory
        GetDpiForMonitor SetProcessDpiAwareness GetProcessDpiAwareness
        GetScaleFactorForMonitor LogicalToPhysicalPointForPerMonitorDPI
        PhysicalToLogicalPointForPerMonitorDPI
    """,
    WIN10: """
        GetSystemCpuSetInformation GetProcessDefaultCpuSets SetProcessDefaultCpuSets
        GetThreadSelectedCpuSets SetThreadSelectedCpuSets QueryInterruptTime
        QueryInterruptTimePrecise QueryUnbiasedInterruptTimePrecise
        GetSystemTimeAdjustmentPrecise VirtualAllocFromApp VirtualProtectFromApp
        CompareObjectHandles
    """,
    WIN10_1511: "IsWow64Process2",
    WIN10_1607: """
        SetThreadDescription GetThreadDescription GetDpiForWindow GetDpiForSystem
        AdjustWindowRectExForDpi GetSystemMetricsForDpi SystemParametersInfoForDpi
        EnableNonClientDpiScaling SetThreadDpiAwarenessContext GetThreadDpiAwarenessContext
        GetWindowDpiAwarenessContext GetAwarenessFromDpiAwarenessContext
        AreDpiAwarenessContextsEqual IsValidDpiAwarenessContext
    """,
    WIN10_1703: "SetProcessDpiAwarenessContext OpenThemeDataForDpi",
    WIN10_1803: "VirtualAlloc2 MapViewOfFile3",
    WIN10_1809: "CreatePseudoConsole ResizePseudoConsole ClosePseudoConsole CreateFileMapping2",
    WIN11: "GetTempPath2A GetTempPath2W GetMachineTypeAttributes GetFileInformationByName",
}
NEWER_FUNCTIONS = {name: release for release, names in _FUNCTIONS.items() for name in names.split()}

MACHINES = {"amd64": "coff-x86-64", "arm64": "coff-arm64"}
IMAGE_GUARD_SECURITY_COOKIE_UNUSED = 0x800


def check_load_config(data: bytes) -> tuple[dict, list[str]]:
    details = {}

    def read(format, offset, label):
        size = struct.calcsize(format)
        if offset < 0 or offset + size > len(data):
            raise ValueError(f"truncated {label}")
        return struct.unpack_from(format, data, offset)

    try:
        if data[:2] != b"MZ":
            raise ValueError("missing DOS signature")
        pe, = read("<I", 0x3c, "DOS header")
        if data[pe:pe + 4] != b"PE\0\0":
            raise ValueError("missing PE signature")
        sections_count, = read("<H", pe + 6, "COFF header")
        optional_size, = read("<H", pe + 20, "COFF header")
        optional = pe + 24
        magic, = read("<H", optional, "optional header")
        if magic == 0x20b:
            pointer_format, base_offset, directories_offset = "<Q", 24, 112
            cookie_offset, flags_offset = 88, 144
        elif magic == 0x10b:
            pointer_format, base_offset, directories_offset = "<I", 28, 96
            cookie_offset, flags_offset = 60, 88
        else:
            raise ValueError(f"unsupported optional-header magic {magic:#x}")
        if optional_size < directories_offset or optional + optional_size > len(data):
            raise ValueError("truncated optional header")
        subsystem = read("<HH", optional + 48, "subsystem version")
        details.update(subsystem_version=list(subsystem), required=subsystem >= (6, 3))
        if not details["required"]:
            return details, []
        image_base, = read(pointer_format, optional + base_offset, "image base")
        image_size, headers_size = read("<II", optional + 56, "image sizes")
        directories_count, = read("<I", optional + directories_offset - 4,
                                  "data-directory count")
        if directories_count <= 10:
            raise ValueError("missing load-configuration directory")
        if optional_size < directories_offset + 11 * 8:
            raise ValueError("truncated load-configuration directory entry")
        directory_rva, directory_size = read("<II", optional + directories_offset + 10 * 8,
                                             "load-configuration directory entry")
        details.update(directory_rva=directory_rva, directory_size=directory_size)
        if not directory_rva or not directory_size:
            raise ValueError("missing load-configuration directory")
        if directory_size < 4:
            raise ValueError("load-configuration directory is too short for Size")
        sections = []
        for index in range(sections_count):
            section = optional + optional_size + index * 40
            if section + 40 > len(data):
                raise ValueError("truncated section table")
            virtual_size, rva, raw_size, raw_offset = read("<IIII", section + 8, "section")
            sections.append((rva, max(virtual_size, raw_size), raw_offset, raw_size))

        def storage(rva, size, label, file_backed=True):
            if size <= 0 or rva < 0 or rva + size > image_size:
                raise ValueError(f"{label} is outside the image")
            if rva + size <= headers_size and rva + size <= len(data):
                return rva
            matches = [section for section in sections
                       if section[0] <= rva and rva + size <= section[0] + section[1]]
            if len(matches) != 1:
                raise ValueError(f"{label} does not map to one image section")
            section_rva, _, raw_offset, raw_size = matches[0]
            offset = rva - section_rva
            if offset + size > raw_size:
                if file_backed:
                    raise ValueError(f"{label} is not backed by file data")
                return None
            if raw_offset + offset + size > len(data):
                raise ValueError(f"truncated {label}")
            return raw_offset + offset

        config = storage(directory_rva, directory_size, "load-configuration directory")
        config_size, = read("<I", config, "load-configuration Size")
        details["structure_size"] = config_size
        pointer_size = struct.calcsize(pointer_format)
        if config_size > directory_size:
            raise ValueError("load-configuration Size exceeds its directory")
        if config_size < cookie_offset + pointer_size:
            raise ValueError("load-configuration structure is too short for SecurityCookie")
        cookie, = read(pointer_format, config + cookie_offset, "SecurityCookie")
        flags = read("<I", config + flags_offset, "GuardFlags")[0] \
            if config_size >= flags_offset + 4 else 0
        unused = bool(flags & IMAGE_GUARD_SECURITY_COOKIE_UNUSED)
        details.update(security_cookie=cookie, guard_flags=flags, cookie_unused=unused)
        if not unused:
            if not cookie:
                raise ValueError("subsystem 6.3 or later requires SecurityCookie or "
                                 "IMAGE_GUARD_SECURITY_COOKIE_UNUSED (0x800); "
                                 "Windows can reject this image with 0xc000007b")
            storage(cookie - image_base, pointer_size, "SecurityCookie", file_backed=False)
        return details, []
    except ValueError as error:
        return details, [f"invalid PE load configuration: {error}"]


def find_objdump(architecture: str) -> str:
    candidates = [
        os.environ.get("DEWARPER_LLVM_OBJDUMP"),
        ROOT / f"output/cross-build/windows-{architecture}/toolchain/bin/llvm-objdump",
        ROOT / "output/cross-build/windows-amd64/toolchain/bin/llvm-objdump",
        shutil.which("llvm-objdump"),
        "/opt/homebrew/opt/llvm/bin/llvm-objdump",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise SystemExit("llvm-objdump not found; pass --objdump or set DEWARPER_LLVM_OBJDUMP")


def parse(report: str) -> dict:
    header = {}
    for key in ("MajorOSystemVersion", "MinorOSystemVersion",
                "MajorSubsystemVersion", "MinorSubsystemVersion"):
        match = re.search(rf"^{key}\s+(\d+)\s*$", report, re.MULTILINE)
        header[key] = int(match.group(1)) if match else None
    machine = re.search(r"file format (\S+)", report)
    imports: dict[str, list[str]] = {}
    delayed: set[str] = set()
    current = None
    delay_section = False
    for line in report.splitlines():
        if line.startswith("The Delay Import Tables"):
            delay_section = True
        elif line.startswith("The Import Tables"):
            delay_section = False
        match = re.match(r"^\s+DLL Name: (.+?)\s*$", line)
        if match:
            current = match.group(1)
            imports.setdefault(current, [])
            if delay_section:
                delayed.add(current)
            continue
        if current is None or "Hint/Ord" in line:
            continue
        match = re.match(r"^\s+\d+\s+(\S+)\s*$", line)
        if match:
            imports[current].append(match.group(1))
        elif re.match(r"^\s+\d+\s*$", line):
            imports[current].append("#ordinal")
        elif line.strip() and not line.startswith(" "):
            current = None
    return {"machine": machine.group(1) if machine else None, "header": header,
            "imports": imports, "delay_imports": sorted(delayed)}


def release_name(release: tuple[int, int, int]) -> str:
    return RELEASE_NAMES.get(release, ".".join(map(str, release)))


def check_executable(path: Path, architecture: str, objdump: str) -> dict:
    values = target(architecture)
    minimum_release = TARGET_RELEASE[architecture]
    report = subprocess.check_output([objdump, "-p", str(path)], text=True)
    parsed = parse(report)
    load_config, violations = check_load_config(path.read_bytes())
    notes = []
    machines = {MACHINES[architecture]}
    if architecture == "arm64" and path.suffix.lower() == ".dll":
        machines.add("coff-arm64x")
    if parsed["machine"] not in machines:
        violations.append(f"PE machine {parsed['machine']}, expected {MACHINES[architecture]}")
    header = parsed["header"]
    expected = values["pe_version"]
    for field, label in (("OSystem", "OS"), ("Subsystem", "subsystem")):
        found = (header[f"Major{field}Version"], header[f"Minor{field}Version"])
        if None in found:
            violations.append(f"cannot read the PE {label} version")
        elif found > expected:
            violations.append(f"PE {label} version {found[0]}.{found[1]} is newer than the target "
                              f"{expected[0]}.{expected[1]}; {values['name']} would refuse to load it")
        elif found != expected and path.suffix.lower() != ".dll":
            violations.append(f"PE {label} version {found[0]}.{found[1]} does not match the target "
                              f"{expected[0]}.{expected[1]}; the target's link flags were not applied")
    if not parsed["imports"]:
        violations.append("no imports were parsed")
    for dll, functions in parsed["imports"].items():
        name = dll.lower()
        if name.startswith("api-ms-win-crt-") or name == "ucrtbase.dll":
            continue
        if name.startswith("ext-ms-"):
            violations.append(f"imports API set {dll}, which {values['name']} does not provide")
        release = NEWER_DLLS.get(name)
        if release and release > minimum_release:
            violations.append(f"imports {dll} ({release_name(release)} or later)")
        for function in functions:
            release = NEWER_FUNCTIONS.get(function)
            if release and release > minimum_release:
                violations.append(f"imports {dll}!{function} ({release_name(release)} or later)")
    if any(dll.lower().startswith("api-ms-win-crt-") or dll.lower() == "ucrtbase.dll"
           for dll in parsed["imports"]):
        notes.append("uses the Universal C Runtime included in Windows 10")
    return {"file": str(path), "architecture": architecture, "target": values["name"],
            "pe_versions": header, "imports": parsed["imports"],
            "delay_imports": parsed["delay_imports"], "load_config": load_config,
            "notes": notes, "violations": violations}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("executables", nargs="+", type=Path)
    parser.add_argument("--arch", choices=sorted(TARGETS),
                        default=os.environ.get("DEWARPER_WINDOWS_ARCH", "amd64"))
    parser.add_argument("--objdump", help="llvm-objdump executable")
    parser.add_argument("--report", type=Path, help="Write the full JSON report here")
    args = parser.parse_args()
    objdump = args.objdump or find_objdump(args.arch)
    results = [check_executable(path, args.arch, objdump) for path in args.executables]
    failed = False
    for result in results:
        count = sum(len(functions) for functions in result["imports"].values())
        header = result["pe_versions"]
        print(f"{result['file']}: {len(result['imports'])} DLLs, {count} imports; PE OS "
              f"{header['MajorOSystemVersion']}.{header['MinorOSystemVersion']}, subsystem "
              f"{header['MajorSubsystemVersion']}.{header['MinorSubsystemVersion']}; "
              f"target {result['target']}")
        for note in result["notes"]:
            print("  note:", note)
        for violation in result["violations"]:
            print("  violation:", violation)
        failed = failed or bool(result["violations"])
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(results, indent=2) + "\n")
    print("FAIL" if failed else "PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
