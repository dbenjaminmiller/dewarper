#!/usr/bin/env python3
import importlib.util
import os
from pathlib import Path

_BUILD_ROOT_SPEC = importlib.util.spec_from_file_location(
    "build_root", Path(__file__).resolve().parents[1] / "build_root.py")
_build_root = importlib.util.module_from_spec(_BUILD_ROOT_SPEC)
_BUILD_ROOT_SPEC.loader.exec_module(_build_root)

TARGETS = {
    "amd64": {
        "name": "Windows 10",
        "winnt": "0x0A00",
        "ntddi": "0x0A000000",
        "pe_version": (10, 0),
    },
    "arm64": {
        "name": "Windows 10",
        "winnt": "0x0A00",
        "ntddi": "0x0A000000",
        "pe_version": (10, 0),
    },
}


def target(architecture: str) -> dict:
    try:
        return TARGETS[architecture]
    except KeyError:
        raise SystemExit(f"Unsupported Windows architecture: {architecture}") from None


def compile_definitions(architecture: str) -> list[str]:
    values = target(architecture)
    return [
        "-D_WIN32_WINNT=" + values["winnt"],
        "-DWINVER=" + values["winnt"],
        "-DNTDDI_VERSION=" + values["ntddi"],
    ]


def link_flags(architecture: str) -> list[str]:
    major, minor = target(architecture)["pe_version"]
    return [
        f"-Wl,--major-os-version={major},--minor-os-version={minor},"
        f"--major-subsystem-version={major},--minor-subsystem-version={minor}"
    ]


def linkage() -> str:
    value = os.environ.get("DEWARPER_WINDOWS_LINKAGE", "static")
    if value not in ("static", "shared"):
        raise SystemExit("DEWARPER_WINDOWS_LINKAGE must be static or shared")
    return value


def sdk_directory(root: Path, architecture: str) -> Path:
    target(architecture)
    work = root / "output/cross-build" / ("windows-" + architecture)
    return work.with_name(work.name + "-shared").resolve() if linkage() == "shared" else work


def build_directory(architecture: str) -> Path:
    target(architecture)
    suffix = "-installed" if linkage() == "shared" else ""
    return _build_root.build_root() / ("build-windows-" + architecture + suffix)


SYSTEM_LIBRARIES = {
    "kernel32.dll",
    "user32.dll",
    "gdi32.dll",
    "ole32.dll",
    "oleaut32.dll",
    "shell32.dll",
    "advapi32.dll",
    "version.dll",
    "winspool.drv",
    "urlmon.dll",
    "uxtheme.dll",
    "comdlg32.dll",
    "comctl32.dll",
    "oleacc.dll",
    "gdiplus.dll",
    "msimg32.dll",
    "shlwapi.dll",
    "ws2_32.dll",
    "winmm.dll",
    "rpcrt4.dll",
    "wininet.dll",
    "dbghelp.dll",
    "windowscodecs.dll",
    "imagehlp.dll",
    "crypt32.dll",
}


def system_library(name):
    return name.lower() in SYSTEM_LIBRARIES or name.lower().startswith("api-ms-win-")
