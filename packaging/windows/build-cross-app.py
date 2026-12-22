#!/usr/bin/env python3
import os
import shlex
from pathlib import Path
import subprocess
import sys

from windows_targets import build_directory, compile_definitions, link_flags, linkage, sdk_directory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packaging"))
from build_root import build_root  # noqa: E402
import update_hosting  # noqa: E402
import updater_sources  # noqa: E402
ARCH = os.environ.get("DEWARPER_WINDOWS_ARCH", "amd64")
if ARCH not in ("amd64", "arm64"):
    raise SystemExit("DEWARPER_WINDOWS_ARCH must be amd64 or arm64")
INSTALLED = linkage() == "shared"
TRIPLE = ("x86_64" if ARCH == "amd64" else "aarch64") + "-w64-mingw32"
WORK = sdk_directory(ROOT, ARCH)
SDK = WORK / "sdk"
BUILD = build_directory(ARCH)
TEST_TARGETS = shlex.split(os.environ.get("DEWARPER_TEST_TARGETS", ""))
TEST_ARGUMENTS = (["-DCMAKE_TEST_LAUNCHER=" + os.environ.get("DEWARPER_TEST_LAUNCHER", ""),
                   "-DDEWARPER_TEST_PYTHON="] if TEST_TARGETS else [])
NUMERIC_ARGUMENTS = ["-D" + name + "=" + os.environ[name]
                     for name in ("DEWARPER_EIGEN_ARCHIVE", "DEWARPER_CERES_ARCHIVE")
                     if os.environ.get(name)]
NOTICES = BUILD / "notices"

environment = os.environ.copy()
environment["PATH"] = os.pathsep.join([str(WORK / "bin"), str(WORK / "toolchain/bin"), environment["PATH"]])
environment["PKG_CONFIG_LIBDIR"] = os.pathsep.join(
    str(SDK / path) for path in ("lib/pkgconfig", "share/pkgconfig")
)
environment["PKG_CONFIG_PATH"] = environment["PKG_CONFIG_LIBDIR"]

winsparkle = updater_sources.fetch("winsparkle") if INSTALLED else None
subprocess.run(
    ["python3", ROOT / "packaging/windows/collect-notices.py", "--output", NOTICES],
    env=environment, check=True,
)
if INSTALLED:
    LINKAGE_ARGUMENTS = [
        "-DUnwind_LIBRARY:FILEPATH=" + str(WORK / "toolchain" / TRIPLE / "lib/libunwind.dll.a"),
        "-DDEWARPER_EMBED_MODELS=OFF",
        "-DDEWARPER_WINDOWS_INSTALLED=ON",
        "-DDEWARPER_WINSPARKLE_DIR=" + str(winsparkle),
        "-DDEWARPER_UPDATE_FEED_URL="
        + update_hosting.feed("appcast-windows.xml", update_hosting.repository()),
        "-DDEWARPER_UPDATE_PRERELEASE_FEED_URL="
        + update_hosting.feed("appcast-windows-beta.xml", update_hosting.repository()),
        "-DDEWARPER_UPDATE_PUBLIC_KEY=" + os.environ.get("DEWARPER_UPDATE_PUBLIC_KEY", ""),
    ]
else:
    LINKAGE_ARGUMENTS = [
        "-DwxWidgets_USE_STATIC=ON",
        "-DUnwind_LIBRARY:FILEPATH=" + str(WORK / "toolchain" / TRIPLE / "lib/libunwind.a"),
        "-Dpkgcfg_lib_MagickWand_c++:FILEPATH=" + str(WORK / "toolchain" / TRIPLE / "lib/libc++.a"),
        "-Dpkgcfg_lib_MagickWand_pthread:FILEPATH="
        + str(WORK / "toolchain" / TRIPLE / "lib/libpthread.a"),
        "-DDEWARPER_EMBED_MODELS=ON",
        "-DDEWARPER_WINDOWS_INSTALLED=OFF",
    ]
subprocess.run(
    [
        "cmake",
        "-S",
        ROOT,
        "-B",
        BUILD,
        "-G",
        "Ninja",
        "-DCMAKE_TOOLCHAIN_FILE=" + str(WORK / "llvm-mingw.cmake"),
        "-DCMAKE_PREFIX_PATH=" + str(SDK),
        *NUMERIC_ARGUMENTS,
        "-DwxWidgets_CONFIG_EXECUTABLE=" + str(SDK / "bin/wx-config"),
        *LINKAGE_ARGUMENTS,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_C_FLAGS=" + " ".join(compile_definitions(ARCH)),
        "-DCMAKE_CXX_FLAGS=" + " ".join(compile_definitions(ARCH)),
        "-DCMAKE_EXE_LINKER_FLAGS=" + ("" if INSTALLED else "-static ") + " ".join(link_flags(ARCH))
        + " -lurlmon -L" + str(SDK / "lib"),
        "-DDEWARPER_BUILD_GUI=ON",
        "-DDEWARPER_GPU=ON",
        "-DDEWARPER_ML=OFF",
        "-DBUILD_TESTING=" + ("ON" if TEST_TARGETS else "OFF"),
        *TEST_ARGUMENTS,
        "-DDEWARPER_ACKNOWLEDGMENTS_HEADER=" + str(NOTICES / "acknowledgments.hpp"),
    ],
    env=environment,
    check=True,
)
build_command = ["cmake", "--build", BUILD, "--parallel", os.environ.get("JOBS", "6")]
if TEST_TARGETS:
    build_command += ["--target", "autodewarp", "autodewarp-batch", "Dewarper", *TEST_TARGETS]
subprocess.run(build_command, env=environment, check=True)
