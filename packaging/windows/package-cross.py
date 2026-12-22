#!/usr/bin/env python3
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import zipfile

from windows_targets import build_directory, linkage, sdk_directory, system_library

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packaging"))
sys.path.insert(0, str(ROOT / "po"))
from gpu_support import require_gpu
from models_support import copy_to, require_embedded
import platform_strings
from release_version import numeric_version as numeric_part, release_version
import updater_sources
ARCH = os.environ.get("DEWARPER_WINDOWS_ARCH", "amd64")
if ARCH not in ("amd64", "arm64"):
    raise SystemExit("DEWARPER_WINDOWS_ARCH must be amd64 or arm64")
INSTALLED = linkage() == "shared"
TRIPLE = ("x86_64" if ARCH == "amd64" else "aarch64") + "-w64-mingw32"
WORK = sdk_directory(ROOT, ARCH)
SDK = WORK / "sdk"
TOOLCHAIN = WORK / "toolchain"
BUILD = build_directory(ARCH)
DIST = ROOT / "dist"
STAGING = WORK / "package-stage"
VERSION = release_version(ROOT)
PACKAGE = STAGING / f"dewarper-{VERSION}-windows-{ARCH}-{'setup' if INSTALLED else 'portable'}"
WINSPARKLE = updater_sources.folder("winsparkle") / ("x64" if ARCH == "amd64" else "ARM64") / "Release"
SIGN = os.environ.get("DEWARPER_WINDOWS_SIGN_COMMAND", "")
BUILD_INFO = STAGING / "build-info"
EXECUTABLES = ("autodewarp.exe", "autodewarp-batch.exe", "dewarper.exe")
WINDOWS_PAYLOAD = {*EXECUTABLES, "COPYING", "ACKNOWLEDGMENTS"}
IDENTIFIER = "org.dbmiller.dewarper"
TARGET_CHECK_SPEC = importlib.util.spec_from_file_location(
    "check_target", Path(__file__).with_name("check-target.py"))
target_check = importlib.util.module_from_spec(TARGET_CHECK_SPEC)
TARGET_CHECK_SPEC.loader.exec_module(target_check)


def copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def numeric_version(version):
    return numeric_part(version) + ".0"


def installed_files(directory):
    paths = sorted(directory.rglob("*"))
    files = [path for path in paths if path.is_file()]
    folders = sorted((path for path in paths if path.is_dir()), key=lambda path: -len(path.parts))
    lines = ([str(path.relative_to(directory)).replace("/", "\\") for path in files]
             + [str(path.relative_to(directory)).replace("/", "\\") + "\\" for path in folders])
    for line in lines:
        if not re.fullmatch(r"[A-Za-z0-9._+\-]+(\\[A-Za-z0-9._+\-]+)*\\?", line):
            raise RuntimeError(f"The installer cannot record the name {line!r}")
    script = directory.parent / (directory.name + "-files.nsh")
    script.write_text("!macro INSTALLED_FILES HANDLE\n"
                      + "".join(f'  FileWrite ${{HANDLE}} "{line}$\\r$\\n"\n' for line in lines)
                      + "!macroend\n")
    return script


def installer_messages(directory):
    defined = subprocess.check_output(["makensis", "-HDRINFO"], text=True)
    language_files = Path(re.search(r"\bNSISDIR=([^,\n]+)", defined)[1]) / "Contrib/Language files"
    messages = directory.parent / (directory.name + "-messages.nsh")
    platform_strings.nsis(language_files, messages)
    return messages


def write_installer(directory):
    if SIGN:
        for binary in sorted([*directory.glob("*.exe"), *directory.glob("*.dll")]):
            subprocess.run([*shlex.split(SIGN), str(binary)], check=True)
    installer = directory.parent / (directory.name + ".exe")
    subprocess.run(["makensis", "-V2", "-INPUTCHARSET", "UTF8", "-DVERSION=" + VERSION,
                    "-DNUMERIC_VERSION=" + numeric_version(VERSION), "-DARCH=" + ARCH,
                    "-DSTAGE=" + str(directory), "-DOUTPUT=" + str(installer),
                    "-DFILES=" + str(installed_files(directory)),
                    "-DMESSAGES=" + str(installer_messages(directory)),
                    *(["-DSIGN=" + SIGN] if SIGN else []),
                    str(Path(__file__).with_name("installer.nsi"))],
                   env=dict(os.environ, LC_ALL="en_US.UTF-8"), check=True)
    return installer


def write_zip(directory):
    archive = directory.parent / (directory.name + ".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as output:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                output.write(path, path.name)
    return archive


def imported_libraries(binary, toolchain):
    report = subprocess.check_output([toolchain / "bin/llvm-readobj", "--coff-imports", binary],
                                     text=True)
    return re.findall(r"^  Name: (.+)$", report, re.MULTILINE)


def bundle_libraries(package, toolchain):
    folders = (SDK / "bin", SDK / "lib", toolchain / TRIPLE / "bin", WINSPARKLE)
    available = {path.name.lower(): path for folder in folders if folder.is_dir()
                 for path in folder.glob("*.dll") if not path.is_symlink()}
    bundled, queue = {}, [package / name for name in EXECUTABLES]
    while queue:
        for name in imported_libraries(queue.pop(), toolchain):
            if system_library(name) or name.lower() in bundled:
                continue
            source = available.get(name.lower())
            if source is None:
                raise RuntimeError(f"No {name} in the SDK, the toolchain or WinSparkle")
            staged = package / source.name
            copy_file(source, staged)
            if source.parent != WINSPARKLE:
                subprocess.run([toolchain / "bin/llvm-strip", "--strip-all", staged], check=True)
            bundled[name.lower()] = staged
            queue.append(staged)
    if "winsparkle.dll" not in bundled:
        raise RuntimeError("dewarper.exe does not load WinSparkle: build it with DEWARPER_WINDOWS_LINKAGE=shared")
    return sorted(bundled.values())


def stage_executable(source, staged, architecture, toolchain):
    copy_file(source, staged)
    subprocess.run([toolchain / "bin/llvm-strip", "--strip-all", staged], check=True)
    report = subprocess.check_output(
        [toolchain / "bin/llvm-readobj", "--file-headers", "--coff-imports", staged],
        text=True,
    )
    machine = "IMAGE_FILE_MACHINE_AMD64" if architecture == "amd64" else "IMAGE_FILE_MACHINE_ARM64"
    if machine not in report:
        raise RuntimeError(f"Wrong executable architecture: {staged}")
    imports = re.findall(r"^  Name: (.+)$", report, re.MULTILINE)
    if not imports:
        raise RuntimeError(f"No DLL imports were parsed: {staged}")
    if b"<activeCodePage" not in staged.read_bytes():
        raise RuntimeError(f"Missing UTF-8 Windows application manifest: {staged}")
    unexpected = [library for library in imports if not system_library(library)]
    if unexpected and not INSTALLED:
        raise RuntimeError(f"Non-system DLL imports: {unexpected}")
    target_report = target_check.check_executable(
        staged, architecture, str(toolchain / "bin/llvm-objdump"))
    if target_report["violations"]:
        raise RuntimeError(f"{staged.name} does not support {target_report['target']}: "
                           + "; ".join(target_report["violations"]))
    return report, target_report


def main():
    magick_configuration = SDK / "include/ImageMagick-7/MagickCore/magick-baseconfig.h"
    if "#define MAGICKCORE_ZERO_CONFIGURATION_SUPPORT 1" not in magick_configuration.read_text():
        raise RuntimeError("Rebuild the Windows SDK with zero-configuration ImageMagick before packaging")

    for directory in (PACKAGE, BUILD_INFO):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)

    manifest = {
        "identifier": IDENTIFIER,
        "version": VERSION,
        "architecture": ARCH,
        "minimum_os": target_check.target(ARCH)["name"],
        "gui_source_sha256": hashlib.sha256(
            (ROOT / "src/gui/dewarper_app.cpp").read_bytes()
        ).hexdigest(),
        "source_sha256": {
            path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            for path in (
                "CMakeLists.txt",
                "packaging/windows/load_config.S",
                "packaging/windows/windows_targets.py",
                "packaging/windows/check-target.py",
                "src/gui/dewarper_app.cpp",
                "src/gui/background_job.hpp",
                "include/dewarper/pipeline.hpp",
                "src/pipeline.cpp",
                "src/pipeline_output.cpp",
                "src/pipeline_layer_crop.cpp",
                "src/session.cpp",
                "COPYING",
            )
        },
        "executables": [],
    }
    for name in EXECUTABLES:
        staged = PACKAGE / name
        report, target_report = stage_executable(BUILD / name, staged, ARCH, TOOLCHAIN)
        (BUILD_INFO / (name + ".imports.txt")).write_text(report)
        (BUILD_INFO / (name + ".target-check.json")).write_text(json.dumps(target_report, indent=2) + "\n")
        manifest["executables"].append(
            {
                "name": name,
                "file": str(staged),
                "imports": list(target_report["imports"]),
                "pe_versions": target_report["pe_versions"],
                "load_config": target_report["load_config"],
                "sha256": hashlib.sha256(staged.read_bytes()).hexdigest(),
            }
        )

    if INSTALLED:
        manifest["libraries"] = {}
        for library in bundle_libraries(PACKAGE, TOOLCHAIN):
            library_report = target_check.check_executable(
                library, ARCH, str(TOOLCHAIN / "bin/llvm-objdump"))
            if library_report["violations"]:
                raise RuntimeError(f"{library.name} does not support {library_report['target']}: "
                                   + "; ".join(library_report["violations"]))
            manifest["libraries"][library.name] = hashlib.sha256(library.read_bytes()).hexdigest()
    manifest["gpu"] = require_gpu(BUILD, [PACKAGE / name for name in EXECUTABLES])
    manifest["models"] = (copy_to(BUILD, PACKAGE / "models") if INSTALLED
                          else require_embedded(BUILD, [PACKAGE / name for name in EXECUTABLES]))
    if manifest["gpu"]:
        dawn_build = SDK / "share/dawn-onnxruntime/build.json"
        if not dawn_build.is_file():
            raise RuntimeError("The Windows SDK has no Dawn and ONNX Runtime: run build-cross-sdk.py")
        manifest["dawn_onnxruntime"] = json.loads(dawn_build.read_text())

    copy_file(ROOT / "COPYING", PACKAGE / "COPYING")
    copy_file(BUILD / "notices/ACKNOWLEDGMENTS", PACKAGE / "ACKNOWLEDGMENTS")
    copy_file(ROOT / "packaging/numerics/manifest.json", BUILD_INFO / "numerical-recipe.json")
    copy_file(ROOT / "packaging/numerics/patches.json", BUILD_INFO / "numerical-patches.json")
    manifest["numerical_dependencies"] = json.loads((ROOT / "packaging/numerics/manifest.json").read_text())
    copy_file(WORK / "sources.json", BUILD_INFO / "dependency-sources.json")
    copy_file(WORK / "toolchain-source.json", BUILD_INFO / "toolchain-source.json")
    (BUILD_INFO / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    payload = WINDOWS_PAYLOAD | ({*manifest["libraries"], "models"} if INSTALLED else set())
    if {path.name for path in PACKAGE.iterdir()} != payload:
        raise RuntimeError("The Windows package must contain only the three executables, "
                           "COPYING and ACKNOWLEDGMENTS, and when installed their DLLs and models")

    archive = write_installer(PACKAGE) if INSTALLED else write_zip(PACKAGE)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    checksum = archive.with_suffix(archive.suffix + ".sha256")
    checksum.write_text(digest + "  " + archive.name + "\n")
    published_archive = DIST / archive.name
    copy_file(archive, published_archive)
    copy_file(checksum, DIST / checksum.name)
    print(published_archive, published_archive.stat().st_size, digest)
    print(BUILD_INFO)


if __name__ == "__main__":
    main()
