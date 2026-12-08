#!/usr/bin/env python3
import concurrent.futures
from datetime import datetime
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
import subprocess
import sys

from windows_targets import compile_definitions, link_flags, linkage, sdk_directory, target

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packaging"))
import pinned_sources as pinned  # noqa: E402
ARCH = os.environ.get("DEWARPER_WINDOWS_ARCH", "amd64")
if ARCH not in ("amd64", "arm64"):
    raise SystemExit("DEWARPER_WINDOWS_ARCH must be amd64 or arm64")
LINKAGE = linkage()
SHARED = LINKAGE == "shared"
TRIPLE = ("x86_64" if ARCH == "amd64" else "aarch64") + "-w64-mingw32"
WORK = sdk_directory(ROOT, ARCH)
CACHE = ROOT / "output/cross-build/windows-amd64"
SOURCES = WORK / "sources"
DOWNLOADS = WORK / "downloads"
PREFIX = WORK / "sdk"
TOOLCHAIN = WORK / "toolchain/bin"
BUILD = WORK / "build"
LOGS = WORK / "logs"
JOBS = os.environ.get("JOBS", "6")
TARGET_CFLAGS = " ".join(compile_definitions(ARCH))
TARGET_LDFLAGS = " ".join(link_flags(ARCH))
LDFLAGS = "-L" + str(PREFIX / "lib") if SHARED else "-static " + TARGET_LDFLAGS

PACKAGES = {
    "leptonica": (
        "1.85.0",
        "https://github.com/DanBloomberg/leptonica/releases/download/1.85.0/leptonica-1.85.0.tar.gz",
        "3745ae3bf271a6801a2292eead83ac926e3a9bc1bf622e9cd4dd0f3786e17205",
    ),
    "tesseract": (
        "5.5.3",
        "https://github.com/tesseract-ocr/tesseract/archive/refs/tags/5.5.3.tar.gz",
        "9218e62793116d42a9f6d14cd9348518b27f382096eea3d0f2d1a24616bb5884",
    ),
    "zlib": (
        "1.3.1",
        "https://zlib.net/fossils/zlib-1.3.1.tar.gz",
        "9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23",
    ),
    "jpeg": (
        "3.1.2",
        "https://github.com/libjpeg-turbo/libjpeg-turbo/archive/refs/tags/3.1.2.tar.gz",
        "560f6338b547544c4f9721b18d8b87685d433ec78b3c644c70d77adad22c55e6",
    ),
    "png": (
        "1.6.50",
        "https://github.com/pnggroup/libpng/archive/refs/tags/v1.6.50.tar.gz",
        "71158e53cfdf2877bc99bcab33641d78df3f48e6e0daad030afe9cb8c031aa46",
    ),
    "tiff": (
        "4.7.1",
        "https://download.osgeo.org/libtiff/tiff-4.7.1.tar.gz",
        "f698d94f3103da8ca7438d84e0344e453fe0ba3b7486e04c5bf7a9a3fabe9b69",
    ),
    "openjpeg": (
        "2.5.3",
        "https://github.com/uclouvain/openjpeg/archive/refs/tags/v2.5.3.tar.gz",
        "368fe0468228e767433c9ebdea82ad9d801a3ad1e4234421f352c8b06e7aa707",
    ),
    "webp": (
        "1.6.0",
        "https://github.com/webmproject/libwebp/archive/refs/tags/v1.6.0.tar.gz",
        "93a852c2b3efafee3723efd4636de855b46f9fe1efddd607e1f42f60fc8f2136",
    ),
    "eigen": (
        "3.4.0",
        "https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz",
        "8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72",
    ),
    "glog": (
        "0.7.1",
        "https://github.com/google/glog/archive/refs/tags/v0.7.1.tar.gz",
        "00e4a87e87b7e7612f519a41e491f16623b12423620006f59f5688bfd8d13b08",
    ),
    "ceres": (
        "2.2.0",
        "https://github.com/ceres-solver/ceres-solver/archive/refs/tags/2.2.0.tar.gz",
        "12efacfadbfdc1bbfa203c236e96f4d3c210bed96994288b3ff0c8e7c6f350d4",
    ),
    "json": (
        "3.12.0",
        "https://github.com/nlohmann/json/archive/refs/tags/v3.12.0.tar.gz",
        "4b92eb0c06d10683f7447ce9406cb97cd4b453be18d7279320f7b2f025c10187",
    ),
    "tbb": (
        "2023.1.0",
        "https://github.com/uxlfoundation/oneTBB/archive/refs/tags/v2023.1.0.tar.gz",
        "191288b52e1e6b17198000b64d77d194bb65e791be46ebc606e9b091781e2070",
    ),
    "opencv": (
        "5.0.0",
        "https://github.com/opencv/opencv/archive/refs/tags/5.0.0.tar.gz",
        "b0528f5a1d379d59d4701cb28c36e22214cc51cf64594e5b56f2d3e6c0233095",
    ),
    "imagemagick": (
        "7.1.2-31",
        "https://github.com/ImageMagick/ImageMagick/archive/refs/tags/7.1.2-31.tar.gz",
        "34d9cc3acddc3e3c429d23af60eda5ceaac477a8b296ddb9469f773f44a80a5f",
    ),
    "wxwidgets": (
        "3.3.3",
        "https://github.com/wxWidgets/wxWidgets/releases/download/v3.3.3/wxWidgets-3.3.3.tar.bz2",
        "81b09d6dd9f1ed9301f8c55a968a488d0491f264dc2bab19a7e407ac67009482",
    ),
    "lcms": (
        "2.17",
        "https://github.com/mm2/Little-CMS/releases/download/lcms2.17/lcms2-2.17.tar.gz",
        "d11af569e42a1baa1650d20ad61d12e41af4fead4aa7964a01f93b08b53ab074",
    ),
    "de265": (
        "1.0.16",
        "https://github.com/strukturag/libde265/releases/download/v1.0.16/libde265-1.0.16.tar.gz",
        "b92beb6b53c346db9a8fae968d686ab706240099cdd5aff87777362d668b0de7",
    ),
    "aom": (
        "3.13.1",
        "https://storage.googleapis.com/aom-releases/libaom-3.13.1.tar.gz",
        "19e45a5a7192d690565229983dad900e76b513a02306c12053fb9a262cbeca7d",
    ),
    "heif": (
        "1.20.2",
        "https://github.com/strukturag/libheif/releases/download/v1.20.2/libheif-1.20.2.tar.gz",
        "68ac9084243004e0ef3633f184eeae85d615fe7e4444373a0a21cebccae9d12a",
    ),
    "xz": (
        "5.8.1",
        "https://github.com/tukaani-project/xz/releases/download/v5.8.1/xz-5.8.1.tar.gz",
        "507825b599356c10dca1cd720c9d0d0c9d5400b9de300af00e4d1ea150795543",
    ),
    "zstd": (
        "1.5.7",
        "https://github.com/facebook/zstd/archive/refs/tags/v1.5.7.tar.gz",
        "37d7284556b20954e56e1ca85b80226768902e2edabd3b649e9e72c0c9012ee3",
    ),
    "bzip2": (
        "1.0.8",
        "https://sourceware.org/pub/bzip2/bzip2-1.0.8.tar.gz",
        "ab5a03176ee106d3f0fa90e381da478ddae405918153cca248e682cd0c4a2269",
    ),
    "libdeflate": (
        "1.26",
        "https://github.com/ebiggers/libdeflate/archive/refs/tags/v1.26.tar.gz",
        "bba03fffc5538576213675ce6968fcff6ce2e67d82e4d5febea2d05f9f13cf85",
    ),
    "openjph": (
        "0.32.0",
        "https://github.com/aous72/OpenJPH/archive/refs/tags/0.32.0.tar.gz",
        "5cb1ebe18e5ee1322d23ff2130b37562d447d1ad5586c3d16cf84be3ae30f719",
    ),
    "imath": (
        "3.2.3",
        "https://github.com/AcademySoftwareFoundation/Imath/archive/refs/tags/v3.2.3.tar.gz",
        "e10c12b3f21f45bf08e09d4215d9c7691368d747beebd840de0b6fefed2df9f8",
    ),
    "openexr": (
        "3.5.1",
        "https://github.com/AcademySoftwareFoundation/openexr/archive/refs/tags/v3.5.1.tar.gz",
        "61559d6d0657f228f8dd5e3165ed6b74437b95e81849ad41c6d3493c0c144c1d",
    ),
}


def download(label, url, archive, digest):
    if not archive.is_file() or pinned.sha256(archive) != digest:
        print("Download", label, flush=True)
        pinned.download(url, archive, digest)


def download_package(item):
    name, (version, url, digest) = item
    archive = DOWNLOADS / (name + ".tar")
    if not archive.exists() and (CACHE / "downloads" / archive.name).is_file():
        shutil.copy2(CACHE / "downloads" / archive.name, archive)
    download(name + " " + version, url, archive, digest)
    pinned.unpack(archive, SOURCES / name)
    return {"name": name, "version": version, "url": url, "sha256": digest}


def run(name, command, cwd=None, environment=None):
    print(name, " ".join(map(str, command)), flush=True)
    with (LOGS / (name + ".log")).open("a") as log:
        subprocess.run(
            list(map(str, command)),
            cwd=cwd,
            env=environment or ENV,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def cmake(name, *options, source_subdirectory="", target_api_level=True):
    marker = BUILD / (name + ".done")
    if marker.exists():
        return
    directory = BUILD / name
    if target_api_level:
        options = [
            option.replace("=", "=" + TARGET_CFLAGS + " ", 1)
            if option.startswith(("-DCMAKE_C_FLAGS=", "-DCMAKE_CXX_FLAGS="))
            else option
            for option in options
        ]
    else:
        options = ["-DCMAKE_C_FLAGS=", "-DCMAKE_CXX_FLAGS=", *options]
    run(
        name,
        [
            "cmake",
            "-S",
            SOURCES / name / source_subdirectory,
            "-B",
            directory,
            "-G",
            "Ninja",
            "-DCMAKE_TOOLCHAIN_FILE=" + str(WORK / "llvm-mingw.cmake"),
            "-DCMAKE_INSTALL_PREFIX=" + str(PREFIX),
            "-DCMAKE_PREFIX_PATH=" + str(PREFIX),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_SHARED_LIBS=" + ("ON" if SHARED else "OFF"),
            "-DBUILD_TESTING=OFF",
            *options,
        ],
    )
    run(name, ["cmake", "--build", directory, "--parallel", JOBS])
    run(name, ["cmake", "--install", directory])
    if SHARED:
        if name == "zlib" and not (PREFIX / "lib/libz.dll.a").is_symlink():
            (PREFIX / "lib/libz.dll.a").symlink_to("libzlib.dll.a")
        if name == "tbb" and not (PREFIX / "lib/libtbb.dll.a").is_symlink():
            (PREFIX / "lib/libtbb.dll.a").symlink_to("libtbb12.dll.a")
    else:
        for import_library in PREFIX.rglob("*.dll.a"):
            import_library.unlink()
        for shared_library in PREFIX.rglob("*.dll"):
            shared_library.unlink()
    if name == "zlib" and not SHARED:
        for alias in ("libz.a", "libzlib.a"):
            (PREFIX / "lib" / alias).symlink_to("libzlibstatic.a")
    if name == "tbb" and not SHARED and not (PREFIX / "lib/libtbb.a").is_symlink():
        (PREFIX / "lib/libtbb.a").symlink_to("libtbb12.a")
    if name == "tiff":
        fix_tiff_dependencies()
    marker.touch()


def autotools(name, *options):
    marker = BUILD / (name + ".done")
    if name == "imagemagick" and marker.exists():
        configuration = PREFIX / "include/ImageMagick-7/MagickCore/magick-baseconfig.h"
        if not configuration.exists() or not all(
                "#define MAGICKCORE_" + feature + " 1" in configuration.read_text()
                for feature in ("ZERO_CONFIGURATION_SUPPORT", "OPENEXR_DELEGATE")):
            marker.unlink()
    if marker.exists():
        return
    directory = BUILD / name
    directory.mkdir(exist_ok=True)
    environment = ENV.copy()
    environment.update(
        {
            "CC": TRIPLE + "-clang",
            "CXX": TRIPLE + "-clang++",
            "AR": "llvm-ar",
            "RANLIB": "llvm-ranlib",
            "RC": TRIPLE + "-windres",
            "WINDRES": TRIPLE + "-windres",
            "CPPFLAGS": "-I" + str(PREFIX / "include"),
            "LDFLAGS": (LDFLAGS + " -L" + str(PREFIX / "lib")).strip(),
        }
    )
    if SHARED:
        environment.update({"OBJDUMP": "llvm-objdump", "DLLTOOL": "llvm-dlltool", "NM": "llvm-nm",
                            "lt_cv_deplibs_check_method": "pass_all"})
    run(
        name,
        [
            SOURCES / name / "configure",
            "--host=" + TRIPLE,
            "--build=aarch64-apple-darwin",
            "--prefix=" + str(PREFIX),
            *(("--enable-shared", "--disable-static") if SHARED
              else ("--disable-shared", "--enable-static")),
            *options,
        ],
        directory,
        environment,
    )
    run(name, ["make", "-j" + JOBS], directory, environment)
    run(name, ["make", "install"], directory, environment)
    marker.touch()


def fix_tiff_dependencies():
    config = PREFIX / "lib/cmake/tiff/TiffConfig.cmake"
    if config.exists() and "find_dependency(WebP CONFIG)" not in config.read_text():
        config.write_text(
            "include(CMakeFindDependencyMacro)\nfind_dependency(ZLIB)\n"
            "find_dependency(JPEG)\nfind_dependency(WebP CONFIG)\n" + config.read_text()
        )
    zstd = "zstd::libzstd_shared" if SHARED else "zstd::libzstd_static"
    zstd_alias = "add_library(ZSTD::ZSTD ALIAS " + zstd + ")\n"
    zstd_target = (
        "add_library(ZSTD::ZSTD INTERFACE IMPORTED)\n"
        "set_property(TARGET ZSTD::ZSTD PROPERTY INTERFACE_LINK_LIBRARIES " + zstd + ")\n"
    )
    if (
        config.exists()
        and (PREFIX / "lib/cmake/liblzma").exists()
        and "find_dependency(liblzma CONFIG)" not in config.read_text()
    ):
        config.write_text(
            "include(CMakeFindDependencyMacro)\nfind_dependency(liblzma CONFIG)\n"
            "find_dependency(zstd CONFIG)\nif(NOT TARGET ZSTD::ZSTD)\n"
            + zstd_target + "endif()\n" + config.read_text()
        )

    if config.exists():
        legacy = (
            "if(NOT TARGET CMath::CMath)\n"
            'include("${CMAKE_CURRENT_LIST_DIR}/FindCMath.cmake")\nendif()\n'
        )
        contents = config.read_text().replace(legacy, "").replace(zstd_alias, zstd_target)
        if "add_library(CMath::CMath INTERFACE IMPORTED)" not in contents:
            contents = (
                "if(NOT TARGET CMath::CMath)\nadd_library(CMath::CMath INTERFACE IMPORTED)\n"
                "set_property(TARGET CMath::CMath PROPERTY INTERFACE_LINK_LIBRARIES m)\n"
                "endif()\n" + contents
            )
        config.write_text(contents)


def build_bzip2():
    marker = BUILD / "bzip2.done"
    if marker.exists():
        return
    directory = BUILD / "bzip2"
    directory.mkdir(exist_ok=True)
    units = (
        "blocksort",
        "huffman",
        "crctable",
        "randtable",
        "compress",
        "decompress",
        "bzlib",
    )
    objects = []
    for unit in units:
        output = directory / (unit + ".o")
        run(
            "bzip2",
            [
                TOOLCHAIN / (TRIPLE + "-clang"),
                "-O2",
                *compile_definitions(ARCH),
                "-c",
                SOURCES / "bzip2" / (unit + ".c"),
                "-o",
                output,
            ],
        )
        objects.append(output)
    if SHARED:
        (PREFIX / "bin").mkdir(exist_ok=True)
        run("bzip2", [TOOLCHAIN / (TRIPLE + "-clang"), "-shared", "-o", PREFIX / "bin/libbz2-1.dll",
                      *objects, "-Wl,--out-implib," + str(PREFIX / "lib/libbz2.dll.a")])
    else:
        run("bzip2", [TOOLCHAIN / "llvm-ar", "rcs", PREFIX / "lib/libbz2.a", *objects])
    shutil.copyfile(SOURCES / "bzip2/bzlib.h", PREFIX / "include/bzlib.h")
    marker.touch()


TARGET_STAMP = WORK / "windows-target.json"
target_record = json.dumps(
    {"architecture": ARCH, "cflags": TARGET_CFLAGS, "ldflags": TARGET_LDFLAGS}, indent=2
) + "\n"


def api_level(record):
    try:
        values = json.loads(record)
    except ValueError:
        return None
    match = re.search(r"-D_WIN32_WINNT=0x([0-9A-Fa-f]+)", values.get("cflags", ""))
    return (values.get("architecture"), int(match.group(1), 16)) if match else None


if (BUILD.exists() or PREFIX.exists()) and (
    not TARGET_STAMP.exists() or TARGET_STAMP.read_text() != target_record
):
    built = api_level(TARGET_STAMP.read_text()) if TARGET_STAMP.exists() else None
    wanted = api_level(target_record)
    if built and built[0] == wanted[0] and built[1] <= wanted[1]:
        print(f"Windows target raised to {target(ARCH)['name']}; the SDK built for the older "
              "one serves it and is kept", flush=True)
    else:
        print("Windows target changed, or unknown: the previous SDK and build directories "
              "are moved aside, and the SDK built anew", flush=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        for folder in (BUILD, PREFIX):
            if folder.exists():
                aside = folder.with_name(f"{folder.name}.superseded-{stamp}")
                folder.rename(aside)
                print(f"  {folder} -> {aside}", flush=True)
for folder in (SOURCES, DOWNLOADS, PREFIX, BUILD, LOGS):
    folder.mkdir(parents=True, exist_ok=True)
TARGET_STAMP.write_text(target_record)

toolchain_version = "20260922"
toolchain_url = (
    "https://github.com/mstorsjo/llvm-mingw/releases/download/"
    + toolchain_version
    + "/llvm-mingw-"
    + toolchain_version
    + "-ucrt-macos-universal.tar.xz"
)
toolchain_sha256 = "52e5f5a7b131021d0c39a37a38fa380a1da7885cd04bd61afd0cd4ecfb8bc1f3"
toolchain_archive = DOWNLOADS / "llvm-mingw.tar.xz"
if ARCH != "amd64" or SHARED:
    if not TOOLCHAIN.parent.exists() and (CACHE / "toolchain").is_dir():
        TOOLCHAIN.parent.symlink_to((CACHE / "toolchain").resolve(), target_is_directory=True)
    if not toolchain_archive.exists() and (CACHE / "downloads/llvm-mingw.tar.xz").is_file():
        toolchain_archive.symlink_to((CACHE / "downloads/llvm-mingw.tar.xz").resolve())
if not (TOOLCHAIN / (TRIPLE + "-clang++")).exists():
    if TOOLCHAIN.parent.is_symlink():
        TOOLCHAIN.parent.unlink()
    elif TOOLCHAIN.parent.exists():
        shutil.rmtree(TOOLCHAIN.parent)
    download("LLVM-MinGW " + toolchain_version, toolchain_url, toolchain_archive,
             toolchain_sha256)
    pinned.unpack(toolchain_archive, TOOLCHAIN.parent)
if toolchain_archive.exists():
    (WORK / "toolchain-source.json").write_text(
        json.dumps(
            {
                "name": "LLVM-MinGW",
                "version": toolchain_version,
                "url": toolchain_url,
                "sha256": hashlib.sha256(toolchain_archive.read_bytes()).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )

ENV = os.environ.copy()
ENV.update(
    {
        "PATH": str(TOOLCHAIN) + os.pathsep + ENV["PATH"],
        "PKG_CONFIG_LIBDIR": str(PREFIX / "lib/pkgconfig")
        + os.pathsep
        + str(PREFIX / "share/pkgconfig"),
        "PKG_CONFIG_PATH": str(PREFIX / "lib/pkgconfig")
        + os.pathsep
        + str(PREFIX / "share/pkgconfig"),
        "CFLAGS": "-O2 " + TARGET_CFLAGS,
        "CXXFLAGS": "-O2 " + TARGET_CFLAGS,
        "LDFLAGS": LDFLAGS,
    }
)

if SHARED:
    pkg_config = WORK / "bin/pkg-config"
    pkg_config.parent.mkdir(exist_ok=True)
    pkg_config.write_text('#!/bin/sh\nexec /opt/homebrew/bin/pkg-config "$@"\n')
    ENV["PATH"] = str(pkg_config.parent) + os.pathsep + ENV["PATH"]
else:
    pkg_config = TOOLCHAIN / "pkg-config"
    pkg_config.write_text('#!/bin/sh\nexec /opt/homebrew/bin/pkg-config --static "$@"\n')
pkg_config.chmod(0o755)

(WORK / "llvm-mingw.cmake").write_text(f"""set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR {"AMD64" if ARCH == "amd64" else "aarch64"})
set(CMAKE_C_COMPILER \"{TOOLCHAIN}/{TRIPLE}-clang\")
set(CMAKE_CXX_COMPILER \"{TOOLCHAIN}/{TRIPLE}-clang++\")
set(CMAKE_RC_COMPILER \"{TOOLCHAIN}/{TRIPLE}-windres\")
set(CMAKE_AR \"{TOOLCHAIN}/llvm-ar\")
set(CMAKE_RANLIB \"{TOOLCHAIN}/llvm-ranlib\")
# Minimum Windows: {target(ARCH)["name"]}. Fix the SDK API level for every
# source and write the matching PE OS/subsystem versions into executables.
set(CMAKE_C_FLAGS_INIT \"{TARGET_CFLAGS}\")
set(CMAKE_CXX_FLAGS_INIT \"{TARGET_CFLAGS}\")
set(CMAKE_EXE_LINKER_FLAGS_INIT \"{LDFLAGS}\")
set(CMAKE_SHARED_LINKER_FLAGS_INIT \"{LDFLAGS if SHARED else TARGET_LDFLAGS}\")
set(ZLIB_USE_STATIC_LIBS {"OFF" if SHARED else "ON"})
set(CMAKE_FIND_ROOT_PATH \"{PREFIX}\" \"{TOOLCHAIN.parent}/{TRIPLE}\")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
""")

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
    manifest = list(executor.map(download_package, PACKAGES.items()))
(WORK / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
fix_tiff_dependencies()
stereo_source = SOURCES / "opencv/modules/stereo/src/stereo_geom.cpp"
if "#include <iterator>" not in stereo_source.read_text():
    stereo_source.write_text("#include <iterator>\n" + stereo_source.read_text())
aom_optimization = SOURCES / "aom/build/cmake/aom_optimization.cmake"
aom_optimization.write_text(
    aom_optimization.read_text().replace(
        "${CMAKE_ASM_NASM_COMPILER} -hf", "${CMAKE_ASM_NASM_COMPILER} -h all"
    )
)
heif_jpeg_encoder = SOURCES / "heif/heifio/encoder_jpeg.cc"
if "#include <cstdlib>" not in heif_jpeg_encoder.read_text():
    heif_jpeg_encoder.write_text("#include <cstdlib>\n" + heif_jpeg_encoder.read_text())
tesseract_project = SOURCES / "tesseract/CMakeLists.txt"
tesseract_project.write_text(tesseract_project.read_text().replace(
    'MATCHES "arm64|aarch64.*|AARCH64.*"', 'MATCHES "arm64|ARM64|aarch64.*|AARCH64.*"'
))
wx_project = SOURCES / "wxwidgets/CMakeLists.txt"
wx_project.write_text(
    wx_project.read_text().replace(
        'if(APPLE AND NOT CMAKE_VERSION VERSION_LESS "3.16")',
        'if(APPLE AND NOT CMAKE_SYSTEM_NAME STREQUAL "Windows" AND NOT CMAKE_VERSION VERSION_LESS "3.16")',
    )
)

cmake("zlib", "-DZLIB_BUILD_EXAMPLES=OFF")
cmake(
    "jpeg",
    "-DENABLE_SHARED=" + ("ON" if SHARED else "OFF"),
    "-DENABLE_STATIC=" + ("OFF" if SHARED else "ON"),
    "-DWITH_TURBOJPEG=OFF",
    "-DWITH_TOOLS=OFF",
    "-DWITH_TESTS=OFF",
)
cmake(
    "png", "-DPNG_SHARED=" + ("ON" if SHARED else "OFF"), "-DPNG_STATIC=" + ("OFF" if SHARED else "ON"),
    "-DPNG_TESTS=OFF", "-DPNG_TOOLS=OFF"
)
cmake(
    "webp",
    "-DWEBP_BUILD_ANIM_UTILS=OFF",
    "-DWEBP_BUILD_CWEBP=OFF",
    "-DWEBP_BUILD_DWEBP=OFF",
    "-DWEBP_BUILD_GIF2WEBP=OFF",
    "-DWEBP_BUILD_IMG2WEBP=OFF",
    "-DWEBP_BUILD_VWEBP=OFF",
    "-DWEBP_BUILD_WEBPINFO=OFF",
    "-DWEBP_BUILD_EXTRAS=OFF",
)
cmake(
    "xz",
    "-DXZ_TOOL_XZ=OFF",
    "-DXZ_TOOL_XZDEC=OFF",
    "-DXZ_TOOL_LZMADEC=OFF",
    "-DXZ_TOOL_LZMAINFO=OFF",
    "-DXZ_DOC=OFF",
    "-DXZ_NLS=OFF",
)
cmake(
    "zstd",
    "-DZSTD_BUILD_PROGRAMS=OFF",
    "-DZSTD_BUILD_TESTS=OFF",
    "-DZSTD_BUILD_SHARED=" + ("ON" if SHARED else "OFF"),
    "-DZSTD_BUILD_STATIC=" + ("OFF" if SHARED else "ON"),
    source_subdirectory="build/cmake",
)
build_bzip2()
cmake(
    "tiff",
    "-Dtiff-tools=OFF",
    "-Dtiff-tests=OFF",
    "-Dtiff-contrib=OFF",
    "-Dtiff-docs=OFF",
    "-Dlzma=ON",
    "-Dzstd=ON",
    "-Dlibdeflate=OFF",
    "-Djbig=OFF",
    "-Dwebp=ON",
)
cmake("openjpeg", "-DBUILD_CODEC=OFF", "-DBUILD_DOC=OFF")
leptonica_marker = BUILD / "leptonica.done"
leptonica_metadata = PREFIX / "lib/pkgconfig/lept.pc"
if leptonica_marker.exists() and (
    not leptonica_metadata.exists() or "libjpeg" not in leptonica_metadata.read_text()
):
    leptonica_marker.unlink()
cmake(
    "leptonica", "-DBUILD_PROG=OFF", "-DSW_BUILD=OFF", "-DENABLE_ZLIB=ON",
    "-DENABLE_PNG=ON", "-DENABLE_GIF=OFF", "-DENABLE_JPEG=ON",
    "-DENABLE_TIFF=ON", "-DENABLE_WEBP=OFF", "-DENABLE_OPENJPEG=OFF",
)
(PREFIX / "lib/pkgconfig/lept.pc").write_bytes(
    (PREFIX / "lib/pkgconfig/lept_Release.pc").read_bytes()
)
leptonica_config = PREFIX / "lib/cmake/leptonica/LeptonicaConfig.cmake"
leptonica_dependencies = "include(CMakeFindDependencyMacro)\nfind_dependency(Tiff CONFIG)\n"
if leptonica_dependencies not in leptonica_config.read_text():
    leptonica_config.write_text(leptonica_dependencies + leptonica_config.read_text())
cmake(
    "tesseract", "-DBUILD_TRAINING_TOOLS=OFF", "-DBUILD_TESTS=OFF",
    "-DOPENMP_BUILD=OFF", "-DGRAPHICS_DISABLED=ON", "-DDISABLE_TIFF=ON",
    "-DDISABLE_ARCHIVE=ON", "-DDISABLE_CURL=ON", "-DENABLE_NATIVE=OFF",
    "-DLEPT_TIFF_RESULT=1", "-DCMAKE_CXX_FLAGS=-D_USE_MATH_DEFINES",
)
cmake("eigen", "-DEIGEN_BUILD_DOC=OFF", "-DEIGEN_BUILD_PKGCONFIG=ON")
cmake(
    "glog",
    "-DWITH_GFLAGS=OFF",
    "-DWITH_GTEST=OFF",
    "-DWITH_UNWIND=none",
    "-DWITH_SYMBOLIZE=OFF",
)
if not SHARED:
    cmake(
        "ceres",
        "-DSUITESPARSE=OFF",
        "-DCXSPARSE=OFF",
        "-DLAPACK=OFF",
        "-DUSE_CUDA=OFF",
        "-DACCELERATESPARSE=OFF",
        "-DEIGENSPARSE=ON",
        "-DMINIGLOG=OFF",
        "-DBUILD_EXAMPLES=OFF",
        "-DBUILD_BENCHMARKS=OFF",
        "-DEXPORT_BUILD_DIR=OFF",
    )
cmake("json", "-DJSON_BuildTests=OFF")
cmake(
    "libdeflate",
    "-DLIBDEFLATE_BUILD_SHARED_LIB=" + ("ON" if SHARED else "OFF"),
    "-DLIBDEFLATE_BUILD_STATIC_LIB=" + ("OFF" if SHARED else "ON"),
    "-DLIBDEFLATE_BUILD_GZIP=OFF",
)
cmake("openjph", "-DOJPH_BUILD_EXECUTABLES=OFF", "-DOJPH_BUILD_TESTS=OFF")
cmake("imath", "-DIMATH_BUILD_PYTHON=OFF", "-DIMATH_BUILD_EXAMPLES=OFF")
cmake(
    "openexr",
    "-DOPENEXR_BUILD_TOOLS=OFF",
    "-DOPENEXR_BUILD_EXAMPLES=OFF",
    "-DOPENEXR_INSTALL_EXAMPLES=OFF",
    "-DOPENEXR_BUILD_PYTHON=OFF",
    "-DOPENEXR_FORCE_INTERNAL_IMATH=OFF",
    "-DOPENEXR_FORCE_INTERNAL_DEFLATE=OFF",
    "-DOPENEXR_FORCE_INTERNAL_OPENJPH=OFF",
    "-DOPENEXR_USE_INTERNAL_OPENJPH=0",
)
cmake(
    "tbb",
    "-DTBB_TEST=OFF",
    "-DTBB_EXAMPLES=OFF",
    "-DTBB_STRICT=OFF",
    "-DTBB4PY_BUILD=OFF",
    "-DTBBMALLOC_BUILD=OFF",
    *(["-DCMAKE_CXX_FLAGS=-DLOAD_LIBRARY_SAFE_CURRENT_DIRS=0x00002000"] if SHARED else []),
)
opencv_marker = BUILD / "opencv.done"
opencv_modules = PREFIX / "lib/cmake/opencv5/OpenCVModules.cmake"


def opencv_with(definition, target):
    if SHARED:
        configuration = BUILD / "opencv/cvconfig.h"
        return configuration.exists() and "#define " + definition in configuration.read_text()
    return opencv_modules.exists() and target in opencv_modules.read_text()


def opencv_complete():
    return opencv_with("HAVE_TBB", "$<LINK_ONLY:tbb>") and opencv_with("HAVE_OPENEXR", "OpenEXR::")


if opencv_marker.exists() and not opencv_complete():
    opencv_marker.unlink()
cmake(
    "opencv",
    "-DBUILD_LIST=core,imgproc,imgcodecs,calib,geometry,features2d,flann",
    "-DBUILD_TESTS=OFF",
    "-DBUILD_PERF_TESTS=OFF",
    "-DBUILD_EXAMPLES=OFF",
    "-DBUILD_opencv_apps=OFF",
    "-DWITH_FFMPEG=OFF",
    "-DWITH_GSTREAMER=OFF",
    "-DWITH_OPENCL=OFF",
    "-DWITH_OPENVINO=OFF",
    "-DWITH_LAPACK=OFF",
    "-DWITH_IPP=OFF",
    "-DWITH_ITT=OFF",
    "-DWITH_TBB=ON",
    "-DBUILD_TBB=OFF",
    "-DWITH_OPENEXR=ON",
    "-DBUILD_OPENEXR=OFF",
    "-DWITH_JASPER=OFF",
    "-DWITH_AVIF=OFF",
    "-DWITH_GDAL=OFF",
    "-DWITH_GDCM=OFF",
    "-DBUILD_JPEG=OFF",
    "-DBUILD_PNG=OFF",
    "-DBUILD_TIFF=OFF",
    "-DBUILD_OPENJPEG=OFF",
    "-DBUILD_WEBP=OFF",
    "-DBUILD_ZLIB=OFF",
    "-DOPENCV_ENABLE_NONFREE=OFF",
    "-DWITH_PROTOBUF=OFF",
    "-DBUILD_PROTOBUF=OFF",
)
if not opencv_complete():
    raise SystemExit("OpenCV was built without oneTBB or OpenEXR; see " + str(LOGS / "opencv.log"))

print("CMake SDK libraries complete", flush=True)

autotools("lcms", "--without-jpeg", "--without-tiff")
cmake("de265", "-DENABLE_SDL=OFF", "-DENABLE_DECODER=OFF", "-DENABLE_ENCODER=OFF")
cmake(
    "aom",
    "-DCONFIG_AV1_ENCODER=0",
    "-DENABLE_TESTS=OFF",
    "-DENABLE_EXAMPLES=OFF",
    "-DENABLE_TOOLS=OFF",
    "-DENABLE_DOCS=OFF",
    "-DAOM_TARGET_CPU=" + ("x86_64" if ARCH == "amd64" else "arm64"),
)
cmake(
    "heif",
    "-DWITH_LIBDE265=ON",
    "-DWITH_LIBDE265_PLUGIN=OFF",
    "-DWITH_AOM_DECODER=ON",
    "-DWITH_AOM_DECODER_PLUGIN=OFF",
    "-DWITH_AOM_ENCODER=OFF",
    "-DWITH_X265=OFF",
    "-DWITH_RAV1E=OFF",
    "-DWITH_SvtEnc=OFF",
    "-DWITH_EXAMPLES=OFF",
    "-DWITH_GDK_PIXBUF=OFF",
    "-DENABLE_PLUGIN_LOADING=OFF",
    *([] if SHARED else ["-DCMAKE_CXX_FLAGS=-DLIBDE265_STATIC_BUILD"]),
)
autotools(
    "imagemagick",
    "--enable-zero-configuration",
    "--without-modules",
    "--disable-openmp",
    "--without-perl",
    "--without-magick-plus-plus",
    "--without-x",
    "--without-zip",
    "--with-bzlib",
    "--with-zstd",
    "--without-autotrace",
    "--without-dps",
    "--without-fftw",
    "--without-flif",
    "--without-fpx",
    "--without-djvu",
    "--without-fontconfig",
    "--without-freetype",
    "--without-raqm",
    "--without-gslib",
    "--without-gvc",
    "--without-dmr",
    "--with-heic",
    "--without-jbig",
    "--without-jxl",
    "--without-lqr",
    "--with-lzma",
    "--with-openexr",
    "--without-pango",
    "--without-raw",
    "--without-rsvg",
    "--without-uhdr",
    "--without-wmf",
    "--without-xml",
    "--with-jpeg",
    "--with-png",
    "--with-tiff",
    "--with-openjp2",
    "--with-webp",
    "--with-lcms",
    "--with-zlib",
    "--with-quantum-depth=16",
    "--enable-hdri",
)
cmake(
    "wxwidgets",
    "-DAPPLE=OFF",
    "-DCMAKE_SYSTEM_NAME=Windows",
    "-DwxBUILD_SHARED=" + ("ON" if SHARED else "OFF"),
    "-DwxBUILD_SAMPLES=OFF",
    "-DwxBUILD_TESTS=OFF",
    "-DwxBUILD_DEMOS=OFF",
    "-DwxBUILD_INSTALL=ON",
    "-DwxBUILD_USE_STATIC_RUNTIME=" + ("OFF" if SHARED else "ON"),
    "-DwxBUILD_INSTALL_PLATFORM_SUBDIR=OFF",
    "-DwxBUILD_WIN32_MSVC_NAMING=OFF",
    "-DwxUSE_WEBVIEW=OFF",
    "-DwxUSE_MEDIACTRL=OFF",
    "-DwxUSE_OPENGL=OFF",
    "-DwxUSE_LIBJPEG=sys",
    "-DwxUSE_LIBPNG=sys",
    "-DwxUSE_LIBTIFF=sys",
    "-DwxUSE_LIBWEBP=sys",
    "-DwxUSE_ZLIB=sys",
    target_api_level=False,
)

wx_release = ".".join(PACKAGES["wxwidgets"][0].split(".")[:2])
wx_config = PREFIX / "lib/wx/config" / (
    "msw-unicode-" + ("" if SHARED else "static-") + wx_release)
wx_config_text = wx_config.read_text()
for target, archive in {
    "ZLIB::ZLIB": "z" if SHARED else "zlibstatic",
    "JPEG::JPEG": "jpeg",
    "liblzma::liblzma": "lzma",
    "ZSTD::ZSTD": "zstd",
    "WebP::webp": "webp",
    "CMath::CMath": "m",
}.items():
    wx_config_text = wx_config_text.replace("$<LINK_ONLY:" + target + ">", archive)
wx_config.write_text(wx_config_text)
for jet_header in (
    SOURCES / "ceres/include/ceres/jet.h",
    PREFIX / "include/ceres/jet.h",
):
    if not jet_header.exists():
        continue
    jet_text = jet_header.read_text()
    for function in ("j0", "j1", "jn"):
        jet_text = jet_text.replace(
            "return " + function + "(", "return _" + function + "("
        )
    jet_header.write_text(jet_text)
for metadata in (PREFIX / "lib/pkgconfig").glob("Magick*.pc"):
    contents = metadata.read_text()
    if "-lurlmon" not in contents:
        contents = contents.replace("-lgdi32 -luser32", "-lurlmon -lgdi32 -luser32")
    metadata.write_text(contents)
dawn_marker = BUILD / "dawn-onnxruntime.done"
dawn_record = hashlib.sha256(b"".join(
    path.read_bytes()
    for path in [ROOT / "packaging/build-dawn-onnxruntime.py", ROOT / "packaging/pinned_sources.py"]
    + sorted((ROOT / "packaging/dawn-onnxruntime/patches").glob("*.patch"))
)).hexdigest() + "\n"
if not dawn_marker.exists() or dawn_marker.read_text() != dawn_record:
    run("dawn-onnxruntime", ["python3", ROOT / "packaging/build-dawn-onnxruntime.py",
                             "--target", "windows-" + ARCH, "--prefix", PREFIX,
                             "--work", BUILD / "dawn-onnxruntime",
                             "--cache", CACHE / "dawn-onnxruntime-downloads",
                             "--toolchain", TOOLCHAIN.parent, "--jobs", JOBS,
                             *(["--shared"] if SHARED else [])])
    dawn_marker.write_text(dawn_record)
print("Windows", ARCH, LINKAGE, "SDK complete", flush=True)
