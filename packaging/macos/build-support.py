#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys

from deployment_targets import minimum_macos
from linkage import is_static, output_directory, sdk_name

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packaging"))
import pinned_sources as pinned  # noqa: E402
OUTPUT = output_directory(ROOT)
SOURCE_ROOT = OUTPUT / "dependency-sources"
UNPACKED = SOURCE_ROOT / "unpacked"
ARCH = os.environ.get("DEWARPER_MACOS_ARCH", "arm64")
if ARCH not in ("arm64", "x86_64"):
    raise SystemExit("DEWARPER_MACOS_ARCH must be arm64 or x86_64")
MINIMUM = minimum_macos(ARCH)
STATIC = is_static()
BUILD_ROOT = OUTPUT / "dependency-build" / sdk_name(ARCH)
PREFIX = OUTPUT / "dependencies" / sdk_name(ARCH)
LOGS = BUILD_ROOT / "support-logs"
PACKAGES = {
    "leptonica": {
        "version": "1.85.0",
        "url": "https://github.com/DanBloomberg/leptonica/releases/download/1.85.0/leptonica-1.85.0.tar.gz",
        "sha256": "3745ae3bf271a6801a2292eead83ac926e3a9bc1bf622e9cd4dd0f3786e17205",
        "local": "output/cross-build/windows-amd64/downloads/leptonica.tar",
        "options": ["-DBUILD_PROG=OFF", "-DSW_BUILD=OFF", "-DENABLE_ZLIB=ON",
                    "-DENABLE_PNG=ON", "-DENABLE_GIF=OFF", "-DENABLE_JPEG=ON",
                    "-DENABLE_TIFF=ON", "-DENABLE_WEBP=OFF", "-DENABLE_OPENJPEG=OFF"],
    },
    "tesseract": {
        "version": "5.5.3",
        "url": "https://github.com/tesseract-ocr/tesseract/archive/refs/tags/5.5.3.tar.gz",
        "sha256": "9218e62793116d42a9f6d14cd9348518b27f382096eea3d0f2d1a24616bb5884",
        "local": "output/cross-build/windows-amd64/downloads/tesseract.tar",
        "options": ["-DBUILD_TRAINING_TOOLS=OFF", "-DBUILD_TESTS=OFF", "-DOPENMP_BUILD=OFF",
                    "-DGRAPHICS_DISABLED=ON", "-DDISABLE_TIFF=ON", "-DDISABLE_ARCHIVE=ON",
                    "-DDISABLE_CURL=ON", "-DLEPT_TIFF_RESULT=0", "-DENABLE_NATIVE=OFF", "-DENABLE_PRECOMPILED_HEADERS=OFF"],
    },
    "gflags": {
        "version": "2.3.1",
        "url": "https://github.com/gflags/gflags/archive/refs/tags/v2.3.1.tar.gz",
        "sha256": "1b5e0648d7b94021895086e65479b4eaca7935eecfffd7dd9512eb576181c53d",
        "options": ["-DBUILD_STATIC_LIBS=OFF", "-DBUILD_TESTING=OFF"],
        "static_options": ["-DBUILD_STATIC_LIBS=ON", "-DBUILD_TESTING=OFF"],
    },
    "glog": {
        "version": "0.7.1",
        "url": "https://github.com/google/glog/archive/refs/tags/v0.7.1.tar.gz",
        "sha256": "00e4a87e87b7e7612f519a41e491f16623b12423620006f59f5688bfd8d13b08",
        "options": [
            "-DWITH_GFLAGS=ON",
            "-DWITH_GTEST=OFF",
            "-DWITH_UNWIND=OFF",
            "-DWITH_PKGCONFIG=ON",
        ],
    },
    "tbb": {
        "version": "2023.1.0",
        "url": "https://github.com/uxlfoundation/oneTBB/archive/refs/tags/v2023.1.0.tar.gz",
        "sha256": "191288b52e1e6b17198000b64d77d194bb65e791be46ebc606e9b091781e2070",
        "options": [
            "-DTBB_TEST=OFF",
            "-DTBB4PY_BUILD=OFF",
            "-DTBB_EXAMPLES=OFF",
            "-DTBB_STRICT=OFF",
            "-DTBB_BIND=OFF",
        ],
    },
    "json": {
        "version": "3.12.0",
        "url": "https://github.com/nlohmann/json/archive/refs/tags/v3.12.0.tar.gz",
        "sha256": "4b92eb0c06d10683f7447ce9406cb97cd4b453be18d7279320f7b2f025c10187",
        "local": "output/cross-build/windows-amd64/downloads/json.tar",
        "options": ["-DJSON_BuildTests=OFF"],
    },
    "imath": {
        "version": "3.2.3",
        "url": "https://github.com/AcademySoftwareFoundation/Imath/archive/refs/tags/v3.2.3.tar.gz",
        "sha256": "e10c12b3f21f45bf08e09d4215d9c7691368d747beebd840de0b6fefed2df9f8",
        "options": ["-DIMATH_BUILD_PYTHON=OFF", "-DIMATH_BUILD_EXAMPLES=OFF"],
    },
    "openexr": {
        "version": "3.5.1",
        "url": "https://github.com/AcademySoftwareFoundation/openexr/archive/refs/tags/v3.5.1.tar.gz",
        "sha256": "61559d6d0657f228f8dd5e3165ed6b74437b95e81849ad41c6d3493c0c144c1d",
        "options": [
            "-DOPENEXR_BUILD_TOOLS=OFF",
            "-DOPENEXR_BUILD_EXAMPLES=OFF",
            "-DOPENEXR_INSTALL_EXAMPLES=OFF",
            "-DOPENEXR_BUILD_PYTHON=OFF",
            "-DOPENEXR_FORCE_INTERNAL_IMATH=OFF",
            "-DOPENEXR_FORCE_INTERNAL_DEFLATE=OFF",
            "-DOPENEXR_FORCE_INTERNAL_OPENJPH=OFF",
            "-DOPENEXR_USE_INTERNAL_OPENJPH=0",
        ],
    },
}


def fetch(item):
    name, package = item
    filename = name + "-" + package["version"]
    archive = SOURCE_ROOT / (filename + ".tar.gz")
    if not archive.exists() and package.get("local"):
        cached = ROOT / package["local"]
        if cached.exists():
            shutil.copy2(cached, archive)
    pinned.download(package["url"], archive, package["sha256"])
    destination = pinned.unpack(archive, UNPACKED / filename)
    return {
        "name": name,
        "version": package["version"],
        "url": package["url"],
        "sha256": package["sha256"],
        "source": str(destination),
    }


def run(name, arguments):
    print(name, " ".join(map(str, arguments)), flush=True)
    with (LOGS / (name + ".log")).open("a") as output:
        subprocess.run(
            arguments,
            env=ENVIRONMENT,
            check=True,
            stdout=output,
            stderr=subprocess.STDOUT,
        )


def build(name):
    package = PACKAGES[name]
    directory = BUILD_ROOT / name
    marker = BUILD_ROOT / (name + ".support.done")
    if marker.exists():
        return
    options = package.get("static_options", package["options"]) if STATIC else package["options"]
    if STATIC and name == "tesseract":
        subprocess.run(["python3", Path(__file__).with_name("system-pkgconfig.py"), PREFIX], check=True)
        tiff = subprocess.check_output(["pkgconf", "--static", "--libs", "libtiff-4"],
                                       env=ENVIRONMENT, text=True).strip()
        options = [*options, "-DCMAKE_CXX_STANDARD_LIBRARIES=" + tiff]
    if name == "openexr":
        for codec, installed in (("libdeflate", PREFIX / "lib/pkgconfig/libdeflate.pc"),
                                 ("OpenJPH", PREFIX / "lib/cmake/openjph/openjph-config.cmake")):
            if not installed.exists():
                raise RuntimeError(f"Build the macOS {codec} codec dependency (build-codecs.py) before OpenEXR")
    run(
        name,
        [
            "cmake",
            "--fresh",
            "-S",
            UNPACKED / (name + "-" + package["version"]),
            "-B",
            directory,
            "-G",
            "Ninja",
            "-DCMAKE_MAKE_PROGRAM=/opt/homebrew/bin/ninja",
            "-DCMAKE_C_COMPILER=/usr/bin/clang",
            "-DCMAKE_CXX_COMPILER=/usr/bin/clang++",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_OSX_DEPLOYMENT_TARGET=" + MINIMUM,
            "-DCMAKE_OSX_ARCHITECTURES=" + ARCH,
            "-DCMAKE_SYSTEM_NAME=Darwin",
            "-DCMAKE_SYSTEM_PROCESSOR=" + ARCH,
            "-DCMAKE_OSX_SYSROOT=" + SDK,
            "-DCMAKE_INSTALL_PREFIX=" + str(PREFIX),
            "-DCMAKE_PREFIX_PATH=" + str(PREFIX),
            "-DCMAKE_IGNORE_PREFIX_PATH=/opt/homebrew;/usr/local",
            "-DCMAKE_FIND_FRAMEWORK=LAST",
            "-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF",
            "-DCMAKE_EXPORT_NO_PACKAGE_REGISTRY=ON",
            "-DCMAKE_EXPORT_PACKAGE_REGISTRY=OFF",
            "-DGFLAGS_REGISTER_BUILD_DIR=OFF",
            "-DGFLAGS_REGISTER_INSTALL_PREFIX=OFF",
            "-DREGISTER_BUILD_DIR=OFF",
            "-DREGISTER_INSTALL_PREFIX=OFF",
            "-DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF",
            "-DCMAKE_INSTALL_RPATH=@loader_path",
            "-DCMAKE_INSTALL_NAME_DIR=@rpath",
            "-DBUILD_SHARED_LIBS=" + ("OFF" if STATIC else "ON"),
            "-DBUILD_TESTING=OFF",
            *options,
        ],
    )
    run(name, ["cmake", "--build", directory, "--parallel", ARGS.jobs])
    run(name, ["cmake", "--install", directory])
    if name == "leptonica":
        generated = PREFIX / "lib/pkgconfig/lept_Release.pc"
        if generated.exists():
            (PREFIX / "lib/pkgconfig/lept.pc").write_bytes(generated.read_bytes())
    marker.touch()


parser = argparse.ArgumentParser()
parser.add_argument("--only", nargs="+", choices=PACKAGES, default=list(PACKAGES))
parser.add_argument("--jobs", default="3")
ARGS = parser.parse_args()
for directory in (SOURCE_ROOT, UNPACKED, BUILD_ROOT, PREFIX, LOGS):
    directory.mkdir(parents=True, exist_ok=True)
SDK = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
ENVIRONMENT = os.environ.copy()
ENVIRONMENT.update(
    {
        "MACOSX_DEPLOYMENT_TARGET": MINIMUM,
        "SDKROOT": SDK,
        "PKG_CONFIG_LIBDIR": str(PREFIX / "lib/pkgconfig"),
        "PKG_CONFIG_PATH": str(PREFIX / "lib/pkgconfig"),
    }
)
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
    manifest = list(executor.map(fetch, PACKAGES.items()))
(SOURCE_ROOT / "macos-support-sources.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)
for component in ARGS.only:
    build(component)
print(f"macOS {ARCH} (minimum {MINIMUM}) support libraries installed:", ", ".join(ARGS.only), flush=True)
