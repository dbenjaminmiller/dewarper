#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from deployment_targets import minimum_macos
from linkage import is_static, output_directory, sdk_name

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packaging"))
import pinned_sources as pinned  # noqa: E402
ARCH = os.environ.get("DEWARPER_MACOS_ARCH", "arm64")
if ARCH not in ("arm64", "x86_64"):
    raise SystemExit("DEWARPER_MACOS_ARCH must be arm64 or x86_64")
MINIMUM = minimum_macos(ARCH)
STATIC = is_static()
OUTPUT = output_directory(ROOT)
PREFIX = OUTPUT / "dependencies" / sdk_name(ARCH)
WORK = OUTPUT / "cross-build" / sdk_name(ARCH) / "codecs"
SOURCES = OUTPUT / "dependency-sources/macos-codecs"
PACKAGES = json.loads((Path(__file__).with_name("codec-sources.json")).read_text())
JOBS = os.environ.get("DEWARPER_BUILD_JOBS", "4")
SDK = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
ENV = os.environ.copy()
ENV.update({
    "CC": "/usr/bin/clang", "CXX": "/usr/bin/clang++",
    "MACOSX_DEPLOYMENT_TARGET": MINIMUM, "SDKROOT": SDK,
    "CFLAGS": f"-arch {ARCH} -O2 -mmacosx-version-min={MINIMUM} -Werror=unguarded-availability-new",
    "CXXFLAGS": f"-arch {ARCH} -O2 -mmacosx-version-min={MINIMUM} -Werror=unguarded-availability-new",
    "CPPFLAGS": "-I" + str(PREFIX / "include"),
    "LDFLAGS": f"-arch {ARCH} -mmacosx-version-min={MINIMUM} -L" + str(PREFIX / "lib"),
    "PKG_CONFIG_PATH": str(PREFIX / "lib/pkgconfig"),
    "PKG_CONFIG_LIBDIR": str(PREFIX / "lib/pkgconfig"),
    "lt_cv_sys_max_cmd_len": "262144",
})


def run(name, command, cwd=None):
    print(name, " ".join(map(str, command)), flush=True)
    with (WORK / (name + ".log")).open("a") as log:
        subprocess.run(list(map(str, command)), env=ENV, cwd=cwd,
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def source(name):
    package = PACKAGES[name]
    archive = SOURCES / (name + "-" + package["version"] + ".tar")
    if not archive.exists():
        local_archive = ROOT / package["local"] if package.get("local") else None
        if local_archive is not None and local_archive.is_file():
            shutil.copy2(local_archive, archive)
    pinned.download(package["url"], archive, package["checksum"])
    return pinned.unpack(archive, SOURCES / (name + "-" + package["version"]))


def cmake(name, options=(), subdirectory=""):
    marker = WORK / (name + ".done")
    if marker.exists():
        return
    directory = WORK / name
    run(name, ["cmake", "-S", source(name) / subdirectory, "-B", directory,
               "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
               "-DCMAKE_INSTALL_PREFIX=" + str(PREFIX),
               "-DCMAKE_PREFIX_PATH=" + str(PREFIX),
               "-DCMAKE_IGNORE_PREFIX_PATH=/opt/homebrew;/usr/local",
               "-DCMAKE_FIND_FRAMEWORK=LAST",
               "-DCMAKE_OSX_SYSROOT=" + SDK,
               "-DCMAKE_OSX_ARCHITECTURES=" + ARCH,
               "-DCMAKE_OSX_DEPLOYMENT_TARGET=" + MINIMUM,
               "-DCMAKE_INSTALL_RPATH=" + str(PREFIX / "lib"),
               "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
               "-DBUILD_SHARED_LIBS=" + ("OFF" if STATIC else "ON"), "-DBUILD_TESTING=OFF",
               *options])
    run(name, ["cmake", "--build", directory, "--parallel", JOBS])
    run(name, ["cmake", "--install", directory])
    marker.touch()


def autotools(name, options=()):
    marker = WORK / (name + ".done")
    if marker.exists():
        return
    directory = WORK / name
    directory.mkdir(exist_ok=True)
    kind = ["--enable-static", "--disable-shared"] if STATIC else ["--enable-shared", "--disable-static"]
    run(name, [source(name) / "configure", "--prefix=" + str(PREFIX),
               *kind, "--host=" + ARCH + "-apple-darwin", *options], cwd=directory)
    run(name, ["make", "-j" + JOBS], cwd=directory)
    run(name, ["make", "install"], cwd=directory)
    marker.touch()


def meson(name, options=()):
    marker = WORK / (name + ".done")
    if marker.exists():
        return
    directory = WORK / name
    cross_options = []
    if ARCH != os.uname().machine:
        cross_file = WORK / "meson-cross.ini"
        cross_file.write_text(
            "[binaries]\nc = '/usr/bin/clang'\ncpp = '/usr/bin/clang++'\n"
            "ar = '/usr/bin/ar'\nstrip = '/usr/bin/strip'\npkg-config = '/opt/homebrew/bin/pkgconf'\n"
            f"[host_machine]\nsystem = 'darwin'\ncpu_family = '{ARCH}'\ncpu = '{ARCH}'\nendian = 'little'\n"
            f"[built-in options]\nc_args = ['-arch', '{ARCH}', '-mmacosx-version-min={MINIMUM}', "
            "'-Werror=unguarded-availability-new']\n"
            f"c_link_args = ['-arch', '{ARCH}', '-mmacosx-version-min={MINIMUM}']\n")
        cross_options = ["--cross-file", cross_file]
    run(name, ["meson", "setup", directory, source(name), *cross_options,
               "--prefix=" + str(PREFIX), "--buildtype=release",
               "--default-library=" + ("static" if STATIC else "shared"),
               "--wrap-mode=nodownload", *options])
    run(name, ["ninja", "-C", directory, "-j", JOBS])
    run(name, ["ninja", "-C", directory, "install"])
    marker.touch()


def kind(shared, static):
    return static if STATIC else shared


def remove_tiff_package():
    shutil.rmtree(PREFIX / "lib/cmake/tiff", ignore_errors=True)


def build(name):
    if name == "libdeflate":
        cmake(name, [*kind(["-DLIBDEFLATE_BUILD_STATIC_LIB=OFF"], ["-DLIBDEFLATE_BUILD_SHARED_LIB=OFF"]),
                     "-DLIBDEFLATE_BUILD_GZIP=OFF"])
    elif name == "jpeg-turbo":
        cmake(name, [*kind(["-DENABLE_SHARED=ON", "-DENABLE_STATIC=OFF"],
                           ["-DENABLE_SHARED=OFF", "-DENABLE_STATIC=ON"]),
                     "-DWITH_JPEG8=ON", "-DWITH_TURBOJPEG=OFF"])
    elif name == "libpng":
        cmake(name, [*kind(["-DPNG_STATIC=OFF"], ["-DPNG_SHARED=OFF", "-DPNG_FRAMEWORK=OFF"]),
                     "-DPNG_TESTS=OFF", "-DPNG_TOOLS=OFF"])
    elif name == "zstd":
        cmake(name, [*kind(["-DZSTD_BUILD_STATIC=OFF"], ["-DZSTD_BUILD_SHARED=OFF"]),
                     "-DZSTD_BUILD_PROGRAMS=OFF", "-DZSTD_BUILD_TESTS=OFF"], "build/cmake")
    elif name == "xz":
        cmake(name, ["-DXZ_TOOL_XZ=OFF", "-DXZ_TOOL_XZDEC=OFF", "-DXZ_TOOL_LZMADEC=OFF",
                     "-DXZ_TOOL_LZMAINFO=OFF", "-DXZ_TOOL_SCRIPTS=OFF", "-DENABLE_NLS=OFF"])
    elif name == "pcre2":
        cmake(name, ["-DPCRE2_BUILD_PCRE2_8=ON", "-DPCRE2_BUILD_PCRE2_16=ON",
                     "-DPCRE2_BUILD_PCRE2_32=ON", "-DPCRE2_SUPPORT_JIT=ON",
                     "-DPCRE2_BUILD_TESTS=OFF", "-DPCRE2_BUILD_PCRE2GREP=OFF"])
    elif name == "webp":
        flags = ["ANIM_UTILS", "CWEBP", "DWEBP", "GIF2WEBP", "IMG2WEBP", "VWEBP",
                 "WEBPINFO", "WEBPMUX", "EXTRAS"]
        cmake(name, ["-DWEBP_BUILD_" + flag + "=OFF" for flag in flags])
    elif name == "libtiff":
        cmake(name, ["-Dtiff-tools=OFF", "-Dtiff-tests=OFF", "-Dtiff-contrib=OFF",
                     "-Dtiff-docs=OFF", *kind(["-Dtiff-static=OFF"], ["-Dtiff-static=ON"]),
                     "-Dlerc=OFF"])
        if STATIC:
            remove_tiff_package()
    elif name == "freetype":
        cmake(name, ["-DFT_DISABLE_HARFBUZZ=ON", "-DFT_DISABLE_BROTLI=ON"])
    elif name == "openjpeg":
        cmake(name, [*kind(["-DBUILD_STATIC_LIBS=OFF"], ["-DBUILD_STATIC_LIBS=ON"]),
                     "-DBUILD_CODEC=OFF", "-DBUILD_DOC=OFF"])
    elif name == "openjph":
        cmake(name, ["-DOJPH_BUILD_EXECUTABLES=OFF", "-DOJPH_BUILD_TESTS=OFF"])
    elif name == "little-cms2":
        autotools(name, ["--without-jpeg", "--without-tiff"])
    elif name == "libzip":
        cmake(name, ["-DBUILD_TOOLS=OFF", "-DBUILD_REGRESS=OFF", "-DBUILD_EXAMPLES=OFF",
                     "-DBUILD_DOC=OFF", "-DENABLE_OPENSSL=OFF", "-DENABLE_GNUTLS=OFF",
                     "-DENABLE_MBEDTLS=OFF"])
    elif name == "libde265":
        cmake(name, ["-DENABLE_SDL=OFF", "-DENABLE_DECODER=OFF", "-DENABLE_ENCODER=OFF"])
    elif name == "dav1d":
        meson(name, ["-Denable_tools=false", "-Denable_tests=false"])
    elif name == "aom":
        cmake(name, ["-DENABLE_DOCS=OFF", "-DENABLE_EXAMPLES=OFF", "-DENABLE_TESTDATA=OFF",
                     "-DENABLE_TESTS=OFF", "-DENABLE_TOOLS=OFF", "-DENABLE_APPS=OFF",
                     "-DCONFIG_TUNE_VMAF=0", "-DAOM_TARGET_CPU=" + ("arm64" if ARCH == "arm64" else "x86_64")])
    elif name == "libavif":
        cmake(name, ["-DAVIF_CODEC_AOM=SYSTEM", "-DAVIF_CODEC_DAV1D=SYSTEM",
                     "-DAVIF_CODEC_RAV1E=OFF", "-DAVIF_CODEC_SVT=OFF", "-DAVIF_BUILD_APPS=OFF",
                     "-DAVIF_BUILD_TESTS=OFF", "-DAVIF_LIBYUV=OFF"])
    else:
        raise ValueError(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("packages", nargs="*", help="Build selected packages only")
    args = parser.parse_args()
    PREFIX.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    SOURCES.mkdir(parents=True, exist_ok=True)
    order = ["libdeflate", "jpeg-turbo", "libpng", "pcre2", "webp", "xz", "zstd",
             "libtiff", "freetype", "openjpeg", "openjph", "little-cms2", "libzip",
             "libde265", "dav1d", "aom", "libavif"]
    for name in args.packages or order:
        build(name)
    mapping = {name: {**package, "source_root": str(SOURCES / (name + "-" + package["version"]))}
               for name, package in PACKAGES.items()}
    (SOURCES / "source-manifest.json").write_text(json.dumps(mapping, indent=2) + "\n")


if __name__ == "__main__":
    main()
