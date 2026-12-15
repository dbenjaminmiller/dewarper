#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys

from windows_targets import linkage, sdk_directory

ROOT = Path(__file__).resolve().parents[2]
ARCH = os.environ.get("DEWARPER_WINDOWS_ARCH", "amd64")
if ARCH not in ("amd64", "arm64"):
    raise SystemExit("DEWARPER_WINDOWS_ARCH must be amd64 or arm64")
TRIPLE = ("x86_64" if ARCH == "amd64" else "aarch64") + "-w64-mingw32"
WORK = sdk_directory(ROOT, ARCH)
SOURCES = WORK / "sources"
TOOLCHAIN = WORK / "toolchain"
parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, help="build-local notice output directory")
args = parser.parse_args()
DESTINATION = args.output if args.output else WORK / "licenses"
HEADER = DESTINATION / "acknowledgments.hpp" if args.output else WORK / "acknowledgments.hpp"
DESTINATION.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "packaging"))
sys.path.insert(0, str(ROOT / "packaging/numerics"))
import acknowledgments
from numerics_notices import windows_components
import updater_sources


COMPONENTS = [
    ("Tesseract orientation models tessdata_fast 4.1.0", ROOT / "resources/ocr", ["COPYING", "readme.md", "provenance.json"], []),
    ("Tesseract 5.5.3", SOURCES / "tesseract", ["LICENSE", "AUTHORS"], []),
    ("Leptonica 1.85.0", SOURCES / "leptonica", ["leptonica-license.txt"], []),
    (
        "wxWidgets 3.3.3",
        SOURCES / "wxwidgets",
        ["docs/licence.txt", "docs/lgpl.txt"],
        [],
    ),
    ("OpenCV 5.0.0", SOURCES / "opencv", ["COPYRIGHT", "LICENSE"], []),
    (
        "SoftFloat",
        SOURCES / "opencv",
        ["modules/core/3rdparty/SoftFloat/COPYING.txt"],
        [],
    ),
    (
        "FLANN",
        SOURCES / "opencv",
        ["modules/flann/include/opencv2/flann/defines.h"],
        [],
    ),
    ("Annoy", SOURCES / "opencv", ["modules/features/3rdparty/annoy/LICENSE"], []),
    *([(
        "Carotene",
        ROOT / "packaging/licenses/carotene",
        ["LICENSE.txt"],
        [SOURCES / "opencv/hal/carotene"],
    )] if ARCH == "arm64" else []),
    (
        "oneTBB 2023.1.0",
        SOURCES / "tbb",
        ["LICENSE.txt", "third-party-programs.txt"],
        ["include", "src/tbb"],
    ),
    *windows_components(),
    ("glog 0.7.1", SOURCES / "glog", ["COPYING"], []),
    ("nlohmann JSON 3.12.0", SOURCES / "json", ["LICENSE.MIT"], []),
    ("ImageMagick 7.1.2-31", SOURCES / "imagemagick", ["NOTICE", "LICENSE"], []),
    ("liblzma 5.8.1", SOURCES / "xz", ["COPYING.0BSD"], ["src/liblzma"]),
    ("Zstandard 1.5.7", SOURCES / "zstd", ["LICENSE"], []),
    ("bzip2 1.0.8", SOURCES / "bzip2", ["LICENSE"], []),
    ("zlib 1.3.1", SOURCES / "zlib", ["LICENSE"], []),
    ("libjpeg-turbo 3.1.2", SOURCES / "jpeg", ["LICENSE.md", "README.ijg"], []),
    ("libpng 1.6.50", SOURCES / "png", ["LICENSE"], []),
    ("LibTIFF 4.7.1", SOURCES / "tiff", ["LICENSE.md"], []),
    ("OpenJPEG 2.5.3", SOURCES / "openjpeg", ["LICENSE"], []),
    ("WebP 1.6.0", SOURCES / "webp", ["COPYING", "PATENTS"], []),
    ("Little CMS 2.17", SOURCES / "lcms", ["LICENSE"], []),
    ("libheif 1.20.2", SOURCES / "heif", ["COPYING"], ["libheif"]),
    (
        "libde265 1.0.16",
        SOURCES / "de265",
        ["libde265/COPYING", "COPYING"],
        ["libde265"],
    ),
    ("AOM 3.13.1", SOURCES / "aom", ["LICENSE", "PATENTS"], []),
    ("OpenEXR 3.5.1", SOURCES / "openexr", ["LICENSE.md", "PATENTS"], []),
    ("Imath 3.2.3", SOURCES / "imath", ["LICENSE.md"], []),
    ("libdeflate 1.26", SOURCES / "libdeflate", ["COPYING"], []),
    ("OpenJPH 0.32.0", SOURCES / "openjph", ["LICENSE"], []),
    ("x86inc", SOURCES / "aom", ["third_party/x86inc/LICENSE"], []),
    ("PCRE2", SOURCES / "wxwidgets", ["3rdparty/pcre/LICENCE.md"], []),
    ("NanoSVG", SOURCES / "wxwidgets", ["3rdparty/nanosvg/LICENSE.txt"], []),
    ("CORE-MATH", ROOT / "third_party/core-math", ["LICENSE"], [""]),
    (
        "Dawn and ONNX Runtime",
        WORK / "sdk/share/dawn-onnxruntime",
        ["NOTICES.txt"],
        [],
    ),
    (
        "Models",
        ROOT / "third_party/models",
        ["COPYRIGHT", "LICENSE.docaligner", "LICENSE.paddleocr", "LICENSE.efficienttam"],
        [],
    ),
    *([("WinSparkle 0.9.4", updater_sources.folder("winsparkle"), ["COPYING", "COPYING.expat"], [])]
      if linkage() == "shared" else []),
    ("LLVM runtimes", TOOLCHAIN, ["LICENSE.TXT"], []),
    (
        "MinGW-w64 runtime",
        TOOLCHAIN / TRIPLE / "share/mingw32",
        ["COPYING.MinGW-w64-runtime.txt", "COPYING.winpthreads.txt"],
        [],
    ),
]


def recorded(path):
    for base, shown in ((ROOT, Path()), (WORK, Path("output/cross-build") / WORK.name)):
        if path.is_relative_to(base):
            return str(shown / path.relative_to(base))
    return str(path)


def copyright_notices(directory, roots, licence_text):
    notices = set()
    texts = [licence_text]
    for root in roots:
        for source in (directory / root).rglob("*"):
            if source.is_file() and source.suffix in (".c", ".h", ".cpp", ".hpp"):
                texts.append(source.read_text(errors="replace")[:6000])
    for text in texts:
        for line in text.splitlines():
            if re.search(r"copyright\s*(?:\(c\)|©|[12][0-9]{3})", line, re.I):
                clean = re.sub(r"^\s*(?://|/\*|\*|#)\s*", "", line).strip()
                clean = clean.rstrip("*/ ")
                if "[yyyy]" not in clean and "<year>" not in clean:
                    notices.add(clean)
    return "\n".join(sorted(notices))


sections = [acknowledgments.INTRODUCTION]
manifest = []
for name, directory, files, roots in COMPONENTS:
    texts = []
    entries = []
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    output = DESTINATION / slug
    output.mkdir(exist_ok=True)
    for index, filename in enumerate(files):
        path = directory / filename
        if not path.exists():
            raise FileNotFoundError(path)
        content = path.read_text(errors="replace")
        if path.suffix == ".h":
            content = content.split("*/", 1)[0] + "*/"
        if content.strip() not in texts:
            texts.append(content.strip())
        shutil.copyfile(path, output / (str(index + 1) + "-" + path.name))
        entries.append(
            {
                "source": recorded(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    licences = "\n\n".join(texts)
    copyrights = copyright_notices(directory, roots, licences)
    sections.append(
        name + "\n" + "=" * len(name) + "\n\n" + copyrights + "\n\n" + licences
    )
    manifest.append({"component": name, "notices": entries})

text = "\n\n".join(sections) + "\n"
header = "#pragma once\n" + acknowledgments.declaration(text, "DEWARPER_NOTICES")
acknowledgments.write(DESTINATION, text, header, HEADER)
(DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print("Collected", len(COMPONENTS), "Windows runtime component notices")
