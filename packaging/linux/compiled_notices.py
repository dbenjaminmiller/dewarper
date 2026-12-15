#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "packaging"), str(ROOT / "packaging/numerics")]
import acknowledgments
import numerics_notices


class Notice(NamedTuple):
    name: str
    files: list[Path]
    text: str


def dawn_version(prefix: Path) -> str:
    built = json.loads((prefix / "share/dawn-onnxruntime/build.json").read_text())
    return f"Dawn {built['dawn']}, ONNX Runtime {built['onnxruntime']}"


def dawn_onnxruntime(prefix: Path) -> Notice:
    notices = prefix / "share/dawn-onnxruntime/NOTICES.txt"
    return Notice("dawn-onnxruntime", [notices],
                  f"Dawn and ONNX Runtime ({dawn_version(prefix)})\n\n" + notices.read_text())


def models() -> Notice:
    files = [ROOT / "third_party/models" / name for name in
             ("COPYRIGHT", "LICENSE.docaligner", "LICENSE.paddleocr", "LICENSE.efficienttam")]
    texts = dict.fromkeys(path.read_text() for path in files)
    return Notice("models", files, "Models\n\n" + "\n\n".join(texts))


def own_sources() -> list[Notice]:
    orientation = [ROOT / "resources/ocr" / name for name in ("COPYING", "readme.md", "provenance.json")]
    nanosvg = ROOT / "third_party/nanosvg/LICENSE.txt"
    core_math = ROOT / "third_party/core-math"
    copyrights = [line.strip() for source in sorted(core_math.glob("*.c"))
                  for line in source.read_text().splitlines()[:10]
                  if line.strip().startswith("Copyright")]
    return [
        Notice("orientation-model", orientation, "Tesseract tessdata_fast 4.1.0 orientation models\n\n" +
               "\n\n".join(path.read_text() for path in orientation)),
        Notice("nanosvg", [nanosvg],
               "NanoSVG (as carried by wxWidgets 3.3.3)\n\n" + nanosvg.read_text()),
        Notice("core-math", [core_math / "LICENSE"], "CORE-MATH (exp and tanh)\n\n" +
               "\n".join(copyrights) + "\n\n" + (core_math / "LICENSE").read_text()),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--dawn-onnxruntime", type=Path, required=True, metavar="PREFIX")
    args = parser.parse_args()
    json_license = (ROOT / "packaging/licenses/nlohmann-json/LICENSE.MIT").read_text()
    text = "\n\n".join([
        acknowledgments.INTRODUCTION, "JSON for Modern C++\n\n" + json_license,
        *numerics_notices.sections().values(), dawn_onnxruntime(args.dawn_onnxruntime).text,
        models().text, *(notice.text for notice in own_sources())]) + "\n"
    args.output.mkdir(parents=True, exist_ok=True)
    acknowledgments.write(args.output, text, "#pragma once\n\n" + acknowledgments.declaration(text))


if __name__ == "__main__":
    main()
