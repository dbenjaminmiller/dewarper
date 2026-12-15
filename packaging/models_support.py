#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packaging"))
from gpu_support import CMAKE_FALSE, architectures  # noqa: E402

SAMPLE = 1 << 16


def cache_value(build: Path, name: str) -> str | None:
    for line in (build / "CMakeCache.txt").read_text(errors="replace").splitlines():
        key, separator, value = line.partition("=")
        if separator and key.split(":", 1)[0] == name:
            return value.strip()
    return None


def models(build: Path) -> list[tuple[str, Path, str]]:
    provenance = json.loads((ROOT / "resources/ocr/provenance.json").read_text())
    carried = [(Path(model["model"]).stem, ROOT / "resources/ocr" / model["model"], model["sha256"])
               for model in provenance["models"]]
    enabled = (cache_value(build, "DEWARPER_ML") or "").upper()
    if enabled in CMAKE_FALSE or enabled.endswith("-NOTFOUND"):
        return carried
    manifest = json.loads((ROOT / "third_party/models/models.json").read_text())
    return carried + [(model["name"], ROOT / "third_party/models" / (model["name"] + ".onnx"),
                       model["sha256"]) for model in manifest["models"]]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def require_embedded(build: Path, programs) -> bool:
    carried = models(build)
    if not carried:
        print(f"Models: none in {build} (DEWARPER_ML)", flush=True)
        return False
    samples = {}
    for name, file, _ in carried:
        data = file.read_bytes()
        samples[name] = (data[:SAMPLE], data[-SAMPLE:])
    for program in programs:
        for part in architectures(Path(program).read_bytes()):
            missing = [name for name, (first, last) in samples.items()
                       if first not in part or last not in part]
            if missing:
                raise RuntimeError(f"{program} does not carry the models {', '.join(missing)}, "
                                   f"although its build has them ({build})")
    print("Models: compiled into " + ", ".join(Path(program).name for program in programs),
          flush=True)
    return True


def require_folder(build: Path, folder: Path) -> bool:
    carried = models(build)
    if not carried:
        print(f"Models: none in {build} (DEWARPER_ML)", flush=True)
        return False
    for name, source, digest in carried:
        file = folder / source.name
        if not file.is_file() or sha256(file) != digest:
            raise RuntimeError(f"{folder} does not hold the model {name} as it is pinned")
    print(f"Models: in {folder}", flush=True)
    return True


def copy_to(build: Path, folder: Path) -> bool:
    carried = models(build)
    if not carried:
        return False
    folder.mkdir(parents=True, exist_ok=True)
    for _, file, _ in carried:
        shutil.copyfile(file, folder / file.name)
    return require_folder(build, folder)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--embedded", type=Path, nargs="+", metavar="PROGRAM")
    group.add_argument("--folder", type=Path)
    group.add_argument("--copy-to", type=Path)
    arguments = parser.parse_args()
    try:
        if arguments.embedded:
            require_embedded(arguments.build, arguments.embedded)
        elif arguments.folder:
            require_folder(arguments.build, arguments.folder)
        else:
            copy_to(arguments.build, arguments.copy_to)
    except RuntimeError as error:
        raise SystemExit(f"error: {error}")


if __name__ == "__main__":
    main()
