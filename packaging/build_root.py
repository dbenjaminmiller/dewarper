#!/usr/bin/env python3
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_root() -> Path:
    if os.environ.get("DEWARPER_BUILD_ROOT"):
        return Path(os.environ["DEWARPER_BUILD_ROOT"]).absolute()
    configuration = PROJECT_ROOT / ".build-root"
    if configuration.is_file():
        lines = [line.strip() for line in configuration.read_text().splitlines()]
        volume = next((Path(line) for line in lines if line and not line.startswith("#")), None)
        if volume is not None and volume.is_dir():
            return volume
    return PROJECT_ROOT / "output"


if __name__ == "__main__":
    print(build_root())
