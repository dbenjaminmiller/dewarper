#!/usr/bin/env python3
import os
from pathlib import Path
import sys

LINKAGES = ("shared", "static")


def linkage() -> str:
    value = os.environ.get("DEWARPER_MACOS_LINKAGE", "shared")
    if value not in LINKAGES:
        raise SystemExit("DEWARPER_MACOS_LINKAGE must be shared or static")
    return value


def is_static() -> bool:
    return linkage() == "static"


def sdk_name(architecture: str) -> str:
    return ("macos-static-" if is_static() else "macos-dist-") + architecture


def output_directory(project: Path) -> Path:
    return (project / "output").resolve()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: linkage.py arm64|x86_64")
    print(sdk_name(sys.argv[1]))
