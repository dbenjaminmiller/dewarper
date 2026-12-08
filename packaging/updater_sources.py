#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packaging"))
import pinned_sources as pinned  # noqa: E402

UPDATERS = {
    "sparkle": {
        "name": "Sparkle",
        "version": "2.10.1",
        "url": "https://github.com/sparkle-project/Sparkle/releases/download/2.10.1/Sparkle-2.10.1.tar.xz",
        "sha256": "1a856d2a9edb8e628de88121d7be04cf0e2167f8641650b78fca00b14244cf27",
        "license": "MIT",
        "homepage": "https://sparkle-project.org",
        "archive": "dependency-sources/Sparkle-2.10.1.tar.xz",
        "folder": "dependencies/sparkle-2.10.1",
        "strip": 0,
    },
    "winsparkle": {
        "name": "WinSparkle",
        "version": "0.9.4",
        "url": "https://github.com/vslavik/winsparkle/releases/download/v0.9.4/WinSparkle-0.9.4.zip",
        "sha256": "6037df37fc263bd1650a1c4949681a9d40ffe991d01f35892a406cb5d103c976",
        "license": "MIT",
        "homepage": "https://winsparkle.org",
        "archive": "cross-build/downloads/WinSparkle-0.9.4.zip",
        "folder": "cross-build/winsparkle-0.9.4",
        "strip": 0,
        "skip": ("__MACOSX",),
        "root": "WinSparkle-0.9.4",
    },
}


def folder(name: str, output: Path | None = None) -> Path:
    updater = UPDATERS[name]
    return (output or ROOT / "output") / updater["folder"] / updater.get("root", "")


def fetch(name: str, output: Path | None = None) -> Path:
    updater = UPDATERS[name]
    output = output or ROOT / "output"
    archive = pinned.download(updater["url"], output / updater["archive"], updater["sha256"])
    pinned.unpack(archive, output / updater["folder"], updater["strip"], updater.get("skip", ()))
    return folder(name, output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("updater", choices=sorted(UPDATERS))
    parser.add_argument("--output", type=Path, help="instead of the checkout's output folder")
    parser.add_argument("--path", action="store_true", help="print the folder without fetching")
    arguments = parser.parse_args()
    print(folder(arguments.updater, arguments.output) if arguments.path
          else fetch(arguments.updater, arguments.output))


if __name__ == "__main__":
    main()
