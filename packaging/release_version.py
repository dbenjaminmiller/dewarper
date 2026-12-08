#!/usr/bin/env python3
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
SEMANTIC = re.compile(r"(\d+\.\d+\.\d+)(-(alpha|beta|rc)\.\d+)?")


def release_version(root: Path = ROOT) -> str:
    version = (root / "VERSION").read_text().strip()
    if not SEMANTIC.fullmatch(version):
        raise ValueError("VERSION must hold MAJOR.MINOR.PATCH or MAJOR.MINOR.PATCH-(alpha|beta|rc).N, "
                         f"not {version!r}")
    return version


def prerelease(version: str) -> bool:
    return "-" in version


def numeric_version(version: str) -> str:
    return version.partition("-")[0]


def package_version(version: str) -> str:
    return version.replace("-", "~")


def source_epoch(root: Path = ROOT) -> int:
    if (root / ".git").exists():
        return int(subprocess.check_output(["git", "-C", str(root), "log", "-1", "--format=%ct"]))
    if os.environ.get("SOURCE_DATE_EPOCH"):
        return int(os.environ["SOURCE_DATE_EPOCH"])
    return int((root / "VERSION").stat().st_mtime)


def build_number(epoch: int) -> str:
    return time.strftime("%Y%m%d%H%M", time.gmtime(epoch))


if __name__ == "__main__":
    print(release_version())
