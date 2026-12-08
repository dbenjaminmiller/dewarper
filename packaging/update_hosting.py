#!/usr/bin/env python3
from __future__ import annotations

import os
import re
import sys

FEEDS = "https://raw.githubusercontent.com/{}/master/updates/{}"
GITHUB = re.compile(r"https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")


def repository() -> str:
    value = os.environ.get("DEWARPER_UPDATE_REPOSITORY", "").strip().rstrip("/")
    if value and not GITHUB.fullmatch(value):
        raise SystemExit("DEWARPER_UPDATE_REPOSITORY must be a GitHub repository's address, "
                         f"https://github.com/OWNER/NAME, not {value!r}")
    return value


def feed(name: str, releases: str) -> str:
    return FEEDS.format(GITHUB.fullmatch(releases)[1], name) if releases else ""


def downloads(version: str, releases: str) -> str:
    return f"{releases}/releases/download/v{version}/"


def release_page(version: str, releases: str) -> str:
    return f"{releases}/releases/tag/v{version}"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit('usage: update_hosting.py NAME')
    print(feed(sys.argv[1], repository()))
