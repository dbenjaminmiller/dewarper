#!/usr/bin/env python3
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CALL = r"[\w:]+\s*(?:<[^;{}()]*?>)?\s*\([^;{}]*?\)"
LOOP = re.compile(r"\bfor\s*\([^;{}()]*?(?<!:):(?!:)\s*(?:\*\s*" + CALL + r"\s*\)|" + CALL + r"\s*->)")


def main() -> int:
    sources = sorted(path for folder in ("src", "include") for path in (ROOT / folder).rglob("*")
                     if path.suffix in {".cpp", ".hpp", ".mm"})
    found = []
    for path in sources:
        text = path.read_text(encoding="utf-8")
        for loop in LOOP.finditer(text):
            line = text.count("\n", 0, loop.start()) + 1
            found.append(f"{path.relative_to(ROOT)}:{line}: {text.splitlines()[line - 1].strip()}")
    if found:
        print("Loops over a temporary's contents (hold the result in a local first):",
              *found, sep="\n  ")
        return 1
    print(f"No loop over a temporary's contents in {len(sources)} sources.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
