#!/usr/bin/env python3
import sys

MINIMUM_MACOS = {"x86_64": "11.0", "arm64": "11.0"}
ARCHITECTURES = tuple(MINIMUM_MACOS)
SPARKLE_MINIMUM_MACOS = "12.0"
SPARKLE = "Sparkle.framework"


def minimum_macos(architecture: str) -> str:
    try:
        return MINIMUM_MACOS[architecture]
    except KeyError:
        raise SystemExit(f"Unsupported macOS architecture: {architecture}") from None


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: deployment_targets.py arm64|x86_64")
    print(minimum_macos(sys.argv[1]))
