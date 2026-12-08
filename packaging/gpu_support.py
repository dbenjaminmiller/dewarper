#!/usr/bin/env python3
from __future__ import annotations

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ("src/gpu_render.wgsl", "src/gpu_analysis.wgsl")
CMAKE_FALSE = {"", "0", "OFF", "NO", "FALSE", "N", "IGNORE", "NOTFOUND"}


def build_enables_gpu(build: Path) -> bool:
    cache = build / "CMakeCache.txt"
    for line in cache.read_text(errors="replace").splitlines():
        name, separator, value = line.partition("=")
        if separator and name.split(":", 1)[0] == "DEWARPER_GPU":
            value = value.strip().upper()
            return value not in CMAKE_FALSE and not value.endswith("-NOTFOUND")
    raise RuntimeError(f"{cache} does not record DEWARPER_GPU")


def architectures(data: bytes) -> list[bytes]:
    magic = data[:4]
    if magic not in (b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"):
        return [data]
    count, = struct.unpack_from(">I", data, 4)
    wide = magic == b"\xca\xfe\xba\xbf"
    parts = []
    for index in range(count):
        if wide:
            offset, size = struct.unpack_from(">QQ", data, 8 + index * 32 + 8)
        else:
            offset, size = struct.unpack_from(">II", data, 8 + index * 20 + 8)
        parts.append(data[offset:offset + size])
    return parts


def missing_kernels(program: Path) -> list[str]:
    kernels = {name: (ROOT / name).read_bytes() + b"\0" for name in KERNELS}
    parts = architectures(program.read_bytes())
    return [name for name, text in kernels.items() if not all(text in part for part in parts)]


def require_gpu(build: Path, programs) -> bool:
    if not build_enables_gpu(build):
        print(f"GPU acceleration: off in {build} (DEWARPER_GPU); the programs render on the CPU",
              flush=True)
        return False
    for program in programs:
        missing = missing_kernels(program)
        if missing:
            raise RuntimeError(f"{program} has no GPU acceleration ({', '.join(missing)} not "
                               f"compiled in), although its build enabled it (DEWARPER_GPU in {build})")
    print("GPU acceleration: compiled into " + ", ".join(program.name for program in programs),
          flush=True)
    return True


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit('usage: gpu_support.py BUILD PROGRAM...')
    try:
        require_gpu(Path(sys.argv[1]), [Path(name) for name in sys.argv[2:]])
    except RuntimeError as error:
        raise SystemExit(f"error: {error}")
