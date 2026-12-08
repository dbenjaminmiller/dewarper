#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import plistlib
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deployment_targets import (ARCHITECTURES, SPARKLE, SPARKLE_MINIMUM_MACOS,  # noqa: E402
                                minimum_macos)

MACH_O_MAGIC = {
    b"\xfe\xed\xfa\xce", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf",
    b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca",
    b"\xca\xfe\xba\xbf", b"\xbf\xba\xfe\xca",
}
SYSTEM_PREFIXES = ("/usr/lib/", "/System/Library/")


def version_tuple(value: str) -> tuple[int, ...]:
    parts = tuple(int(part) for part in value.split("."))
    return (parts + (0, 0, 0))[:3]


def is_mach_o(path: Path) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    with path.open("rb") as stream:
        return stream.read(4) in MACH_O_MAGIC


def inside(path: Path, roots: list[Path]) -> bool:
    return any(path == root or root in path.parents for root in roots)


def check_plist(path: Path, expected: dict[str, str], actual: dict[str, str]) -> list[str]:
    plist = plistlib.loads(path.read_bytes())
    problems = []
    by_architecture = plist.get("LSMinimumSystemVersionByArchitecture")
    if not isinstance(by_architecture, dict):
        problems.append(f"{path}: missing LSMinimumSystemVersionByArchitecture")
        by_architecture = {}
    if set(by_architecture) != set(expected):
        problems.append(f"{path}: LSMinimumSystemVersionByArchitecture names "
                        f"{sorted(by_architecture)}, expected {sorted(expected)}")
    for architecture, limit in expected.items():
        value = by_architecture.get(architecture)
        if value is None:
            continue
        if version_tuple(value) > version_tuple(limit):
            problems.append(f"{path}: {architecture} minimum {value} exceeds target {limit}")
        found = actual.get(architecture)
        if found and version_tuple(value) < version_tuple(found):
            problems.append(f"{path}: {architecture} minimum {value} is below the "
                            f"binaries' minimum {found}")
    minimum = plist.get("LSMinimumSystemVersion")
    lowest = min(expected.values(), key=version_tuple)
    if minimum is None or version_tuple(minimum) != version_tuple(lowest):
        problems.append(f"{path}: LSMinimumSystemVersion {minimum}, expected {lowest} "
                        "(the lowest slice minimum)")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--minimum-os",
                        help="Override every architecture's minimum (default: deployment_targets.py)")
    parser.add_argument("--architecture", default="arm64",
                        help="arm64, x86_64, a comma-separated list, or universal")
    parser.add_argument("--dependency-root", action="append", type=Path, default=[])
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    roots = [root.resolve() for root in args.roots]
    allowed = roots + [root.resolve() for root in args.dependency_root]
    specification = importlib.util.spec_from_file_location(
        "dewarper_packager", Path(__file__).with_name("package.py"))
    packager = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(packager)
    files = sorted({path.resolve() for root in roots
                    for path in ([root] if root.is_file() else root.rglob("*"))
                    if is_mach_o(path)})
    expected_architectures = (set(ARCHITECTURES) if args.architecture == "universal"
                              else set(args.architecture.split(",")))
    unknown = expected_architectures - set(ARCHITECTURES)
    if unknown:
        parser.error(f"unsupported architecture(s): {', '.join(sorted(unknown))}")
    expected_minimum = {arch: args.minimum_os or minimum_macos(arch)
                        for arch in sorted(expected_architectures)}
    violations = []
    entries = []
    actual_minimum: dict[str, str] = {}
    for binary in files:
        architecture = packager.architectures(binary)
        minimum_versions = packager.slice_minimum_versions(binary)
        sparkle = SPARKLE in binary.parts
        if set(architecture) != expected_architectures:
            violations.append(f"{binary}: unexpected architectures {architecture}")
        for slice_architecture, versions in minimum_versions.items():
            limit = expected_minimum.get(slice_architecture)
            if limit is None:
                continue
            if sparkle:
                limit = max(limit, SPARKLE_MINIMUM_MACOS, key=version_tuple)
            if not versions or any(
                    version_tuple(v) > version_tuple(limit) for v in versions):
                violations.append(f"{binary}: unsupported {slice_architecture} minimum OS "
                                  f"{versions} (allowed: {limit})")
            if sparkle:
                continue
            for version in versions:
                current = actual_minimum.get(slice_architecture)
                if current is None or version_tuple(version) > version_tuple(current):
                    actual_minimum[slice_architecture] = version
        dependencies = []
        for load in packager.dependencies(binary):
            if load.startswith(SYSTEM_PREFIXES):
                dependencies.append({"load": load, "system": True})
                continue
            try:
                resolved = packager.resolve_dependency(load, binary, binary)
            except RuntimeError as error:
                violations.append(str(error))
                continue
            dependencies.append({"load": load, "resolved": str(resolved)})
            if not resolved.exists() or not inside(resolved, allowed):
                violations.append(f"{binary}: dependency outside distribution {load} -> {resolved}")
        for search in packager.rpaths(binary):
            if search.startswith("/") and not search.startswith(SYSTEM_PREFIXES):
                if not inside(Path(search).resolve(), allowed):
                    violations.append(f"{binary}: runtime search outside distribution {search}")
        entries.append({"file": str(binary), "architecture": architecture,
                        "minimum_os": minimum_versions, "dependencies": dependencies})
    for root in roots:
        for path in ([root / "Contents/Info.plist"] if root.suffix == ".app"
                     else root.rglob("*.app/Contents/Info.plist") if root.is_dir() else []):
            if path.exists() and SPARKLE not in path.parts:
                violations.extend(check_plist(path, expected_minimum, actual_minimum))
    if not files:
        violations.append("No Mach-O files found")
    report = {"architecture": args.architecture, "minimum_os": expected_minimum,
              "slice_minimum_os": actual_minimum,
              "mach_o": entries, "violations": violations}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(files)} Mach-O files audited; {len(violations)} violations")
    for violation in violations:
        print(violation)
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
