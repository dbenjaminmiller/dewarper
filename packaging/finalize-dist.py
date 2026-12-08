#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import sys
from pathlib import Path
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'packaging'))
from release_validation import APPCASTS, audit_identities
from release_version import release_version


def artifacts(version: str, directory: Path | None = None) -> set[str]:
    names = {f"dewarper-{version}-macos-universal.zip"}
    for arch in ("amd64", "arm64"):
        names.add(f"dewarper-{version}-windows-{arch}-portable.zip")
        names.add(f"dewarper-{version}-windows-{arch}-setup.exe")
    if directory is not None:
        names |= {name for name in APPCASTS if (directory / name).is_file()}
    return names


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_staged_files(directory: Path, contents: dict[str, str]) -> None:
    expected = set(contents) | {name + ".sha256" for name in contents}
    paths = list(directory.rglob("*"))
    actual = {path.relative_to(directory).as_posix() for path in paths if path.is_file()}
    if actual - expected or any(path.is_symlink() for path in paths):
        raise RuntimeError("Staging contains unexpected files or symlinks")


def audit_layout(directory: Path, version: str) -> None:
    with zipfile.ZipFile(directory / f"dewarper-{version}-macos-universal.zip") as package:
        payload = [name for name in package.namelist() if not name.startswith("__MACOSX/")]
        if (not payload or any(name != "Dewarper.app" and not name.startswith("Dewarper.app/")
                               for name in payload)
                or "Dewarper.app/Contents/MacOS/Dewarper" not in payload):
            raise RuntimeError("The macOS GUI ZIP must contain only Dewarper.app")
    for arch in ("amd64", "arm64"):
        with zipfile.ZipFile(directory / f"dewarper-{version}-windows-{arch}-portable.zip") as package:
            if set(package.namelist()) != {"autodewarp.exe", "autodewarp-batch.exe", "dewarper.exe",
                                           "COPYING", "ACKNOWLEDGMENTS"}:
                raise RuntimeError(f"Unexpected Windows {arch} ZIP contents")


def same_volume(first: Path, second: Path) -> bool:
    return first.stat().st_dev == second.stat().st_dev


def promote(source: Path, root: Path, expected: dict[str, str]) -> None:
    destination = root / "dist"
    if source == destination.resolve():
        raise RuntimeError("Staging and dist must be different directories")
    archive_root = root / "output/release-archive"
    archive_root.mkdir(parents=True, exist_ok=True)
    if not same_volume(archive_root, root):
        raise RuntimeError(f"{archive_root} must be on the same volume as {destination}, "
                           "which promotion renames into it")
    archive = Path(tempfile.mkdtemp(prefix="promotion-", dir=archive_root))
    incoming = archive / "incoming"
    shutil.copytree(source, incoming)
    audit_staged_files(incoming, expected)
    for name, checksum in expected.items():
        if sha256(incoming / name) != checksum:
            raise RuntimeError(f"Artifact changed during promotion: {name}")
    for name in expected:
        expected_sidecar = expected[name] + "  " + name
        if (incoming / (name + ".sha256")).read_text().strip() != expected_sidecar:
            raise RuntimeError(f"Checksum changed during promotion: {name}")
    previous = archive / "previous-dist"
    if destination.exists():
        os.replace(destination, previous)
    try:
        os.replace(incoming, destination)
    except BaseException:
        if previous.exists():
            os.replace(previous, destination)
        raise
    print(f"Promoted verified release; previous dist retained at {previous}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--verify", action="store_true", help="fail if incomplete, invalid or checksums differ")
    parser.add_argument("--seal", action="store_true", help="validate a new staged release and record its checksums")
    parser.add_argument("--from", dest="staged", type=Path, help="promote this verified staging directory")
    parser.add_argument("--receipt", type=Path, help="private build receipt, outside dist")
    args = parser.parse_args()
    verified = None
    directory = args.staged.resolve() if args.staged else ROOT / "dist"
    if args.staged:
        marker = directory.parent / ".release-verified.json"
        if not marker.is_file():
            raise RuntimeError("Staging has no successful frozen-release verification receipt")
        verified = json.loads(marker.read_text())
    version = verified["version"] if verified else release_version(ROOT)
    if args.staged and not (args.verify or args.apply):
        parser.error("--from requires --verify or --apply")
    expected = artifacts(version, directory)
    keep = expected | {name + ".sha256" for name in expected}
    obsolete = sorted(path for path in directory.iterdir()
                      if path.name not in keep) if directory.is_dir() else []
    missing = sorted(name for name in expected if not (directory / name).is_file())
    print(json.dumps({"version": version, "missing": missing,
                      "archive": [str(path.relative_to(directory)) for path in obsolete]}, indent=2))
    if not (args.apply or args.verify or args.seal):
        return
    if missing:
        raise RuntimeError("Refusing finalization until all current artifacts exist")
    audit_layout(directory, version)
    frozen = directory.parent / ".release-source.json"
    epoch = json.loads(frozen.read_text())["source_date_epoch"] if frozen.is_file() else None
    audit_identities(directory, version, epoch)
    sums = {name: sha256(directory / name) for name in sorted(expected)}
    if args.staged or args.seal or args.verify:
        audit_staged_files(directory, sums)
    if verified and (verified.get("artifacts") != sums or obsolete):
        raise RuntimeError("Staging changed after verification or contains obsolete files")
    if args.seal:
        if not frozen.is_file() or not args.receipt:
            parser.error("--seal requires a frozen source tree and --receipt")
        receipt = json.loads(frozen.read_text())
        receipt["artifacts"] = sums
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
        for name, checksum in sums.items():
            (directory / (name + ".sha256")).write_text(checksum + "  " + name + "\n")
    for name, checksum in sums.items():
        sidecar = directory / (name + ".sha256")
        if not sidecar.is_file() or sidecar.read_text().strip() != checksum + "  " + name:
            raise RuntimeError(f"Missing or incorrect checksum: {name}")
    if args.staged and args.apply:
        promote(directory, ROOT, sums)
        return
    if not args.apply:
        print(f"Verified {len(expected)} artifacts")
        return
    archive_root = ROOT / "output/release-archive"
    archive_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive = Path(tempfile.mkdtemp(prefix=stamp + "-", dir=archive_root))
    moved = []
    for source in obsolete:
        relative = source.relative_to(directory)
        target = archive / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise RuntimeError(f"Archive destination unexpectedly exists: {target}")
        shutil.move(str(source), str(target))
        moved.append(relative.as_posix())
    (archive / "archive-manifest.json").write_text(json.dumps({
        "created_utc": stamp, "version": version, "moved_from_dist": moved,
    }, indent=2) + "\n")
    if any(path.name != path.name.lower() for path in directory.iterdir()):
        raise RuntimeError("Uppercase top-level distribution filename remains")
    print(f"Finalized {len(expected)} artifacts; previous files retained at {archive}")


if __name__ == "__main__":
    main()
