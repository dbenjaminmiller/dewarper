#!/usr/bin/env python3
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'packaging'))
from release_version import release_version, source_epoch

SOURCE_DIRECTORIES = {'src', 'include', 'cmake', 'po', 'resources', 'packaging',
                      'scripts', 'tests', 'third_party'}
SOURCE_FILES = {'.clang-format', '.gitattributes', '.gitignore',
                'CMakeLists.txt', 'CMakePresets.json', 'Makefile', 'VERSION', 'COPYING'}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def is_source(path: Path) -> bool:
    return path.parts[0] in SOURCE_DIRECTORIES or path.as_posix() in SOURCE_FILES


def source_files(root: Path) -> list[Path]:
    output = subprocess.check_output(['git', '-C', str(root), 'ls-files', '-z',
                                      '--cached', '--others', '--exclude-standard'])
    paths = set()
    for value in output.split(b'\0'):
        if not value:
            continue
        path = Path(os.fsdecode(value))
        if not is_source(path):
            continue
        source = root / path
        if source.is_symlink():
            raise RuntimeError(f'Release source must be a regular file: {path}')
        if source.is_file():
            paths.add(path)
    return sorted(paths)


def untracked_sources(root: Path) -> list[str]:
    output = subprocess.check_output(['git', '-C', str(root), 'ls-files', '-z',
                                      '--others', '--exclude-standard'])
    paths = (Path(os.fsdecode(value)) for value in output.split(b'\0') if value)
    return sorted(path.as_posix() for path in paths if is_source(path))


def changes_since_commit(root: Path, files: list[Path]) -> tuple[list[str], list[str]]:
    listing = subprocess.check_output(['git', '-C', str(root), 'ls-tree', '-r', '-z', 'HEAD'])
    committed = {}
    for entry in filter(None, listing.split(b'\0')):
        information, name = entry.split(b'\t', 1)
        committed[os.fsdecode(name)] = information.split()[2].decode()
    names = [path.as_posix() for path in files]
    blobs = subprocess.check_output(['git', '-C', str(root), 'hash-object', '--stdin-paths'],
                                    input=''.join(name + '\n' for name in names),
                                    text=True).split() if names else []
    changed = sorted(name for name, blob in zip(names, blobs) if committed.get(name) != blob)
    deleted = sorted(name for name in set(committed) - set(names) if is_source(Path(name)))
    return changed, deleted


def freeze(root: Path, destination: Path) -> dict:
    files = source_files(root)
    hashes = {path.as_posix(): digest(root / path) for path in files}
    for path in files:
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / path, target)
        if digest(target) != hashes[path.as_posix()]:
            raise RuntimeError(f'Source changed while being frozen: {path}')
        target.chmod(0o555 if target.stat().st_mode & 0o111 else 0o444)
    changed, deleted = changes_since_commit(root, files)
    if source_files(root) != files or any(digest(root / path) != hashes[path.as_posix()]
                                        for path in files):
        raise RuntimeError('Source changed while being frozen; restart the release')
    record = {
        'version': release_version(destination),
        'origin': str(root),
        'commit': subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip(),
        'source_date_epoch': source_epoch(root),
        'dirty': bool(changed or deleted),
        'changed_since_commit': changed,
        'deleted_since_commit': deleted,
        'files': hashes,
        'source_sha256': hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
    }
    (destination / '.release-source.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def verify(source: Path) -> dict:
    record = json.loads((source / '.release-source.json').read_text())
    actual = {name for name in SOURCE_FILES if (source / name).exists()}
    for directory in SOURCE_DIRECTORIES:
        for path in (source / directory).rglob('*'):
            if '__pycache__' in path.parts or path.name == '.DS_Store':
                continue
            if path.is_symlink():
                raise RuntimeError(f'Frozen source contains a symlink: {path.relative_to(source)}')
            if path.is_file():
                actual.add(path.relative_to(source).as_posix())
    if actual != set(record['files']):
        raise RuntimeError('Frozen source inventory changed')
    for name, expected in record['files'].items():
        if digest(source / name) != expected:
            raise RuntimeError(f'Frozen source was modified: {name}')
    return record


def dependency_identity(root: Path) -> dict[str, str]:
    result = {}
    hashed = {}
    prefixes = [root / "output/dependencies" / f"macos-dist-{arch}" for arch in ("arm64", "x86_64")]
    prefixes += [root / "output/cross-build" / f"windows-{arch}" / component
                 for arch in ("amd64", "arm64") for component in ("sdk", "toolchain")]
    for prefix in prefixes:
        if not prefix.is_dir():
            continue
        for path in sorted(prefix.rglob("*")):
            if not path.is_file():
                continue
            resolved = path.resolve()
            if resolved not in hashed:
                hashed[resolved] = digest(path)
            result[str(path.relative_to(root))] = hashed[resolved]
    return result


def run_build_root(run: Path, kept_root: Path) -> Path:
    build = kept_root / 'release-staging' / run.name / 'build'
    build.mkdir(parents=True)
    if build != run / 'build':
        (run / 'build').symlink_to(build, target_is_directory=True)
    return build


def main():
    arguments = sys.argv[1:]
    if arguments == ['--verify']:
        verify(ROOT)
        return
    untracked = [] if '--allow-uncommitted' in arguments else untracked_sources(ROOT)
    if untracked:
        raise SystemExit('error: untracked source files, which a release takes only with '
                         '--allow-uncommitted (or commit or remove them):\n  '
                         + '\n  '.join(untracked))
    runs = ROOT / 'output/release-staging'
    runs.mkdir(parents=True, exist_ok=True)
    with (runs / 'release.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = Path(tempfile.mkdtemp(prefix='release-', dir=runs))
        source = run / 'source'
        record = freeze(ROOT, source)
        record["dependencies"] = dependency_identity(ROOT)
        record["tools"] = {}
        for command in (["cmake", "--version"], ["ninja", "--version"],
                        ["xcrun", "--find", "clang"], ["xcrun", "--show-sdk-path"],
                        ["xcrun", "clang", "--version"]):
            record["tools"][" ".join(command)] = subprocess.check_output(command, text=True).strip()
        (source / ".release-source.json").write_text(json.dumps(record, indent=2) + "\n")
        for name in ('output/cross-build', 'output/dependencies', '.venv'):
            original = ROOT / name
            if original.exists():
                target = source / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(original.resolve(), target_is_directory=True)
        environment = dict(os.environ)
        kept_root = Path(subprocess.check_output(
            [sys.executable, str(ROOT / 'packaging/build_root.py')], text=True).strip())
        build = run_build_root(run, kept_root)
        environment['DEWARPER_BUILD_ROOT'] = str(build)
        environment['SOURCE_DATE_EPOCH'] = str(record['source_date_epoch'])
        environment['DEWARPER_RELEASE_ORIGIN'] = str(ROOT)
        print(f"Frozen {record['version']} source: {source}", flush=True)
        print(f"Build trees and logs: {build}", flush=True)
        subprocess.run(['bash', str(source / 'scripts/release-all.sh'), *arguments],
                       env=environment, check=True)
        verify(source)
        if dependency_identity(ROOT) != record["dependencies"]:
            raise RuntimeError("Dependency SDK changed during the release; staging must not be promoted")
        receipt = build / "release" / record["version"] / "release.json"
        verified = json.loads(receipt.read_text())
        (source / ".release-verified.json").write_text(json.dumps({
            "version": verified["version"], "source_sha256": verified["source_sha256"],
            "artifacts": verified["artifacts"], "receipt": str(receipt),
        }, indent=2) + "\n")
        print(f'Verified release staged at {source / "dist"}')
        if record['dirty']:
            print(f"warning: built from commit {record['commit'][:12]} with "
                  f"{len(record['changed_since_commit'])} source files changed and "
                  f"{len(record['deleted_since_commit'])} deleted since then "
                  f"(--allow-uncommitted); the receipt lists them: {receipt}")
        print('Promote after review: python3 packaging/finalize-dist.py --apply --from ' + str(source / 'dist'))


if __name__ == '__main__':
    main()
