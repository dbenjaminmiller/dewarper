#!/usr/bin/env python3
from __future__ import annotations

import argparse
import filecmp
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

PARTS = ['CMakeLists.txt', 'VERSION', 'src', 'include', 'cmake', 'po', 'resources',
         'packaging', 'tests', 'third_party']


def volume_trash(path):
    volume = Path(*path.resolve().parts[:3])
    if volume.parent == Path('/Volumes'):
        return volume / '.Trashes' / str(os.getuid())
    return None


def trash_root(destination):
    return volume_trash(destination) or destination.parent / 'gui-selftest-trash'


def reconcile(staging, destination, trash, keep=frozenset()):
    expected = {path.relative_to(staging): path for path in staging.rglob('*')}
    retired = None
    removed = 0

    def retire(path):
        nonlocal retired, removed
        if retired is None:
            trash.mkdir(parents=True, exist_ok=True)
            retired = Path(tempfile.mkdtemp(prefix='gui-selftest-obsolete-', dir=trash))
        target = retired / path.relative_to(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), target)
        removed += 1

    for path in sorted(destination.rglob('*'), key=lambda item: len(item.parts)):
        if not path.exists() and not path.is_symlink():
            continue
        if path.relative_to(destination).parts[0] in keep:
            continue
        wanted = expected.get(path.relative_to(destination))
        if wanted is None or path.is_symlink() or path.is_dir() != wanted.is_dir():
            retire(path)

    changed = 0
    for relative, path in expected.items():
        if path.is_file():
            target = destination / relative
            if not target.is_file() or not filecmp.cmp(path, target, shallow=False):
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                shutil.copymode(path, target)
                changed += 1
    return changed, removed


def mirror(source, destination, patch, keep=frozenset()):
    listing = subprocess.run(
        ['git', '-C', str(source), 'ls-files', '-z', '--cached', '--others',
         '--exclude-standard', '--', *PARTS], check=True, capture_output=True).stdout
    destination.mkdir(parents=True, exist_ok=True)
    trash = trash_root(destination)
    staging = Path(tempfile.mkdtemp(prefix='gui-selftest-stage-', dir=destination.parent))
    try:
        for name in sorted({os.fsdecode(item) for item in listing.split(b'\0') if item}):
            original = source / name
            if original.is_file():
                target = staging / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(original, target)
        subprocess.run(['git', 'apply', '--whitespace=nowarn', str(patch.resolve())],
                       cwd=staging, check=True,
                       env={**os.environ, 'GIT_CEILING_DIRECTORIES': str(staging.parent)})
        changed, removed = reconcile(staging, destination, trash, keep)
        print(f'{changed} files updated, {removed} obsolete entries moved to trash in {destination}')
    finally:
        if volume_trash(staging):
            trash.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staging), trash / staging.name)
        else:
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('patch', type=Path)
    parser.add_argument('--keep', action='append', default=[], metavar='NAME',
                        help="a top-level entry of the mirror's own to leave alone")
    args = parser.parse_args()
    mirror(args.source.resolve(), args.destination.resolve(), args.patch.resolve(),
           frozenset(args.keep))


if __name__ == '__main__':
    main()
