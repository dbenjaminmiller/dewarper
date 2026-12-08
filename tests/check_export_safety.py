#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from PIL import Image

from native_tools import diagnostic_file, native_binary, work_dir


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cli', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    binary = args.cli or native_binary()
    folder = args.output or work_dir('export-safety')
    if not args.output:
        shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=False)
    records = []

    def run(name, source, target, *options, success=True):
        command = [str(binary), '--no-gpu', str(source), str(target), *options]
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        (folder / (name + '.log')).write_text(result.stdout + result.stderr)
        records.append({'name': name, 'command': command, 'exit': result.returncode})
        assert (result.returncode == 0) == success, result.stdout + result.stderr
        return result

    source = folder / 'original.tif'
    Image.new('RGB', (100, 150), (238, 237, 231)).save(source)
    original_hash = digest(source)
    alias = folder / 'hardlink.tif'
    alias.hardlink_to(source)
    for name, options in [('export-alias', ()), ('layer-alias', ('--separate-layers',))]:
        result = run(name, source, alias, *options, success=False)
        assert 'input and output must be different files' in (result.stdout + result.stderr).lower()
        assert digest(source) == original_hash and digest(alias) == original_hash

    protected = [folder / 'original.tif.full-preview.jpg', folder / 'original.tif.report.json']
    for path in protected:
        path.hardlink_to(source)
    run('diagnostics-first', source, folder / 'first.tif', '--diagnostics', str(folder))
    generated = [folder / 'original.tif.full-preview-2.jpg', folder / 'original.tif.report-2.json']
    assert all(path.is_file() for path in generated)
    assert diagnostic_file(folder) == generated[1]
    first_hashes = {path: digest(path) for path in generated}
    run('diagnostics-again', source, folder / 'second.tif', '--diagnostics', str(folder))
    assert (folder / 'original.tif.full-preview-3.jpg').is_file()
    assert (folder / 'original.tif.report-3.json').is_file()
    assert diagnostic_file(folder) == folder / 'original.tif.report-3.json'
    assert all(digest(path) == value for path, value in first_hashes.items())
    assert all(digest(path) == original_hash for path in [source, alias, *protected])

    old_collision = folder / 'full-preview.jpg'
    Image.new('RGB', (100, 150), (223, 231, 237)).save(old_collision)
    old_hash = digest(old_collision)
    run('legacy-name', old_collision, folder / 'legacy.tif', '--diagnostics', str(folder))
    assert digest(old_collision) == old_hash
    assert (folder / 'full-preview.jpg.full-preview.jpg').is_file()
    assert (folder / 'full-preview.jpg.report.json').is_file()

    unicode_source = folder / 'Näme 𝄞.tif'
    Image.new('RGB', (90, 130), (232, 235, 238)).save(unicode_source)
    run('unicode-name', unicode_source, folder / 'unicode.tif', '--diagnostics', str(folder))
    assert (folder / (unicode_source.name + '.full-preview.jpg')).is_file()
    assert (folder / (unicode_source.name + '.report.json')).is_file()
    (folder / 'test-results.json').write_text(json.dumps(records, indent=2) + '\n')
    print(f'PASS: {len(records)} CLI source-alias and diagnostics checks')


if __name__ == '__main__':
    main()
