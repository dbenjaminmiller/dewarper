#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--wine', help='Wine executable (omit on native Windows)')
    args = parser.parse_args()
    if os.name != 'nt' and not args.wine:
        parser.error('use --wine when not running on Windows')
    root = args.work.resolve()
    if root.exists():
        parser.error('--work must be a new directory')
    root.mkdir(parents=True)
    inputs = root / 'inputs 日本語 é with spaces'
    inputs.mkdir()
    environment = os.environ.copy()
    if args.wine:
        environment['WINEPREFIX'] = str(root / 'wine-prefix')
        environment['WINEDEBUG'] = '-all'
        environment['WINEDLLOVERRIDES'] = 'winemac.drv=d;winemenubuilder.exe=d;mscoree=;mshtml='
    report = {'runs': [], 'checks': []}

    def win(path):
        path = str(path)
        return 'Z:' + path.replace('/', '\\') if args.wine else path

    def run(name, arguments, *, batch=True, success=True, cwd=None):
        binary = args.build.resolve() / ('autodewarp-batch.exe' if batch else 'autodewarp.exe')
        command = ([args.wine] if args.wine else []) + [str(binary), '--no-gpu']
        if batch:
            command += ['--jobs', '1']
        result = subprocess.run(command + arguments, cwd=cwd or root, env=environment,
                                capture_output=True, text=True, encoding='utf-8',
                                errors='replace', timeout=120)
        (root / (name + '.log')).write_text(result.stdout + result.stderr, encoding='utf-8')
        report['runs'].append({'name': name, 'arguments': arguments,
                               'returncode': result.returncode})
        assert (result.returncode == 0) == success, (name, result.stdout, result.stderr)
        return result

    def fixture(name, color, frames=None):
        path = inputs / name
        image = Image.new('RGB', (1, 1), color)
        image.save(path, format='TIFF', save_all=bool(frames),
                   append_images=[Image.new('RGB', (1, 1), c) for c in frames or []])
        return path

    def output_case(name, patterns, expected, **kwargs):
        output = root / name
        result = run(name, ['--output-dir', win(output), *patterns], **kwargs)
        actual = sorted(p.name for p in output.iterdir())
        assert actual == sorted(expected), (name, actual, expected, result.stderr)
        return output, result

    def pixel(path):
        with Image.open(path) as image:
            assert image.size == (1, 1)
            return image.convert('RGB').getpixel((0, 0))

    first = fixture('page1.tif', (20, 40, 60))
    second = fixture('page2.TIF', (80, 100, 120))
    fixture('白紙 é.tif', (140, 160, 180))
    fixture('-page.tif', (200, 180, 160))
    fixture('stack.tif', (12, 34, 56), [(78, 90, 123)])
    fixture('noextension', (200, 210, 220))
    (inputs / 'notes.txt').write_text('not an image\n', encoding='utf-8')
    (inputs / 'ignored.tif').mkdir()
    (inputs / 'empty.dewarper').write_text(json.dumps({
        'format': 'dewarper-project', 'version': 2, 'images': [],
        'active_image': 0, 'gui_state': {}}), encoding='utf-8')
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in inputs.iterdir() if p.is_file()}
    try:
        expected = ['page1.dewarped.tif', 'page2.dewarped.tif']
        output, result = output_case('star', [win(inputs / 'page*.tif')], expected)
        assert pixel(output / expected[0]) == (20, 40, 60)
        assert pixel(output / expected[1]) == (80, 100, 120)
        assert result.stderr.index('Correcting page1') < result.stderr.index('Correcting page2')
        report['checks'].append('star, case-insensitive extension, Unicode directory, fixed order')

        output_case('question', [win(inputs / 'page?.tif')], expected)
        output_case('deduplicated', [win(inputs / 'page*.tif'), win(first),
                                   win(inputs / 'page?.tif')], expected)
        report['checks'].append('question mark and overlapping inputs processed once')

        output_case('unicode', [win(inputs / '白紙*.tif')], ['白紙 é.dewarped.tif'])
        output_case('dash', ['--', '-*.tif'], ['-page.dewarped.tif'], cwd=inputs)
        report['checks'].append('Unicode filename and -- with an option-like matching filename')

        output, result = output_case('all-files', [win(inputs / '*.*')], [
            '-page.dewarped.tif', 'page1.dewarped.tif', 'page2.dewarped.tif',
            '白紙 é.dewarped.tif', 'stack.page-1.dewarped.tif',
            'stack.page-2.dewarped.tif', 'noextension.dewarped.tif'])
        assert 'notes.txt did not load as an image file. Skipping.' in result.stderr
        assert 'Opening project ' in result.stderr and 'empty.dewarper' in result.stderr
        assert 'ignored.tif' not in result.stderr
        assert pixel(output / 'stack.page-1.dewarped.tif') == (12, 34, 56)
        assert pixel(output / 'stack.page-2.dewarped.tif') == (78, 90, 123)
        assert pixel(output / 'noextension.dewarped.tif') == (200, 210, 220)
        report['checks'].append('*.* includes extensionless files; directories excluded; project, non-image and TIFF frames retain behavior')

        single = root / 'single output.tif'
        run('single-match', [win(inputs / '白紙*.tif'), win(single)], batch=False)
        assert pixel(single) == (140, 160, 180)
        run('single-default', [win(inputs / '白紙*.tif')], batch=False)
        assert pixel(inputs / '白紙 é.dewarped.tif') == (140, 160, 180)
        (inputs / '白紙 é.dewarped.tif').unlink()
        result = run('multiple-single', [win(inputs / 'page*.tif')], batch=False, success=False)
        assert 'matches multiple files; use autodewarp-batch' in result.stderr
        report['checks'].append('single-image exact-one match, default output, and multi-match rejection')

        output = root / 'unmatched-output'
        result = run('unmatched', ['--output-dir', win(output), win(first),
                                  win(inputs / 'absent*.tif')], success=False)
        assert 'no files match input pattern:' in result.stderr
        assert not output.exists(), 'unmatched input must fail before exporting earlier inputs'
        result = run('directory-only', [win(inputs / 'ignored*.tif')], success=False)
        assert 'no files match input pattern:' in result.stderr
        result = run('wildcard-directory', [win(root / 'inputs*' / '*.tif')], success=False)
        assert 'not its directories:' in result.stderr
        report['checks'].append('unmatched and directory-only matches fail before processing; directory wildcards rejected')

        extended = '\\\\?\\' + win(first)
        run('extended-literal', [extended, win(root / 'extended-literal.tif')], batch=False)
        extended_pattern = '\\\\?\\' + win(inputs / 'page?.tif')
        output_case('extended-pattern', [extended_pattern], expected)
        report['checks'].append('extended-length Windows path prefix with literal and patterned inputs')

        protected = root / 'protected1.tif'
        protected.write_bytes(first.read_bytes())
        before = hashlib.sha256(protected.read_bytes()).hexdigest()
        run('output-not-expanded', [win(second), win(root / 'protected?.tif')],
            batch=False, success=False)
        assert hashlib.sha256(protected.read_bytes()).hexdigest() == before
        result = run('numeric-option-not-expanded', ['--width', 'page*.tif', win(first)],
                     cwd=inputs, success=False)
        assert 'invalid numeric value: page*.tif' in result.stderr
        (root / 'destination-one').mkdir()
        result = run('directory-option-not-expanded', ['--output-dir', win(root / 'destination-*'),
                                                       win(first)], success=False)
        assert not list((root / 'destination-one').iterdir())
        assert 'destination-*' in result.stderr
        report['checks'].append('output paths and numeric/directory option values remain literal')

        assert sources == {name: hashlib.sha256((inputs / name).read_bytes()).hexdigest()
                           for name in sources}, 'an input was changed'
        report['checks'].append('all original inputs unchanged')
        report['status'] = 'pass'
    finally:
        (root / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n',
                                          encoding='utf-8')
        if args.wine:
            subprocess.run(['wineserver', '-k'], env=environment, capture_output=True)
    print(f"Windows wildcard regression: {len(report['runs'])} runs passed")
    print(root / 'report.json')


if __name__ == '__main__':
    main()
