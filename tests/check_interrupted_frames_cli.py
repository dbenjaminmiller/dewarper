#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from native_tools import ANALYSIS_SIZES, diagnostic_file, real_image, supplied


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cli', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--real', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stepped = np.full((1500, 1100), 20, np.uint8)
    stepped[30:1470, 30:1070] = 240
    contour = np.array([(100, 220), (350, 220), (350, 120), (750, 120),
                        (750, 220), (1000, 220), (1000, 1380), (100, 1380)])
    cv2.polylines(stepped, [contour], True, 20, 2)
    for y in range(400, 1250, 65):
        cv2.putText(stepped, 'Printed material on the page', (160, y),
                    cv2.FONT_HERSHEY_SIMPLEX, .9, 25, 2, cv2.LINE_AA)
    arch = np.full_like(stepped, 20)
    arch[30:1470, 30:1070] = 240
    for inset in (0, 12):
        cv2.ellipse(arch, (550, 600), (450-inset, 450-inset), 0, 180, 360, 20, 3)
        cv2.line(arch, (100+inset, 600), (100+inset, 1380-inset), 20, 3)
        cv2.line(arch, (1000-inset, 600), (1000-inset, 1380-inset), 20, 3)
        cv2.line(arch, (100+inset, 1380-inset), (1000-inset, 1380-inset), 20, 3)
    for text, y in [('A DECORATIVE TITLE', 650), ('For Voice and Piano', 850),
                    ('PUBLISHER', 1250)]:
        cv2.putText(arch, text, (250, y), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1, 25, 2, cv2.LINE_AA)
    results = []
    for name, source_image in [('interrupted-frame', stepped), ('arched-frame', arch)]:
        source = args.output / f'{name}.png'
        cv2.imwrite(str(source), source_image)
        folder = args.output / name
        folder.mkdir(exist_ok=True)
        run = subprocess.run([str(args.cli.resolve()), '--1', '--non-music',
                              '--orientation', '0', '--width', '1800',
                              '--diagnostics', str(folder), str(source),
                              str(folder / 'corrected.tif')],
                             capture_output=True, text=True)
        folder.mkdir(exist_ok=True)
        (folder / 'run.log').write_text(run.stdout + run.stderr)
        assert run.returncode == 0, (name, run.stderr)
        results.append(check(folder, name == 'interrupted-frame'))
        observations = json.loads((diagnostic_file(folder, 'document-observations.json')).read_text())
        assert not any(line['name'] == 'decorative_content_top'
                       for line in observations['reference_lines']), (
            name, 'A plain arch or stepped rule is not a repeated floral content top')
    if args.real:
        source = real_image('1920s-book-full', 'IMG_7822.tif')
        supplied([source])
        failures = []
        for size in ANALYSIS_SIZES:
            try:
                results += check_floral_spread(args.cli, source, args.output / f'IMG_7822-{size}', size)
            except AssertionError as error:
                failures.append((size, error))
        assert not failures, failures
    (args.output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(f'Passed {len(results)} interrupted-frame CLI pages.')


def check_floral_spread(cli, source, folder, size):
    folder.mkdir(exist_ok=True)
    run = subprocess.run([str(cli.resolve()), '--width', '1800', '--analysis-size', str(size),
                          '--auto-crop-content', '--diagnostics', str(folder), str(source),
                          str(folder / 'corrected.tif')], capture_output=True, text=True)
    (folder / 'run.log').write_text(run.stdout + run.stderr)
    assert run.returncode == 0, run.stderr
    pages = [check(folder / 'a', True), check(folder / 'b', False)]
    report = json.loads((diagnostic_file(folder/'b')).read_text())
    guide = report['document_lines'].get('decorative_content_top')
    assert guide and guide['p90_absolute_pixels'] < 3., (
        'The two floral shoulders need a shared measured content-top guide', guide)
    pages[-1]['floral_shoulder_offset_fraction'] = check_floral_shoulders(folder / 'corrected_b.tif')
    return pages


def check_floral_shoulders(path):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    values = gray.astype(np.float32)
    ink = np.uint8(cv2.GaussianBlur(values, (0, 0), 3.) - values > 15.) * 255
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, statistics, _ = cv2.connectedComponentsWithStats(ink)
    offsets = []
    for component in range(1, count):
        x, _, width, height, _ = statistics[component]
        if width < gray.shape[1] * .75 or height < gray.shape[0] * .70:
            continue
        heights = []
        for first, last in ((0., .25), (.75, 1.)):
            envelope = []
            for column in range(x + int(first * width), x + int(last * width)):
                rows = np.flatnonzero(labels[:, column] == component)
                if rows.size:
                    envelope.append(rows[0])
            assert envelope, (path, 'Missing floral shoulder pixels')
            heights.append(float(np.percentile(envelope, 10)))
        offsets.append(abs(heights[0] - heights[1]) / width)
    assert offsets, (path, 'No enclosing floral frame in the corrected image')
    assert max(offsets) < .025, (path, 'Upper floral clusters stretch asymmetrically', offsets)
    return max(offsets)


def check(folder, interrupted):
    report = json.loads((diagnostic_file(folder)).read_text())
    observations = json.loads((diagnostic_file(folder, 'document-observations.json')).read_text())
    joined = []
    for line in observations['reference_lines']:
        if line['orientation'] != 1 or not line['name'].startswith('frame_segment_'):
            continue
        xs = np.sort(np.asarray(line['points'])[:, 0])
        if np.max(np.diff(xs)) > np.ptp(xs) * .35:
            joined.append(line['name'])
    if interrupted:
        assert joined, (folder, 'No shared guide across the interrupted frame')
        for name in joined:
            assert report['document_lines'][name]['p90_absolute_pixels'] < 3., (
                folder, name, report['document_lines'][name])
    for name in ('left', 'right', 'bottom'):
        if name in report['document_lines']:
            assert report['document_lines'][name]['p90_absolute_pixels'] < 4., (
                folder, name, report['document_lines'][name])
    text_error = report['model'].get('text_residual_p95_px')
    assert text_error is None or text_error < 4., (folder, 'Text baseline alignment', text_error)
    return {'page': str(folder), 'joined_frame_guides': joined,
            'text_p95': text_error}


if __name__ == '__main__':
    main()
