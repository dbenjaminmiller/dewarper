#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from make_physical_fixtures import photograph
from native_tools import native_tool, work_dir


def column_texture():
    texture = np.full((1650, 1200, 3), (241, 237, 221), np.uint8)
    cv2.putText(texture, 'THE SHAPE OF A PRINTED PAGE', (140, 110),
                cv2.FONT_HERSHEY_SIMPLEX, .95, (29, 27, 25), 2, cv2.LINE_AA)
    text = ('The printed page gives evidence of its shape. Short lines in separate columns '
            'share the same sheet. Their letters and spaces must keep their original proportions. ')
    lines = []
    for x in (100, 640):
        words = (text * 20).split()
        index = 0
        for row, y in enumerate(range(200, 1450, 49)):
            line = []
            width = 435 * (.62 if row % 6 == 5 else 1)
            while cv2.getTextSize(' '.join(line + [words[index]]),
                                 cv2.FONT_HERSHEY_SIMPLEX, .72, 1)[0][0] < width:
                line.append(words[index])
                index += 1
            label = ' '.join(line)
            left = x + (28 if row % 6 == 0 else 0)
            length = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .72, 1)[0][0]
            cv2.putText(texture, label, (left, y), cv2.FONT_HERSHEY_SIMPLEX, .72,
                        (29, 27, 25), 1, cv2.LINE_AA)
            lines.append(dict(group=0, line=0, start=[left - 600, y - 825],
                              end=[left + length - 600, y - 825]))
    return texture, lines


def projected_grid(truth):
    grid = np.array([[x, y] for y in np.linspace(-730, 730, 19)
                     for x in np.linspace(-480, 480, 15)])
    u, v = grid.T
    radius, bend = truth['radius'], truth['bend']
    world = (np.column_stack((radius * np.sin(u / radius), v,
                              bend * radius * (1 - np.cos(u / radius)))) if bend else
             np.column_stack((u, v, np.zeros_like(u))))
    camera = world @ np.array(truth['camera_rotation']).T + truth['camera_translation']
    image = camera[:, :2] / camera[:, 2:] * truth['focal_length'] + truth['principal_point']
    return grid, image


def similarity_error(actual, expected):
    actual = actual - actual.mean(axis=0)
    expected = expected - expected.mean(axis=0)
    left, values, right = np.linalg.svd(actual.T @ expected)
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
        values[-1] *= -1
    fitted = (actual @ (left @ right)) * values.sum() / np.sum(actual * actual)
    return float(np.sqrt(np.mean(np.sum((fitted - expected) ** 2, axis=1))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    args.binary = args.binary or native_tool('dewarper-document-probe')
    args.output = args.output or work_dir('document-columns')
    texture, lines = column_texture()
    results = []
    for name, bend, curved_print in [('concave', -1, False), ('flat', 0, False),
                                     ('curved-print-flat', 0, True),
                                     ('mixed-directions', 1, False),
                                     ('inclined-title', 0, False)]:
        pixels = texture.copy()
        if name in ('mixed-directions', 'inclined-title'):
            rotation = cv2.getRotationMatrix2D((600, 95), -3.5, 1.)
            pixels[:180] = cv2.warpAffine(texture[:180], rotation, (1200, 180),
                                          borderValue=(241, 237, 221))
        if name == 'mixed-directions':
            strip = np.full((52, 850, 3), (241, 237, 221), np.uint8)
            cv2.putText(strip, 'Printed for the original edition of the songs', (10, 35),
                        cv2.FONT_HERSHEY_TRIPLEX, .94, (29, 27, 25), 2, cv2.LINE_AA)
            pixels[330:1180, 24:76] = cv2.rotate(strip, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if curved_print:
            y, x = np.indices(pixels.shape[:2], dtype=np.float32)
            shift = 45 * ((x - 600) / 600) ** 2
            pixels = cv2.remap(pixels, x, y - shift, cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(241, 237, 221))
        photograph(pixels, lines, [[-600, -825], [600, -825], [600, 825], [-600, 825]],
                   bend=bend, angles=[7, 17, -2], crop=[0, 0, 1300, 1700],
                   name=name, output=args.output)
        folder = args.output / name
        truth = json.loads((folder / 'ground_truth.json').read_text())
        material, observed = projected_grid(truth)
        request = folder / 'request.json'
        request.write_text(json.dumps(dict(fit=True, page_count=1, crinkled=None,
                                           points=observed.tolist())))
        run = subprocess.run([str(args.binary), str(folder / 'input.tif'), str(request)],
                             capture_output=True, text=True)
        (folder / 'probe.log').write_text(run.stderr)
        (folder / 'probe.json').write_text(run.stdout)
        assert run.returncode == 0, (name, run.stderr)
        pages = json.loads(run.stdout)['pages']
        assert len(pages) == 1, name
        page = pages[0]
        actual = np.array(page['flat_points'])
        roundtrip = float(np.max(np.linalg.norm(np.array(page['roundtrip_points']) - observed, axis=1)))
        error = similarity_error(actual, material)
        curvature = page['diagnostics']['curvature']
        result = dict(case=name, material_grid_rms_px=error, roundtrip_input_px=roundtrip,
                      broad_curvature=curvature)
        results.append(result)
        print(result, flush=True)
        assert roundtrip < .001, result
        if curved_print:
            assert abs(curvature) < 1e-12, 'Curved original printing acquired a paper bend'
        else:
            assert error < (3. if bend else 2.), result
    (args.output / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
