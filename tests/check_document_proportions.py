#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from native_tools import native_tool, work_dir

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ('flat', 0, [5, 12, -3]),
    ('convex', 1, [8, 14, -4]),
    ('concave', -1, [-6, -11, 3]),
]


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-tree', type=Path, default=ROOT,
                        help='fixture renderer source tree (default: this checkout)')
    parser.add_argument('--probe', type=Path,
                        help='document probe (default: native_tool("dewarper-document-probe"))')
    parser.add_argument('--output', type=Path,
                        help='scratch folder (default: work_dir("document-proportions"))')
    parser.add_argument('--measure-only', action='store_true',
                        help='write the same measurements without checking acceptance thresholds')
    args = parser.parse_args()
    args.probe = args.probe or native_tool('dewarper-document-probe')
    args.output = args.output or work_dir('document-proportions')
    return args


def load_photograph(source_tree):
    path = source_tree / 'tests' / 'make_physical_fixtures.py'
    specification = importlib.util.spec_from_file_location('document_proportion_fixtures', path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module.photograph


def make_texture():
    texture = np.full((1650, 1200, 3), 235, np.uint8)
    texts = [
        'A printed page carries evidence of its original shape.',
        'Lines share one surface; letters follow their baselines.',
        'Preserve page proportions and the space between rows.',
    ]
    font = cv2.FONT_HERSHEY_COMPLEX
    font_scale = .80
    thickness = 1
    lines = []
    for index, y in enumerate(range(165, 1510, 47)):
        text = texts[index % len(texts)]
        x = 110 + (25 if index % 6 == 0 else 0)
        cv2.putText(texture, text, (x, y), font, font_scale, (25, 25, 25),
                    thickness, cv2.LINE_AA)
        width = cv2.getTextSize(text, font, font_scale, thickness)[0][0]
        lines.append({
            'group': index,
            'line': 0,
            'start': [x - 600, y - 825],
            'end': [x + width - 600, y - 825],
        })
    return texture, lines


def run_probe(probe, folder, observed_points):
    request = {'fit': True, 'page_count': 1, 'points': observed_points.tolist()}
    request_path = folder / 'request.json'
    request_path.write_text(json.dumps(request))
    result = subprocess.run([str(probe), str(folder / 'input.tif'), str(request_path)],
                            capture_output=True, text=True)
    (folder / 'probe.json').write_text(result.stdout)
    (folder / 'probe.stderr').write_text(result.stderr)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)['pages'][0]


def measure_proportions(name, truth_points, observed_points, page):
    fitted_points = np.array(page['flat_points'])
    centered_truth = truth_points - truth_points.mean(0)
    centered_fitted = fitted_points - fitted_points.mean(0)

    left, singular_values, right = np.linalg.svd(centered_fitted.T @ centered_truth)
    scale = singular_values.sum() / np.square(centered_fitted).sum()
    errors = np.linalg.norm(centered_fitted @ left @ right * scale - centered_truth, axis=1)

    affine_fit = np.linalg.lstsq(centered_truth, centered_fitted, rcond=None)[0]
    affine_scales = np.linalg.svd(affine_fit, compute_uv=False)
    roundtrip = np.array(page['roundtrip_points']) - observed_points
    return {
        'id': name,
        'isotropic_rms_texture_px': float(np.sqrt(np.mean(errors ** 2))),
        'anisotropy': float(max(affine_scales) / min(affine_scales)),
        'roundtrip_max_px': float(np.max(np.linalg.norm(roundtrip, axis=1))),
    }


def check_acceptance(metrics):
    for row in metrics:
        assert row['isotropic_rms_texture_px'] < 10., row
        assert row['anisotropy'] < 1.05, row
        assert row['roundtrip_max_px'] < .05, row


def main():
    args = parse_arguments()
    photograph = load_photograph(args.source_tree)
    texture, lines = make_texture()
    corners = [[-600, -825], [600, -825], [600, 825], [-600, 825]]
    metrics = []
    for name, bend, angles in CASES:
        photograph(texture, lines, corners, bend=bend, angles=angles,
                   crop=[0, 0, 1300, 1700], name=name, output=args.output)
        folder = args.output / name
        truth = json.loads((folder / 'ground_truth.json').read_text())
        truth_points = np.concatenate([line['flat'] for line in truth['staff_lines']])
        observed_points = np.concatenate([line['image'] for line in truth['staff_lines']])
        page = run_probe(args.probe, folder, observed_points)
        row = measure_proportions(name, truth_points, observed_points, page)
        metrics.append(row)
        print(row, flush=True)

    (args.output / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    if not args.measure_only:
        check_acceptance(metrics)


if __name__ == '__main__':
    main()
