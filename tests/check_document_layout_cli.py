#!/usr/bin/env python3
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from native_tools import diagnostic_file, real_image, supplied


def text_row(image, left, right, baseline):
    glyphs = max(12, (right - left) // 16)
    for x in np.rint(np.linspace(left, right - 7, glyphs)).astype(int):
        cv2.line(image, (x, baseline - 12), (x, baseline), 25, 2)
        cv2.line(image, (x + 6, baseline - 12), (x + 6, baseline), 25, 2)
        cv2.line(image, (x, baseline - 6), (x + 6, baseline - 6), 25, 2)


def synthetic_fixtures(root):
    paper = lambda: np.full((1400, 1100), 240, np.uint8)
    cases = []
    gap = paper()
    for i in range(6):
        for y in (200 + i * 24, 1060 + i * 24):
            text_row(gap, 180, 940, y)
    gap = cv2.warpAffine(gap, np.array([[1., .035, 0.], [.02, 1., 0.]]),
                         (1100, 1400), borderValue=240)
    hanging = paper()
    changing_indents = paper()
    for i in range(40):
        y = 190 + i * 25
        text_row(hanging, 230, 960, y)
        text_row(changing_indents, 230, 960, y)
        if i % 3 == 0:
            cv2.putText(hanging, '12', (160, y), cv2.FONT_HERSHEY_SIMPLEX,
                        .45, 25, 1, cv2.LINE_AA)
        if i in (0, 3, 18, 34, 36, 39):
            indent = 150 if i < 10 else (157 if i < 30 else 164)
            cv2.putText(changing_indents, '12', (indent, y), cv2.FONT_HERSHEY_SIMPLEX,
                        .45, 25, 1, cv2.LINE_AA)
    ragged = paper()
    for i in range(30):
        text_row(ragged, 180, 540 + ((i * 137) % 410), 210 + i * 30)
    isolated = paper()
    for y in (210, 240, 1130):
        text_row(isolated, 180, 940, y)
    noise = np.clip(np.random.default_rng(7815).normal(230, 12, (1400, 1100)),
                    0, 255).astype(np.uint8)
    for name, image, required, forbidden in [
        ('separated-blocks', gap, ['text_block_left_', 'text_block_right_'], []),
        ('hanging-labels', hanging, ['text_block_left_', 'text_block_right_'], []),
        ('changing-label-indents', changing_indents,
         ['text_block_left_1', 'text_block_right_'], ['text_block_left_2']),
        ('ragged-prose', ragged, ['text_block_left_'], ['text_block_right_']),
        ('isolated-rows', isolated, [], ['text_block_']),
        ('paper-texture', noise, [], ['text_block_']),
    ]:
        source = root / f'{name}.png'
        cv2.imwrite(str(source), image)
        cases.append(dict(name=name, source=source, page='', required=required,
                          forbidden=forbidden, synthetic=True))
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cli', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--real', action='store_true')
    parser.add_argument('--jobs', type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sources = args.output / 'fixtures'
    sources.mkdir(exist_ok=True)
    cases = synthetic_fixtures(sources)
    if args.real:
        real = []
        for number, side in [('7878', 'a'), ('7892', 'b')]:
            real.append(dict(name=f'IMG_{number}', source=real_image(
                '1920s-book-full', f'IMG_{number}.tif'),
                page=side, required=['traced_printed_rule_'], forbidden=[],
                synthetic=False, minimum_vertical_rules=4 if number == '7892' else 1,
                minimum_vertical_span=1000 if number == '7892' else 0))
        found = supplied([case['source'] for case in real])
        cases += [dict(case, name=f"{case['name']}-{size}", size=size)
                  for case in real if case['source'] in found for size in (5000, 3000)]

    def run_case(case):
        folder = args.output / case['name']
        folder.mkdir(exist_ok=True)
        command = [str(args.cli.resolve()), '--width', '1800', '--diagnostics', str(folder)]
        if case['synthetic']:
            command += ['--1', '--non-music', '--orientation', '0']
        else:
            command += ['--analysis-size', str(case['size'])]
        command += [str(case['source']), str(folder / 'corrected.tif')]
        run = subprocess.run(command, capture_output=True, text=True)
        (folder / 'run.log').write_text(run.stdout + run.stderr)
        assert run.returncode == 0, (case['name'], run.stderr[-2000:])
        page = folder / case['page']
        observations_path = diagnostic_file(page, 'document-observations.json')
        observations = json.loads(observations_path.read_text()) if observations_path.exists() else {}
        lines = observations.get('reference_lines', [])
        names = [line['name'] for line in lines]
        for prefix in case['required']:
            assert any(name.startswith(prefix) for name in names), (case['name'], prefix, names)
        for prefix in case['forbidden']:
            assert not any(name.startswith(prefix) for name in names), (case['name'], prefix, names)
        if case.get('minimum_vertical_rules'):
            vertical_rules = [line for line in lines
                              if line['name'].startswith('traced_printed_rule_') and
                              line['orientation'] == 0]
            assert len(vertical_rules) >= case['minimum_vertical_rules'], (
                case['name'], vertical_rules)
            assert max(np.ptp(np.asarray(line['points'])[:, 1])
                       for line in vertical_rules) > case['minimum_vertical_span'], (
                case['name'], vertical_rules)
        if case['name'] == 'separated-blocks':
            for line in lines:
                if line['name'].startswith('text_block_'):
                    assert np.ptp(np.asarray(line['points'])[:, 1]) > 900, line
        report_path = diagnostic_file(page)
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        residuals = {name: value for name, value in report.get('document_lines', {}).items()
                     if name.startswith(('traced_printed_rule_', 'text_block_'))}
        if case['synthetic']:
            assert all(value['p90_absolute_pixels'] < 3. for value in residuals.values()), residuals
        return dict(name=case['name'], references={line['name']: len(line['points']) for line in lines
                    if line['name'].startswith(('traced_printed_rule_', 'text_block_'))},
                    residuals=residuals)

    def outcome(case):
        try:
            return run_case(case)
        except AssertionError as error:
            return dict(name=case['name'], failure=str(error))

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(outcome, cases))
    (args.output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    failures = [result for result in results if 'failure' in result]
    assert not failures, failures
    print(f'Passed {len(results)} CLI document-layout cases.')


if __name__ == '__main__':
    main()
