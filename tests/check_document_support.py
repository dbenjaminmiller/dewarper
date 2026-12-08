#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import subprocess
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    request = args.work / 'request.json'
    request.write_text(json.dumps({'fit': True, 'page_count': 1, 'crinkled': False}))
    cases = {
        'bottom-right': (-80, -80, 500, 680),
        'bottom-left': (100, -80, 700, 680),
        'top-right': (-80, 120, 500, 880),
        'top-left': (100, 120, 700, 880),
        'full': (80, 80, 520, 720),
        'single-line': (-80, -80, 500, 680),
    }
    records = []
    for name, rectangle in cases.items():
        image = Image.new('L', (600, 800), 30)
        draw = ImageDraw.Draw(image)
        draw.rectangle(rectangle, fill=235)
        if name == 'single-line':
            for x in range(90, 430, 18):
                draw.line([(x, 350), (x, 372)], fill=20, width=3)
                draw.line([(x + 10, 350), (x + 10, 372)], fill=20, width=3)
                draw.line([(x, 360), (x + 10, 360)], fill=20, width=3)
        source = args.work / (name + '.png')
        image.save(source)
        run = subprocess.run([str(args.binary), str(source), str(request)],
                             capture_output=True, text=True, timeout=90)
        (args.work / (name + '.json')).write_text(run.stdout or run.stderr)
        supported = name in ('full', 'single-line')
        assert run.returncode == (0 if supported else 3), (name, run.returncode, run.stderr)
        if supported:
            output = json.loads(run.stdout)
            assert len(output['pages']) == 1, name
            fit = output['pages'][0]
            bounds = fit['music_bounds']
            assert bounds[2] > bounds[0] and bounds[3] > bounds[1], name
            if name == 'single-line':
                assert fit['diagnostics']['text_line_count'] == 1, name
        else:
            assert 'insufficient_geometry' in json.loads(run.stderr), name
        records.append({'case': name, 'supported': supported, 'returncode': run.returncode})
    (args.work / 'results.json').write_text(json.dumps(records, indent=2) + '\n')
    print('All six document-support checks passed')


if __name__ == '__main__':
    main()
