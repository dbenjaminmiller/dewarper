#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, subprocess
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from native_tools import native_tool

VARIANTS = ['classic-tight', 'classic-loose', 'classic-content', 'classic-content-layer',
            'layer-tight', 'layer-loose', 'layer-content', 'layer-content-layer']
PANEL_W, PANEL_H, PREVIEW_W, LABEL_H = 420, 630, 150, 14


def photograph(path, size):
    image = cv2.imread(str(path))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def poly(canvas, points, colour, thickness, scale, closed=True):
    if not points:
        return
    pts = np.array([[p[0] * scale, p[1] * scale] for p in points], np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [pts], closed, colour, thickness, cv2.LINE_AA)


def boxes(canvas, items, colour, scale, limit=6000):
    for b in items[:limit]:
        x, y, w, h = b[0] * scale, b[1] * scale, b[2] * scale, b[3] * scale
        cv2.rectangle(canvas, (int(x), int(y)), (int(x + w) + 1, int(y + h) + 1), colour, 1)


def panel(source, probe, layer):
    aw, ah = probe['analysis_size']
    scale = min(PANEL_W / aw, PANEL_H / ah)
    size = (int(aw * scale), int(ah * scale))
    canvas = photograph(source, size).copy()
    page = probe['pages'][0] if probe['pages'] else {}
    for fold in probe['folds']:
        poly(canvas, fold['points'], (0, 0, 255), 1, scale, closed=False)
    if not layer:
        if 'boundary' in page.get('paper_detected', {}):
            poly(canvas, page['paper_detected']['boundary'], (0, 200, 0), 1, scale)
        if 'boundary' in page.get('paper', {}):
            poly(canvas, page['paper']['boundary'], (0, 120, 0), 2, scale)
        boxes(canvas, page.get('content', {}).get('boxes', []), (255, 80, 0), scale)
        poly(canvas, page.get('print_outline', []), (255, 0, 0), 1, scale)
    else:
        layers = page.get('layers', {})
        poly(canvas, layers.get('outline', []), (0, 140, 255), 2, scale)
        boxes(canvas, layers.get('content_boxes', []), (255, 255, 0), scale)
    for bound in page.get('bounding_folds', []):
        poly(canvas, bound['points'], (255, 0, 255), 2, scale, closed=False)
    colours = {'tight': (0, 255, 255), 'loose': (0, 160, 255), 'content': (255, 255, 255)}
    for crop in page.get('crops', []):
        if crop['layer_crops'] != layer or crop['mode'] == 'content-layer':
            continue
        if crop.get('outline'):
            poly(canvas, crop['outline'], colours[crop['mode']], 1, scale)
    out = np.full((PANEL_H, PANEL_W, 3), 60, np.uint8)
    out[:size[1], :size[0]] = canvas
    return out


def preview(run_dir, source, variant):
    folder = run_dir / source.stem / variant
    reports = sorted(folder.glob('*.report.json')) if folder.is_dir() else []
    label, image = variant, None
    if reports:
        report = json.loads(reports[0].read_text())
        previews = (sorted(folder.glob('*/*.full-preview.jpg')) if report.get('page_count') == 2
                    else sorted(folder.glob('*.full-preview*.jpg')))
        if previews:
            image = Image.open(previews[0]).convert('RGB')
            canvas = report.get('canvas', {})
            if canvas.get('crop'):
                label += f" {canvas.get('size')}"
            if canvas.get('warnings'):
                label += ' !'
    out = Image.new('RGB', (PREVIEW_W, PANEL_H), (60, 60, 60))
    if image is not None:
        thumb = ImageOps.contain(image, (PREVIEW_W - 4, PANEL_H - LABEL_H - 4))
        out.paste(thumb, (2, LABEL_H + 2))
    else:
        label += ' (missing)'
    ImageDraw.Draw(out).text((2, 1), label[:34], fill=(255, 255, 0))
    return out


def probe_json(probe_dir, source, probe):
    path = probe_dir / f'{source.stem}.json'
    if not path.exists() or path.stat().st_size == 0:
        process = subprocess.run([str(probe), str(source)], capture_output=True, text=True)
        path.write_text(process.stdout)
        (probe_dir / f'{source.stem}.err').write_text(process.stderr)
    return json.loads(path.read_text()) if path.stat().st_size else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('images', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--probe-dir', type=Path, help='default: <out>/probe')
    parser.add_argument('--probe', type=Path, default=native_tool('dewarper-fold-probe'))
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--per-sheet', type=int, default=3)
    args = parser.parse_args()
    probe_dir = args.probe_dir or args.out / 'probe'
    probe_dir.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    row_w = 2 * PANEL_W + (len(VARIANTS) * PREVIEW_W if args.run_dir else 0)
    rows = []
    for source in args.images:
        probe = probe_json(probe_dir, source, args.probe)
        row = Image.new('RGB', (row_w, PANEL_H + LABEL_H), (40, 40, 40))
        draw = ImageDraw.Draw(row)
        if probe:
            for i, layer in enumerate((False, True)):
                img = cv2.cvtColor(panel(source, probe, layer), cv2.COLOR_BGR2RGB)
                row.paste(Image.fromarray(img), (i * PANEL_W, LABEL_H))
            page = probe['pages'][0] if probe['pages'] else {}
            folds = ', '.join(f"x{round(f['points'][len(f['points']) // 2][0])} s{f['support']:.2f}"
                              + (' soft' if f['diagnostics'].get('soft') else '') for f in probe['folds'])
            bound = ', '.join(f"{b['page_side']:+d}@{round(b['points'][len(b['points']) // 2][0])}"
                              for b in page.get('bounding_folds', []))
            label = (f"{source.name} pages={probe['page_count']} mode={page.get('mode')} folds=[{folds}] "
                     f"bounding=[{bound}] paper={page.get('paper', {}).get('error', 'ok')} "
                     f"content={page.get('content', {}).get('components')}")
        else:
            label = f'{source.name} (the probe gave nothing)'
        draw.text((2, 1), label[:230], fill=(255, 255, 255))
        if args.run_dir:
            for j, variant in enumerate(VARIANTS):
                row.paste(preview(args.run_dir, source, variant), (2 * PANEL_W + j * PREVIEW_W, LABEL_H))
        rows.append(row)
    for k in range(0, len(rows), args.per_sheet):
        chunk = rows[k:k + args.per_sheet]
        sheet = Image.new('RGB', (row_w, len(chunk) * (PANEL_H + LABEL_H)), (0, 0, 0))
        for i, row in enumerate(chunk):
            sheet.paste(row, (0, i * (PANEL_H + LABEL_H)))
        sheet.save(args.out / f'folds-{k // args.per_sheet + 1:02d}.jpg', quality=90)
    print(f'{len(rows)} photographs in {(len(rows) + args.per_sheet - 1) // args.per_sheet} sheets')


if __name__ == '__main__':
    main()
