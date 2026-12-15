#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'packaging'))
sys.path.insert(0, str(ROOT / 'packaging/numerics'))
import acknowledgments
from numerics_notices import sections


def collect(share: Path, imaging_notices: Path) -> str:
    notices = sorted(share.glob('*/copyright'))
    if not notices:
        raise RuntimeError(f'No installed vcpkg notices found in {share}')
    if not imaging_notices.is_file() or not imaging_notices.read_text(encoding='utf-8').strip():
        raise RuntimeError('ImageMagickNotices must contain notices for the complete static ImageMagick SDK')
    parts = ['Dewarper third-party acknowledgments', *sections().values()]
    for path in notices:
        if path.parent.name in ('eigen3', 'ceres'):
            continue
        parts.append(path.parent.name + '\n\n' + path.read_text(encoding='utf-8').strip())
    parts.append('Static ImageMagick SDK\n\n' + imaging_notices.read_text(encoding='utf-8').strip())
    parts.append('Tesseract orientation models\n\n' + (ROOT / 'resources/ocr/COPYING').read_text())
    return '\n\n' + ('\n\n' + '=' * 78 + '\n\n').join(parts) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--share', type=Path, required=True)
    parser.add_argument('--imaging-notices', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    text = collect(args.share, args.imaging_notices)
    header = '#pragma once\n' + acknowledgments.declaration(text, 'DW_NOTICES')
    args.output.mkdir(parents=True, exist_ok=True)
    acknowledgments.write(args.output, text, header)


if __name__ == '__main__':
    main()
