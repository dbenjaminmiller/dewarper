#!/usr/bin/env python3
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from make_physical_fixtures import make_texture, photograph, rotation
from native_tools import work_dir


def make_facing_cases(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    texture, lines, corners = make_texture(indent=True)
    for name, bend, angles in [('left', 1, [5, -10, 2]),
                               ('right', -1, [-5, 11, -2])]:
        photograph(texture, lines, corners, bend=bend, angles=angles,
                   crop=[0, 0, 1300, 1700], name=name, output=output/'components')
    components = []
    for name in ('left', 'right'):
        root = output/'components'/name
        components.append((np.asarray(Image.open(root/'input.tif')),
                           json.loads((root/'ground_truth.json').read_text())))
    source = np.concatenate([pair[0] for pair in components], axis=1)
    cases = {
        'both_full': ((0, 0, 2600, 1700), ['left', 'right']),
        'left_full_right_sliver': ((0, 0, 1710, 1700), ['left']),
        'left_sliver_right_full': ((890, 0, 2600, 1700), ['right']),
        'single_page': ((0, 0, 1300, 1700), ['left']),
    }
    for name, (crop, expected) in cases.items():
        x0, y0, x1, y1 = crop
        image = source[y0:y1, x0:x1].copy()
        height, width = image.shape[:2]
        frame_markers = []
        for x, y, color in [(12, 12, (225, 30, 30)), (width-13, 12, (30, 190, 30)),
                            (12, height-13, (30, 30, 225)),
                            (width-13, height-13, (190, 30, 190))]:
            cv2.rectangle(image, (x-6, y-6), (x+6, y+6), color, -1)
            frame_markers.append({'image': [x, y], 'color': list(color)})
        truth = {'name': name, 'width': width, 'height': height,
                 'expected_automatic_pages': expected, 'frame_markers': frame_markers,
                 'pages': []}
        for index, (_, original) in enumerate(components):
            page = copy.deepcopy(original)
            offset = np.array([index*1300-x0, -y0])
            page['side'] = ('left', 'right')[index]
            page['music_corners_image'] = (np.array(page['music_corners_image'])+offset).tolist()
            page['principal_point'] = (np.array(page['principal_point'])+offset).tolist()
            for line in page['staff_lines']:
                line['image'] = (np.array(line['image'])+offset).tolist()
            page['visible_fraction'] = float(np.mean([
                np.mean((np.array(line['image'])[:, 0] >= 0) &
                        (np.array(line['image'])[:, 0] < width))
                for line in page['staff_lines']]))
            truth['pages'].append(page)
        folder = output/name
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(folder/'input.tif', compression='tiff_lzw')
        Image.fromarray(image).save(folder/'input.jpg', quality=94)
        (folder/'ground_truth.json').write_text(json.dumps(truth, indent=2)+'\n')
    return list(cases)


PAPER = (245, 240, 225)
INK = (28, 28, 28)


def leaf_texture(kind):
    width, height = 1200, 1650
    texture = np.full((height, width, 3), PAPER, np.uint8)
    if kind == 'blank':
        cv2.circle(texture, (960, 210), 44, (150, 75, 70), 3, cv2.LINE_AA)
        cv2.putText(texture, 'LIB', (931, 221), cv2.FONT_HERSHEY_SIMPLEX, .8, (150, 75, 70), 2,
                    cv2.LINE_AA)
        return texture
    words = ('the text of a libretto page facing the score with the verses that are sung '
             'and the names of all who sing them in order').split()
    rng = np.random.default_rng(5213)
    cv2.putText(texture, 'ACT THE FIRST', (430, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.1, INK, 2,
                cv2.LINE_AA)
    for row, y in enumerate(range(260, 1530, 42)):
        right = 1080 if row % 7 != 6 else int(rng.integers(400, 800))
        line = ''
        while True:
            longer = (line+' '+words[int(rng.integers(len(words)))]).strip()
            if cv2.getTextSize(longer, cv2.FONT_HERSHEY_SIMPLEX, .8, 2)[0][0] > right-130:
                break
            line = longer
        cv2.putText(texture, line, (130, y), cv2.FONT_HERSHEY_SIMPLEX, .8, INK, 2, cv2.LINE_AA)
    return texture


def photograph_book(left, right, *, name, output, angles=(3., -4., 1.), depth=12., gutter=25.):
    canvas_w, canvas_h = 2300, 1560
    focal = 2100.0
    orientation = rotation(angles)
    translation = np.array([0.0, 0.0, 2500.0])
    principal = np.array([canvas_w/2, canvas_h/2])
    tex_h, tex_w = left.shape[:2]
    yy, xx = np.indices((canvas_h, canvas_w), dtype=float)
    rays = np.stack([(xx-principal[0])/focal, (yy-principal[1])/focal, np.ones_like(xx)], axis=-1)
    directions = rays @ orientation
    origin = -orientation.T @ translation

    def height(x):
        return depth*np.exp(-np.abs(x)/gutter)

    low = (0.0-origin[2])/directions[..., 2]
    high = (depth-origin[2])/directions[..., 2]
    for _ in range(50):
        middle = (low+high)/2
        nearer = origin[2]+middle*directions[..., 2] < height(origin[0]+middle*directions[..., 0])
        low, high = np.where(nearer, middle, low), np.where(nearer, high, middle)
    points = origin+((low+high)/2)[..., None]*directions
    x, y = points[..., 0], points[..., 1]
    distance = np.linspace(0.0, 1.5*tex_w, 30001)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(distance), np.diff(height(distance))))])
    s = np.interp(np.abs(x), distance, arc)
    rows = (y+tex_h/2).astype(np.float32)
    projected = np.where((x < 0)[..., None],
                         cv2.remap(left, (tex_w-1-s).astype(np.float32), rows, cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE),
                         cv2.remap(right, s.astype(np.float32), rows, cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE))
    valid = (s < tex_w-1) & (np.abs(y) < tex_h/2-1)
    slope = -np.sign(x)*depth/gutter*np.exp(-np.abs(x)/gutter)
    light = np.array([-.3, -.3, -1.0])
    lambert = (slope*light[0]-light[2])/np.sqrt(1+slope**2)/-light[2]
    shade = (lambert*(1-.2*np.exp(-np.abs(x)/(.35*gutter)))*(1-.1*np.exp(-(s/1.2)**2))
             * (.96+.03*np.cos((xx-500)/900)-.03*yy/canvas_h))
    noise = np.random.default_rng(4721).normal(0, .6, projected.shape)
    image = np.clip(projected*shade[..., None]+noise, 0, 255)
    image[~valid] = (45, 49, 54)
    image = image.astype(np.uint8)

    def project(world):
        camera = np.asarray(world, dtype=float) @ orientation.T+translation
        return camera[..., :2]/camera[..., 2:3]*focal+principal

    spine = project(np.stack([np.zeros(201), np.linspace(-tex_h/2, tex_h/2, 201),
                              np.full(201, depth)], axis=-1))
    middle_row = (canvas_h-1)/2
    fold_x = float(np.interp(middle_row, spine[:, 1], spine[:, 0]))
    target = output/name
    target.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(target/'input.tif', compression='tiff_lzw')
    truth = {'name': name, 'width': canvas_w, 'height': canvas_h, 'fold': spine.tolist(),
             'fold_x_at_middle_row': fold_x, 'gutter_depth': depth, 'gutter_width': gutter,
             'rotation_degrees': list(angles), 'focal_length': focal}
    return truth


def make_mixed_spreads(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    music = make_texture(indent=True)[0]
    cases = {
        'music_blank': (music, leaf_texture('blank'), ['music', 'passthrough']),
        'text_music': (leaf_texture('text'), music, ['document', 'music']),
        'music_music': (music, music, ['music', 'music']),
    }
    for name, (left, right, modes) in cases.items():
        truth = photograph_book(left, right, name=name, output=output)
        truth['expected_modes'] = modes
        truth['music_side'] = ('both' if modes == ['music', 'music']
                               else 'left' if modes[0] == 'music' else 'right')
        (output/name/'ground_truth.json').write_text(json.dumps(truth, indent=2)+'\n')
    return list(cases)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', nargs='?', type=Path, help="default: work_dir('facing')")
    args = parser.parse_args()
    args.output = args.output or work_dir('facing')
    print(json.dumps(make_facing_cases(args.output)+make_mixed_spreads(args.output)))


if __name__ == '__main__':
    main()
