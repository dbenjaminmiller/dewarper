#!/usr/bin/env python3
import argparse
import io
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageChops, ImageCms, ImageDraw, ImageFilter, ImageStat

packaging = Path(__file__).resolve().parent.parent
application = packaging / 'macos' / 'Dewarper.icon'
source = packaging / 'icons' / 'source'
drawn = {int(path.stem.split('-')[1]): path for path in source.glob('dewarper-*.png')}
ictool = Path('/Applications/Icon Composer.app/Contents/Executables/ictool')


def export(document, target, size, platform='iOS', rendition='Default', generation=None):
    generation = ['--design-generation', str(generation)] if generation else []
    subprocess.run([str(ictool), str(document), '--export-image', '--output-file', str(target),
                    '--platform', platform, '--rendition', rendition, '--width', str(size),
                    '--height', str(size), '--scale', '1', *generation], check=True,
                   capture_output=True)


def rendering(document, size):
    if not ictool.exists():
        return None
    with tempfile.TemporaryDirectory() as scratch:
        output = Path(scratch) / 'icon.png'
        export(document, output, size)
        with Image.open(output) as picture:
            picture.load()
            return picture


def image(document, size):
    drawing = rendering(document, size)
    if drawing is None:
        if document.resolve() != application.resolve():
            sys.exit(f'Icon Composer is needed to render {document}')
        path = drawn[size] if size in drawn else drawn[min(s for s in drawn if s > size)]
        drawing = Image.open(path)
    profile = drawing.info.get('icc_profile')
    icon = drawing.convert('RGBA')
    if icon.size != (size, size):
        icon = icon.resize((size, size), Image.LANCZOS)
    if profile:
        icon = ImageCms.profileToProfile(icon, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                         ImageCms.createProfile('sRGB'), outputMode='RGBA')
    icon.info.pop('icc_profile', None)
    return icon


def write_mac(document, folder, name='Dewarper'):
    if subprocess.run(['xcrun', '--find', 'actool'], capture_output=True).returncode != 0:
        print('actool is not available (Xcode, on macOS); the macOS icon is unchanged')
        return
    with tempfile.TemporaryDirectory() as scratch:
        compiled = Path(scratch)
        icon = compiled / 'document' / f'{name}.icon'
        shutil.copytree(document, icon)
        subprocess.run(['xcrun', 'actool', '--compile', str(compiled), '--platform', 'macosx',
                        '--minimum-deployment-target', '10.15', '--app-icon', name,
                        '--output-partial-info-plist', str(compiled / 'partial.plist'),
                        '--output-format', 'human-readable-text', str(icon)],
                       check=True, stdout=subprocess.DEVNULL)
        for file in ('Assets.car', f'{name}.icns'):
            shutil.copyfile(compiled / file, folder / file)


SVG_SIZE = 1024
SVG_CORNER = {'start': 510.56, 'handle': 229.75, 'joint': (189.51, 13.60), 'angle': 0.2312,
              'joint_handle': 59.37, 'middle_handle': 85.35}
SVG_BACKGROUND_TOP = '#0095fe'
SVG_RIM = [(0, '#b0ffff'), (.02, '#6af5ff'), (.05, '#34d0ff'), (.12, '#16b6ff'), (.22, '#049dfc'),
           (.33, '#008bfd'), (.45, '#007ff5'), (.5, '#007bf3'), (.55, '#007cf0'), (.64, '#0180f7'),
           (.73, '#0287fb'), (.83, '#0a95fc'), (.92, '#20abfc'), (.96, '#2cb4ff'), (.99, '#49d1ff'),
           (1, '#6cf8ff')]
SVG_RIM_FADE = [(1, .89), (2, .70), (3, .57), (4, .47), (5, .40), (6, .34), (8, .23), (10, .12),
                (13, .045), (16, 0)]
SVG_LAYER_SHADING = [(0, '#fbfdfd'), (.4, '#f8fcfe'), (.55, '#e2f2ff'), (.65, '#d3ecfd'),
                     (1, '#cfe7fc')]
SVG_SHADOW = [(64, '#00306a', .018, 8), (44, '#00306a', .02, 6), (28, '#00306a', .022, 4),
              (14, '#00306a', .03, 2), (7, '#00408a', .3, 0)]
SVG_COLOURS = {'background': SVG_BACKGROUND_TOP, 'rim': SVG_RIM, 'layer': SVG_LAYER_SHADING,
               'shadow': [colour for _, colour, _, _ in SVG_SHADOW]}
SVG_COLOURS_FILL = {'automatic-gradient': 'extended-srgb:0.00000,0.53333,1.00000,1.00000'}
MASTER_TOLERANCE = .1
MASTER_SHADOW = (38, 26, .2)
MASTER_EDGE = (7, .3, 1)
P3_TO_SRGB = ((1.2249401763, -0.2249401763, 0), (-0.0420569547, 1.0420569547, 0),
              (-0.0196375546, -0.0786360456, 1.0982736001))


def number(value, places=2):
    text = f'{value:.{places}f}'.rstrip('0').rstrip('.')
    return '0' if text == '-0' else text


def outline(inset=0.0):
    start, handle = SVG_CORNER['start'], SVG_CORNER['handle']
    jx, jy = SVG_CORNER['joint']
    angle = SVG_CORNER['angle']
    heading = (-math.cos(angle), math.sin(angle))
    mirrored = (-math.sin(angle), math.cos(angle))
    b, m = SVG_CORNER['joint_handle'], SVG_CORNER['middle_handle']
    corner = [((start - handle, 0), (jx - b * heading[0], jy - b * heading[1]), (jx, jy)),
              ((jx + m * heading[0], jy + m * heading[1]),
               (jy - m * mirrored[0], jx - m * mirrored[1]), (jy, jx)),
              ((jy + b * mirrored[0], jx + b * mirrored[1]), (0, start - handle), (0, start))]
    centre = SVG_SIZE / 2
    scale = (centre - inset) / centre

    def place(point, quarter):
        x, y = (SVG_SIZE - point[0] - centre) * scale, (SVG_SIZE - point[1] - centre) * scale
        for _ in range(quarter):
            x, y = y, -x
        return f'{number(x + centre)} {number(y + centre)}'

    path = ''
    for quarter in range(4):
        path += ('M' if quarter == 0 else 'L') + place((start, 0), quarter)
        for curve in corner:
            path += 'C' + ' '.join(place(point, quarter) for point in curve)
    return path + 'Z'


def transform_matrix(text):
    result = (1, 0, 0, 1, 0, 0)
    for name, arguments in re.findall(r'(\w+)\s*\(([^)]*)\)', text):
        values = [float(v) for v in re.split(r'[\s,]+', arguments.strip())]
        if name == 'matrix':
            step = tuple(values)
        elif name == 'translate':
            step = (1, 0, 0, 1, values[0], values[1] if len(values) > 1 else 0)
        elif name == 'scale':
            step = (values[0], 0, 0, values[-1], 0, 0)
        elif name == 'rotate':
            cos, sin = math.cos(math.radians(values[0])), math.sin(math.radians(values[0]))
            x, y = values[1:] if len(values) == 3 else (0, 0)
            step = compose(compose((1, 0, 0, 1, x, y), (cos, sin, -sin, cos, 0, 0)),
                           (1, 0, 0, 1, -x, -y))
        elif name in ('skewX', 'skewY'):
            skew = math.tan(math.radians(values[0]))
            step = (1, 0, skew, 1, 0, 0) if name == 'skewX' else (1, skew, 0, 1, 0, 0)
        else:
            raise ValueError(f'unsupported transform {name}')
        result = compose(result, step)
    return result


def compose(first, then_):
    a, b, c, d, e, f = first
    A, B, C, D, E, F = then_
    return (a * A + c * B, b * A + d * B, a * C + c * D, b * C + d * D,
            a * E + c * F + e, b * E + d * F + f)


def segments(data):
    tokens = re.findall(r'[A-Za-z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?', data)
    result, index, command = [], 0, None
    current = start = control = (0.0, 0.0)

    def take(count):
        nonlocal index
        index += count
        return [float(v) for v in tokens[index - count:index]]

    def flag():
        nonlocal index
        token = tokens[index]
        if len(token) > 1:
            tokens[index] = token[1:]
        else:
            index += 1
        return token[0] == '1'

    while index < len(tokens):
        if tokens[index].isalpha():
            command = tokens[index]
            index += 1
            if command in 'Zz':
                result.append(('Z',))
                current = control = start
                continue
        elif command is None:
            raise ValueError('path data must start with a command')
        kind, relative = command.upper(), command.islower()
        dx, dy = current if relative else (0.0, 0.0)

        def point(x, y):
            return (dx + x, dy + y)

        previous = result[-1][0] if result else None
        if kind == 'M':
            current = start = control = point(*take(2))
            result.append(('M', current))
            command = 'l' if relative else 'L'
        elif kind in 'LHV':
            if kind == 'L':
                current = point(*take(2))
            elif kind == 'H':
                current = (dx + take(1)[0], current[1])
            else:
                current = (current[0], dy + take(1)[0])
            control = current
            result.append(('L', current))
        elif kind in 'CS':
            values = take(4 if kind == 'S' else 6)
            if kind == 'S':
                first = ((2 * current[0] - control[0], 2 * current[1] - control[1])
                         if previous == 'C' else current)
                values = [*first, *point(*values[:2]), *point(*values[2:])]
            else:
                values = [*point(*values[:2]), *point(*values[2:4]), *point(*values[4:])]
            control, current = tuple(values[2:4]), tuple(values[4:])
            result.append(('C', tuple(values[:2]), control, current))
        elif kind in 'QT':
            if kind == 'T':
                control = ((2 * current[0] - control[0], 2 * current[1] - control[1])
                           if previous == 'Q' else current)
                end = point(*take(2))
            else:
                values = take(4)
                control, end = point(*values[:2]), point(*values[2:])
            current = end
            result.append(('Q', control, current))
        elif kind == 'A':
            rx, ry, angle = take(3)
            large, sweep = flag(), flag()
            end = point(*take(2))
            result += arc(current, rx, ry, angle, large, sweep, end)
            current = control = end
        else:
            raise ValueError(f'unsupported path command {command}')
    return result


def arc(p0, rx, ry, angle, large, sweep, p1):
    if p0 == p1:
        return []
    if not rx or not ry:
        return [('L', p1)]
    rx, ry = abs(rx), abs(ry)
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    hx, hy = (p0[0] - p1[0]) / 2, (p0[1] - p1[1]) / 2
    x, y = cos * hx + sin * hy, -sin * hx + cos * hy
    grow = math.sqrt(max(1.0, x * x / (rx * rx) + y * y / (ry * ry)))
    rx, ry = rx * grow, ry * grow
    root = math.sqrt(max(0.0, (rx * rx * ry * ry - rx * rx * y * y - ry * ry * x * x)
                         / (rx * rx * y * y + ry * ry * x * x)))
    root = -root if large == sweep else root
    cx, cy = root * rx * y / ry, -root * ry * x / rx
    centre = (cos * cx - sin * cy + (p0[0] + p1[0]) / 2, sin * cx + cos * cy + (p0[1] + p1[1]) / 2)
    first = math.atan2((y - cy) / ry, (x - cx) / rx)
    turn = math.atan2((-y - cy) / ry, (-x - cx) / rx) - first
    if sweep and turn < 0:
        turn += 2 * math.pi
    elif not sweep and turn > 0:
        turn -= 2 * math.pi
    pieces = max(1, math.ceil(abs(turn) / (math.pi / 6)))
    step = turn / pieces
    handle = 4 / 3 * math.tan(step / 4)

    def at(t, derivative=False):
        ex, ey = (-rx * math.sin(t), ry * math.cos(t)) if derivative else (rx * math.cos(t),
                                                                           ry * math.sin(t))
        offset = (0, 0) if derivative else centre
        return (cos * ex - sin * ey + offset[0], sin * ex + cos * ey + offset[1])

    curves = []
    for piece in range(pieces):
        a, b = first + piece * step, first + (piece + 1) * step
        (ax, ay), (bx, by) = at(a), at(b) if piece < pieces - 1 else p1
        (ta, tb), (ua, ub) = at(a, True), at(b, True)
        curves.append(('C', (ax + handle * ta, ay + handle * tb),
                       (bx - handle * ua, by - handle * ub), (bx, by)))
    return curves


def transform_path(data, matrix):
    a, b, c, d, e, f = matrix
    text = ''
    for letter, *points in segments(data):
        text += letter + ''.join(f'{number(a * x + c * y + e)} {number(b * x + d * y + f)} '
                                 for x, y in points)
    return text.strip()


def srgb(colour):
    space, values = colour.split(':')
    values = [float(v) for v in values.split(',')]
    rgb = values[:1] * 3 if 'gray' in space else values[:3]
    if 'p3' in space:
        linear = rgb if 'linear' in space else [math.copysign(
            abs(v) / 12.92 if abs(v) <= 0.04045 else ((abs(v) + 0.055) / 1.055) ** 2.4, v)
            for v in rgb]
        linear = [min(max(sum(m * v for m, v in zip(row, linear)), 0), 1) for row in P3_TO_SRGB]
        rgb = [12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055 for v in linear]
    elif 'linear' in space:
        rgb = [12.92 * v if v <= 0.0031308 else 1.055 * max(v, 0) ** (1 / 2.4) - 0.055 for v in rgb]
    return '#%02x%02x%02x' % tuple(round(255 * min(max(v, 0), 1)) for v in rgb)


def layer_path(document, drawing=None):
    settings = json.loads((document / 'icon.json').read_text())
    (group,) = settings['groups']
    (layer,) = group['layers']
    drawing = ET.parse(drawing or document / 'Assets' / layer['image-name']).getroot()
    namespace = '{http://www.w3.org/2000/svg}'
    left, top, width, height = (float(v) for v in drawing.get('viewBox').split())
    position = layer['position']
    dx, dy = position.get('translation-in-points', (0, 0))
    centre = SVG_SIZE / 2
    scale = position['scale']
    matrix = (scale, 0, 0, scale, centre + dx - scale * (left + width / 2),
              centre + dy - scale * (top + height / 2))
    paths, rules = [], set()

    def walk(element, matrix, rule):
        tag = element.tag.replace(namespace, '')
        if tag in ('defs', 'title', 'desc', 'metadata'):
            return
        if tag not in ('svg', 'g', 'path'):
            raise ValueError(f'{tag} elements are not supported in the layer drawing')
        found = re.search(r'fill-rule\s*:\s*(\w+)', element.get('style', ''))
        rule = found.group(1) if found else element.get('fill-rule', rule)
        if element.get('transform'):
            matrix = compose(matrix, transform_matrix(element.get('transform')))
        if tag == 'path':
            paths.append(transform_path(element.get('d'), matrix))
            rules.add(rule)
        for child in element:
            walk(child, matrix, rule)

    walk(drawing, matrix, 'nonzero')
    if len(rules) > 1:
        raise ValueError('the layer drawing mixes fill rules')
    fill = settings['fill']
    colour = fill.get('automatic-gradient') or fill.get('solid')
    if not isinstance(colour, str):
        raise ValueError(f'unsupported background fill {fill}')
    return ''.join(paths), srgb(colour), rules.pop()


def layer_extent(glyph):
    heights = [float(v) for v in re.findall(r'-?[\d.]+', glyph)[1::2]]
    return min(heights), max(heights)


def stops(pairs):
    return ''.join(f'<stop offset="{number(o, 4)}" stop-color="{c}"/>' for o, c in pairs)


def gradients(colours, glyph, colour):
    top, bottom = layer_extent(glyph)
    return [
        f'    <linearGradient id="body" x1="0" y1="0" x2="0" y2="{SVG_SIZE}" '
        f'gradientUnits="userSpaceOnUse">{stops([(0, colours["background"]), (1, colour)])}'
        '</linearGradient>',
        f'    <linearGradient id="rim" x1="0" y1="0" x2="0" y2="{SVG_SIZE}" '
        f'gradientUnits="userSpaceOnUse">{stops(colours["rim"])}</linearGradient>',
        f'    <linearGradient id="layer" x1="0" y1="{number(top)}" x2="0" '
        f'y2="{number(bottom)}" gradientUnits="userSpaceOnUse">'
        f'{stops(colours["layer"])}</linearGradient>']


def made_from(*paths):
    names = []
    for path in paths:
        try:
            names.append(path.resolve().relative_to(packaging.parent.resolve()).as_posix())
        except ValueError:
            names.append(path.name)
    return ' and '.join(names)


def svg_colours(document, measured=False):
    settings = json.loads((document / 'icon.json').read_text())
    if settings['fill'] == SVG_COLOURS_FILL and not measured:
        return SVG_COLOURS
    return measure(document)


def write_svg(document, target, colours, drawing=None):
    glyph, colour, rule = layer_path(document, drawing)
    rule = '' if rule == 'nonzero' else f' fill-rule="{rule}"'
    rim = []
    left = 1.0
    for depth, remaining in SVG_RIM_FADE:
        opacity = 1 - remaining / left
        left = remaining
        rim.append(f'  <path d="{outline(depth)}" fill="url(#body)"' +
                   ('' if remaining == 0 else f' opacity="{number(opacity)}"') + '/>')
    shadow = [f'  <path d="{glyph}" transform="translate(0 {number(drop)})" fill="none" '
              f'stroke="{c}" stroke-opacity="{number(opacity)}" stroke-width="{number(width)}" '
              f'stroke-linejoin="round"/>'
              for (width, _, opacity, drop), c in zip(SVG_SHADOW, colours['shadow'])]
    svg = '\n'.join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SVG_SIZE}" height="{SVG_SIZE}" '
        f'viewBox="0 0 {SVG_SIZE} {SVG_SIZE}">',
        f'  <!-- Made by packaging/icons/make_icons.py from {made_from(document)}. -->',
        '  <defs>',
        *gradients(colours, glyph, colour),
        '  </defs>',
        f'  <path d="{outline()}" fill="url(#rim)"/>',
        *rim,
        *shadow,
        f'  <path d="{glyph}" fill="url(#layer)"{rule}/>',
        '</svg>',
        ''])
    target.write_text(svg)


def write_master_svg(document, target, colours, drawing=None):
    glyph, colour, rule = layer_path(document, drawing)
    rule = '' if rule == 'nonzero' else f' fill-rule="{rule}"'
    shadow, edge = colours['blurred shadow']
    drop, blur, opacity = MASTER_SHADOW
    width, edge_opacity, edge_blur = MASTER_EDGE
    fading, slices = rim_fade()
    region = (f'filterUnits="userSpaceOnUse" x="0" y="0" width="{SVG_SIZE}" height="{SVG_SIZE}" '
              'color-interpolation-filters="sRGB"')
    svg = '\n'.join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SVG_SIZE}" height="{SVG_SIZE}" '
        f'viewBox="0 0 {SVG_SIZE} {SVG_SIZE}">',
        f'  <!-- Made by packaging/icons/make_icons.py from '
        f'{made_from(document, *[drawing] if drawing else [])}. -->',
        '  <defs>',
        *gradients(colours, glyph, colour),
        *fading,
        f'    <mask id="fading" maskUnits="userSpaceOnUse" x="0" y="0" width="{SVG_SIZE}" '
        f'height="{SVG_SIZE}">',
        f'      <rect width="{SVG_SIZE}" height="{SVG_SIZE}"/>',
        *slices,
        '    </mask>',
        f'    <clipPath id="outline"><path d="{outline()}"/></clipPath>',
        f'    <filter id="shadow" {region}><feOffset dy="{number(drop)}"/>'
        f'<feGaussianBlur stdDeviation="{number(blur)}"/></filter>',
        f'    <filter id="edge" {region}><feGaussianBlur stdDeviation="{number(edge_blur)}"/>'
        '</filter>',
        '  </defs>',
        '  <g clip-path="url(#outline)">',
        f'    <rect width="{SVG_SIZE}" height="{SVG_SIZE}" fill="url(#body)"/>',
        f'    <rect width="{SVG_SIZE}" height="{SVG_SIZE}" fill="url(#rim)" mask="url(#fading)"/>',
        f'    <path d="{glyph}" fill="{shadow}" opacity="{number(opacity)}"{rule} '
        'filter="url(#shadow)"/>',
        f'    <path d="{glyph}" fill="none" stroke="{edge}" stroke-width="{number(width)}" '
        f'stroke-linejoin="round" opacity="{number(edge_opacity)}" filter="url(#edge)"/>',
        '  </g>',
        f'  <path d="{glyph}" fill="url(#layer)"{rule}/>',
        '</svg>',
        ''])
    target.write_text(svg)


def fade_profile():
    starts = [0] + [depth for depth, _ in SVG_RIM_FADE]
    parts = [1] + [part for _, part in SVG_RIM_FADE]
    return ([((a + b) / 2, part) for a, b, part in zip(starts, starts[1:], parts)] +
            [(starts[-1], 0)])


def fade(depth):
    profile = fade_profile()
    if depth <= profile[0][0]:
        return 1.0
    for (d0, f0), (d1, f1) in zip(profile, profile[1:]):
        if depth <= d1:
            return f0 + (f1 - f0) * (depth - d0) / (d1 - d0)
    return 0.0


def rim_fade(outside=4, inside=24, reach=3):
    (points,) = polygons(outline(), MASTER_TOLERANCE)
    count = len(points)
    area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]))
    turn = 1 if area > 0 else -1

    def normal(i):
        (x0, y0), (x1, y1) = points[i % count], points[(i + 1) % count]
        length = math.hypot(x1 - x0, y1 - y0)
        return turn * (y1 - y0) / length, -turn * (x1 - x0) / length

    def corner(i):
        (ax, ay), (bx, by) = normal(i - 1), normal(i)
        length = math.hypot(ax + bx, ay + by)
        return (ax + bx) / length, (ay + by) / length

    grey = [(0, '#fff')] + [((depth + outside) / (outside + inside), '#%02x%02x%02x' % (
        (round(255 * part),) * 3)) for depth, part in fade_profile()] + [(1, '#000')]
    fading = [f'    <linearGradient id="fade" gradientUnits="userSpaceOnUse">{stops(grey)}'
              '</linearGradient>']
    slices = []
    for i in range(count):
        span = range(i, min(i + reach, count) + 1) if i else range(-2, reach + 1)
        (x0, y0), (x1, y1) = points[i], points[(i + 1) % count]
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        nx, ny = normal(i)
        fading.append(f'    <linearGradient id="fade{i}" href="#fade" '
                      f'x1="{number(mx + nx * outside)}" y1="{number(my + ny * outside)}" '
                      f'x2="{number(mx - nx * inside)}" y2="{number(my - ny * inside)}"/>')
        edge = [(points[k % count], corner(k)) for k in span]
        ring = ([(x + ux * outside, y + uy * outside) for (x, y), (ux, uy) in edge] +
                [(x - ux * inside, y - uy * inside) for (x, y), (ux, uy) in reversed(edge)])
        slices.append('      <path d="M' + 'L'.join(f'{number(x)} {number(y)}' for x, y in ring) +
                      f'Z" fill="url(#fade{i})"/>')
    return fading, slices


def polygons(data, tolerance=.1):
    result, points = [], []

    def halfway(u, v):
        return (u[0] + v[0]) / 2, (u[1] + v[1]) / 2

    def flatten(p0, p1, p2, p3):
        dx, dy = p3[0] - p0[0], p3[1] - p0[1]
        length = math.hypot(dx, dy) or 1e-9
        if max(abs((x - p0[0]) * dy - (y - p0[1]) * dx) for x, y in (p1, p2)) * .75 <= (
                tolerance * length):
            points.append(p3)
            return
        a, b, c = halfway(p0, p1), halfway(p1, p2), halfway(p2, p3)
        d, e = halfway(a, b), halfway(b, c)
        flatten(p0, a, d, halfway(d, e))
        flatten(halfway(d, e), e, c, p3)

    for letter, *given in segments(data):
        if letter == 'M':
            if len(points) > 1:
                result.append(points)
            points = [given[0]]
        elif letter == 'L':
            points.append(given[0])
        elif letter == 'C':
            flatten(points[-1], *given)
        elif letter == 'Q':
            (qx, qy), (x, y), (px, py) = given[0], given[1], points[-1]
            flatten(points[-1], (px + 2 * (qx - px) / 3, py + 2 * (qy - py) / 3),
                    (x + 2 * (qx - x) / 3, y + 2 * (qy - y) / 3), (x, y))
        elif len(points) > 1:
            if math.dist(points[0], points[-1]) < 1e-6:
                points.pop()
            result.append(points)
            points = [points[0]]
    if len(points) > 1:
        result.append(points)
    return result


def coverage(data, stroke=0):
    scale = 4
    result = Image.new('L', (SVG_SIZE * scale,) * 2)
    for points in polygons(data):
        shape = Image.new('L', result.size)
        points = [(x * scale, y * scale) for x, y in points]
        if stroke:
            ImageDraw.Draw(shape).line(points + points[:2], fill=255, width=round(stroke * scale),
                                       joint='curve')
            result = ImageChops.lighter(result, shape)
        else:
            ImageDraw.Draw(shape).polygon(points, fill=255)
            result = ImageChops.difference(result, shape)
    return result.reduce(scale)


def grown(mask, pixels, shrink=False):
    for _ in range(pixels):
        mask = mask.filter(ImageFilter.MinFilter(3) if shrink else ImageFilter.MaxFilter(3))
    return mask


def full(mask):
    return mask.point(lambda v: 255 if v == 255 else 0)


def masked(picture, mask, *layers):
    colours = picture.getdata()
    layers = [layer.getdata() for layer in layers]
    for i, inside in enumerate(mask.getdata()):
        if inside:
            yield colours[i][:3], i // SVG_SIZE + .5, [layer[i] / 255 for layer in layers]


def sample(picture, x, y):
    x, y = x - .5, y - .5
    left, top = math.floor(x), math.floor(y)
    total, weight = [0.0] * 3, 0.0
    for i, j, share in ((left, top, (1 - (x - left)) * (1 - (y - top))),
                        (left + 1, top, (x - left) * (1 - (y - top))),
                        (left, top + 1, (1 - (x - left)) * (y - top)),
                        (left + 1, top + 1, (x - left) * (y - top))):
        if 0 <= i < SVG_SIZE and 0 <= j < SVG_SIZE:
            *colour, alpha = picture.getpixel((i, j))
            share *= alpha
            total = [t + share * c for t, c in zip(total, colour)]
            weight += share
    return [t / weight for t in total]


def hex_colour(rgb):
    return '#%02x%02x%02x' % tuple(round(min(max(v, 0), 255)) for v in rgb)


def mean(colours):
    colours = list(colours)
    return [sum(channel) / len(colours) for channel in zip(*colours)]


def measure(document, drawing=None):
    picture = image(document, SVG_SIZE)
    glyph, colour, _ = layer_path(document, drawing)
    bottom = [int(colour[i:i + 2], 16) for i in (1, 3, 5)]
    layer = coverage(glyph)
    region = full(coverage(outline(24)))
    left, upper, right, lower = layer.getbbox()
    ImageDraw.Draw(region).rectangle((left - 96, upper - 96, right + 96, lower + 96), fill=0)
    sums, weight = [0.0] * 3, 0.0
    for y in range(SVG_SIZE):
        box = (0, y, SVG_SIZE, y + 1)
        if region.crop(box).getbbox():
            stat = ImageStat.Stat(picture.crop(box), region.crop(box))
            share = 1 - (y + .5) / SVG_SIZE
            sums = [s + stat.count[0] * share * (m - b * (1 - share))
                    for s, m, b in zip(sums, stat.mean, bottom)]
            weight += stat.count[0] * share * share
    top = [s / weight for s in sums]

    def background(y):
        return [t + (b - t) * y / SVG_SIZE for t, b in zip(top, bottom)]

    (edge,) = polygons(outline())
    centre = SVG_SIZE / 2
    rim = []
    for offset, _ in SVG_RIM:
        y = offset * SVG_SIZE
        crossings = [x0 + (x1 - x0) * (y - y0) / (y1 - y0) for (x0, y0), (x1, y1)
                     in zip(edge, edge[1:] + edge[:1]) if (y0 - y) * (y1 - y) <= 0 and y0 != y1]
        x = max(crossings) if 0 < y < SVG_SIZE else centre
        total, weight = [0.0] * 3, 0.0
        for side in (-1, 1):
            for depth in (1.5, 2.5, 3.5, 4.5):
                part, scale = fade(depth), (centre - depth) / centre
                px, py = centre + side * (x - centre) * scale, centre + (y - centre) * scale
                total = [t + part * (p - (1 - part) * b)
                         for t, p, b in zip(total, sample(picture, px, py), background(py))]
                weight += part * part
        rim.append((offset, hex_colour(t / weight for t in total)))
    inner = grown(full(layer), 6, shrink=True)
    top_row, bottom_row = inner.getbbox()[1] + 4, inner.getbbox()[3] - 5
    upper, lower = layer_extent(glyph)
    shading = []
    for offset, _ in SVG_LAYER_SHADING:
        y = min(max(round(upper + offset * (lower - upper)), top_row), bottom_row)
        box = (0, y - 4, SVG_SIZE, y + 5)
        shading.append((offset, hex_colour(ImageStat.Stat(picture.crop(box),
                                                          inner.crop(box)).mean[:3])))
    faint, edge, blurred = shadow_colours(picture, glyph, layer, background)
    return {'background': hex_colour(top), 'rim': rim, 'layer': shading,
            'shadow': [faint] * (len(SVG_SHADOW) - 1) + [edge], 'blurred shadow': blurred}


def shadow_colours(picture, glyph, layer, background):
    somewhere = layer.point(lambda v: 255 if v else 0)
    near = grown(somewhere, 3)
    above_below = [ImageChops.offset(somewhere, 0, k) for k in (-4, -3, -2, -1, 1, 2, 3, 4)]
    beside = ImageChops.subtract(near, somewhere)
    for shifted in above_below:
        beside = ImageChops.subtract(beside, shifted)
    below = Image.new('L', layer.size)
    for k in range(4, 10):
        below = ImageChops.lighter(below, ImageChops.offset(somewhere, 0, k))
    below = ImageChops.subtract(below, near)
    faint_part = 1 - math.prod(1 - opacity for _, _, opacity, _ in SVG_SHADOW[:-1])
    edge_part = SVG_SHADOW[-1][2]
    faint = mean([(p - (1 - faint_part) * b) / faint_part for p, b in zip(colour, background(y))]
                 for colour, y, _ in masked(picture, below))
    edge = mean([(p - (1 - edge_part) * ((1 - faint_part) * b + faint_part * s)) / edge_part
                 for p, b, s in zip(colour, background(y), faint)]
                for colour, y, _ in masked(picture, beside))
    drop, blur, opacity = MASTER_SHADOW
    width, edge_opacity, edge_blur = MASTER_EDGE
    shadow = ImageChops.offset(layer, 0, round(drop)).filter(ImageFilter.GaussianBlur(blur))
    stroke = coverage(glyph, stroke=width).filter(ImageFilter.GaussianBlur(edge_blur))
    clear = ImageChops.subtract(full(coverage(outline(20))), grown(somewhere, 7))
    clear = ImageChops.multiply(clear, shadow.point(lambda v: 255 if v > 2 else 0))
    total, weight = [0.0] * 3, 0.0
    for colour, y, (part,) in masked(picture, clear, shadow):
        part *= opacity
        total = [t + part * (p - (1 - part) * b) for t, p, b in zip(total, colour, background(y))]
        weight += part * part
    soft = [t / weight for t in total]
    total, weight = [0.0] * 3, 0.0
    for colour, y, (part, line) in masked(picture, beside, shadow, stroke):
        part, line = part * opacity, line * edge_opacity
        under = [(1 - part) * b + part * s for b, s in zip(background(y), soft)]
        total = [t + line * (p - (1 - line) * u) for t, p, u in zip(total, colour, under)]
        weight += line * line
    blurred_edge = [t / weight for t in total]
    return hex_colour(faint), hex_colour(edge), (hex_colour(soft), hex_colour(blurred_edge))


def dib(icon):
    width, height = icon.size
    header = struct.pack('<IiiHHIIiiII', 40, width, height * 2, 1, 32, 0, 0, 0, 0, 0, 0)
    pixels = bytearray()
    for y in reversed(range(height)):
        for x in range(width):
            r, g, b, a = icon.getpixel((x, y))
            pixels += bytes((b, g, r, a))
    mask_row = ((width + 31) // 32) * 4
    return header + bytes(pixels) + bytes(mask_row * height)


def write_ico(document, target, sizes=(16, 20, 24, 32, 40, 48, 64, 96, 256)):
    entries = []
    for size in sizes:
        icon = image(document, size)
        if size >= 256:
            data = io.BytesIO()
            icon.save(data, 'PNG', optimize=True)
            entries.append((size, data.getvalue()))
        else:
            entries.append((size, dib(icon)))
    directory = struct.pack('<HHH', 0, 1, len(entries))
    offset = 6 + 16 * len(entries)
    body = b''
    for size, data in entries:
        directory += struct.pack('<BBBBHHII', size % 256, size % 256, 0, 0, 1, 32, len(data),
                                 offset + len(body))
        body += data
    target.write_bytes(directory + body)


def write_linux(document, folder, name='org.dbmiller.dewarper',
                sizes=(16, 22, 24, 32, 48, 64, 128, 256, 512)):
    for size in sizes:
        path = folder / f'{size}x{size}' / 'apps' / f'{name}.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        image(document, size).save(path, optimize=True)


def write_pdf_eps(master):
    pdf, eps = master.with_suffix('.pdf'), master.with_suffix('.eps')
    if not shutil.which('rsvg-convert'):
        print('rsvg-convert (librsvg) is not available; no PDF or EPS of the SVG')
        return
    if not shutil.which('gs'):
        print('Ghostscript is not available; the PDF and EPS pictures are coarser')
        for kind, target in (('pdf', pdf), ('eps', eps)):
            subprocess.run(['rsvg-convert', '--format', kind, '--output', str(target), str(master)],
                           check=True)
        return
    points = str(SVG_SIZE * 72 // 96)
    ghostscript = ['gs', '-q', '-dNOPAUSE', '-dBATCH', '-dSAFER']
    with tempfile.TemporaryDirectory() as scratch:
        larger = Path(scratch) / 'larger.pdf'
        subprocess.run(['rsvg-convert', '--format', 'pdf', '--zoom', '4', '--output', str(larger),
                        str(master)], check=True)
        subprocess.run([*ghostscript, '-sDEVICE=pdfwrite', '-dFIXEDMEDIA', '-dPDFFitPage',
                        f'-dDEVICEWIDTHPOINTS={points}', f'-dDEVICEHEIGHTPOINTS={points}',
                        '-dAutoRotatePages=/None', '-dDownsampleColorImages=false',
                        '-dDownsampleGrayImages=false', '-dDownsampleMonoImages=false',
                        '-dAutoFilterColorImages=false', '-dAutoFilterGrayImages=false',
                        '-dColorImageFilter=/FlateEncode', '-dGrayImageFilter=/FlateEncode',
                        f'-sOutputFile={pdf}', str(larger)], check=True)
    subprocess.run([*ghostscript, '-sDEVICE=eps2write', '-r300', f'-sOutputFile={eps}', str(pdf)],
                   check=True)


SET_SIZES = (16, 20, 22, 24, 29, 32, 38, 40, 48, 60, 64, 68, 76, 83, 96, 128, 256, 512, 1024)
SET_EXPORTS = {'iOS': (16, 20, 29, 32, 38, 40, 60, 64, 68, 76, 83.5, 128, 256, 512, 1024),
               'watchOS': (22, 24, 27.5, 29, 30, 32, 33, 40, 43.5, 44, 46, 50, 51, 54, 86, 98,
                           108, 117, 129, 1088)}
SET_APPEARANCES = ('Dark', 'TintedLight', 'TintedDark', 'ClearLight', 'ClearDark')
SET_APPEARANCE_SIZES = (16, 32, 64, 128, 256, 512, 1024)


def write_set(document, folder, name=None, drawing=None):
    mac, base, linux = (name,) * 3 if name else ('Dewarper', 'dewarper', 'org.dbmiller.dewarper')
    if not ictool.exists():
        sys.exit('Icon Composer is needed to write a set of the icon')
    parts = {part: folder / part for part in ('macos', 'windows', 'svg', 'png', 'exports',
                                               'renditions')}
    for path in parts.values():
        path.mkdir(parents=True, exist_ok=True)
    write_mac(document, parts['macos'], mac)
    iconset = parts['macos'] / f'{mac}.iconset'
    shutil.rmtree(iconset, ignore_errors=True)
    subprocess.run(['iconutil', '-c', 'iconset', '-o', str(iconset),
                    str(parts['macos'] / f'{mac}.icns')], check=True)
    write_ico(document, parts['windows'] / f'{base}.ico')
    write_linux(document, folder / 'linux' / 'hicolor', linux)
    master = parts['svg'] / f'{base}.svg'
    write_master_svg(document, master, measure(document, drawing), drawing)
    scalable = folder / 'linux' / 'hicolor' / 'scalable' / 'apps'
    scalable.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(master, scalable / f'{linux}.svg')
    write_pdf_eps(master)
    for size in SET_SIZES:
        image(document, size).save(parts['png'] / f'{base}-{size}.png', optimize=True)
    stem = document.stem
    for platform, sizes in SET_EXPORTS.items():
        for size in sizes:
            export(document, parts['exports'] / f'{stem}-{platform}-Default-{size}@1x.png', size,
                   platform)
    for appearance in SET_APPEARANCES:
        for size in SET_APPEARANCE_SIZES:
            export(document, parts['renditions'] / f'{stem}-iOS-{appearance}-{size}@1x.png', size,
                   rendition=appearance)
    earlier = parts['renditions'] / 'design-26'
    earlier.mkdir(exist_ok=True)
    for appearance in ('Default', *SET_APPEARANCES):
        export(document, earlier / f'{stem}-iOS-{appearance}-1024@1x.png', 1024,
               rendition=appearance, generation=26)


def main():
    parser = argparse.ArgumentParser(description='Makes the application icon\'s files for each '
                                     'platform, or with --output every form of an icon.')
    parser.add_argument('--output', type=Path, help='write every form of the icon into this '
                        'folder instead of the application\'s icons')
    parser.add_argument('--document', type=Path, default=application,
                        help='its Icon Composer document (with --output)')
    parser.add_argument('--base-image', type=Path, help='its layer\'s SVG drawing (with --output; '
                        'by default, the document\'s own copy)')
    parser.add_argument('--name', help='its files\' name (with --output; by default, the '
                        'application\'s names)')
    parser.add_argument('--measure', action='store_true', help='measure dewarper.svg\'s colors '
                        'from the rendering even for the blue icon')
    options = parser.parse_args()
    if options.output:
        write_set(options.document, options.output, options.name, options.base_image)
        print('icons written to', options.output)
        return
    if options.document != application or options.base_image or options.name:
        parser.error('--document, --base-image and --name are for --output')
    if not drawn:
        sys.exit(f'no drawn icons in {source}')
    if not ictool.exists():
        print('Icon Composer is not installed; the Windows and Linux icons come from the drawings')
    write_mac(application, packaging / 'macos')
    write_svg(application, packaging / 'icons' / 'dewarper.svg',
              svg_colours(application, options.measure))
    write_ico(application, packaging / 'windows' / 'dewarper.ico')
    write_linux(application, packaging / 'linux' / 'icons')
    print('icons written')


if __name__ == '__main__':
    main()
