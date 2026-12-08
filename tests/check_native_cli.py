#!/usr/bin/env python3
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from native_tools import diagnostic_file, native_binary, work_dir

BINARY = native_binary()
OUT = work_dir('native-cli-options')
OUT.mkdir(parents=True, exist_ok=True)


def run(source, name, *flags, success=True):
    output = OUT/(name+'.tif')
    report = OUT/name
    result = subprocess.run([str(BINARY), str(source), str(output), '--diagnostics', str(report), *flags],
                            capture_output=True, text=True)
    (OUT/(name+'.log')).write_text(result.stdout+result.stderr)
    assert (result.returncode == 0) == success, result.stdout+result.stderr
    if success:
        return output, json.loads((diagnostic_file(report)).read_text())


def min_is_white_tiff(path, image):
    bits = np.packbits(~np.asarray(image, bool), axis=1)
    entries = [(256, 3, image.width), (257, 3, image.height), (258, 3, 1), (259, 3, 1),
               (262, 3, 0), (273, 4, 8), (277, 3, 1), (278, 3, image.height),
               (279, 4, bits.size)]
    data = struct.pack('<2sHI', b'II', 42, 8 + bits.size) + bits.tobytes()
    data += struct.pack('<H', len(entries))
    for tag, kind, value in entries:
        data += struct.pack('<HHII', tag, kind, 1, value)
    path.write_bytes(data + struct.pack('<I', 0))


for name, values in [('uint16', np.array([0, 32768, 65535], np.uint16)),
                     ('float', np.array([0, .5, 1], np.float32))]:
    path = OUT/(name+'.data')
    Image.fromarray(np.tile(values, (4, 1))).save(path, format='TIFF', dpi=(300, 300))
    output, report = run(path, name, '--non-music')
    with Image.open(output) as im:
        v = np.asarray(im)
        assert im.format == 'TIFF' and im.tag_v2[259] == 5
        assert (v[:, 0] == 0).all() and (v[:, 2] == 255).all() and ((v[:, 1] >= 127) & (v[:, 1] <= 128)).all()
        assert abs(im.info['dpi'][0]-300) < .1
pixels = np.full((400, 300, 3), 238, np.uint8)
source = OUT/'blank.png'
Image.fromarray(pixels).save(source)
output, report = run(source, 'blank')
assert np.array_equal(np.asarray(Image.open(output)), pixels)
bilevel_sheet = Image.new('1', (240, 180), 1)
ImageDraw.Draw(bilevel_sheet).rectangle([30, 40, 90, 60], fill=0)
ImageDraw.Draw(bilevel_sheet).rectangle([150, 120, 160, 150], fill=0)
bilevel_pixels = np.repeat(np.asarray(bilevel_sheet, np.uint8)[..., None] * 255, 3, axis=2)
for compression in (None, 'raw', 'group4', 'packbits', 'tiff_lzw'):
    name = 'bilevel-' + (compression or 'min-is-white')
    bilevel_source = OUT/(name+'-source.tif')
    if compression:
        bilevel_sheet.save(bilevel_source, compression=compression)
    else:
        min_is_white_tiff(bilevel_source, bilevel_sheet)
    bilevel_output, bilevel_report = run(bilevel_source, name, '--non-music')
    decoded = np.asarray(Image.open(bilevel_output).convert('RGB'))
    assert bilevel_report['model']['mode'] == 'passthrough', (name, bilevel_report['model'])
    assert np.array_equal(decoded, bilevel_pixels), (name, np.unique(decoded))
with tempfile.TemporaryDirectory(prefix='output-error-', dir=OUT) as missing_parent:
    missing_output = Path(missing_parent)/'absent'/'output.tif'
    failed = subprocess.run([str(BINARY), str(source), str(missing_output), '--non-music'],
                            capture_output=True, text=True)
    assert failed.returncode == 1, (failed.returncode, failed.stdout, failed.stderr)
    assert not missing_output.exists()
for name in ('default-name.tif', 'default.multi.JPG', 'extensionless', '.hidden'):
    implicit = OUT/name
    Image.fromarray(pixels).save(implicit, format='TIFF')
    result = subprocess.run([str(BINARY), '--non-music', str(implicit)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout+result.stderr
    expected = implicit.with_name(implicit.stem+'.dewarped.tif')
    with Image.open(expected) as im:
        assert im.format == 'TIFF' and im.tag_v2[259] == 5
        assert np.array_equal(np.asarray(im), pixels)
for requested, written in (('explicit.png', 'explicit.tif'), ('explicit.TIFF', 'explicit.TIFF')):
    result = subprocess.run([str(BINARY), '--non-music', str(OUT/'default-name.tif'), str(OUT/requested)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout+result.stderr
    expected = OUT/written
    with Image.open(expected) as im:
        assert im.format == 'TIFF' and im.tag_v2[259] == 5
        assert np.array_equal(np.asarray(im), pixels)
folder = OUT/'into-folder'
folder.mkdir(exist_ok=True)
for requested, flags, written in ((str(folder), (), 'default-name.dewarped.tif'),
                                  (str(folder)+os.sep, (), 'default-name.dewarped.tif'),
                                  (str(folder/'.tif'), (), 'default-name.dewarped.tif'),
                                  (str(folder)+os.sep, ('--separate-layers',),
                                   'default-name.layers.tif')):
    expected = folder/written
    expected.unlink(missing_ok=True)
    result = subprocess.run([str(BINARY), '--non-music', *flags, str(OUT/'default-name.tif'),
                             requested], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout+result.stderr
    assert expected.is_file(), (requested, flags, sorted(path.name for path in folder.iterdir()))
    assert not (folder/'.tif').exists() and not Path(str(folder)+'.tif').exists()
run(source, 'blank-force-music', '--music', success=False)
rgba = np.zeros((8, 12, 4), np.uint8)
rgba[:] = [200, 0, 0, 128]
alpha = OUT/'alpha.png'
Image.fromarray(rgba).save(alpha)
output, _ = run(alpha, 'alpha', '--non-music')
assert np.max(abs(np.asarray(Image.open(output)).astype(int)-[227, 127, 127])) <= 1
camera = OUT/'camera-photo.dat'
camera_pixels = np.zeros((24, 40, 3), np.uint8)
camera_pixels[:] = np.arange(40, dtype=np.uint8)[None, :, None]*5
camera_image = Image.fromarray(camera_pixels)
exif = Image.Exif()
exif[274] = 6
camera_image.save(camera, format='JPEG', quality=95, exif=exif)
output, _ = run(camera, 'camera', '--non-music')
expected = ImageOps.exif_transpose(Image.open(camera)).convert('RGB')
assert np.array_equal(np.asarray(Image.open(output)), np.asarray(expected))
no_paper = OUT/'no-paper-area.tif'
Image.new('RGB', (100, 80), (0, 0, 0)).save(no_paper)
for crop in ('tight', 'loose'):
    name = 'crop-fallback-'+crop
    output, report = run(no_paper, name, '--non-music', '--auto-crop-'+crop)
    with Image.open(output) as im:
        assert im.size == (100, 80) and im.tag_v2[259] == 5 and np.asarray(im).max() == 0
    assert report['canvas']['crop'] is None
    assert report['canvas']['warnings'] == ['No page area could be identified for auto-crop.']
    assert (OUT/(name+'.log')).read_text().count('No page area could be identified for auto-crop.') == 1
for flag in ('--height', '--scale'):
    for value in ('0', '-1', 'nan', 'inf'):
        run(source, flag[2:]+value, flag, value, success=False)
for index, (flag, value) in enumerate([('--scale', 'abc'), ('--width', '1e400'),
                                       ('--height', '2x'), ('--analysis-size', '')]):
    name = f'not-a-number-{index}'
    run(source, name, flag, value, success=False)
    assert f'error: invalid numeric value: {value}\n' in (OUT/(name+'.log')).read_text()
for flags in [('--1', '--2'), ('--music', '--non-music'), ('--crinkled', '--non-crinkled')]:
    run(source, 'conflict'+flags[0], *flags, success=False)
for value in ('1.5', 'nan', 'inf', '2147483648', '-2147483649', '17px'):
    run(source, 'invalid-content-margin-'+value, '--auto-crop-content', '--extra-crop-margin', value, success=False)
for flags in [('--auto-crop-content', '--auto-crop-tight'),
              ('--auto-crop-loose', '--auto-crop-content'),
              ('--auto-crop-content-plus', '17', '--auto-crop-content'),
              ('--auto-crop-content-plus',)]:
    run(source, 'invalid-content-options', *flags, success=False)
for flags in [('--auto-crop-content-layer', '--auto-crop-content'),
              ('--auto-crop-content', '--auto-crop-content-layer'),
              ('--auto-crop-tight', '--auto-crop-content-layer')]:
    run(source, 'exclusive-content-layer', *flags, success=False)
    assert 'auto-crop options are mutually exclusive' in (OUT/'exclusive-content-layer.log').read_text()
for index, flags in enumerate(
        [('--auto-crop-content',), ('--auto-crop-content', '--extra-crop-margin', '17'),
         ('--auto-crop-content', '--extra-crop-margin', '1000000', '--width', '900', '--scale', '2', '--height', '.5'),
         ('--auto-crop-content-layer', '--extra-crop-margin', '17')]):
    output, report = run(source, 'blank-content-'+str(index), '--non-music', *flags)
    with Image.open(output) as im:
        assert im.size == (1, 1) and im.getpixel((0, 0)) == (255, 255, 255)
    assert report['canvas']['crop']['blank']
    assert report['canvas']['crop']['mode'] == 'content'
plain, _ = run(source, 'handwriting', '--non-music', '--content-handwriting', '--auto-crop-content')
flagged, _ = run(source, 'handwriting-flag', '--non-music', '--layer-crops',
                 '--content-handwriting', '--auto-crop-content')
with Image.open(plain) as a, Image.open(flagged) as b:
    assert a.size == b.size and a.tobytes() == b.tobytes(), '--layer-crops changed a crop'
for index, flags in enumerate([('--layer-crops', '--content-handwriting', '--auto-crop-tight'),
                               ('--content-handwriting',)]):
    run(source, f'handwriting-refused-{index}', '--non-music', *flags, success=False)
    assert ('--content-handwriting needs --auto-crop-content'
            in (OUT/f'handwriting-refused-{index}.log').read_text())
cut_page = Image.new('RGB', (760, 1000), (50, 45, 40))
draw = ImageDraw.Draw(cut_page)
draw.polygon([(80, 60), (500, 60), (680, 240), (680, 940), (80, 940)], fill=(235, 220, 200))
font = ImageFont.load_default(size=26)
draw.text((130, 85), 'CONTENT BOX TITLE', fill=(25, 25, 25), font=font)
for row in range(12):
    draw.text((130, 280+row*50), f'CONTENT BOX ROW {row}', fill=(25, 25, 25), font=font)
    draw.text((580, 280+row*50), 'END', fill=(25, 25, 25), font=font)
cut_corner = OUT/'cut-corner.png'
cut_page.save(cut_corner)
crops = {}
for crop in ('content', 'content-layer'):
    for background in ('photographed', 'white', 'transparent'):
        output, report = run(cut_corner, f'{crop}-{background}', '--non-music', '--1',
                             '--non-crinkled', '--no-gpu', '--auto-crop-'+crop,
                             '--crop-background', background)
        assert report['canvas']['crop']['mode'] == 'content'
        with Image.open(output) as im:
            crops[crop, background] = im.mode, np.asarray(im)
box = crops['content', 'photographed'][1]
for case, (mode, pixels) in crops.items():
    assert mode == 'RGB' and np.array_equal(pixels, box), case
cut_flags = ('--non-music', '--1', '--non-crinkled', '--no-gpu')
for crop, emptying in (('tight', '-100000'), ('loose', '-2147483648'),
                       ('content', '-2147483648')):
    plain, _ = run(cut_corner, f'margin-{crop}-0', *cut_flags, '--auto-crop-'+crop)
    narrowed, narrowed_report = run(cut_corner, f'margin-{crop}-9', *cut_flags,
                                    '--auto-crop-'+crop, '--extra-crop-margin', '-9')
    with Image.open(plain) as a, Image.open(narrowed) as b:
        assert b.size == (a.width-18, a.height-18), (crop, a.size, b.size)
        whole, narrow = np.asarray(a).astype(int), np.asarray(b).astype(int)
    assert np.abs(narrow-whole[9:-9, 9:-9]).max() <= 1, crop
    assert narrowed_report['canvas']['crop']['extra_margin_pixels'] == -9
    name = f'margin-{crop}-emptied'
    output, report = run(cut_corner, name, *cut_flags, '--auto-crop-'+crop,
                         '--extra-crop-margin', emptying, '--crop-background', 'transparent')
    with Image.open(output) as im:
        assert im.mode == 'RGB' and im.size == (1, 1) and im.getpixel((0, 0)) == (255, 255, 255)
    emptied = report['canvas']['crop']
    assert emptied['blank'] and emptied['emptied_by_margin'] and emptied['mode'] == crop, emptied
    assert 'warnings' not in report['canvas'] and 'crop_failure_code' not in report['canvas']
    log = (OUT/(name+'.log')).read_text()
    assert 'WARNING' not in log and 'error' not in log.lower(), log
tiny = OUT/'one-pixel-white.tif'
Image.new('1', (1, 1), 1).save(tiny)
for crop in ('tight', 'loose', 'content'):
    for width in (None, 1800):
        flags = ['--auto-crop-'+crop]
        if width:
            flags += ['--width', str(width)]
        output, report = run(tiny, f'tiny-{crop}-{width}', *flags)
        assert output.read_bytes() == tiny.read_bytes()
        assert report['original_file_preserved']
for color in (0, 1):
    Image.new('1', (1, 1), color).save(tiny, compression='raw', dpi=(72, 144))
    output, report = run(tiny, 'tiny-forced-'+str(color), '--2', '--music', '--diagnostic',
                         '--auto-crop-content', '--extra-crop-margin', '99', '--scale', '2', '--height', '3')
    assert output.read_bytes() == tiny.read_bytes()
    assert report['original_file_preserved']
wide = OUT/'wide.png'
Image.new('RGB', (2000, 2), (240, 240, 240)).save(wide)
output, _ = run(wide, 'wide-stream', '--scale', '20', '--non-music')
with Image.open(output) as im:
    assert im.size == (40000, 40) and im.tag_v2[259] == 5
    assert im.getpixel((39999, 39)) == (240, 240, 240)
fixture = work_dir('synthetic')/'convex_indented/input.tif'
output, report = run(fixture, 'music-default', '--1', '--non-crinkled')
c = report['canvas']
assert c['pixels_per_unit'] >= c['conservative_pixels_per_unit']
assert c['scale_source'] == 'conservative music sampling'
for flag, ratio in [('--height', 1.5), ('--scale', 1.5)]:
    output, changed = run(fixture, 'music-'+flag[2:], '--1', '--non-crinkled', flag, str(ratio))
    canvas = changed['canvas']
    expected_size = ([c['size'][0], round(c['size'][1]*ratio)] if flag == '--height'
                     else [int(np.ceil(value*ratio)) for value in c['size']])
    with Image.open(output) as im:
        assert list(im.size) == expected_size
    assert canvas['source_bounds_flat'] == c['source_bounds_flat']
    assert canvas['origin'] == c['origin']
    assert canvas['pixels_per_unit'] == c['pixels_per_unit']*(ratio if flag == '--scale' else 1)
    assert canvas['vertical_pixels_per_unit'] == c['vertical_pixels_per_unit']*ratio
output, report = run(fixture, 'diagnostic', '--1', '--non-crinkled', '--diagnostic',
                     '--width', '800', '--scale', '.5', '--height', '1.5')
with Image.open(output) as im:
    assert im.width == 400 and im.height == 784 and im.tag_v2[259] == 5
    a = np.asarray(im).astype(int)
    assert np.count_nonzero(a.max(2)-a.min(2) > 70) > 100
assert report['model']['output_kind'] == 'annotated_source' and report['diagnostic_image']['size'] == [400, 784]
assert report['model']['crinkle_mode'] == 'disabled'
layered = OUT/'layered.tif'
layered.write_bytes(fixture.read_bytes())
result = subprocess.run([str(BINARY), '--separate-layers', '--handwriting-caution', '.7', str(layered)],
                        capture_output=True, text=True)
assert result.returncode == 0, result.stdout+result.stderr
layer_map = OUT/'layered.layers.tif'
assert 'TIFF LZW layer map' in result.stdout and layer_map.exists(), result.stdout+result.stderr
with Image.open(layer_map) as im, Image.open(fixture) as source_image:
    assert im.format == 'TIFF' and im.tag_v2[259] == 5
    assert im.size == source_image.size, (im.size, source_image.size)
    colours = np.unique(np.asarray(im.convert('RGB')).reshape(-1, 3), axis=0)
    assert 2 <= len(colours) <= 8, colours
for flags, message in [(['--handwriting-caution', '.5'], '--handwriting-caution needs --separate-layers'),
                       (['--separate-layers', '--handwriting-caution', '1.5'],
                        '--handwriting-caution must be between 0 and 1'),
                       (['--flat-paper-color'], '--flat-paper-color needs --crop-background paper'),
                       (['--crop-background', 'white', '--flat-paper-color'],
                        '--flat-paper-color needs --crop-background paper')]:
    result = subprocess.run([str(BINARY), *flags, str(layered), str(OUT/'refused.tif')],
                            capture_output=True, text=True)
    assert result.returncode != 0 and message in result.stderr, result.stdout+result.stderr
rng = np.random.default_rng(3)
photo = np.full((900, 700, 3), 55.0) + rng.normal(0, 3, (900, 700, 3))
ys, xs = np.mgrid[70:830, 80:620]
fade = (.55*(xs-80)/540 + .45*(ys-70)/760)[..., None]
photo[70:830, 80:620] = [226, 214, 200] - fade*[16, 26, 38] + rng.normal(0, 3.5, (760, 540, 1))
for row in range(9):
    photo[260+row*50:272+row*50, 200:500] = 25
paper_page = OUT/'paper-page.png'
Image.fromarray(np.clip(photo, 0, 255).astype(np.uint8)).save(paper_page)
paper_flags = ('--non-music', '--1', '--auto-crop-loose', '--extra-crop-margin', '20',
               '--crop-background', 'paper')
synthesized, synthesized_report = run(paper_page, 'paper-synthesized', *paper_flags)
flat, flat_report = run(paper_page, 'paper-flat', *paper_flags, '--flat-paper-color')
assert synthesized_report['model']['crop_background']['synthesis']['synthesized'], synthesized_report['model']['crop_background']
assert 'synthesis' not in flat_report['model']['crop_background']
colour = flat_report['model']['crop_background']['colour']
with Image.open(flat) as im, Image.open(synthesized) as other:
    flat_pixels, synthesized_pixels = np.asarray(im).astype(int), np.asarray(other).astype(int)
corner = (slice(0, 10), slice(0, 10))
assert (flat_pixels[corner] == colour).all(), flat_pixels[corner][0, 0]
assert synthesized_pixels[corner].std() > .5 and (synthesized_pixels[corner] != colour).any()
print('PASS: native decoding, TIFF LZW/DPI, passthrough, EXIF, alpha, flags, content box and content layer crops, negative crop margins, --scale, --height, --diagnostic, conservative sampling, 40000-pixel-wide streamed output, --separate-layers, synthesized paper')
