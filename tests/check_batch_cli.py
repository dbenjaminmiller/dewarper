#!/usr/bin/env python3
import json
import os
import shutil
import struct
import subprocess

import numpy as np
from PIL import Image

from native_tools import ROOT, native_binary, native_tool, work_dir

AUTODEWARP = native_binary()
BATCH = native_tool('autodewarp-batch')
release = (ROOT/'VERSION').read_text().strip()
for program in (AUTODEWARP, BATCH):
    shown = subprocess.run([str(program), '--version'], capture_output=True, text=True, check=True)
    assert shown.stdout.strip() == f'{program.stem} {release}', shown.stdout
OUT = work_dir('batch-cli')
shutil.rmtree(OUT, ignore_errors=True)
(OUT/'in').mkdir(parents=True)
fixture = work_dir('synthetic')/'convex_indented/input.tif'
assert fixture.exists(), 'Generate fixtures with tests/make_physical_fixtures.py first'
page = OUT/'in'/'page.tif'
shutil.copy(fixture, page)
notes = OUT/'in'/'notes.txt'
notes.write_text('not an image\n')
empty = OUT/'in'/'empty.tif'
empty.write_bytes(b'')


def batch(*arguments):
    result = subprocess.run([str(BATCH), *map(str, arguments)], capture_output=True, text=True)
    (OUT/'batch.log').write_text(result.stdout + result.stderr)
    return result


def pixels(path):
    return np.asarray(Image.open(path))


def tiff_declaring(width, height):
    entries = [(256, 4, width), (257, 4, height), (258, 3, 8), (259, 3, 1), (262, 3, 1),
               (273, 4, 8), (277, 3, 1), (278, 4, height), (279, 4, 2)]
    directory = struct.pack('<H', len(entries))
    for tag, kind, value in entries:
        directory += struct.pack('<HHI' + ('HH' if kind == 3 else 'I'), tag, kind, 1,
                                 *((value, 0) if kind == 3 else (value,)))
    return b'II' + struct.pack('<HI', 42, 10) + bytes(2) + directory + struct.pack('<I', 0)


reference = OUT/'reference.tif'
run = subprocess.run([str(AUTODEWARP), '--non-crinkled', str(page), str(reference)],
                     capture_output=True, text=True)
assert run.returncode == 0, run.stdout + run.stderr

result = batch('--non-crinkled', '--output-dir', OUT/'out', page, notes, empty)
assert result.returncode == 0, result.stdout + result.stderr
for skipped in (notes, empty):
    assert f'WARNING: {skipped} did not load as an image file. Skipping.' in result.stderr, \
        result.stderr
assert 'incomplete or skipped' not in result.stderr, result.stderr
exported = OUT/'out'/'page.dewarped.tif'
assert exported.exists(), result.stdout + result.stderr
assert np.array_equal(pixels(exported), pixels(reference)), 'batch output differs from autodewarp'

result = batch('--non-crinkled', '--output-dir', OUT/'twice', page, f'{page.parent}/./{page.name}',
               page.parent/'..'/'in'/page.name)
assert result.returncode == 0, result.stdout + result.stderr
assert result.stderr.count('Correcting ') == 1, result.stderr
assert [path.name for path in (OUT/'twice').iterdir()] == ['page.dewarped.tif'], result.stdout

assert batch('--non-crinkled', page).returncode == 0
beside = OUT/'in'/'page.dewarped.tif'
assert beside.exists() and np.array_equal(pixels(beside), pixels(reference))
assert batch('--non-crinkled', page).returncode == 0
assert (OUT/'in'/'page.dewarped-2.tif').exists(), 'a second run overwrote the first export'
assert batch('--non-crinkled', '--overwrite', page).returncode == 0
assert not (OUT/'in'/'page.dewarped-3.tif').exists(), '--overwrite created a new name'

crop_reference = OUT/'crop-reference.tif'
run = subprocess.run([str(AUTODEWARP), '--non-crinkled', '--auto-crop-loose', str(page),
                      str(crop_reference)], capture_output=True, text=True)
assert run.returncode == 0, run.stdout + run.stderr
assert Image.open(crop_reference).mode == 'RGB', 'a crop is not as photographed by default'
result = batch('--non-crinkled', '--auto-crop-loose', '--output-dir', OUT/'crop', page)
assert result.returncode == 0, result.stdout + result.stderr
assert np.array_equal(pixels(OUT/'crop'/'page.dewarped.tif'), pixels(crop_reference))
result = batch('--non-crinkled', '--auto-crop-loose', '--crop-background', 'WHITE',
               '--output-dir', OUT/'boxed', page)
assert result.returncode == 0, result.stdout + result.stderr
assert np.array_equal(pixels(OUT/'boxed'/'page.dewarped.tif'), pixels(crop_reference)), \
    'a crop background changed the inside of a loose crop'
result = batch('--non-crinkled', '--auto-crop-loose', '--crop-background', 'WHITE',
               '--extra-crop-margin', '8', '--output-dir', OUT/'white', page)
assert result.returncode == 0, result.stdout + result.stderr
white = pixels(OUT/'white'/'page.dewarped.tif')
assert white.ndim == 3 and white.shape[2] == 3, 'a white crop background has an alpha channel'
assert (white[0, 0] == 255).all(), 'a white crop background is not white'
assert batch('--crop-background', 'blue', page).returncode != 0
loose = pixels(crop_reference)
for margin in ('-9', '-100000'):
    narrow_reference = OUT/f'narrow-reference{margin}.tif'
    run = subprocess.run([str(AUTODEWARP), '--non-crinkled', '--auto-crop-loose',
                          '--extra-crop-margin', margin, str(page), str(narrow_reference)],
                         capture_output=True, text=True)
    assert run.returncode == 0 and 'WARNING' not in run.stdout + run.stderr, \
        run.stdout + run.stderr
    folder = OUT/f'narrow{margin}'
    result = batch('--non-crinkled', '--auto-crop-loose', '--extra-crop-margin', margin,
                   '--output-dir', folder, page)
    assert result.returncode == 0 and 'WARNING' not in result.stdout + result.stderr, \
        result.stdout + result.stderr
    narrowed = pixels(folder/'page.dewarped.tif')
    assert np.array_equal(narrowed, pixels(narrow_reference)), margin
    if margin == '-9':
        assert narrowed.shape[:2] == (loose.shape[0] - 18, loose.shape[1] - 18), narrowed.shape
    else:
        assert narrowed.shape == (1, 1, 3) and (narrowed == 255).all(), narrowed

for index, flags in enumerate((['--auto-crop-content', '--layer-crops'],
                               ['--auto-crop-content', '--layer-crops',
                                '--content-handwriting'])):
    layer_reference = OUT/'layer-reference.tif'
    run = subprocess.run([str(AUTODEWARP), '--non-crinkled', *flags,
                          str(page), str(layer_reference)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    folder = OUT/('layers' + str(index))
    result = batch('--non-crinkled', *flags, '--output-dir', folder, page)
    assert result.returncode == 0, result.stdout + result.stderr
    assert np.array_equal(pixels(folder/'page.dewarped.tif'), pixels(layer_reference)), \
        f'batch ignored {" ".join(flags)}'

projects = OUT/'projects'
run = subprocess.run([str(native_tool('native-pipeline-check')), str(projects),
                      '--crop-algorithm-projects'], capture_output=True, text=True)
assert run.returncode == 0, run.stdout + run.stderr
pencil = projects/'layer-content-pencil.tif'
references = []
for name, flags in (('default', []), ('flag', ['--layer-crops'])):
    reference = OUT/f'algorithm-{name}.tif'
    run = subprocess.run([str(AUTODEWARP), '--1', '--non-crinkled', '--auto-crop-tight', *flags,
                          str(pencil), str(reference)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    references.append(pixels(reference))
assert np.array_equal(references[0], references[1]), '--layer-crops changed the crop'
for project, flags in (('batch-layers.dewarper', []), ('batch-paper.dewarper', []),
                       ('batch-paper.dewarper', ['--layer-crops'])):
    result = batch(*flags, projects/'crop-algorithm'/project)
    assert result.returncode == 0, result.stdout + result.stderr
    exported = projects/'dewarper_out'/'layer-content-pencil.dewarped.tif'
    assert np.array_equal(pixels(exported), references[0]), \
        f'{project} {" ".join(flags)} did not crop with the combined engine'

rng = np.random.default_rng(5)
photo = np.full((900, 700, 3), 55.0) + rng.normal(0, 3, (900, 700, 3))
ys, xs = np.mgrid[70:830, 80:620]
fade = (.55*(xs-80)/540 + .45*(ys-70)/760)[..., None]
photo[70:830, 80:620] = [226, 214, 200] - fade*[16, 26, 38] + rng.normal(0, 3.5, (760, 540, 1))
for row in range(9):
    photo[260+row*50:272+row*50, 200:500] = 25
paper_page = OUT/'in-paper'/'paper.png'
paper_page.parent.mkdir(parents=True, exist_ok=True)
Image.fromarray(np.clip(photo, 0, 255).astype(np.uint8)).save(paper_page)
paper_flags = ['--non-music', '--1', '--auto-crop-loose', '--crop-background', 'paper',
               '--extra-crop-margin', '40']
exports = {}
for flat in (False, True):
    flags = paper_flags + (['--flat-paper-color'] if flat else [])
    paper_reference = OUT/f'paper-reference-{flat}.tif'
    run = subprocess.run([str(AUTODEWARP), *flags, str(paper_page), str(paper_reference)],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    folder = OUT/f'paper-{flat}'
    result = batch(*flags, '--output-dir', folder, paper_page)
    assert result.returncode == 0, result.stdout + result.stderr
    exports[flat] = pixels(folder/'paper.dewarped.tif')
    assert np.array_equal(exports[flat], pixels(paper_reference)), f'batch paper differs (flat: {flat})'
assert not np.array_equal(exports[False], exports[True]), 'batch ignored --flat-paper-color'
assert batch('--flat-paper-color', paper_page).returncode != 0

with_thumbnail = OUT/'in-thumbnail'/'scan.tif'
with_thumbnail.parent.mkdir(parents=True, exist_ok=True)
first = Image.open(page).convert('RGB')
first.save(with_thumbnail, save_all=True,
           append_images=[first.resize((first.width // 8, first.height // 8))])
result = batch('--non-crinkled', '--ignore-thumbnails', '--output-dir', OUT/'thumbs', with_thumbnail)
assert result.returncode == 0, result.stdout + result.stderr
assert sorted(p.name for p in (OUT/'thumbs').iterdir()) == ['scan.dewarped.tif'], result.stdout
result = batch('--non-crinkled', '--output-dir', OUT/'all-pages', with_thumbnail)
assert result.returncode == 0, result.stdout + result.stderr
assert len(list((OUT/'all-pages').iterdir())) == 2, result.stdout

if hasattr(os, 'geteuid') and os.geteuid() != 0:
    locked = OUT/'locked'
    locked.mkdir()
    shutil.copy(page, locked/'hidden.tif')
    unreadable = OUT/'in-unreadable'/'unreadable.tif'
    unreadable.parent.mkdir()
    shutil.copy(page, unreadable)
    os.chmod(locked, 0)
    os.chmod(unreadable, 0)
    try:
        result = batch('--non-crinkled', '--output-dir', OUT/'unreadable', locked/'hidden.tif',
                       unreadable, page)
    finally:
        os.chmod(locked, 0o755)
        os.chmod(unreadable, 0o644)
    assert result.returncode == 0, result.stdout + result.stderr
    for skipped in (locked/'hidden.tif', unreadable):
        assert f'WARNING: {skipped}: File appears unreadable.' in result.stderr, result.stderr
    assert (OUT/'unreadable'/'page.dewarped.tif').exists(), result.stdout + result.stderr
    assert '2 incomplete or skipped; see Warnings.' in result.stderr, result.stderr

too_large = OUT/'in-too-large'/'huge.tif'
too_large.parent.mkdir()
too_large.write_bytes(tiff_declaring(20000, 20000))
result = batch('--non-crinkled', '--output-dir', OUT/'too-large', too_large, notes, page)
assert result.returncode == 1, result.stdout + result.stderr
assert 'WARNING: huge.tif: input image is too large' in result.stderr, result.stderr
assert f'WARNING: {notes} did not load as an image file. Skipping.' in result.stderr, result.stderr
assert '1 incomplete or skipped; see Warnings.' in result.stderr, result.stderr
assert (OUT/'too-large'/'page.dewarped.tif').exists(), result.stdout + result.stderr

too_wide = OUT/'in-too-wide'/'wide.tif'
too_wide.parent.mkdir()
too_wide.write_bytes(tiff_declaring(32767, 100))
refusal = 'input image is wider or taller than 32766 pixels'
result = batch('--non-crinkled', '--output-dir', OUT/'too-wide', too_wide)
assert f'WARNING: wide.tif: {refusal}' in result.stderr, result.stderr
single = subprocess.run([str(AUTODEWARP), str(too_wide), str(OUT/'wide.tif')],
                        capture_output=True, text=True)
assert single.returncode == 1 and f'error: {refusal}' in single.stderr, single.stderr

unloaded = 'The crop models could not be loaded'
pages = OUT/'in-unloaded'
pages.mkdir()
for name in ('first.tif', 'second.tif'):
    shutil.copy(page, pages/name)
for case, models, told in (('missing', OUT/'no-models', int(os.environ.get('DEWARPER_ML', '1'))),
                           ('carried', '', 0)):
    environment = {**os.environ, 'DEWARPER_MODELS': str(models)}
    single = subprocess.run([str(AUTODEWARP), '--non-crinkled', '--auto-crop-tight',
                             str(pages/'first.tif'), str(OUT/f'unloaded-{case}.tif')],
                            capture_output=True, text=True, env=environment)
    assert single.returncode == 0 and single.stderr.count(unloaded) == told, single.stderr
    result = subprocess.run([str(BATCH), '--non-crinkled', '--auto-crop-tight', '--output-dir',
                             OUT/f'unloaded-{case}', pages/'first.tif', pages/'second.tif'],
                            capture_output=True, text=True, env=environment)
    assert result.returncode == 0 and result.stderr.count(unloaded) == told, result.stderr

damaged = OUT/'damaged-project'
damaged.mkdir()
shutil.copy(page, damaged/'page.tif')
(damaged/'damaged.dewarper').write_text(json.dumps({
    'format': 'dewarper-project', 'version': 3, 'images': [{'document': {
        'format': 'dewarper-session', 'version': 3,
        'source': {'absolute_path': str(damaged/'page.tif'), 'fingerprint_algorithm': 'fnv1a64',
                   'fingerprint': '0000000000000000', 'frame': 0}}}]}))
result = batch(damaged/'damaged.dewarper')
assert result.returncode == 1, result.stdout + result.stderr
assert ('page.tif: its saved correction could not be used (Project file appears invalid.); '
        'it will be corrected again.') in result.stderr, result.stderr
assert (damaged/'dewarper_out'/'page.dewarped.tif').exists(), result.stdout + result.stderr

older = OUT/'older-projects'
run = subprocess.run([str(native_tool('dewarper-source-changes-check')), str(older),
                      '--older-projects'], capture_output=True, text=True)
assert run.returncode == 0, run.stdout + run.stderr
result = batch(older/'older-kept'/'older.dewarper')
assert result.returncode == 0, result.stdout + result.stderr
assert 'apparently changed' not in result.stderr, result.stderr
assert (older/'older-kept'/'dewarper_out'/'older.dewarped.tif').exists(), \
    result.stdout + result.stderr
result = batch(older/'older-changed'/'older.dewarper')
assert result.returncode == 0, result.stdout + result.stderr
assert 'older.jpg: Image apparently changed. Automatically recorrected.' in result.stderr, \
    result.stderr
assert (older/'older-changed'/'dewarper_out'/'older.dewarped.tif').exists(), \
    result.stdout + result.stderr

as_is = OUT/'as-is-reference.tif'
run = subprocess.run([str(AUTODEWARP), '--no-auto-correction', str(page), str(as_is)],
                     capture_output=True, text=True)
assert run.returncode == 0, run.stdout + run.stderr
assert '; "no_auto_correction")' in run.stdout, run.stdout
assert np.array_equal(pixels(as_is), np.asarray(Image.open(page).convert('RGB'))), \
    'autodewarp --no-auto-correction changed the photograph'
result = batch('--no-auto-correction', '--1', '--output-dir', OUT/'as-is', page)
assert result.returncode == 0, result.stdout + result.stderr
assert np.array_equal(pixels(OUT/'as-is'/'page.dewarped.tif'), pixels(as_is)), \
    'batch --no-auto-correction differs from autodewarp'
result = batch('--correction', 'none', '--1', '--output-dir', OUT/'none', page)
assert result.returncode == 0, result.stdout + result.stderr
assert np.array_equal(pixels(OUT/'none'/'page.dewarped.tif'), pixels(as_is)), \
    'batch --correction none differs from --no-auto-correction'
for given in (('--no-auto-correction',), ('--correction', 'none')):
    for other in ('--music', '--non-music', '--2', '--crinkled', '--non-crinkled'):
        result = batch(*given, other, page)
        assert result.returncode != 0, result.stdout + result.stderr
        assert f'error: --correction none and {other} are mutually exclusive\n' in result.stderr, \
            result.stderr
for other in ('--crinkled', '--non-crinkled'):
    result = batch('--correction', 'perspective', other, page)
    assert result.returncode != 0, result.stdout + result.stderr
    assert f'error: --correction perspective and {other} are mutually exclusive\n' in \
        result.stderr, result.stderr
for value in ('flat', 'Full', '', 'rotation'):
    result = batch('--correction', value, page)
    assert result.returncode != 0, result.stdout + result.stderr
    assert 'error: --correction must be full, perspective or none\n' in result.stderr, result.stderr
uncorrected = OUT/'uncorrected'
run = subprocess.run([str(native_tool('dewarper-no-auto-correction-check')), str(uncorrected),
                      '--batch-projects'], capture_output=True, text=True)
assert run.returncode == 0, run.stdout + run.stderr
uncorrected /= 'batch-projects'
result = batch('--no-gpu', uncorrected/'no-auto-correction.dewarper')
assert result.returncode == 0, result.stdout + result.stderr
written = uncorrected/'dewarper_out'
for name in ('as-is', 'waiting'):
    assert np.array_equal(pixels(written/f'{name}.dewarped.tif'),
                          np.asarray(Image.open(uncorrected/f'{name}.png').convert('RGB'))), \
        f'a project exported its {name} image with No Auto-Correction corrected'
corrected = pixels(written/'rectangle.dewarped.tif')
assert np.array_equal(corrected, pixels(uncorrected/'rectangle-reference.tif')), \
    'a project did not export its image with No Auto-Correction by its perspective rectangle'
assert corrected.shape != pixels(uncorrected/'rectangle.png').shape, \
    'a project exported its image corrected by a perspective rectangle as it is'

assert batch().returncode != 0
assert batch('--width', '3', page).returncode != 0
for value in ('x', '2x', '1e400'):
    result = batch('--jobs', value, page)
    assert result.returncode != 0, result.stdout + result.stderr
    assert f'error: invalid numeric value: {value}\n' in result.stderr, result.stderr
print('batch CLI check passed')
