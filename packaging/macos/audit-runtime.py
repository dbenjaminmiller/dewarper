#!/usr/bin/env python3
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess

project = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('build_root', project/'packaging/build_root.py')
build_root = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_root)
parser = argparse.ArgumentParser()
parser.add_argument('--build', type=Path, default=build_root.build_root()/'build-macos-dist-arm64')
parser.add_argument('--output', type=Path, default=project/'packaging/dependency-inventory.json')
parser.add_argument('--prefix', type=Path, default=project/'output/dependencies/macos-dist-arm64')
parser.add_argument('--source-manifest', type=Path, action='append',
                    help='default: the macos-codecs and macos-support source manifests')
parser.add_argument('--platform', default='macos-universal')
args = parser.parse_args()
if not args.source_manifest:
    args.source_manifest = [project/'output/dependency-sources/macos-codecs/source-manifest.json',
                            project/'output/dependency-sources/macos-support-sources.json']
given_prefix = args.prefix.absolute()
resolved_prefix = args.prefix.resolve()
resolved_build = args.build.resolve()
checkouts = [project]
common = subprocess.run(['git', '-C', str(project), 'rev-parse', '--path-format=absolute',
                         '--git-common-dir'], capture_output=True, text=True)
if common.returncode == 0:
    checkouts.append(Path(common.stdout.strip()).parent)


def recorded(path):
    if path.is_relative_to(resolved_prefix):
        path = given_prefix/path.relative_to(resolved_prefix)
    elif path.is_relative_to(resolved_build):
        return str(Path(resolved_build.name)/path.relative_to(resolved_build))
    for checkout in checkouts:
        if path.is_relative_to(checkout):
            return str(path.relative_to(checkout))
    return str(path)


spec = importlib.util.spec_from_file_location('packager', Path(__file__).with_name('package.py'))
pkg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pkg)
cli = (args.build/'autodewarp').resolve()
queue = [(args.build/name).resolve() for name in pkg.CLI_PROGRAMS]
queue.append((args.build/'Dewarper.app/Contents/MacOS/Dewarper').resolve())
seen = set()
source_roots = {}
component_libraries = {}
custom = {
 'libopencv': ('opencv', 'opencv-5.0.0'),
 'libceres': ('ceres-solver', 'ceres-solver-2.2.0'),
 'libheif': ('libheif', 'libheif-1.23.4'),
 'libMagick': ('imagemagick', 'ImageMagick-7.1.2-31'),
}
rebuilt_sources = {}
for manifest in args.source_manifest:
    data = json.loads(manifest.read_text())
    entries = data.items() if isinstance(data, dict) else ((item['name'], item) for item in data)
    for name, item in entries:
        rebuilt_sources['liblzma' if name == 'xz' else name] = Path(item.get('source_root', item.get('source')))
runtime_names = {
 'libjpeg': 'jpeg-turbo', 'libturbojpeg': 'jpeg-turbo', 'libpng': 'libpng',
 'libtiff': 'libtiff', 'libdeflate': 'libdeflate', 'libpcre2': 'pcre2',
 'libwebp': 'webp', 'libsharpyuv': 'webp', 'liblzma': 'liblzma',
 'libzstd': 'zstd', 'libfreetype': 'freetype', 'libopenjp2': 'openjpeg',
 'libopenjph': 'openjph', 'liblcms2': 'little-cms2', 'libzip': 'libzip',
 'libde265': 'libde265', 'libdav1d': 'dav1d', 'libaom': 'aom',
 'libavif': 'libavif', 'libgflags': 'gflags', 'libglog': 'glog',
 'libtbb': 'tbb', 'libImath': 'imath', 'libOpenEXR': 'openexr',
 'libIex': 'openexr', 'libIlmThread': 'openexr', 'libwx_': 'wxwidgets',
 'libtesseract': 'tesseract', 'libleptonica': 'leptonica',
}
rebuilt_sources['wxwidgets'] = project/'output/dependency-sources/unpacked/wxWidgets-3.3.3'
while queue:
    library = queue.pop().resolve()
    if library in seen:
        continue
    seen.add(library)
    name = None
    if '/Cellar/' in str(library):
        parent, tail = str(library).split('/Cellar/', 1)
        formula, version = tail.split('/')[:2]
        name = 'liblzma' if formula == 'xz' else formula
        source_roots[name] = Path(parent)/'Cellar'/formula/version
    elif library.parent == resolved_prefix/'lib' and library.name.startswith(
            ('libonnxruntime', 'libwebgpu_dawn')):
        name = 'dawn-onnxruntime'
        source_roots[name] = resolved_prefix/'share/dawn-onnxruntime'
    elif library.parent == resolved_prefix/'lib':
        for prefix, (name, folder) in custom.items():
            if library.name.startswith(prefix):
                source_roots[name] = project/'output/dependency-sources/unpacked'/folder
                break
        else:
            for prefix, name in runtime_names.items():
                if library.name.startswith(prefix):
                    source_roots[name] = rebuilt_sources[name]
                    break
            else:
                raise RuntimeError(f'Unknown custom runtime: {library}')
    if name is None and library.is_relative_to(resolved_prefix):
        if 'png.framework' in library.parts:
            name = 'libpng'
            source_roots[name] = rebuilt_sources[name]
        else:
            raise RuntimeError(f'Unidentified rebuilt runtime source: {library}')
    if name:
        component_libraries.setdefault(name, []).append(recorded(library))
    for load in pkg.dependencies(library):
        dependency = pkg.resolve_dependency(load, library, cli)
        if dependency is not None:
            queue.append(dependency)
source_roots['nlohmann-json'] = rebuilt_sources['json']
component_libraries['nlohmann-json'] = ['header-only']
source_roots['eigen'] = (Path('/opt/homebrew/opt')/'eigen').resolve()
component_libraries['eigen'] = ['header-only']
numerical_manifest = None
numerical_marker = resolved_build/'dewarper-numerics-source.txt'
if numerical_marker.is_file():
    numerical_root = Path(numerical_marker.read_text().strip()).resolve()
    if not numerical_root.is_relative_to(resolved_build):
        raise RuntimeError(f'Private numerical sources are outside this build: {numerical_root}')
    numerical_manifest = json.loads((numerical_root/'manifest.json').read_text())
    source_roots['ceres-solver'] = numerical_root/'ceres'
    component_libraries['ceres-solver'] = ['private libceres.a linked into the programs']
    source_roots['eigen'] = numerical_root/'eigen'
    component_libraries['eigen'] = ['private header-only numerical backend']
cv_source = project/'output/dependency-sources/unpacked/opencv-5.0.0'
for name, relative in [('dlpack', '3rdparty/dlpack'), ('opencl-headers', '3rdparty/include/opencl')]:
    source_roots[name] = cv_source/relative
    component_libraries[name] = ['headers incorporated in OpenCV']
source_roots['carotene'] = project/'packaging/licenses/carotene'
component_libraries['carotene'] = ['libtegra_hal.a incorporated in OpenCV']
if (resolved_prefix/'share/dawn-onnxruntime/NOTICES.txt').is_file() and \
        'dawn-onnxruntime' not in component_libraries:
    source_roots['dawn-onnxruntime'] = resolved_prefix/'share/dawn-onnxruntime'
    component_libraries['dawn-onnxruntime'] = [
        'Dawn and ONNX Runtime static libraries linked into the programs']
if any((resolved_build/'Dewarper.app/Contents/Resources/models').glob('*.onnx')):
    source_roots['models'] = project/'third_party/models'
    component_libraries['models'] = ['Contents/Resources/models in Dewarper.app']
if (resolved_build/'Dewarper.app/Contents/Frameworks/Sparkle.framework').is_dir():
    source_roots['sparkle'] = project/'packaging/licenses/sparkle'
    component_libraries['sparkle'] = ['Sparkle.framework in Dewarper.app']
source_roots['nanosvg'] = rebuilt_sources['wxwidgets']/'3rdparty/nanosvg'
component_libraries['nanosvg'] = ['SVG parser/rasterizer incorporated in wxWidgets']
source_roots['core-math'] = project/'third_party/core-math'
component_libraries['core-math'] = ['exp and tanh compiled into the programs (third_party/core-math)']
source_roots['tesseract-model'] = project/'resources/ocr'
component_libraries['tesseract-model'] = [
    'eng, heb, ara, chi_tra, jpn, kor, ell and rus traineddata in Contents/Resources/models in Dewarper.app']
components = []
for name, source in sorted(source_roots.items()):
    candidates = [p for p in source.rglob('*') if p.is_file() and p.name.lower().startswith(
        ('license', 'licence', 'copying', 'copyright', 'notice')) and p.suffix not in ('.html', '.h')]
    if name == 'liblzma':
        candidates = [source/'COPYING.0BSD']
    if name == 'zstd':
        candidates = [source/'LICENSE']
    if name == 'leptonica':
        candidates = [source/'leptonica-license.txt']
    if name == 'wxwidgets':
        candidates = list((project/'packaging/licenses/wxwidgets').glob('*.txt'))
    if name == 'freetype':
        candidates = [project/'packaging/licenses/freetype/FTL.TXT']
    if name == 'dawn-onnxruntime':
        candidates = [source/'NOTICES.txt']
    if name == 'models':
        candidates = [source/'COPYRIGHT', source/'LICENSE.docaligner', source/'LICENSE.paddleocr',
                      source/'LICENSE.efficienttam']
    if name in ('opencv', 'ceres-solver', 'imagemagick', 'libheif', 'nlohmann-json') or (name == 'eigen' and numerical_manifest):
        candidates = [p for p in candidates if p.parent == source]
    elif name in rebuilt_sources and name not in ('wxwidgets', 'freetype', 'liblzma', 'zstd'):
        candidates = [p for p in candidates if p.parent == source]
    if name == 'jpeg-turbo' and (source/'README.ijg').is_file():
        candidates.append(source/'README.ijg')
    if name == 'aom' and (source/'PATENTS').is_file():
        candidates.append(source/'PATENTS')
    if name == 'tbb' and (source/'third-party-programs.txt').is_file():
        candidates.append(source/'third-party-programs.txt')
    if not candidates:
        raise RuntimeError(f'No actual license text for {name}: {source}')
    entry = {'name': name, 'root': recorded(source), 'licenses': sorted(map(recorded, candidates)),
             'runtime_libraries': sorted(component_libraries[name])}
    if numerical_manifest and name in ('ceres-solver', 'eigen'):
        key = 'ceres' if name == 'ceres-solver' else 'eigen'
        entry['numerical_source'] = numerical_manifest['dependencies'][key]
        entry['numerical_patches_sha256'] = numerical_manifest['patches_sha256']
    if name in ('libheif', 'libde265'):
        entry['runtime_license_exception'] = 'LGPL retained to preserve HEIC decoding'
    if name == 'wxwidgets':
        entry['runtime_license_exception'] = 'Explicitly approved wxWidgets license exception'
    if name == 'liblzma':
        entry['selected_license'] = '0BSD; no xz tools or GNU getopt runtime shipped'
    components.append(entry)
blocked = ('libx265', 'libltdl', 'libcholmod', 'libspqr', 'libopenblas', 'libgfortran', 'libgcc_s', 'libquadmath')
violations = [recorded(p) for p in seen if p.name.startswith(blocked)]
if violations:
    raise RuntimeError(f'Unexpected optional copyleft runtime: {violations}')
report = {'platform': args.platform, 'components': components,
          'mach_o': sorted(map(recorded, seen)), 'excluded_runtime_prefixes': blocked,
          'optional_copyleft_runtime_violations': violations,
          'essential_exceptions': ['wxWidgets (explicit user approval)', 'libheif/libde265 (HEIC decoding)']}
args.output.write_text(json.dumps(report, indent=2)+'\n')
print(f'{len(seen)} Mach-O files; {len(components)} source components; optional runtime violations: {len(violations)}')
