#!/usr/bin/env python3
import argparse
import importlib.util
import json
import os
from pathlib import Path
import plistlib
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codec_fixtures import materialize
from release_version import build_number, numeric_version, release_version, source_epoch

parser = argparse.ArgumentParser()
parser.add_argument('distribution', type=Path)
parser.add_argument('--architectures', nargs='+', default=[], help='Run each requested macOS architecture explicitly')
parser.add_argument('--work', type=Path, default=Path('/tmp/dewarper-macos-portability'))
args = parser.parse_args()
spec = importlib.util.spec_from_file_location('bundler', Path(__file__).with_name('package.py'))
bundler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundler)
args.work = args.work.resolve()
args.work.mkdir(parents=True, exist_ok=True)
app_parent = args.work/'app only 日本語'
app_parent.mkdir(exist_ok=True)
app = app_parent/'Dewarper.app'
if app.exists():
    raise SystemExit(f'Refusing to overwrite {app}')
subprocess.run(['cp', '-cR', str(args.distribution/'Dewarper.app'), str(app)], check=True)
subprocess.run(['codesign', '--verify', '--deep', '--strict', str(app)], check=True)
sparkle = app/'Contents/Frameworks/Sparkle.framework'
info = plistlib.loads((app/'Contents/Info.plist').read_bytes())
assert sparkle.is_dir() and not (sparkle/'Versions/B/XPCServices').exists(), sparkle
assert ('SUFeedURL' in info) == ('SUPublicEDKey' in info), info
assert not any('Sparkle' in load for load in bundler.dependencies(app/'Contents/MacOS/Dewarper'))
report = {'updates': {'feed': info.get('SUFeedURL'), 'sparkle': True}}
release = release_version()
bundle = plistlib.loads((app/'Contents/Info.plist').read_bytes())
expected = {'CFBundleShortVersionString': numeric_version(release),
            'CFBundleVersion': build_number(source_epoch())}
assert {key: bundle.get(key) for key in expected} == expected, (bundle, expected)
programs = app/'Contents/MacOS'
for program in bundler.CLI_PROGRAMS:
    version = subprocess.check_output([str(programs/program), '--version'], text=True).strip()
    assert version == program + ' ' + release, (program, version, release)
files = [p for p in app.rglob('*') if p.is_file() and
         (p.parent.name in ('Frameworks', 'MacOS') or p.suffix == '.so')]
for file in files:
    for dependency in bundler.dependencies(file):
        resolved = bundler.resolve_dependency(dependency, file, programs/'autodewarp')
        if resolved is not None:
            assert resolved.is_relative_to(app), (file, dependency, resolved)
            assert resolved.exists(), (file, resolved)
report['app'] = {'path': str(app), 'version': release, 'mach_o_files': len(files)}
inputs = args.work/'inputs'
materialize(inputs)
report['imports'] = []
report['batch_exports'] = []
environment = {key: value for key, value in os.environ.items()
               if not key.startswith(('DYLD_', 'MAGICK_'))}
environment['PATH'] = '/usr/bin:/bin'
environment['DYLD_PRINT_LIBRARIES'] = '1'


def run_relocated(command, log):
    result = subprocess.run(command, capture_output=True, text=True, env=environment)
    log.write_text(result.stdout+result.stderr)
    assert result.returncode == 0, (command, result.stderr)
    loaded = '\n'.join(line for line in result.stderr.splitlines() if line.startswith('dyld['))
    assert '/opt/homebrew/' not in loaded and '/usr/local/' not in loaded, loaded
    assert '/output/dependencies/' not in loaded, loaded


for architecture in (args.architectures or ['native']):
    prefix = [] if architecture == 'native' else ['/usr/bin/arch', '-'+architecture]
    sources = sorted(inputs.iterdir())
    for source in sources:
        name = f'{architecture}-{source.suffix[1:]}'
        output = args.work/f'{name}.tif'
        run_relocated(prefix + [str(programs/'autodewarp'), str(source), str(output), '--width', '128'],
                      args.work/f'{name}.log')
        compression = subprocess.check_output(['magick', 'identify', '-format', '%C', str(output)], text=True)
        assert compression == 'LZW', compression
        report['imports'].append({'architecture': architecture, 'format': source.suffix, 'compression': compression, 'result': 'pass'})
    exports = args.work/f'{architecture}-batch 日本語'
    run_relocated(prefix + [str(programs/'autodewarp-batch'), '--output-dir', str(exports),
                            '--width', '128', *map(str, sources)],
                  args.work/f'{architecture}-batch.log')
    written = sorted(exports.iterdir())
    assert len(written) == len(sources) and all(p.name.endswith('.tif') for p in written), written
    for output in written:
        compression = subprocess.check_output(['magick', 'identify', '-format', '%C', str(output)], text=True)
        assert compression == 'LZW', (output, compression)
    report['batch_exports'].append({'architecture': architecture,
                                    'formats': [source.suffix for source in sources],
                                    'exports': len(written), 'compression': 'LZW', 'result': 'pass'})
(args.work/'report.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2))
