#!/usr/bin/env python3
import argparse
import importlib.util
from pathlib import Path
import subprocess

spec = importlib.util.spec_from_file_location('bundler', Path(__file__).with_name('package.py'))
pkg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pkg)
parser = argparse.ArgumentParser()
parser.add_argument('--prefix', type=Path, required=True,
                    help='private runtime prefix, e.g. output/dependencies/macos-dist-arm64')
args = parser.parse_args()
for library in sorted({p.resolve() for p in (args.prefix/'lib').glob('*.dylib')}):
    changed = False
    for path in pkg.rpaths(library):
        if path in ('/opt/homebrew/lib', '/usr/local/lib'):
            subprocess.run(['install_name_tool', '-delete_rpath', path, str(library)], check=True, capture_output=True)
            changed = True
    if changed:
        subprocess.run(['codesign', '--force', '--sign', '-', '--timestamp=none', str(library)], check=True, capture_output=True)
