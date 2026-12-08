#!/usr/bin/env python3
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'packaging'))
from release_version import release_version
spec = importlib.util.spec_from_file_location('deployment', Path(__file__).with_name('check-deployment.py'))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
spec = importlib.util.spec_from_file_location('bundler', Path(__file__).with_name('package.py'))
bundler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundler)


def run(*args):
    return subprocess.check_output([str(value) for value in args], text=True).strip()


SPARKLE = Path('Dewarper.app/Contents/Frameworks/Sparkle.framework')


def macho_files(root):
    return {path.relative_to(root): path for path in root.rglob('*')
            if audit.is_mach_o(path) and not path.relative_to(root).is_relative_to(SPARKLE)}


def sign(path, identity):
    options = ['--timestamp=none'] if identity == '-' else ['--options', 'runtime', '--timestamp']
    run('codesign', '--force', '--sign', identity, *options, path)


def sign_sparkle(output, identity):
    framework = output/SPARKLE
    if not framework.exists():
        return
    if (framework/'XPCServices').exists() or (framework/'Versions/B/XPCServices').exists():
        raise SystemExit(f'{framework} keeps the XPC services a sandboxed application needs')
    for nested in (framework/'Versions/B/Autoupdate', framework/'Versions/B/Updater.app', framework):
        sign(nested, identity)


def notarize(path, profile):
    with tempfile.TemporaryDirectory(prefix='dewarper-notarize-') as folder:
        submission = Path(folder)/(path.name+'.zip')
        run('ditto', '-c', '-k', '--sequesterRsrc', '--keepParent', path, submission)
        print(f'Notarizing {path.name}', flush=True)
        result = subprocess.run(['xcrun', 'notarytool', 'submit', str(submission),
                                 '--keychain-profile', profile, '--wait', '--output-format', 'json'],
                                capture_output=True, text=True)
    try:
        outcome = json.loads(result.stdout)
    except json.JSONDecodeError:
        raise SystemExit(f'notarytool failed for {path.name}:\n{result.stdout}{result.stderr}')
    if outcome.get('status') != 'Accepted':
        log = subprocess.run(['xcrun', 'notarytool', 'log', outcome.get('id', ''),
                              '--keychain-profile', profile], capture_output=True, text=True)
        raise SystemExit(f'Notarization of {path.name} ended with {outcome.get("status")}:\n'
                         f'{log.stdout}{log.stderr}')
    print(f'  accepted ({outcome.get("id")})', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm64', required=True, type=Path)
    parser.add_argument('--x86-64', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--archive-dir', type=Path, default=ROOT/'dist')
    version = release_version()
    parser.add_argument('--version', default=version, choices=[version])
    parser.add_argument('--identity', default='-',
                        help='codesign identity: - (ad hoc, development) or a Developer ID '
                             'Application identity (distribution)')
    parser.add_argument('--notary-profile',
                        help='notarytool keychain profile; notarizes and staples the app')
    args = parser.parse_args()
    if args.notary_profile and args.identity == '-':
        raise SystemExit('Notarization needs a Developer ID Application --identity.')
    arm, intel, output = args.arm64.resolve(), args.x86_64.resolve(), args.output.resolve()
    if output.exists():
        raise SystemExit(f'Refusing to replace existing package directory: {output}')
    arm_files, intel_files = macho_files(arm), macho_files(intel)
    if arm_files.keys() != intel_files.keys():
        raise SystemExit('Runtime closures differ: '+str(sorted(set(arm_files)^set(intel_files))))
    if not arm_files:
        raise SystemExit('No Mach-O inputs found')
    shutil.copytree(arm, output, symlinks=True,
                    ignore=shutil.ignore_patterns("_CodeSignature", bundler.APP_RECEIPT))
    for relative in sorted(arm_files):
        left, right, destination = arm_files[relative], intel_files[relative], output/relative
        if run('lipo', '-archs', left).split() != ['arm64'] or run('lipo', '-archs', right).split() != ['x86_64']:
            raise RuntimeError(f'Incorrect thin input architecture: {relative}')
        temporary = destination.with_name(destination.name+'.universal-tmp')
        run('lipo', '-create', left, right, '-output', temporary)
        temporary.chmod(destination.stat().st_mode)
        temporary.replace(destination)
        with tempfile.TemporaryDirectory(prefix='dewarper-universal-sign-') as folder:
            payload = Path(folder)/destination.name
            shutil.copy2(destination, payload)
            sign(payload, args.identity)
            shutil.copy2(payload, destination)
    app = output/'Dewarper.app'
    minimum_macos, minimum_by_architecture = bundler.write_minimum_system_version(
        app, bundler.app_mach_o_files(app))
    if set(minimum_by_architecture) != {'arm64', 'x86_64'}:
        raise RuntimeError(f'Unexpected universal slice minima: {minimum_by_architecture}')
    manifest = json.loads((app/'Contents/Resources/manifest.json').read_text())
    manifest.update(platform='Darwin universal', architectures=['arm64', 'x86_64'],
                    signing_identity='ad-hoc' if args.identity == '-' else args.identity,
                    minimum_macos=minimum_macos, minimum_macos_by_architecture=minimum_by_architecture,
                    libraries={name: {'architectures': ['arm64', 'x86_64']}
                               for name in manifest['libraries']})
    bundler.write_app_manifest(app, manifest)
    sign_sparkle(output, args.identity)
    sign(app, args.identity)
    run('codesign', '--verify', '--deep', '--strict', app)
    subprocess.run(['python3', str(Path(__file__).with_name('check-deployment.py')),
                    str(output), '--architecture', 'universal',
                    '--report', str(output/'universal-audit.json')], check=True)
    for architecture in ('arm64', 'x86_64'):
        for program in bundler.CLI_PROGRAMS:
            print(run('/usr/bin/arch', '-'+architecture, app/'Contents/MacOS'/program, '--version'))
    if args.notary_profile:
        notarize(app, args.notary_profile)
        run('xcrun', 'stapler', 'staple', app)
        run('xcrun', 'stapler', 'validate', app)
        print(run('spctl', '--assess', '--type', 'execute', '--verbose', app), flush=True)
    elif args.identity != '-':
        print('warning: signed but not notarized (no --notary-profile)', flush=True)
    bundler.write_app_receipt(app, output)
    args.archive_dir.mkdir(parents=True, exist_ok=True)
    app_archive = args.archive_dir/f'dewarper-{args.version}-macos-universal.zip'
    app.touch()
    run('ditto', '-c', '-k', '--sequesterRsrc', '--keepParent', app, app_archive)
    print(f'{len(arm_files)} universal Mach-O files verified')
    print(app_archive)


if __name__ == '__main__':
    main()
