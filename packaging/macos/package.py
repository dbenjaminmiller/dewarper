#!/usr/bin/env python3
from __future__ import annotations
import argparse
import hashlib
import json
import os
import plistlib
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_support import require_gpu
from models_support import require_folder
from release_version import release_version


CLI_PROGRAMS = ('autodewarp', 'autodewarp-batch')
APP_RECEIPT = 'Dewarper-manifest.json'


def run(*args):
    return subprocess.check_output([str(a) for a in args], text=True).strip()


def write_app_manifest(app, manifest):
    manifest = dict(manifest)
    manifest.pop('executable_sha256', None)
    (app/'Contents/Resources/manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


def write_app_receipt(app, output):
    manifest = json.loads((app/'Contents/Resources/manifest.json').read_text())
    manifest['executable_sha256'] = hashlib.sha256((app/'Contents/MacOS/Dewarper').read_bytes()).hexdigest()
    (output/APP_RECEIPT).write_text(json.dumps(manifest, indent=2)+'\n')


def sign_code(binary, identity):
    with tempfile.TemporaryDirectory(prefix='dewarper-sign-') as folder:
        temporary = Path(folder)/binary.name
        shutil.copy2(binary, temporary)
        run('codesign', '--force', '--sign', identity, '--timestamp=none', temporary)
        shutil.copy2(temporary, binary)


def dependencies(binary):
    identities = {line.strip() for line in run('otool', '-D', binary).splitlines()
                  if line.startswith((' ', '\t'))}
    loads = [line.strip().split(' (compatibility version', 1)[0]
             for line in run('otool', '-L', binary).splitlines()
             if line.startswith((' ', '\t'))]
    if not identities:
        identities = {line for line in run('otool', '-D', binary).splitlines()[1:]
                      if not line.endswith(':')}
    return sorted(set(loads) - identities)


def architectures(binary):
    return run('lipo', '-archs', binary).split()


def version_key(value):
    parts = tuple(int(part) for part in value.split('.'))
    return (parts + (0, 0, 0))[:3]


def slice_minimum_versions(binary):
    result = {}
    for architecture in architectures(binary):
        commands = run('otool', '-arch', architecture, '-l', binary)
        versions = re.findall(r'\bminos\s+(\d+(?:\.\d+)*)', commands)
        if not versions:
            versions = re.findall(r'cmd LC_VERSION_MIN_MACOSX\s+cmdsize \d+\s+version (\S+)', commands)
        result[architecture] = versions
    return result


def bundle_minimum_versions(binaries):
    minimum = {}
    for binary in binaries:
        for architecture, versions in slice_minimum_versions(binary).items():
            if not versions:
                raise RuntimeError(f'No minimum macOS version in {binary} ({architecture})')
            for version in versions:
                if architecture not in minimum or version_key(version) > version_key(minimum[architecture]):
                    minimum[architecture] = version
    return dict(sorted(minimum.items()))


def write_minimum_system_version(app, binaries):
    minimum = bundle_minimum_versions(binaries)
    lowest = min(minimum.values(), key=version_key)
    plist_path = app/'Contents/Info.plist'
    plist = plistlib.loads(plist_path.read_bytes())
    plist['LSMinimumSystemVersion'] = lowest
    plist['LSMinimumSystemVersionByArchitecture'] = minimum
    plist_path.chmod(plist_path.stat().st_mode | 0o200)
    plist_path.write_bytes(plistlib.dumps(plist))
    return lowest, minimum


def app_mach_o_files(app):
    files = [p for p in (app/'Contents/Frameworks').iterdir() if p.is_file() and not p.is_symlink()]
    return files + [app/'Contents/MacOS'/name for name in ('Dewarper',) + CLI_PROGRAMS]


def rpaths(binary):
    lines = run('otool', '-l', binary).splitlines()
    return [lines[i+2].strip().split(' ', 1)[1].rsplit(' (offset', 1)[0]
            for i, line in enumerate(lines) if line.strip() == 'cmd LC_RPATH']


def resolve_dependency(name, original, executable):
    if name.startswith(('/usr/lib/', '/System/Library/')):
        return None
    if name.startswith('@loader_path/'):
        return (original.parent/name.removeprefix('@loader_path/')).resolve()
    if name.startswith('@executable_path/'):
        return (executable.parent/name.removeprefix('@executable_path/')).resolve()
    if name.startswith('@rpath/'):
        suffix = name.removeprefix('@rpath/')
        for owner in (original, executable):
            for search in rpaths(owner):
                search = search.replace('@loader_path', str(owner.parent))
                search = search.replace('@executable_path', str(executable.parent))
                candidate = Path(search)/suffix
                if candidate.exists():
                    return candidate.resolve()
        raise RuntimeError(f'Cannot resolve {name} from {original}')
    if name.startswith('/'):
        return Path(name).resolve()
    raise RuntimeError(f'Unexpected load command: {name}')


def magick_resources(executable="magick"):
    values = {}
    for line in run(executable, '-list', 'configure').splitlines():
        match = re.match(r'^(CODER_PATH|FILTER_PATH|CONFIGURE_PATH|SHARE_PATH)\s+(.+)$', line)
        if match and match.group(1) not in values:
            values[match.group(1)] = Path(match.group(2))
    return values


def bundle(executables, library_dir, resource_dir, notice_dir, identity, magick="magick"):
    library_dir.mkdir(parents=True, exist_ok=True)
    resource_dir.mkdir(parents=True, exist_ok=True)
    queue = list(executables)
    executable = executables[0][0]
    resources = magick_resources(magick)
    for key, subfolder in [('CONFIGURE_PATH', 'config'), ('CODER_PATH', 'coders'),
                           ('FILTER_PATH', 'filters'), ('SHARE_PATH', 'share')]:
        source = resources.get(key)
        if source and source.is_dir():
            shutil.copytree(source, resource_dir/subfolder, dirs_exist_ok=True)
            for module in source.glob('*.so'):
                queue.append((module.resolve(), resource_dir/subfolder/module.name))
    for metadata in resource_dir.rglob('*.la'):
        body = metadata.read_text()
        body = re.sub(r"(?m)^dependency_libs=.*$", "dependency_libs=''", body)
        body = re.sub(r"(?m)^libdir=.*$", "libdir=''", body)
        metadata.write_text(body)
    for locale in (resource_dir/'share').glob('*.xml'):
        shutil.copy2(locale, resource_dir/'config'/locale.name)
    known = {}
    work = []
    while queue:
        original, copied = queue.pop()
        changes = []
        for dependency in dependencies(original):
            resolved = resolve_dependency(dependency, original, executable)
            if resolved is None:
                continue
            if not resolved.is_file():
                raise RuntimeError(f'Missing dependency: {resolved}')
            name = resolved.name
            prior = known.get(name)
            if prior is not None and prior != resolved:
                raise RuntimeError(f'Colliding library names: {prior} and {resolved}')
            if prior is None:
                known[name] = resolved
                destination = library_dir/name
                shutil.copy2(resolved, destination)
                destination.chmod(destination.stat().st_mode | 0o200)
                queue.append((resolved, destination))
            changes.append((dependency, name))
        work.append((original, copied, changes))
    print(f'Relocating {len(work)} Mach-O files into {library_dir}', flush=True)
    for original, copied, changes in work:
        copied.chmod(copied.stat().st_mode | 0o200)
        subprocess.run(['codesign', '--remove-signature', str(copied)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        is_library = copied.parent == library_dir
        if is_library:
            run('install_name_tool', '-id', '@rpath/'+copied.name, copied)
        for before, name in changes:
            after = '@loader_path/'+name if is_library else '@rpath/'+name
            run('install_name_tool', '-change', before, after, copied)
        if not is_library:
            search = '@loader_path/'+os.path.relpath(library_dir, copied.parent)
            if search not in rpaths(copied):
                run('install_name_tool', '-add_rpath', search, copied)
        for search in rpaths(copied):
            if search.startswith('/') and not search.startswith(('/usr/lib/', '/System/Library/')):
                run('install_name_tool', '-delete_rpath', search, copied)
        for dependency in dependencies(copied):
            if dependency.startswith('/') and not dependency.startswith(('/usr/lib/', '/System/Library/')):
                raise RuntimeError(f'Unbundled dependency in {copied}: {dependency}')
    for index, (_, copied, _) in enumerate(sorted(work, key=lambda item: item[1].parent != library_dir)):
        sign_code(copied, identity)
        if index % 40 == 0:
            print(f'  signed {index+1}/{len(work)}', flush=True)
    project = Path(__file__).resolve().parents[2]
    notice_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = project/'packaging/licenses/manifest.json'
    notices = json.loads(manifest_path.read_text())
    for entry in notices:
        if 'copy' in entry:
            source = project/entry['copy']
            target = notice_dir/entry['component']/source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    shutil.copy2(manifest_path, notice_dir/'manifest.json')
    shutil.copy2(project/'resources/ACKNOWLEDGMENTS', notice_dir/'ACKNOWLEDGMENTS')
    numerical_notices = notice_dir/'numerical-backend'
    shutil.copytree(project/'packaging/numerics/notices', numerical_notices, dirs_exist_ok=True)
    for filename in ('manifest.json', 'patches.json'):
        shutil.copy2(project/'packaging/numerics'/filename, numerical_notices/filename)
    shutil.copy2(project/'COPYING', notice_dir/'COPYING')
    ocr_notices = notice_dir/'ocr'
    ocr_notices.mkdir(exist_ok=True)
    for name in ('COPYING', 'readme.md', 'provenance.json'):
        shutil.copy2(project/'resources/ocr'/name, ocr_notices/name)
    return {name: str(path) for name, path in sorted(known.items())}


def inventory_mismatch(app, project):
    inventory = json.loads((project/'packaging/dependency-inventory.json').read_text())
    named = {Path(path).name for path in inventory['mach_o']} - {'Dewarper', *CLI_PROGRAMS}
    bundled = {path.name for path in (app/'Contents/Frameworks').iterdir()
               if path.is_file() and not path.is_symlink()}
    return sorted(bundled - named), sorted(named - bundled)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', type=Path, default=Path('build-gui'))
    parser.add_argument('--output', type=Path, default=Path('output/packages/macos-arm64'))
    parser.add_argument('--archive-dir', type=Path, default=Path('dist'))
    version = release_version()
    parser.add_argument('--version', default=version, choices=[version])
    parser.add_argument('--identity', default='-')
    parser.add_argument('--magick', default='magick', help='ImageMagick executable matching the linked runtime')
    args = parser.parse_args()
    source_app = (args.build/'Dewarper.app').resolve()
    source_programs = [(args.build/name).resolve() for name in CLI_PROGRAMS]
    if not source_app.exists() or not all(program.exists() for program in source_programs):
        raise SystemExit('Build the Dewarper, autodewarp and autodewarp-batch targets first.')
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f'Refusing to replace an existing package directory: {output}')
    output.mkdir(parents=True)
    app = output/'Dewarper.app'
    shutil.copytree(source_app, app, symlinks=True)
    app_programs = [(source, app/'Contents/MacOS'/name) for name, source in zip(CLI_PROGRAMS, source_programs)]
    for source, copied in app_programs:
        shutil.copy2(source, copied)
    app_libraries = bundle(
        [(source_app/'Contents/MacOS/Dewarper', app/'Contents/MacOS/Dewarper')] + app_programs,
        app/'Contents/Frameworks',
        app/'Contents/Resources/ImageMagick', app/'Contents/Resources/ThirdPartyNotices', args.identity, args.magick)
    unnamed, unbundled = inventory_mismatch(app, Path(__file__).resolve().parents[2])
    if unnamed or unbundled:
        raise SystemExit('packaging/dependency-inventory.json, from which the notices are made, does not '
                         f'name the libraries the app bundles (not named: {unnamed}; not bundled: '
                         f'{unbundled}): run packaging/macos/audit-runtime.py, then packaging/generate_notices.py')
    require_gpu(args.build, [app/'Contents/MacOS'/name for name in ('Dewarper',) + CLI_PROGRAMS])
    require_folder(args.build, app/'Contents/Resources/models')
    minimum_macos, minimum_by_architecture = write_minimum_system_version(app, app_mach_o_files(app))
    write_app_manifest(app, {
        'version': args.version, 'platform': 'Darwin ' + run('lipo', '-archs', source_programs[0]),
        'minimum_macos': minimum_macos,
        'minimum_macos_by_architecture': minimum_by_architecture,
        'signing_identity': 'ad-hoc' if args.identity == '-' else args.identity,
        'libraries': app_libraries})
    run('codesign', '--force', '--sign', args.identity, '--timestamp=none', app)
    run('codesign', '--verify', '--deep', '--strict', app)
    write_app_receipt(app, output)
    architecture = run('lipo', '-archs', source_programs[0]).replace(' ', '-')
    archive_dir = args.archive_dir.resolve()
    archive_dir.mkdir(parents=True, exist_ok=True)
    app_archive = archive_dir/f'dewarper-{args.version}-macos-{architecture}.zip'
    app.touch()
    run('ditto', '-c', '-k', '--sequesterRsrc', '--keepParent', app, app_archive)
    print(app_archive, flush=True)


if __name__ == '__main__':
    main()
