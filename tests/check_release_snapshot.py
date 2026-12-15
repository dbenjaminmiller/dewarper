#!/usr/bin/env python3
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


snapshot = module('release_snapshot', 'scripts/release_snapshot.py')
finalizer = module('finalize_dist', 'packaging/finalize-dist.py')
notices = module('msvc_notices', 'packaging/windows/msvc-notices.py')
macos_package = module('macos_package', 'packaging/macos/package.py')
macos_universal = module('macos_universal', 'packaging/macos/package-universal.py')


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def pe(arch):
    data = bytearray(128)
    data[:2] = b'MZ'
    struct.pack_into('<I', data, 60, 64)
    data[64:68] = b'PE\0\0'
    struct.pack_into('<H', data, 68, 0x8664 if arch == 'amd64' else 0xaa64)
    return data


def fixture(directory, version='1.2.3', build='202612052130', updates={}):
    directory.mkdir(parents=True)
    numeric = version.partition('-')[0]
    with zipfile.ZipFile(directory / f'dewarper-{version}-macos-universal.zip', 'w') as package:
        package.writestr('Dewarper.app/Contents/MacOS/Dewarper', b'fixture')
        package.writestr('Dewarper.app/Contents/Info.plist', plistlib.dumps({
            'CFBundleShortVersionString': numeric, 'CFBundleVersion': build, **updates}))
        package.writestr('Dewarper.app/Contents/Frameworks/Sparkle.framework/Versions/B/Sparkle',
                         b'fixture')
    for arch in ('amd64', 'arm64'):
        with zipfile.ZipFile(directory / f'dewarper-{version}-windows-{arch}-portable.zip', 'w') as package:
            for name in ('autodewarp.exe', 'autodewarp-batch.exe', 'dewarper.exe'):
                package.writestr(name, pe(arch))
            for name in ('COPYING', 'ACKNOWLEDGMENTS'):
                package.writestr(name, b'notice')
        (directory / f'dewarper-{version}-windows-{arch}-setup.exe').write_bytes(
            bytes(pe('amd64')) + b'NullsoftInst' + arch.encode())
    for name in finalizer.artifacts(version):
        write(directory / (name + '.sha256'), finalizer.sha256(directory / name) + '  ' + name + '\n')


def contents(directory):
    return {path.relative_to(directory).as_posix(): finalizer.sha256(path)
            for path in directory.rglob('*') if path.is_file() and path.suffix != '.sha256'}


class ReleaseChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_macos_packaging_updates_read_only_generated_plist(self):
        app = self.root / 'Dewarper.app'
        plist = app / 'Contents/Info.plist'
        plist.parent.mkdir(parents=True)
        plist.write_bytes(plistlib.dumps({'CFBundleIdentifier': 'test.dewarper'}))
        plist.chmod(0o444)
        minimum = {'arm64': '11.0', 'x86_64': '10.15'}
        with patch.object(macos_package, 'bundle_minimum_versions', return_value=minimum):
            self.assertEqual(macos_package.write_minimum_system_version(app, []), ('10.15', minimum))
        updated = plistlib.loads(plist.read_bytes())
        self.assertEqual(updated['CFBundleIdentifier'], 'test.dewarper')
        self.assertEqual(updated['LSMinimumSystemVersion'], '10.15')
        self.assertEqual(updated['LSMinimumSystemVersionByArchitecture'], minimum)
        self.assertEqual(plist.stat().st_mode & 0o777, 0o644)

    def test_macos_bundle_carries_what_the_inventory_names(self):
        project, app = self.root / 'project', self.root / 'Dewarper.app'
        for name in ('libjpeg.8.dylib', 'png'):
            write(app / 'Contents/Frameworks' / name, 'library')
        (app / 'Contents/Frameworks/libjpeg.dylib').symlink_to('libjpeg.8.dylib')

        def inventory(*libraries):
            write(project / 'packaging/dependency-inventory.json', json.dumps({'mach_o': [
                'build-macos-dist-arm64/autodewarp', 'build-macos-dist-arm64/autodewarp-batch',
                'build-macos-dist-arm64/Dewarper.app/Contents/MacOS/Dewarper',
                *('output/dependencies/macos-dist-arm64/lib/' + name for name in libraries)]}))

        inventory('libjpeg.8.dylib', 'png')
        self.assertEqual(macos_package.inventory_mismatch(app, project), ([], []))
        inventory('libjpeg.8.dylib', 'libceres.2.2.0.dylib')
        self.assertEqual(macos_package.inventory_mismatch(app, project),
                         (['png'], ['libceres.2.2.0.dylib']))

    def test_macos_app_receipt_does_not_mutate_sealed_resources(self):
        app = self.root / 'Dewarper.app'
        write(app / 'Contents/Resources/manifest.json', '{}')
        executable = app / 'Contents/MacOS/Dewarper'
        write(executable, 'before signing')
        manifest = {'version': '1.2.3', 'signing_identity': 'Developer ID fixture',
                    'executable_sha256': 'obsolete thin hash', 'libraries': {}}
        macos_package.write_app_manifest(app, manifest)
        resource = app / 'Contents/Resources/manifest.json'
        sealed_resource = resource.read_bytes()
        self.assertNotIn('executable_sha256', json.loads(sealed_resource))
        self.assertEqual(manifest['executable_sha256'], 'obsolete thin hash')
        write(executable, 'final signed executable')
        macos_package.write_app_receipt(app, self.root)
        receipt = json.loads((self.root / macos_package.APP_RECEIPT).read_text())
        self.assertEqual(receipt['executable_sha256'], hashlib.sha256(executable.read_bytes()).hexdigest())
        self.assertEqual(receipt['signing_identity'], 'Developer ID fixture')
        self.assertEqual(resource.read_bytes(), sealed_resource)
        self.assertFalse((app / macos_package.APP_RECEIPT).exists())

    def test_universal_metadata_precedes_signing_and_receipt_follows_notarization(self):
        arm, intel, output = (self.root / name for name in ('arm64', 'x86_64', 'universal'))
        paths = [Path('Dewarper.app/Contents/MacOS') / name
                 for name in ('Dewarper',) + macos_package.CLI_PROGRAMS]
        for directory in (arm, intel):
            for relative in paths:
                write(directory / relative, directory.name)
            write(directory / 'Dewarper.app/Contents/Resources/manifest.json', json.dumps({
                'version': '1.2.3', 'libraries': {}, 'signing_identity': 'ad-hoc',
                'executable_sha256': 'stale thin GUI hash'}))
            write(directory / macos_package.APP_RECEIPT, 'stale thin receipt')
        identity = 'Developer ID fixture'
        events = []
        output = output.resolve()
        app = output / 'Dewarper.app'

        def sign(path, requested_identity):
            self.assertEqual(requested_identity, identity)
            if path == app:
                manifest = json.loads((app / 'Contents/Resources/manifest.json').read_text())
                self.assertEqual(manifest['signing_identity'], identity)
                self.assertEqual(manifest['architectures'], ['arm64', 'x86_64'])
                self.assertNotIn('executable_sha256', manifest)
                path = app / 'Contents/MacOS/Dewarper'
                events.append('app signed')
            path.write_bytes(path.read_bytes() + b' final signature')

        def run(*args):
            if args[:2] == ('lipo', '-archs'):
                return 'arm64' if Path(args[2]).resolve().is_relative_to(arm.resolve()) else 'x86_64'
            if args[:2] == ('lipo', '-create'):
                Path(args[-1]).write_bytes(b'merged executable')
            if args[:2] == ('codesign', '--verify'):
                self.assertEqual(events, ['app signed'])
                self.assertFalse((output / macos_package.APP_RECEIPT).exists())
            if args[0] == 'ditto':
                self.assertEqual(Path(args[-2]), app)
                self.assertTrue((output / macos_package.APP_RECEIPT).is_file())
                Path(args[-1]).write_bytes(b'archive fixture')
            return 'fixture'

        def notarize(path, profile):
            self.assertEqual(profile, 'Fixture')
            self.assertFalse((output / macos_package.APP_RECEIPT).exists())
            events.append('notarized ' + path.name)

        minimum = ('10.15', {'arm64': '11.0', 'x86_64': '10.15'})
        arguments = ['package-universal', '--arm64', str(arm), '--x86-64', str(intel),
                     '--output', str(output), '--archive-dir', str(self.root / 'archives'),
                     '--identity', identity, '--notary-profile', 'Fixture']
        with patch.object(sys, 'argv', arguments), \
                patch.object(macos_universal, 'macho_files', side_effect=lambda root: {p: root / p for p in paths}), \
                patch.object(macos_universal, 'run', side_effect=run), \
                patch.object(macos_universal, 'sign', side_effect=sign), \
                patch.object(macos_universal, 'notarize', side_effect=notarize), \
                patch.object(macos_universal.subprocess, 'run'), \
                patch.object(macos_universal.bundler, 'write_minimum_system_version', return_value=minimum), \
                patch.object(macos_universal.bundler, 'app_mach_o_files', return_value=[]):
            macos_universal.main()
        self.assertEqual(events, ['app signed', 'notarized Dewarper.app'])
        receipt = json.loads((output / macos_package.APP_RECEIPT).read_text())
        executable = app / 'Contents/MacOS/Dewarper'
        self.assertEqual(receipt['executable_sha256'], hashlib.sha256(executable.read_bytes()).hexdigest())
        self.assertEqual(receipt['signing_identity'], identity)
        self.assertEqual(receipt['architectures'], ['arm64', 'x86_64'])
        self.assertEqual([path.name for path in (self.root / 'archives').iterdir()],
                         [f'dewarper-{finalizer.release_version(ROOT)}-macos-universal.zip'])

    def test_snapshot_contains_untracked_source_and_ignores_build_outputs(self):
        source = self.root / 'source'
        write(source / 'VERSION', '1.2.3\n')
        write(source / 'src/new.cpp', 'original\n')
        write(source / 'output/secret', 'excluded')
        subprocess.run(['git', 'init', '-q', str(source)], check=True)
        subprocess.run(['git', '-C', str(source), '-c', 'user.name=Test', '-c', 'user.email=test@example.test',
                        'commit', '--allow-empty', '-qm', 'fixture'], check=True)
        frozen = self.root / 'frozen'
        record = snapshot.freeze(source, frozen)
        self.assertEqual(set(record['files']), {'VERSION', 'src/new.cpp'})
        write(source / 'src/new.cpp', 'changed after freeze\n')
        self.assertEqual((frozen / 'src/new.cpp').read_text(), 'original\n')
        snapshot.verify(frozen)
        write(frozen / 'src/unrecorded.cpp', 'not in the reviewed snapshot')
        with self.assertRaisesRegex(RuntimeError, 'inventory changed'):
            snapshot.verify(frozen)
        (frozen / 'src/unrecorded.cpp').unlink()
        (frozen / 'src/new.cpp').chmod(0o644)
        write(frozen / 'src/new.cpp', 'changed snapshot\n')
        with self.assertRaisesRegex(RuntimeError, 'Frozen source'):
            snapshot.verify(frozen)

    def test_untracked_source_needs_allow_uncommitted(self):
        source = self.root / 'source'
        write(source / 'VERSION', '1.2.3\n')
        write(source / 'src/tracked.cpp', 'committed\n')
        subprocess.run(['git', 'init', '-q', str(source)], check=True)
        subprocess.run(['git', '-C', str(source), 'add', '.'], check=True)
        subprocess.run(['git', '-C', str(source), '-c', 'user.name=Test', '-c', 'user.email=test@example.test',
                        'commit', '-qm', 'fixture'], check=True)
        write(source / 'src/new.cpp', 'untracked\n')
        write(source / 'icon/sketch.svg', 'untracked, not source')

        def release(*arguments):
            with patch.object(snapshot, 'ROOT', source), \
                    patch.object(sys, 'argv', ['release_snapshot.py', '--notarize', *arguments]), \
                    patch.object(snapshot, 'freeze', side_effect=RuntimeError('frozen')):
                snapshot.main()

        with self.assertRaises(SystemExit) as refused:
            release()
        self.assertIn('src/new.cpp', str(refused.exception.code))
        self.assertNotIn('icon/sketch.svg', str(refused.exception.code))
        self.assertIn('--allow-uncommitted', str(refused.exception.code))
        self.assertFalse((source / 'output').exists())
        with self.assertRaisesRegex(RuntimeError, 'frozen'):
            release('--allow-uncommitted')
        (source / 'src/new.cpp').unlink()
        with self.assertRaisesRegex(RuntimeError, 'frozen'):
            release()

    def test_record_names_what_differs_from_the_commit(self):
        source = self.root / 'source'
        for name in ('src/edited.cpp', 'src/kept.cpp', 'src/deleted.cpp', 'docs/notes.md'):
            write(source / name, 'committed\n')
        write(source / 'VERSION', '1.2.3\n')
        subprocess.run(['git', 'init', '-q', str(source)], check=True)
        subprocess.run(['git', '-C', str(source), 'add', '.'], check=True)
        subprocess.run(['git', '-C', str(source), '-c', 'user.name=Test', '-c', 'user.email=test@example.test',
                        'commit', '-qm', 'fixture'], check=True)
        record = snapshot.freeze(source, self.root / 'clean')
        self.assertEqual((record['dirty'], record['changed_since_commit'], record['deleted_since_commit']),
                         (False, [], []))
        write(source / 'src/edited.cpp', 'edited\n')
        write(source / 'src/new.cpp', 'untracked\n')
        (source / 'src/deleted.cpp').unlink()
        write(source / 'docs/notes.md', 'not release source\n')
        record = snapshot.freeze(source, self.root / 'dirty')
        self.assertTrue(record['dirty'])
        self.assertEqual(record['changed_since_commit'], ['src/edited.cpp', 'src/new.cpp'])
        self.assertEqual(record['deleted_since_commit'], ['src/deleted.cpp'])

    def test_runs_build_in_the_build_root_linked_from_the_checkout(self):
        checkout = self.root / 'checkout'
        runs = checkout / 'output/release-staging'
        runs.mkdir(parents=True)
        volume = self.root / 'development volume'
        for kept_root, linked in ((volume, True), (checkout / 'output', False)):
            with self.subTest(linked=linked):
                run = Path(tempfile.mkdtemp(prefix='release-', dir=runs))
                build = snapshot.run_build_root(run, kept_root)
                self.assertEqual(build, kept_root / 'release-staging' / run.name / 'build')
                self.assertTrue(build.is_dir())
                self.assertEqual((run / 'build').is_symlink(), linked)
                self.assertEqual((run / 'build').resolve(), build.resolve())
                with self.assertRaises(FileExistsError):
                    snapshot.run_build_root(run, kept_root)

    def run_finalizer(self, *args):
        with patch.object(finalizer, 'ROOT', self.root), patch.object(sys, 'argv', ['finalize', *args]):
            finalizer.main()

    def test_verify_rejects_missing_corrupt_and_wrong_architecture(self):
        write(self.root / 'VERSION', '1.2.3\n')
        with self.assertRaisesRegex(RuntimeError, 'all current artifacts'):
            self.run_finalizer('--verify')
        fixture(self.root / 'dist')
        self.run_finalizer('--verify')
        name = self.root / 'dist/dewarper-1.2.3-windows-amd64-portable.zip'
        with zipfile.ZipFile(name, 'w') as package:
            for exe in ('autodewarp.exe', 'autodewarp-batch.exe', 'dewarper.exe'):
                package.writestr(exe, pe('arm64'))
            package.writestr('COPYING', 'notice')
            package.writestr('ACKNOWLEDGMENTS', 'notice')
        with self.assertRaisesRegex(RuntimeError, 'wrong architecture'):
            self.run_finalizer('--verify')

    def test_verify_accepts_a_prerelease_in_each_platform_form(self):
        write(self.root / 'VERSION', '1.3.0-beta.2\n')
        fixture(self.root / 'dist', version='1.3.0-beta.2')
        self.run_finalizer('--verify')
        shutil.rmtree(self.root / 'dist')
        fixture(self.root / 'dist', version='1.3.0-beta.2', updates={'CFBundleShortVersionString':
                                                                     '1.3.0-beta.2'})
        with self.assertRaisesRegex(RuntimeError, 'bundle version differs'):
            self.run_finalizer('--verify')

    def test_verify_rejects_a_build_number_other_than_the_commit_time(self):
        write(self.root / 'VERSION', '1.2.3\n')
        write(self.root / '.release-source.json', json.dumps({'source_date_epoch': 1796506259}))
        fixture(self.root / 'dist')
        self.run_finalizer('--verify')
        for build in ('202612052131', '1.2.3'):
            with self.subTest(build=build):
                shutil.rmtree(self.root / 'dist', ignore_errors=True)
                fixture(self.root / 'dist', build=build)
                with self.assertRaisesRegex(RuntimeError, 'not the source commit time'):
                    self.run_finalizer('--verify')

    def test_verify_requires_a_feed_and_its_key_together(self):
        write(self.root / 'VERSION', '1.2.3\n')
        fixture(self.root / 'dist', updates={'SUFeedURL': 'https://example.com/appcast-macos.xml'})
        with self.assertRaisesRegex(RuntimeError, 'feed without its key'):
            self.run_finalizer('--verify')

    def appcasts(self, dist, version, macos_channel=None, release_feed=True):
        sparkle = 'http://www.andymatuschak.org/xml-namespaces/sparkle'

        def enclosure(name, system=''):
            os_attribute = f' sparkle:os="{system}"' if system else ''
            return (f'<enclosure url="https://example.com/v{version}/{name}"{os_attribute} '
                    f'sparkle:edSignature="signed" length="{(dist / name).stat().st_size}"/>')

        def appcast(name, *items):
            write(dist / name, f'<rss xmlns:sparkle="{sparkle}"><channel>' + ''.join(
                f'<item>{item}</item>' for item in items) + '</channel></rss>')
            write(dist / (name + '.sha256'), finalizer.sha256(dist / name) + '  ' + name + '\n')

        channel = f'<sparkle:channel>{macos_channel}</sparkle:channel>' if macos_channel else ''
        appcast('appcast-macos.xml', channel + enclosure(f'dewarper-{version}-macos-universal.zip'))
        windows = (enclosure(f'dewarper-{version}-windows-amd64-setup.exe', 'windows-x64')
                   + enclosure(f'dewarper-{version}-windows-arm64-setup.exe', 'windows-arm64'))
        earlier = '<enclosure url="https://example.com/v1.2.2/dewarper-1.2.2-windows-amd64-setup.exe"/>'
        appcast('appcast-windows.xml', *([windows] if release_feed else []), earlier)
        appcast('appcast-windows-beta.xml', windows, earlier)

    def test_verify_requires_appcasts_to_offer_this_release_signed(self):
        write(self.root / 'VERSION', '1.2.3\n')
        dist = self.root / 'dist'
        fixture(dist)
        self.appcasts(dist, '1.2.3')
        self.run_finalizer('--verify')
        broken = (dist / 'appcast-windows.xml').read_text().replace('windows-arm64', 'windows')
        write(dist / 'appcast-windows.xml', broken)
        write(dist / 'appcast-windows.xml.sha256',
              finalizer.sha256(dist / 'appcast-windows.xml') + '  appcast-windows.xml\n')
        with self.assertRaisesRegex(RuntimeError, 'does not offer this release'):
            self.run_finalizer('--verify')
        self.appcasts(dist, '1.2.3', macos_channel='beta')
        with self.assertRaisesRegex(RuntimeError, 'wrong channel'):
            self.run_finalizer('--verify')

    def test_verify_keeps_a_prerelease_on_the_beta_channel_and_out_of_the_releases_feed(self):
        write(self.root / 'VERSION', '1.3.0-beta.2\n')
        dist = self.root / 'dist'
        fixture(dist, version='1.3.0-beta.2')
        self.appcasts(dist, '1.3.0-beta.2', macos_channel='beta', release_feed=False)
        self.run_finalizer('--verify')
        self.appcasts(dist, '1.3.0-beta.2', macos_channel='beta')
        with self.assertRaisesRegex(RuntimeError, 'offers the pre-release'):
            self.run_finalizer('--verify')
        self.appcasts(dist, '1.3.0-beta.2', release_feed=False)
        with self.assertRaisesRegex(RuntimeError, 'wrong channel'):
            self.run_finalizer('--verify')
        for name in ('appcast-windows-beta.xml', 'appcast-windows-beta.xml.sha256'):
            (dist / name).unlink()
        with self.assertRaisesRegex(RuntimeError, 'go together'):
            self.run_finalizer('--verify')

    def test_verify_never_rewrites_bad_checksum(self):
        write(self.root / 'VERSION', '1.2.3\n')
        fixture(self.root / 'dist')
        checksum = self.root / 'dist/dewarper-1.2.3-macos-universal.zip.sha256'
        checksum.write_text('incorrect')
        with self.assertRaisesRegex(RuntimeError, 'incorrect checksum'):
            self.run_finalizer('--verify')
        self.assertEqual(checksum.read_text(), 'incorrect')

    def test_verify_rejects_old_releases_without_removing_them(self):
        write(self.root / 'VERSION', '1.2.3\n')
        fixture(self.root / 'dist')
        obsolete = self.root / 'dist/dewarper-1.2.2-windows-amd64.zip'
        obsolete.write_bytes(b'previous release')
        with self.assertRaisesRegex(RuntimeError, 'unexpected files'):
            self.run_finalizer('--verify')
        self.assertEqual(obsolete.read_bytes(), b'previous release')

    def test_failed_promotion_restores_previous_release(self):
        fixture(self.root / 'stage')
        write(self.root / 'dist/old-release', 'intact')
        replace = os.replace
        def fail_incoming(source, target):
            if Path(source).name == 'incoming':
                raise OSError('injected publication failure')
            replace(source, target)
        with patch.object(finalizer.os, 'replace', fail_incoming), self.assertRaises(OSError):
            finalizer.promote(self.root / 'stage', self.root, contents(self.root / 'stage'))
        self.assertEqual((self.root / 'dist/old-release').read_text(), 'intact')

    def test_promotion_stops_before_copying_when_the_archive_is_on_another_volume(self):
        fixture(self.root / 'stage')
        write(self.root / 'dist/old-release', 'intact')
        with patch.object(finalizer, 'same_volume', lambda first, second: False), \
                self.assertRaisesRegex(RuntimeError, 'same volume'):
            finalizer.promote(self.root / 'stage', self.root, contents(self.root / 'stage'))
        self.assertEqual((self.root / 'dist/old-release').read_text(), 'intact')
        self.assertEqual(list((self.root / 'output/release-archive').iterdir()), [])

    def test_promotion_rejects_changed_archive_even_with_matching_changed_sidecar(self):
        fixture(self.root / 'stage')
        write(self.root / 'dist/old-release', 'intact')
        expected = contents(self.root / 'stage')
        copytree = shutil.copytree
        def replace_copy(source, destination, *args, **kwargs):
            result = copytree(source, destination, *args, **kwargs)
            if Path(destination).name == 'incoming':
                name = 'dewarper-1.2.3-macos-universal.zip'
                (Path(destination) / name).write_bytes(b'changed after verification')
                write(Path(destination) / (name + '.sha256'),
                      finalizer.sha256(Path(destination) / name) + '  ' + name)
            return result
        with patch.object(finalizer.shutil, 'copytree', replace_copy), self.assertRaisesRegex(RuntimeError, 'changed during promotion'):
            finalizer.promote(self.root / 'stage', self.root, expected)
        self.assertEqual((self.root / 'dist/old-release').read_text(), 'intact')

    def test_promotion_rejects_unexpected_files_added_during_copy(self):
        fixture(self.root / 'stage')
        write(self.root / 'dist/old-release', 'intact')
        expected = contents(self.root / 'stage')
        copytree = shutil.copytree
        def replace_copy(source, destination, *args, **kwargs):
            result = copytree(source, destination, *args, **kwargs)
            if Path(destination).name == 'incoming':
                write(Path(destination) / 'obsolete-release.zip', 'unexpected')
            return result
        with patch.object(finalizer.shutil, 'copytree', replace_copy), self.assertRaisesRegex(RuntimeError, 'unexpected files'):
            finalizer.promote(self.root / 'stage', self.root, expected)
        self.assertEqual((self.root / 'dist/old-release').read_text(), 'intact')

    def test_staging_requires_receipt_and_rejects_changed_files(self):
        stage = self.root / 'frozen/dist'
        fixture(stage)
        with self.assertRaisesRegex(RuntimeError, 'verification receipt'):
            self.run_finalizer('--verify', '--from', str(stage))
        write(stage.parent / '.release-verified.json', json.dumps({
            'version': '1.2.3', 'artifacts': contents(stage)}))
        self.run_finalizer('--verify', '--from', str(stage))
        name = 'dewarper-1.2.3-windows-arm64-setup.exe'
        (stage / name).write_bytes((stage / name).read_bytes() + b'changed')
        with self.assertRaisesRegex(RuntimeError, 'changed after verification'):
            self.run_finalizer('--verify', '--from', str(stage))

    def test_msvc_notices_include_every_installed_component_and_imaging_sdk(self):
        write(self.root / 'share/wxwidgets/copyright', 'wx license')
        write(self.root / 'share/zlib/copyright', 'zlib license')
        imaging = self.root / 'imaging-notices'
        write(imaging, 'ImageMagick and static codec notices')
        result = notices.collect(self.root / 'share', imaging)
        for phrase in ('wx license', 'zlib license', 'ImageMagick and static codec notices',
                       'Ceres Solver', 'Eigen', 'Tesseract orientation models'):
            self.assertIn(phrase, result)
        imaging.unlink()
        with self.assertRaisesRegex(RuntimeError, 'ImageMagickNotices'):
            notices.collect(self.root / 'share', imaging)

    def test_notices_keep_unchanged_files_and_refuse_their_delimiter(self):
        write(self.root / 'share/zlib/copyright', 'zlib license')
        imaging = self.root / 'imaging-notices'
        write(imaging, 'ImageMagick notices')
        output = self.root / 'notices'
        arguments = ['msvc-notices.py', '--share', str(self.root / 'share'),
                     '--imaging-notices', str(imaging), '--output', str(output)]
        with patch.object(sys, 'argv', arguments):
            notices.main()
        for name in ('ACKNOWLEDGMENTS', 'acknowledgments.hpp'):
            os.utime(output / name, (1, 1))
        with patch.object(sys, 'argv', arguments):
            notices.main()
        self.assertEqual({(output / name).stat().st_mtime for name in ('ACKNOWLEDGMENTS', 'acknowledgments.hpp')},
                         {1})
        write(imaging, 'a notice that ends the literal )DW_NOTICES" early')
        with patch.object(sys, 'argv', arguments), self.assertRaisesRegex(RuntimeError, 'delimiter'):
            notices.main()
        self.assertNotIn('early', (output / 'ACKNOWLEDGMENTS').read_text())


if __name__ == '__main__':
    unittest.main()
