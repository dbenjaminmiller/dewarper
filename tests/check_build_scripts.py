#!/usr/bin/env python3
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path, PurePosixPath
import plistlib
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ElementTree
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'packaging'))
import public_source


def write(path, text, executable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if executable:
        path.chmod(0o755)


class ProjectAssociationChecks(unittest.TestCase):
    def test_macos_binary_project_type_does_not_inherit_legacy_json(self):
        with (ROOT / 'packaging/macos/Info.plist.in').open('rb') as source:
            info = plistlib.load(source)
        binary = 'org.dbmiller.dewarper.project-binary'
        legacy = 'org.dbmiller.dewarper.project'
        exported = {entry['UTTypeIdentifier']: entry
                    for entry in info['UTExportedTypeDeclarations']}
        self.assertIn(binary, exported)
        self.assertNotIn(legacy, exported)
        project = exported[binary]
        self.assertEqual(set(project['UTTypeConformsTo']), {'public.data', 'public.content'})
        self.assertEqual(project['UTTypeTagSpecification']['public.filename-extension'],
                         ['dewarper'])
        self.assertEqual(project['UTTypeIcons']['UTTypeIconBadgeName'], 'Dewarper')
        accepted = info['CFBundleDocumentTypes'][0]
        self.assertEqual(accepted['LSItemContentTypes'], [binary, legacy])
        self.assertNotIn('CFBundleTypeExtensions', accepted)


class ShellScriptChecks(unittest.TestCase):
    def test_no_check_is_a_negated_command_of_its_own(self):
        offenders = []
        for script in sorted([*ROOT.glob('scripts/*.sh'), *ROOT.glob('packaging/**/*.sh')]):
            previous = ''
            for number, line in enumerate(script.read_text().splitlines(), 1):
                if (re.match(r'\s*!\s', line)
                        and not re.search(r'(&&|\|\||\||\\)\s*$', previous)):
                    offenders.append(f'{script.relative_to(ROOT)}:{number}: {line.strip()}')
                if line.strip():
                    previous = line
        self.assertEqual(offenders, [])


def version_project(folder):
    source = Path(folder) / 'source'
    write(source / 'version.in', '@DEWARPER_RELEASE_VERSION@')
    write(source / 'CMakeLists.txt',
          'cmake_minimum_required(VERSION 3.20)\n'
          'project(version_check LANGUAGES NONE)\n'
          'include(cmake/ReleaseVersion.cmake)\n'
          'configure_file(version.in version.txt @ONLY)\n')
    (source / 'cmake').mkdir()
    shutil.copy2(ROOT / 'cmake/ReleaseVersion.cmake', source / 'cmake')
    return source


class ReleaseVersionChecks(unittest.TestCase):
    @unittest.skipUnless(shutil.which('cmake') and shutil.which('ninja'), 'CMake and Ninja required')
    def test_direct_build_refreshes_version_and_ignores_old_cache_override(self):
        with tempfile.TemporaryDirectory(prefix='dewarper-version-check-') as folder:
            source = version_project(folder)
            build = Path(folder) / 'build'
            write(source / 'VERSION', '1.2.3\n')
            run = subprocess.run(['cmake', '-S', str(source), '-B', str(build), '-G', 'Ninja',
                                  '-DDEWARPER_RELEASE_VERSION=9.9.9'],
                                 capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual((build / 'version.txt').read_text().strip(), '1.2.3')
            write(source / 'VERSION', '1.10.0\n')
            run = subprocess.run(['cmake', '--build', str(build)],
                                 capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual((build / 'version.txt').read_text().strip(), '1.10.0')

    @unittest.skipUnless(shutil.which('cmake'), 'CMake required')
    def test_version_must_be_semantic(self):
        for label in ('alpha16', '1.0', '1.0.0.0', 'v1.0.0', '1.0.0-beta', '1.1.0-preview.1',
                      '1.1.0-BETA.1', '1.1.0-beta.1.2', '1.1.0~beta.1', ''):
            with self.subTest(label=label), \
                    tempfile.TemporaryDirectory(prefix='dewarper-version-check-') as folder:
                source = version_project(folder)
                write(source / 'VERSION', label + '\n')
                run = subprocess.run(['cmake', '-S', str(source), '-B', str(Path(folder) / 'build')],
                                     capture_output=True, text=True, timeout=30)
                self.assertNotEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertIn('VERSION must hold a semantic version', run.stderr)

    @unittest.skipUnless(shutil.which('cmake'), 'CMake required')
    def test_a_prerelease_gives_each_platform_its_form(self):
        for label, forms, packaged in (('1.1.0-beta.1', '1.1.0-beta.1 1.1.0', '1.1.0~beta.1'),
                                       ('2.0.0-rc.12', '2.0.0-rc.12 2.0.0', '2.0.0~rc.12'),
                                       ('1.0.0', '1.0.0 1.0.0', '1.0.0')):
            with self.subTest(label=label), \
                    tempfile.TemporaryDirectory(prefix='dewarper-version-check-') as folder:
                source = version_project(folder)
                write(source / 'version.in', '@DEWARPER_RELEASE_VERSION@ @DEWARPER_NUMERIC_VERSION@')
                write(source / 'VERSION', label + '\n')
                run = subprocess.run(['cmake', '-S', str(source), '-B', str(Path(folder) / 'build')],
                                     capture_output=True, text=True, timeout=30)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertEqual((Path(folder) / 'build/version.txt').read_text().strip(), forms)
                write(source / 'VERSION', label + '\n')
                versions = load_release_version()
                version = versions.release_version(source)
                self.assertEqual(f'{version} {versions.numeric_version(version)}', forms)
                self.assertEqual(versions.package_version(version), packaged)
                self.assertEqual(versions.prerelease(version), '-' in label)

    def test_python_refuses_what_cmake_refuses(self):
        versions = load_release_version()
        with tempfile.TemporaryDirectory(prefix='dewarper-version-check-') as folder:
            for label in ('alpha16', '1.0.0-beta', '1.1.0-BETA.1', 'v1.0.0'):
                write(Path(folder) / 'VERSION', label + '\n')
                with self.subTest(label=label), self.assertRaises(ValueError):
                    versions.release_version(Path(folder))

    def test_the_windows_version_resource_is_numeric_with_the_prerelease_in_its_text(self):
        with tempfile.TemporaryDirectory(prefix='dewarper-version-check-') as folder:
            output = Path(folder) / 'dewarper.rc'
            subprocess.run([sys.executable, str(ROOT / 'po/platform_strings.py'), 'windows-rc',
                            'dewarper', '1.1.0-beta.1', str(output)], check=True, timeout=30)
            text = output.read_text()
        self.assertIn(' FILEVERSION 1,1,0,0\n', text)
        self.assertIn(' PRODUCTVERSION 1,1,0,0\n', text)
        self.assertIn('VALUE "ProductVersion", L"1.1.0-beta.1"', text)

    def test_packagers_reject_a_label_different_from_source_version(self):
        for script, arguments in [
            ('packaging/macos/package.py', []),
            ('packaging/macos/package-universal.py',
             ['--arm64', 'missing', '--x86-64', 'missing', '--output', 'unused']),
        ]:
            with self.subTest(script=script):
                run = subprocess.run([sys.executable, str(ROOT / script), *arguments,
                                      '--version', '999.0.0'],
                                     capture_output=True, text=True, timeout=30)
                self.assertEqual(run.returncode, 2, run.stdout + run.stderr)
                self.assertIn('invalid choice', run.stderr)
                self.assertIn((ROOT / 'VERSION').read_text().strip(), run.stderr)


class VersionOrderChecks(unittest.TestCase):
    ASCENDING = ('1.0.0', '1.1.0-alpha.1', '1.1.0-beta.1', '1.1.0-beta.2', '1.1.0-beta.10',
                 '1.1.0-rc.1', '1.1.0', '1.1.1')

    def ordered(self, older, newer):
        for index, version in enumerate(self.ASCENDING[1:], 1):
            with self.subTest(older=self.ASCENDING[index - 1], newer=version):
                self.assertTrue(newer(older(self.ASCENDING[index - 1]), older(version)))

    @unittest.skipUnless(shutil.which('dpkg'), 'dpkg required')
    def test_debian_sorts_each_prerelease_before_its_release(self):
        package = load_release_version().package_version
        self.ordered(lambda version: package(version) + '-1',
                     lambda old, new: subprocess.run(['dpkg', '--compare-versions', old, 'lt', new],
                                                     timeout=30).returncode == 0)

    @unittest.skipUnless(shutil.which('rpm'), 'rpm required')
    def test_rpm_sorts_each_prerelease_before_its_release(self):
        package = load_release_version().package_version
        self.ordered(lambda version: package(version) + '-1',
                     lambda old, new: subprocess.run(
                         ['rpm', '--eval', f'%{{lua: print(rpm.vercmp("{old}", "{new}"))}}'],
                         capture_output=True, text=True, timeout=30).stdout.strip() == '-1')

    @unittest.skipUnless(shutil.which('brew'), 'Homebrew required')
    def test_homebrew_sorts_each_prerelease_before_its_release(self):
        script = ('versions = ARGV.map { |version| Version.new(version) }\n'
                  'puts versions.each_cons(2).all? { |old, new| old < new }')
        run = subprocess.run(['brew', 'ruby', '-e', script, *self.ASCENDING],
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(run.stdout.strip(), 'true', run.stdout + run.stderr)


def load_release_version():
    spec = importlib.util.spec_from_file_location('release_version',
                                                  ROOT / 'packaging/release_version.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def commit_tree(source, date):
    git = ['git', '-C', str(source), '-c', 'user.name=Fixture',
           '-c', 'user.email=fixture@example.invalid', '-c', 'commit.gpgsign=false']
    subprocess.run(['git', 'init', '-q', str(source)], check=True)
    subprocess.run([*git, 'add', '.'], check=True)
    subprocess.run([*git, 'commit', '-q', '--no-verify', '-m', 'fixture'], check=True,
                   env={**os.environ, 'GIT_AUTHOR_DATE': date, 'GIT_COMMITTER_DATE': date})


@unittest.skipUnless(shutil.which('cmake') and shutil.which('git'), 'CMake and Git required')
class BuildNumberChecks(unittest.TestCase):
    EPOCH = '1796506259'
    NUMBER = '202612052130'

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='dewarper-build-number-check-')
        self.addCleanup(temporary.cleanup)
        self.source = Path(temporary.name) / 'source'
        write(self.source / 'CMakeLists.txt',
              'cmake_minimum_required(VERSION 3.20)\n'
              'project(build_number_check LANGUAGES NONE)\n'
              'include(cmake/BuildNumber.cmake)\n'
              'dewarper_build_number(number)\n'
              'file(WRITE "${CMAKE_BINARY_DIR}/number.txt" "${number}|$ENV{SOURCE_DATE_EPOCH}")\n')
        (self.source / 'cmake').mkdir()
        shutil.copy2(ROOT / 'cmake/BuildNumber.cmake', self.source / 'cmake')
        self.environment = {key: value for key, value in os.environ.items()
                            if key != 'SOURCE_DATE_EPOCH'}
        self.release_version = load_release_version()

    def configure(self, *arguments, **variables):
        build = self.source.parent / 'build'
        shutil.rmtree(build, ignore_errors=True)
        run = subprocess.run(['cmake', '-S', str(self.source), '-B', str(build), *arguments],
                             env={**self.environment, **variables}, capture_output=True,
                             text=True, timeout=60)
        number = build / 'number.txt'
        return run, number.read_text() if number.is_file() else None

    def source_number(self, **variables):
        with patch.dict(os.environ, {**self.environment, **variables}, clear=True):
            return self.release_version.build_number(
                self.release_version.source_epoch(self.source))

    def test_a_checkout_takes_its_commit_time_in_utc(self):
        commit_tree(self.source, '2026-12-05T16:30:59-05:00')
        run, number = self.configure()
        self.assertEqual(number, self.NUMBER + '|', run.stdout + run.stderr)
        self.assertEqual(self.source_number(), self.NUMBER)

    def test_a_tree_without_history_takes_the_variable(self):
        run, number = self.configure(SOURCE_DATE_EPOCH=self.EPOCH)
        self.assertEqual(number, self.NUMBER + '|' + self.EPOCH, run.stdout + run.stderr)
        self.assertEqual(self.source_number(SOURCE_DATE_EPOCH=self.EPOCH), self.NUMBER)

    def test_an_unpacked_archive_takes_its_files_time(self):
        write(self.source / 'VERSION', '1.0.0\n')
        os.utime(self.source / 'VERSION', (int(self.EPOCH), int(self.EPOCH)))
        run, number = self.configure()
        self.assertEqual(number, self.NUMBER + '|', run.stdout + run.stderr)
        self.assertEqual(self.source_number(), self.NUMBER)

    def test_a_given_number_must_be_twelve_digits(self):
        run, number = self.configure('-DDEWARPER_BUILD_NUMBER=203001010000')
        self.assertEqual(number, '203001010000|', run.stdout + run.stderr)
        for given in ('1.0.0', '20300101000', '2030010100000'):
            with self.subTest(given=given):
                run, _ = self.configure('-DDEWARPER_BUILD_NUMBER=' + given)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn('must be YYYYMMDDHHMM', run.stderr)


class BuildScriptChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='dewarper-script-check-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'source'
        self.source.mkdir()
        for name in ('scripts/gui-selftest.sh', 'scripts/lib.sh', 'scripts/mirror-selftest.py',
                     'packaging/build_root.py', 'packaging/release_version.py'):
            target = self.source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        write(self.source / 'packaging/macos/system-pkgconfig.py',
              'from pathlib import Path\nimport sys\n'
              '(Path(sys.argv[1]) / "lib/pkgconfig").mkdir(parents=True, exist_ok=True)\n')
        write(self.source / 'VERSION', '1.2.3\n')
        write(self.source / 'CMakeLists.txt', '# fake build fixture\n')
        write(self.source / 'src/main.cpp', 'original\n')
        write(self.source / 'include/removed.hpp', 'tracked header\n')
        commit_tree(self.source, '2026-12-05T21:30:00Z')
        self.patch = self.root / 'harness.patch'
        write(self.patch, 'diff --git a/src/main.cpp b/src/main.cpp\n'
              '--- a/src/main.cpp\n+++ b/src/main.cpp\n@@ -1 +1 @@\n-original\n+harness\n')
        self.mirror = self.root / 'mirror'

    def run_mirror(self, expected=0):
        run = subprocess.run(['python3', str(ROOT / 'scripts/mirror-selftest.py'),
                              str(self.source), str(self.mirror), str(self.patch)],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, expected, run.stdout + run.stderr)

    def test_fixtures_stopped_midway_are_made_again(self):
        for name in ('make_physical_fixtures.py', 'make_facing_fixtures.py'):
            write(self.source / 'tests' / name,
                  'import os, pathlib, sys\n'
                  'output = pathlib.Path(sys.argv[1])\n'
                  'output.mkdir(parents=True, exist_ok=True)\n'
                  '(output / "first").write_text(os.environ["TEST_RUN"])\n'
                  'if os.environ.get("TEST_STOP"):\n    sys.exit(1)\n'
                  '(output / "last").write_text(os.environ["TEST_RUN"])\n')
        work = self.root / 'checks'
        environment = {**os.environ, 'DEWARPER_TEST_PYTHON': sys.executable,
                       'DEWARPER_BUILD_ROOT': str(self.root / 'build-root')}
        environment.pop('DW_DRY_RUN', None)

        def make(run, force='0', stop=False):
            result = subprocess.run(
                ['bash', '-c', 'source "$1/scripts/lib.sh"; dw_make_fixtures "$2" "$3"', 'make',
                 str(self.source), str(work), force],
                env={**environment, 'TEST_RUN': run, **({'TEST_STOP': '1'} if stop else {})},
                capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode != 0, stop, result.stdout + result.stderr)

        make('stopped', stop=True)
        self.assertFalse((work / 'synthetic').exists())
        make('complete')
        self.assertEqual({p.name: (p / 'last').read_text() for p in work.iterdir()},
                         {'synthetic': 'complete', 'facing': 'complete'})
        make('again', force='1')
        make('stopped again', force='1', stop=True)
        self.assertEqual((work / 'synthetic/last').read_text(), 'again')
        make('complete again')
        self.assertEqual((work / 'synthetic/last').read_text(), 'again')

    def test_deleted_files_retired_and_unchanged_files_preserved(self):
        write(self.source / 'src/transient.hpp', 'untracked header\n')
        self.run_mirror()
        self.assertEqual((self.mirror / 'src/main.cpp').read_text(), 'harness\n')
        timestamp = (self.mirror / 'src/main.cpp').stat().st_mtime_ns
        (self.source / 'include/removed.hpp').unlink()
        (self.source / 'src/transient.hpp').unlink()
        self.run_mirror()
        self.assertFalse((self.mirror / 'include/removed.hpp').exists())
        self.assertFalse((self.mirror / 'src/transient.hpp').exists())
        retired = list((self.root / 'gui-selftest-trash').rglob('*.hpp'))
        self.assertEqual({p.read_text() for p in retired},
                         {'tracked header\n', 'untracked header\n'})
        self.assertEqual((self.mirror / 'src/main.cpp').stat().st_mtime_ns, timestamp)

    def test_bad_patch_does_not_change_mirror(self):
        self.run_mirror()
        write(self.source / 'src/main.cpp', 'changed independently\n')
        self.run_mirror(expected=1)
        self.assertEqual((self.mirror / 'src/main.cpp').read_text(), 'harness\n')

    def test_kept_entries_are_left_alone(self):
        self.run_mirror()
        (self.mirror / 'output/cross-build').mkdir(parents=True)
        (self.mirror / 'output/cross-build/windows-amd64').symlink_to(self.root)
        write(self.mirror / 'stray.txt', 'not from the checkout\n')
        run = subprocess.run(['python3', str(ROOT / 'scripts/mirror-selftest.py'), '--keep',
                              'output', str(self.source), str(self.mirror), str(self.patch)],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertTrue((self.mirror / 'output/cross-build/windows-amd64').is_symlink())
        self.assertFalse((self.mirror / 'stray.txt').exists())

    def test_wrapper_requires_exit_success_and_marker(self):
        tools = self.root / 'tools'
        write(tools / 'lockf', '#!/bin/sh\nshift 2\nexec "$@"\n', executable=True)
        write(tools / 'timeout', '#!/bin/sh\n'
              'if [ "${TEST_TIMEOUT:-0}" = 1 ]; then\n'
              '  echo "SELF-TEST PASSED"; exit 124\nfi\nshift\nexec "$@"\n', executable=True)
        write(tools / 'cmake', '''#!/usr/bin/env python3
import pathlib, sys
if sys.argv[1] == '--build':
    sys.exit(0)
build = pathlib.Path(sys.argv[sys.argv.index('-B') + 1])
binary = build / 'Dewarper.app/Contents/MacOS/Dewarper'
binary.parent.mkdir(parents=True, exist_ok=True)
binary.write_text('#!/bin/sh\\n# SELF-TEST %s\\n'
                  'if [ "${TEST_NO_MARKER:-0}" != 1 ]; then echo "SELF-TEST PASSED"; fi\\n'
                  'exit "${TEST_EXIT:-0}"\\n')
binary.chmod(0o755)
''', executable=True)
        build_root = self.root / 'build-root'
        write(build_root / 'selftest-guifix/inputs/input.tif', 'unused by fake harness')
        sdk = self.root / 'sdk'
        write(sdk / 'lib/cmake/opencv5/OpenCVConfig.cmake', '# the fake cmake reads nothing\n')
        environment = {**os.environ, 'PATH': str(tools) + os.pathsep + os.environ['PATH'],
                       'DEWARPER_BUILD_ROOT': str(build_root), 'DEWARPER_MAC_SDK': str(sdk),
                       'JOBS': '1'}
        environment.pop('DEWARPER_SELFTEST_LOCKED', None)
        environment.pop('DW_DRY_RUN', None)
        for name, settings, expected in [
            ('success', {}, 0),
            ('crash-after-marker', {'TEST_EXIT': '139'}, 139),
            ('timeout-after-marker', {'TEST_TIMEOUT': '1'}, 124),
            ('missing-marker', {'TEST_NO_MARKER': '1'}, 1),
        ]:
            with self.subTest(name=name):
                run = subprocess.run(['bash', str(self.source / 'scripts/gui-selftest.sh'),
                                      '--patch', str(self.patch), '--name', name],
                                     env={**environment, **settings}, capture_output=True,
                                     text=True, timeout=30)
                self.assertEqual(run.returncode, expected, run.stdout + run.stderr)

    def test_windows_wrapper_uses_private_prefix_and_requires_marker(self):
        tools = self.root / 'tools'
        write(tools / 'lockf', '#!/bin/sh\nshift 2\nexec "$@"\n', executable=True)
        write(tools / 'timeout', '#!/bin/sh\nshift\nexec "$@"\n', executable=True)
        calls = self.root / 'wine-calls'
        for name in ('wineboot', 'wineserver'):
            write(tools / name, f'#!/bin/sh\necho "{name} $WINEPREFIX $WINEDLLOVERRIDES" >> {calls}\n',
                  executable=True)
        write(tools / 'wine', f'''#!/bin/sh
echo "wine $* $WINEPREFIX $WINEDLLOVERRIDES" >> {calls}
case "$1" in *.exe) ;; *) exit 0 ;; esac
if [ "${{TEST_NO_MARKER:-0}}" != 1 ]; then echo "SELF-TEST PASSED"; fi
exit "${{TEST_EXIT:-0}}"
''', executable=True)
        write(self.source / 'packaging/windows/build-cross-app.py', '''import os, pathlib
build = pathlib.Path(os.environ["DEWARPER_BUILD_ROOT"]) / "build-windows-amd64"
build.mkdir(parents=True, exist_ok=True)
(build / "dewarper.exe").write_text("SELF-TEST %s\\n")
''')
        for name in ('sdk', 'toolchain'):
            (self.source / 'output/cross-build/windows-amd64' / name).mkdir(parents=True)
        build_root = self.root / 'build-root'
        environment = {**os.environ, 'PATH': str(tools) + os.pathsep + os.environ['PATH'],
                       'DEWARPER_BUILD_ROOT': str(build_root), 'JOBS': '1'}
        environment.pop('DEWARPER_SELFTEST_LOCKED', None)
        environment.pop('DW_DRY_RUN', None)
        for name, settings, expected in [
            ('success', {}, 0),
            ('crash-after-marker', {'TEST_EXIT': '139'}, 139),
            ('missing-marker', {'TEST_NO_MARKER': '1'}, 1),
        ]:
            with self.subTest(name=name):
                run = subprocess.run(['bash', str(self.source / 'scripts/gui-selftest.sh'),
                                      '--windows', '--patch', str(self.patch), '--name', name],
                                     env={**environment, **settings}, capture_output=True,
                                     text=True, timeout=30)
                self.assertEqual(run.returncode, expected, run.stdout + run.stderr)
        mirror, = build_root.glob('**/gui-selftest-windows-src')
        self.assertEqual((mirror / 'src/main.cpp').read_text(), 'harness\n')
        self.assertTrue((mirror / 'output/cross-build/windows-amd64/sdk').is_dir())
        prefix = mirror.parent / 'gui-selftest-windows/wine-prefix'
        log = calls.read_text().splitlines()
        self.assertEqual(sum(line.startswith('wineboot') for line in log), 1, log)
        self.assertTrue(all(f' {prefix} ' in line and 'winemac.drv=d;winemenubuilder.exe=d' in line
                            for line in log), log)
        self.assertTrue(any('Graphics /d null' in line for line in log), log)
        self.assertTrue((prefix / '.headless').is_file())

    def test_public_archive_contains_nanosvg_headers_and_license(self):
        files = public_source.collect(ROOT)
        for name in ('nanosvg.h', 'nanosvgrast.h', 'LICENSE.txt'):
            relative = 'third_party/nanosvg/' + name
            self.assertEqual(files[relative][0], (ROOT / relative).read_bytes())
        self.assertFalse(any(name.startswith(('tests/', 'docs/', 'scripts/')) for name in files))

    def test_public_archive_contains_core_math_sources_and_license(self):
        files = public_source.collect(ROOT)
        for name in ('exp.c', 'tanh.c', 'LICENSE', 'README.md'):
            relative = 'third_party/core-math/' + name
            self.assertEqual(files[relative][0], (ROOT / relative).read_bytes())

    def test_public_archive_contains_every_model_licence(self):
        files = public_source.collect(ROOT)
        models = json.loads((ROOT / 'third_party/models/models.json').read_text())
        for licence in models['licenses']['files']:
            self.assertIn('third_party/models/' + licence['file'], files)

    def test_mirror_trash_is_on_the_mirrors_volume(self):
        spec = importlib.util.spec_from_file_location(
            'mirror_selftest', ROOT / 'scripts/mirror-selftest.py')
        mirror = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mirror)
        volume = Path('/Volumes') / 'Scratch'
        self.assertEqual(mirror.trash_root(volume / 'mirror'),
                         volume / '.Trashes' / str(os.getuid()))
        self.assertEqual(mirror.trash_root(self.mirror), self.root / 'gui-selftest-trash')


class ReleaseScriptChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='dewarper-release-script-check-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'source'
        (self.source / '.git').mkdir(parents=True)
        for name in ('scripts/lib.sh', 'scripts/release-windows.sh',
                     'scripts/release-all.sh', 'packaging/build_root.py',
                     'packaging/release_version.py', 'packaging/macos/deployment_targets.py'):
            target = self.source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        self.version = '1.2.3'
        write(self.source / 'VERSION', self.version + '\n')
        write(self.source / 'scripts/release-macos.sh',
              '#!/bin/sh\n[ "$#" = 1 ] && [ "$1" = --notarize ] || exit 97\n'
              'printf "STAGE macos %s, updates: %s\\n" "$*" '
              '"${DEWARPER_UPDATE_REPOSITORY-none} ${DEWARPER_UPDATE_PUBLIC_KEY-none}"\n',
              executable=True)
        self.tools = self.root / 'tools'
        self.tools.mkdir()
        for name in ('bash', 'dirname', 'basename', 'tr', 'date', 'uname', 'awk'):
            (self.tools / name).symlink_to(shutil.which(name))
        (self.tools / 'python3').symlink_to(sys.executable)
        write(self.tools / 'git', '''#!/bin/sh
case "$*" in
  *--git-common-dir) printf '%s/.git\\n' "$TEST_RELEASE_SOURCE" ;;
  'status --porcelain --untracked-files=no') ;;
  'rev-parse --short HEAD') printf 'fixture\\n' ;;
  *) exit 98 ;;
esac
''', executable=True)
        for name in ('cmake', 'ninja', 'makensis', '7zz'):
            self.forbid_execution(name)
        self.home = self.root / 'home'
        self.mount(self.root)
        self.environment = {**os.environ, 'PATH': str(self.tools), 'DW_DRY_RUN': '1',
                            'JOBS': '1', 'DEWARPER_BUILD_ROOT': str(self.root / 'build'),
                            'HOME': str(self.home),
                            'DEWARPER_SIGNING_IDENTITY': 'Developer ID Application: Check',
                            'DEWARPER_UPDATE_REPOSITORY': 'https://github.com/o/r',
                            'DEWARPER_UPDATE_PUBLIC_KEY': UpdaterChecks.KEY,
                            'TEST_RELEASE_SOURCE': str(self.source),
                            'TEST_UNEXPECTED_TOOL': str(self.root / 'unexpected-tool')}
        self.environment.pop('DEWARPER_COLIMA_PROFILE', None)

    def forbid_execution(self, name):
        write(self.tools / name,
              '#!/bin/sh\nprintf "%s\\n" "$0" >> "$TEST_UNEXPECTED_TOOL"\nexit 96\n',
              executable=True)

    def mount(self, folder):
        write(self.home / '.colima/dewarper-build/colima.yaml',
              f'cpu: 4\nmounts:\n  - location: {folder}\n    writable: true\n\ndiskImage: ""\n')

    def run_release(self, script, *arguments, expected=0):
        run = subprocess.run([str(self.tools / 'bash'),
                              str(self.source / 'scripts' / script), *arguments],
                             env=self.environment, capture_output=True, text=True, timeout=10)
        self.assertEqual(run.returncode, expected, run.stdout + run.stderr)
        self.assertFalse((self.root / 'unexpected-tool').exists())
        return run.stdout + run.stderr

    def checks(self, output):
        commands = [shlex.split(line[2:]) for line in output.splitlines()
                    if line.startswith('+ python3 packaging/windows/verify.py ')]
        found = {}
        for command in commands:
            arch = command[command.index('--arch') + 1]
            kind, option, extension = (('portable', '--archive', 'zip') if '--archive' in command
                                       else ('setup', '--installer', 'exe'))
            self.assertNotIn((arch, kind), found)
            self.assertEqual(command[command.index(option) + 1],
                             str(self.source / f'dist/dewarper-{self.version}-windows-{arch}-{kind}.{extension}'))
            self.assertIn('--work', command)
            self.assertNotIn('--build', command)
            found[arch, kind] = '--target-check-only' in command
        arches = {arch for arch, _ in found}
        for arch in arches:
            self.assertEqual(found[arch, 'portable'], found[arch, 'setup'])
        return {arch: found[arch, 'portable'] for arch in arches}

    def test_windows_target_checks_need_no_runtime_tools(self):
        output = self.run_release('release-windows.sh', '--target-check-only')
        self.assertEqual(self.checks(output), {'amd64': True, 'arm64': True})
        self.assertEqual(output.count('+ python3 packaging/windows/build-cross-app.py'), 4)
        self.assertEqual(output.count('+ python3 packaging/windows/package-cross.py'), 4)
        self.assertEqual(output.count('+ python3 packaging/appcast.py windows'), 1)
        for arch in ('amd64', 'arm64'):
            with self.subTest(arch=arch):
                output = self.run_release('release-windows.sh', arch, '--target-check-only')
                self.assertEqual(self.checks(output), {arch: True})

    def test_windows_archives_are_named_as_packaged(self):
        self.version = '10.20.30'
        write(self.source / 'VERSION', self.version + '\n')
        output = self.run_release('release-windows.sh', '--target-check-only')
        self.assertEqual(self.checks(output), {'amd64': True, 'arm64': True})
        label = subprocess.run([sys.executable, str(self.source / 'packaging/release_version.py')],
                               capture_output=True, text=True, check=True).stdout
        self.assertEqual(label, '10.20.30\n')

    def test_default_windows_runtime_checks_are_preserved(self):
        self.forbid_execution('wine')
        self.forbid_execution('magick')
        output = self.run_release('release-windows.sh')
        self.assertEqual(self.checks(output), {'amd64': False, 'arm64': True})

    def test_full_release_forwards_option_only_to_windows(self):
        output = self.run_release('release-all.sh', '--notarize', '--target-check-only')
        self.assertEqual(self.checks(output), {'amd64': True, 'arm64': True})
        self.assertIn('STAGE macos --notarize', output)
        self.assertIn('+ python3 packaging/macos/verify.py ', output)
        self.forbid_execution('wine')
        self.forbid_execution('magick')
        output = self.run_release('release-all.sh', '--notarize')
        self.assertEqual(self.checks(output), {'amd64': False, 'arm64': True})

    def test_unknown_flags_and_missing_notarization_are_rejected(self):
        for script in ('release-windows.sh', 'release-all.sh'):
            for flag in ('--skip-runtime', '--target-check-only=yes'):
                with self.subTest(script=script, flag=flag):
                    output = self.run_release(script, flag, expected=1)
                    self.assertIn('unknown argument', output)
                    self.assertNotIn('STAGE ', output)
                    self.assertEqual(self.checks(output), {})
        output = self.run_release('release-all.sh', '--target-check-only', expected=1)
        self.assertIn('pass --notarize', output)
        self.assertNotIn('STAGE ', output)

    def linux_tools(self):
        for name in ('colima', 'docker', 'lockf', 'timeout'):
            write(self.tools / name, '#!/bin/sh\nexit 0\n', executable=True)
        (self.tools / 'mkdir').symlink_to(shutil.which('mkdir'))

    def test_windows_tests_take_turns_with_their_wine_prefix(self):
        shutil.copy2(ROOT / 'scripts/check-windows.sh', self.source / 'scripts/check-windows.sh')
        write(self.tools / 'lockf', '#!/bin/sh\nprintf "LOCKF %s\\n" "$*"\n', executable=True)
        (self.tools / 'mkdir').symlink_to(shutil.which('mkdir'))
        environment = {**self.environment, 'DW_DRY_RUN': '0'}
        for arguments, locked in ((['amd64', '--test'], True), (['amd64'], False)):
            with self.subTest(arguments=arguments):
                run = subprocess.run([str(self.tools / 'bash'), str(self.source / 'scripts/check-windows.sh'),
                                      *arguments], env=environment, capture_output=True, text=True,
                                     timeout=10)
                output = run.stdout + run.stderr
                lock = self.root / 'build/windows-test/wine-prefix.lock'
                command = (f'LOCKF -k {lock} env DEWARPER_WINDOWS_TEST_LOCKED=1 bash '
                           f'{self.source}/scripts/check-windows.sh amd64 --test')
                self.assertEqual(command in output, locked, output)
                self.assertEqual(run.returncode, 0 if locked else 1, output)
                self.assertFalse((self.root / 'unexpected-tool').exists())

    def test_linux_check_and_selftest_compile_in_a_container_without_the_macs_folders(self):
        for name in ('check-linux.sh', 'gui-selftest.sh'):
            shutil.copy2(ROOT / 'scripts' / name, self.source / 'scripts' / name)
        self.linux_tools()
        self.environment['DEWARPER_TEST_PYTHON'] = str(self.tools / 'python3')
        for arguments, option, after in (
                (('check-linux.sh',), '-DBUILD_TESTING=ON', ['/work/build/autodewarp --version']),
                (('check-linux.sh', '--test'), '-DBUILD_TESTING=ON',
                 ['bash /work/source/scripts/linux-check-in-container.sh']),
                (('gui-selftest.sh', '--linux', '--build-only'), '-DDEWARPER_GUI_SELF_TEST=ON', [])):
            with self.subTest(arguments=arguments):
                output = self.run_release(*arguments)
                compiled, *runs = [line for line in output.splitlines() if line.startswith('+ docker run ')]
                self.assertIn(option, compiled.split())
                self.assertEqual([run.split(' dewarper-linux-check:arm64 ')[1] for run in runs], after)
                for line in (compiled, *runs):
                    self.assertNotIn('type=bind', line)

    def test_macos_archives_go_to_a_folder_named_from_the_callers(self):
        shutil.copy2(ROOT / 'scripts/release-macos.sh', self.source / 'scripts/release-macos.sh')
        for name in ('pkg-config', 'xcrun', 'codesign'):
            self.forbid_execution(name)
        caller = self.root / 'caller'
        caller.mkdir()
        run = subprocess.run([str(self.tools / 'bash'),
                              str(self.source / 'scripts/release-macos.sh'), '--adhoc',
                              '--dependencies', '--dist', 'archives'],
                             cwd=caller, env=self.environment, capture_output=True, text=True,
                             timeout=10)
        output = run.stdout + run.stderr
        self.assertEqual(run.returncode, 0, output)
        self.assertFalse((self.root / 'unexpected-tool').exists())
        build, = [shlex.split(line[2:]) for line in output.splitlines()
                  if line.startswith('+ env ')]
        archives, = [value.split('=', 1)[1] for value in build
                     if value.startswith('DEWARPER_MACOS_ARCHIVE_DIR=')]
        self.assertTrue(os.path.isabs(archives), archives)
        self.assertEqual(Path(archives).resolve(), (caller / 'archives').resolve())

    def test_a_trial_is_signed_ad_hoc_whatever_the_environment(self):
        shutil.copy2(ROOT / 'scripts/release-macos.sh', self.source / 'scripts/release-macos.sh')
        for name in ('pkg-config', 'xcrun', 'codesign'):
            self.forbid_execution(name)
        self.environment['DEWARPER_NOTARY_PROFILE'] = 'Notarize'
        output = self.run_release('release-macos.sh', '--adhoc', '--dependencies')
        build, = [shlex.split(line[2:]) for line in output.splitlines()
                  if line.startswith('+ env ')]
        self.assertIn('DEWARPER_SIGNING_IDENTITY=', build)
        self.assertIn('DEWARPER_NOTARY_PROFILE=', build)

    def test_a_release_without_a_signing_identity_stops_at_once(self):
        shutil.copy2(ROOT / 'scripts/release-macos.sh', self.source / 'scripts/release-macos.sh')
        del self.environment['DEWARPER_SIGNING_IDENTITY']
        for script in ('release-all.sh', 'release-macos.sh'):
            with self.subTest(script=script):
                output = self.run_release(script, '--notarize', expected=1)
                self.assertIn('set DEWARPER_SIGNING_IDENTITY', output)
                self.assertFalse([line for line in output.splitlines()
                                  if line.startswith('+ ') or 'STAGE' in line])

    def test_a_release_without_both_update_settings_stops_at_once(self):
        configured = self.environment
        for missing in (['DEWARPER_UPDATE_REPOSITORY'], ['DEWARPER_UPDATE_PUBLIC_KEY'],
                        ['DEWARPER_UPDATE_REPOSITORY', 'DEWARPER_UPDATE_PUBLIC_KEY']):
            with self.subTest(missing=missing):
                self.environment = {name: value for name, value in configured.items()
                                    if name not in missing}
                output = self.run_release('release-all.sh', '--notarize', expected=1)
                self.assertIn('or pass --no-updates', output)
                self.assertFalse([line for line in output.splitlines()
                                  if line.startswith('+ ') or 'STAGE' in line])
        self.environment = configured

    def test_the_keychain_is_asked_before_any_platform_builds(self):
        output = self.run_release('release-all.sh', '--notarize', '--target-check-only')
        check = output.index(f'+ python3 {self.source}/packaging/appcast.py check\n')
        self.assertLess(check, output.index('+ python3 packaging/windows/build-cross-app.py'))
        self.assertIn(f'STAGE macos --notarize, updates: https://github.com/o/r {UpdaterChecks.KEY}', output)
        output = self.run_release('release-all.sh', '--notarize', '--no-updates')
        self.assertNotIn('appcast.py check', output)
        self.assertIn('STAGE macos --notarize, updates: none none', output)

    def test_notarizing_without_an_identity_stops_before_building(self):
        script = self.source / 'packaging/macos/build-universal.sh'
        shutil.copy2(ROOT / 'packaging/macos/build-universal.sh', script)
        stage = self.root / 'stage'
        environment = {**self.environment, 'DEWARPER_NOTARY_PROFILE': 'Notarize',
                       'DEWARPER_MACOS_STAGE': str(stage)}
        del environment['DEWARPER_SIGNING_IDENTITY']
        run = subprocess.run([str(self.tools / 'bash'), str(script)], env=environment,
                             capture_output=True, text=True, timeout=10)
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertIn('DEWARPER_SIGNING_IDENTITY', run.stderr)
        self.assertFalse(stage.exists())


class FormatScriptChecks(unittest.TestCase):
    def test_files_are_named_from_the_callers_folder(self):
        with tempfile.TemporaryDirectory(prefix='dewarper-format-check-') as folder:
            caller = Path(folder)
            source = caller / 'sources/unformatted.cpp'
            write(source, 'int  main( ) {return 0;}\n')

            def run_format(*arguments):
                return subprocess.run(['bash', str(ROOT / 'scripts/format.sh'), *arguments,
                                       'sources/unformatted.cpp'], cwd=caller,
                                      capture_output=True, text=True, timeout=60)

            check = run_format('--check')
            if check.returncode == 77:
                self.skipTest('clang-format 23 is not installed')
            self.assertEqual(check.returncode, 1, check.stdout + check.stderr)
            run = run_format()
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertNotEqual(source.read_text(), 'int  main( ) {return 0;}\n')
            check = run_format('--check')
            self.assertEqual(check.returncode, 0, check.stdout + check.stderr)


class DawnOnnxRuntimeChecks(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location(
            'build_dawn_onnxruntime', ROOT / 'packaging/build-dawn-onnxruntime.py')
        self.script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.script)
        self.temporary = tempfile.TemporaryDirectory(prefix='dewarper-dawn-onnxruntime-')
        self.addCleanup(self.temporary.cleanup)
        self.build = Path(self.temporary.name).resolve()

    def test_link_line_gives_archives_in_order_and_system_libraries_by_name(self):
        line = shlex.split(
            ': && /usr/bin/c++ -O3 -DNDEBUG -arch arm64 -isysroot /SDK -mmacosx-version-min=11.0 '
            '-Wl,-search_paths_first CMakeFiles/dewarper_link_probe.dir/probe.cc.o '
            '-o dewarper_link_probe libonnxruntime_session.a _deps/dawn-build/src/dawn/libdawn_proc.a '
            '-framework Metal -Wl,-framework,IOKit /SDK/usr/lib/libiconv.tbd '
            'libonnxruntime_session.a -lpthread -pthread && :')
        entries = self.script.libraries_of(line, self.build)
        self.assertEqual(entries, [
            self.build / 'libonnxruntime_session.a',
            self.build / '_deps/dawn-build/src/dawn/libdawn_proc.a',
            '-framework Metal', '-framework IOKit', '-liconv',
            self.build / 'libonnxruntime_session.a', '-lpthread', '-pthread'])

    def test_a_toolchain_archive_is_named_not_copied(self):
        entries = self.script.libraries_of(
            ['clang++', 'probe.o', '-o', 'probe.exe', '/toolchain/lib/libws2_32.a', 'libonnx.a'],
            self.build)
        self.assertEqual(entries, ['-lws2_32', self.build / 'libonnx.a'])

    def test_onnxruntime_s_own_archives_leave_dawn_s_and_abseil_s_out(self):
        session = self.build / 'libonnxruntime_session.a'
        onnx = self.build / '_deps/onnx-build/libonnx.a'
        dawn = self.build / '_deps/dawn-build/src/dawn/native/libdawn_native.a'
        abseil = self.build / '_deps/abseil_cpp-build/absl/base/libabsl_base.a'
        entries = ['-framework Metal', session, dawn, onnx, abseil, '-lpthread']
        own = self.script.own_archives(self.build, entries)
        self.assertEqual(own, [session, onnx])
        prelinked = self.build / 'onnxruntime-prelinked/libonnxruntime_prelinked.a'
        self.assertEqual(self.script.isolated_list(entries, own, prelinked),
                         ['-framework Metal', prelinked, dawn, abseil, '-lpthread'])

    def test_windows_archives_must_not_name_eigen_or_the_cpp_api_as_the_programs_do(self):
        names = ['_ZN5Eigen8internal13gebp_kernelIffxEEv', '.refptr._ZN5Eigen8internal5cacheE',
                 '_ZNK3Ort9Exception4whatEv', '_ZTVN3Ort9ExceptionE',
                 '_ZN17onnxruntime_eigen8internal13gebp_kernelIffxEEv',
                 '_ZN15onnxruntime_ort6StatusD2Ev', '_ZN11onnxruntime8OrtValueC2Ev', 'OrtGetApiBase',
                 '_ZN8dewarper15EigenvalueSolveEv']
        self.assertEqual(self.script.unrenamed(names), names[:4])

    def test_a_failed_build_shows_its_errors_without_the_notes(self):
        lines = ['[1/9] Building CXX object a.o', 'FAILED: b.o', 'g++ -c b.cc',
                 'b.cc:3:1: note: parameter passing changed in GCC 10.1',
                 'b.cc:9:2: error: no member named x', '[2/9] Building CXX object c.o',
                 'c.cc:1:1: note: an error-free note of another step', 'ninja: build stopped']
        summary = self.script.failure_summary(lines)
        self.assertEqual(summary[:3], ['FAILED: b.o', 'b.cc:9:2: error: no member named x', '...'])
        self.assertEqual(summary[3:], lines)


class ModelsSupportChecks(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('models_support', ROOT / 'packaging/models_support.py')
        self.models = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.models)
        self.temporary = tempfile.TemporaryDirectory(prefix='dewarper-models-support-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.folder = self.root / 'models'
        self.folder.mkdir()
        self.pins = []
        for index, model in enumerate(['first', 'second']):
            data = bytes([index]) * 100000 + model.encode() * 30000
            (self.folder / (model + '.onnx')).write_bytes(data)
            self.pins.append((model, self.folder / (model + '.onnx'),
                              hashlib.sha256(data).hexdigest()))

    def build(self, ml='ON'):
        build = self.root / 'build'
        write(build / 'CMakeCache.txt', f'DEWARPER_ML:BOOL={ml}\n')
        return build

    def check(self, call, *arguments):
        with patch.object(self.models, 'models', side_effect=lambda build: (
                self.pins if self.models.cache_value(build, 'DEWARPER_ML') == 'ON' else [])), \
                contextlib.redirect_stdout(io.StringIO()):
            return call(*arguments)

    def test_a_program_must_compile_in_every_model(self):
        both = self.root / 'both'
        both.write_bytes(b'code' + b''.join(file.read_bytes() for _, file, _ in self.pins))
        one = self.root / 'one'
        one.write_bytes(b'code' + self.pins[0][1].read_bytes())
        self.assertTrue(self.check(self.models.require_embedded, self.build(), [both]))
        with self.assertRaisesRegex(RuntimeError, 'second'):
            self.check(self.models.require_embedded, self.build(), [both, one])

    def test_a_folder_must_hold_every_model_as_pinned(self):
        self.assertTrue(self.check(self.models.require_folder, self.build(), self.folder))
        (self.folder / 'second.onnx').write_bytes(b'another model')
        with self.assertRaisesRegex(RuntimeError, 'second'):
            self.check(self.models.require_folder, self.build(), self.folder)

    def test_a_build_without_the_models_passes(self):
        self.assertFalse(self.check(self.models.require_embedded, self.build('OFF'), []))
        self.assertFalse(self.check(self.models.require_folder, self.build('OFF'), self.folder))


class GpuSupportChecks(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('gpu_support', ROOT / 'packaging/gpu_support.py')
        self.gpu = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.gpu)
        self.temporary = tempfile.TemporaryDirectory(prefix='dewarper-gpu-support-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        kernels = b''.join((ROOT / name).read_bytes() + b'\0' for name in self.gpu.KERNELS)
        self.with_gpu = b'code' + kernels + b'more code'
        self.without_gpu = b'code rendering on the CPU alone'

    def build(self, value):
        build = self.root / ('build-' + value)
        write(build / 'CMakeCache.txt', f'DEWARPER_BUILD_GUI:BOOL=ON\nDEWARPER_GPU:BOOL={value}\n')
        return build

    def program(self, name, *architectures):
        data = architectures[0]
        if len(architectures) > 1:
            header = struct.pack('>II', 0xCAFEBABE, len(architectures))
            offset, parts = 4096, b''
            for part in architectures:
                header += struct.pack('>IIIII', 0, 0, offset + len(parts), len(part), 12)
                parts += part
            data = header.ljust(offset, b'\0') + parts
        path = self.root / name
        path.write_bytes(data)
        return path

    def require(self, build, programs):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.gpu.require_gpu(build, programs)

    def test_a_build_with_the_gpu_needs_it_in_every_program(self):
        build = self.build('ON')
        self.assertTrue(self.require(build, [
            self.program('thin', self.with_gpu),
            self.program('universal', self.with_gpu, self.with_gpu)]))
        for program in (self.program('cpu', self.without_gpu),
                        self.program('half', self.with_gpu, self.without_gpu)):
            with self.subTest(program=program.name), \
                    self.assertRaisesRegex(RuntimeError, 'has no GPU acceleration'):
                self.require(build, [self.program('thin', self.with_gpu), program])

    def test_a_build_without_the_gpu_needs_none(self):
        for value in ('OFF', '0', 'false'):
            with self.subTest(value=value):
                self.assertFalse(self.require(self.build(value),
                                              [self.program('cpu', self.without_gpu)]))

    def test_a_tree_that_does_not_record_the_option_is_refused(self):
        build = self.root / 'unconfigured'
        write(build / 'CMakeCache.txt', 'DEWARPER_BUILD_GUI:BOOL=ON\n')
        with self.assertRaisesRegex(RuntimeError, 'does not record DEWARPER_GPU'):
            self.require(build, [self.program('thin', self.with_gpu)])


class WindowsSdkDownloadChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='dewarper-windows-sdk-check-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for name in ('packaging/build_root.py', 'packaging/pinned_sources.py',
                     'packaging/windows/build-cross-sdk.py',
                     'packaging/windows/windows_targets.py'):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        tools = self.root / 'tools'
        write(tools / 'curl', '#!/bin/sh\n'
              'while [ $# -gt 0 ]; do\n'
              '    case "$1" in -o | --output) shift; printf "part of a file" > "$1" ;; esac\n'
              '    shift\n'
              'done\n'
              'exit "$TEST_CURL_EXIT"\n', executable=True)
        self.environment = {**os.environ, 'DEWARPER_WINDOWS_ARCH': 'amd64',
                            'PATH': str(tools) + os.pathsep + os.environ['PATH']}
        self.work = self.root / 'output/cross-build/windows-amd64'

    def build_sdk(self, curl_exit):
        run = subprocess.run([sys.executable, str(self.root / 'packaging/windows/build-cross-sdk.py')],
                             env={**self.environment, 'TEST_CURL_EXIT': str(curl_exit)},
                             capture_output=True, text=True, timeout=120)
        self.assertNotEqual(run.returncode, 0, run.stdout + run.stderr)
        return run.stdout + run.stderr

    def test_toolchain_download_is_kept_only_when_pinned(self):
        for curl_exit in (18, 0):
            with self.subTest(curl_exit=curl_exit):
                output = self.build_sdk(curl_exit)
                self.assertFalse((self.work / 'downloads/llvm-mingw.tar.xz').exists(), output)
                self.assertFalse((self.work / 'toolchain').exists(), output)
        self.assertIn('Checksum mismatch', output)

    def set_aside(self, stamp):
        for name in ('sdk', 'build'):
            write(self.work / name / 'kept.txt', name + ' of hours of work\n')
        if stamp is not None:
            write(self.work / 'windows-target.json', stamp)
        output = self.build_sdk(18)
        for name in ('sdk', 'build'):
            aside, = self.work.glob(name + '.superseded-*')
            self.assertEqual((aside / 'kept.txt').read_text(), name + ' of hours of work\n')
            self.assertEqual(list((self.work / name).iterdir()), [], output)
            self.assertIn(str(aside), output)

    def test_an_sdk_without_a_target_stamp_is_moved_aside(self):
        self.set_aside(None)

    def test_an_sdk_with_an_unreadable_target_stamp_is_moved_aside(self):
        self.set_aside('not a target record\n')

    def test_source_downloads_are_kept_and_unpacked_only_when_pinned(self):
        write(self.work / 'toolchain/bin/x86_64-w64-mingw32-clang++', 'fixture', executable=True)
        for curl_exit in (18, 0):
            with self.subTest(curl_exit=curl_exit):
                output = self.build_sdk(curl_exit)
                self.assertEqual(list((self.work / 'downloads').glob('*.tar')), [], output)
                self.assertEqual(list((self.work / 'sources').iterdir()), [], output)
        self.assertIn('Checksum mismatch', output)


class MacosSdkDownloadChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='dewarper-macos-sdk-check-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for name in ('packaging/pinned_sources.py', 'packaging/macos/build-codecs.py',
                     'packaging/macos/build-support.py', 'packaging/macos/codec-sources.json',
                     'packaging/macos/deployment_targets.py', 'packaging/macos/linkage.py'):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        tools = self.root / 'tools'
        write(tools / 'curl', '#!/bin/sh\n'
              'while [ $# -gt 0 ]; do\n'
              '    case "$1" in -o | --output) shift; printf "part of a file" > "$1" ;; esac\n'
              '    shift\n'
              'done\n'
              'exit "$TEST_CURL_EXIT"\n', executable=True)
        self.environment = {**os.environ, 'DEWARPER_MACOS_ARCH': 'arm64',
                            'PATH': str(tools) + os.pathsep + os.environ['PATH']}
        self.environment.pop('DEWARPER_MACOS_LINKAGE', None)

    def check(self, script, *arguments, archives, unpacked):
        for curl_exit in (18, 0):
            with self.subTest(script=script, curl_exit=curl_exit):
                run = subprocess.run([sys.executable, str(self.root / 'packaging/macos' / script),
                                      *arguments],
                                     env={**self.environment, 'TEST_CURL_EXIT': str(curl_exit)},
                                     capture_output=True, text=True, timeout=120)
                output = run.stdout + run.stderr
                self.assertNotEqual(run.returncode, 0, output)
                self.assertTrue(any(archives.glob('*.download')) or curl_exit == 0, output)
                self.assertEqual(sorted(p.name for p in archives.glob('*.tar*')
                                        if not p.name.endswith('.download')), [], output)
                self.assertEqual([p for p in unpacked.rglob('*') if p.is_dir()], [], output)

    def test_codec_sources_are_kept_and_unpacked_only_when_pinned(self):
        sources = self.root / 'output/dependency-sources/macos-codecs'
        self.check('build-codecs.py', 'libdeflate', archives=sources, unpacked=sources)

    def test_support_sources_are_kept_and_unpacked_only_when_pinned(self):
        sources = self.root / 'output/dependency-sources'
        self.check('build-support.py', '--only', 'gflags', archives=sources,
                   unpacked=sources / 'unpacked')

    def test_sdk_libraries_are_found_before_frameworks(self):
        for script in ('build-codecs.py', 'build-support.py'):
            with self.subTest(script=script):
                self.assertIn('"-DCMAKE_FIND_FRAMEWORK=LAST"',
                              (ROOT / 'packaging/macos' / script).read_text())


def load(name, path):
    specification = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


class UpdaterChecks(unittest.TestCase):
    KEY = 'pXAx0wfi8kGbeQln11+V4R3tCepSuLXeo7LkOeudc/U='
    FEED = 'https://raw.githubusercontent.com/owner/name/master/updates/appcast-macos.xml'

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='dewarper-updater-check-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    @unittest.skipUnless(shutil.which('cmake'), 'CMake required')
    def test_a_feed_must_be_https(self):
        write(self.root / 'source/CMakeLists.txt',
              'cmake_minimum_required(VERSION 3.20)\nproject(updates LANGUAGES NONE)\n'
              f'include("{ROOT / "cmake/Updater.cmake"}")\n'
              'dewarper_https_url(DEWARPER_UPDATE_PRERELEASE_FEED_URL "${FEED}")\n')
        for index, (feed, accepted) in enumerate(((self.FEED, True), ('', False),
                                                  ('http://example.com/appcast.xml', False),
                                                  (self.FEED + '"<x>', False))):
            with self.subTest(feed=feed):
                run = subprocess.run(['cmake', '-S', str(self.root / 'source'),
                                      '-B', str(self.root / f'https-{index}'), f'-DFEED={feed}'],
                                     capture_output=True, text=True, timeout=60)
                self.assertEqual(run.returncode == 0, accepted, run.stderr)

    @unittest.skipUnless(shutil.which('cmake'), 'CMake required')
    def test_a_build_updates_only_with_an_https_feed_and_its_key(self):
        cases = {('', ''): 'OFF', (self.FEED, self.KEY): 'ON', (self.FEED, ''): None,
                 ('', self.KEY): None, ('http://example.com/appcast.xml', self.KEY): None,
                 (self.FEED, self.KEY[4:]): None, (self.FEED + '"<x>', self.KEY): None}
        write(self.root / 'source/CMakeLists.txt',
              'cmake_minimum_required(VERSION 3.20)\nproject(updates LANGUAGES NONE)\n'
              f'include("{ROOT / "cmake/Updater.cmake"}")\n'
              'dewarper_update_settings("${FEED}" "${KEY}" updates)\n'
              'message(STATUS "updates: ${updates}")\n')
        for index, ((feed, key), expected) in enumerate(cases.items()):
            with self.subTest(feed=feed, key=key):
                run = subprocess.run(['cmake', '-S', str(self.root / 'source'),
                                      '-B', str(self.root / f'build-{index}'),
                                      f'-DFEED={feed}', f'-DKEY={key}'],
                                     capture_output=True, text=True, timeout=60)
                if expected:
                    self.assertIn(f'updates: {expected}', run.stdout, run.stderr)
                else:
                    self.assertNotEqual(run.returncode, 0, run.stdout)

    def app_archive(self, info):
        archive = self.root / 'dist/dewarper-1.0.1-macos-universal.zip'
        archive.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive, 'w') as package:
            package.writestr('Dewarper.app/Contents/Info.plist', plistlib.dumps(info))
        return archive

    REPOSITORY = 'https://github.com/o/r'
    SPARKLE = '{http://www.andymatuschak.org/xml-namespaces/sparkle}'

    def appcast(self, platform, version, environment=None, previous=None, published=None):
        appcast = load('appcast', 'packaging/appcast.py')
        signatures = iter(f'signature{index}' for index in range(10))
        environment = {'DEWARPER_UPDATE_PUBLIC_KEY': self.KEY,
                       'DEWARPER_UPDATE_REPOSITORY': self.REPOSITORY,
                       **(environment if environment is not None else {})}
        with patch.object(appcast, 'release_version', return_value=version), \
                patch.object(appcast, 'check_key') as check, \
                patch.object(appcast, 'signature', side_effect=lambda path: {
                    appcast.tag('edSignature'): next(signatures),
                    'length': str(path.stat().st_size)}), \
                patch.object(appcast, 'published', side_effect=lambda url: (published or {}).get(url)), \
                patch.dict(os.environ, {}, clear=False), \
                patch.object(sys, 'argv', ['appcast.py', platform, '--dist', str(self.root / 'dist'),
                                           *(['--previous', str(previous)] if previous else [])]):
            for name in ('DEWARPER_UPDATE_PUBLIC_KEY', 'DEWARPER_UPDATE_REPOSITORY',
                         'DEWARPER_RELEASE_NOTES'):
                os.environ.pop(name, None)
            os.environ.update({name: value for name, value in environment.items() if value})
            with contextlib.redirect_stdout(io.StringIO()):
                appcast.main()
        return check

    def listed(self, name):
        return [(item.findtext(self.SPARKLE + 'shortVersionString'), item.findtext(self.SPARKLE + 'channel'))
                for item in ElementTree.parse(self.root / 'dist' / name).findall('channel/item')]

    def macos_release(self, version, build):
        self.app_archive({'CFBundleShortVersionString': version.partition('-')[0],
                          'CFBundleVersion': build, 'LSMinimumSystemVersion': '11.0'})
        (self.root / 'dist/dewarper-1.0.1-macos-universal.zip').rename(
            self.root / f'dist/dewarper-{version}-macos-universal.zip')

    def windows_release(self, version):
        for arch in ('amd64', 'arm64'):
            write(self.root / f'dist/dewarper-{version}-windows-{arch}-setup.exe', arch)

    def published_appcast(self, *versions, channel=None):
        items = ''.join(f'<item><sparkle:version>{version}</sparkle:version><sparkle:shortVersionString>'
                        f'{version}</sparkle:shortVersionString>'
                        + (f'<sparkle:channel>{channel}</sparkle:channel>' if channel else '') + '</item>'
                        for version in versions)
        return ('<?xml version="1.0"?><rss version="2.0" xmlns:sparkle='
                '"http://www.andymatuschak.org/xml-namespaces/sparkle"><channel><title>Dewarper</title>'
                + items + '</channel></rss>').encode()

    def test_no_appcast_without_a_key_and_a_repository(self):
        self.macos_release('1.0.1', '202612052130')
        for environment in ({'DEWARPER_UPDATE_REPOSITORY': ''}, {'DEWARPER_UPDATE_PUBLIC_KEY': ''}):
            with self.subTest(environment=environment):
                self.appcast('macos', '1.0.1', environment).assert_not_called()
                self.assertFalse((self.root / 'dist/appcast-macos.xml').exists())

    def test_the_release_check_signs_with_the_keychain_key(self):
        appcast = load('appcast', 'packaging/appcast.py')
        environment = {'DEWARPER_UPDATE_PUBLIC_KEY': self.KEY,
                       'DEWARPER_UPDATE_REPOSITORY': self.REPOSITORY}
        with patch.object(appcast, 'check_key') as check, \
                patch.object(appcast, 'signature') as sign, \
                patch.dict(os.environ, environment), patch.object(sys, 'argv', ['appcast.py', 'check']):
            appcast.main()
            check.assert_called_once_with(self.KEY)
            signed, = sign.call_args.args
            self.assertFalse(signed.exists())
            os.environ['DEWARPER_UPDATE_REPOSITORY'] = 'https://example.com/o/r'
            with self.assertRaises(SystemExit):
                appcast.main()

    def test_the_repository_must_be_on_github(self):
        self.macos_release('1.0.1', '202612052130')
        with self.assertRaises(SystemExit):
            self.appcast('macos', '1.0.1', {'DEWARPER_UPDATE_REPOSITORY': 'https://example.com/o/r'})

    def test_a_macos_release_comes_first_before_the_published_items(self):
        self.macos_release('1.0.1', '202612052130')
        notes = self.root / 'notes.html'
        notes.write_text('<p>Faster exports.</p>')
        feed = 'https://raw.githubusercontent.com/o/r/master/updates/appcast-macos.xml'
        published = {feed: self.published_appcast('1.0.1-rc.1', channel='beta')
                     .replace(b'</channel>', self.published_appcast('1.0.0').split(b'<title>Dewarper</title>')[1]
                              .split(b'</channel>')[0] + b'</channel>')}
        self.appcast('macos', '1.0.1', {'DEWARPER_RELEASE_NOTES': str(notes)},
                     published=published).assert_called_once_with(self.KEY)
        self.assertEqual(self.listed('appcast-macos.xml'),
                         [('1.0.1', None), ('1.0.1-rc.1', 'beta'), ('1.0.0', None)])
        item = ElementTree.parse(self.root / 'dist/appcast-macos.xml').find('channel/item')
        self.assertEqual(item.findtext(self.SPARKLE + 'version'), '202612052130')
        self.assertEqual(item.findtext('description'), '<p>Faster exports.</p>')
        self.assertEqual(item.findtext(self.SPARKLE + 'fullReleaseNotesLink'),
                         f'{self.REPOSITORY}/releases/tag/v1.0.1')
        self.assertEqual(item.find('enclosure').get('url'), f'{self.REPOSITORY}/releases/download/v1.0.1/'
                                                            'dewarper-1.0.1-macos-universal.zip')

    def test_a_macos_prerelease_is_on_the_beta_channel_of_the_one_appcast(self):
        self.macos_release('1.1.0-beta.1', '202701020304')
        previous = self.root / 'published'
        write(previous / 'appcast-macos.xml', self.published_appcast('1.0.1').decode())
        self.appcast('macos', '1.1.0-beta.1', previous=previous)
        self.assertEqual(self.listed('appcast-macos.xml'), [('1.1.0-beta.1', 'beta'), ('1.0.1', None)])

    def test_a_windows_release_goes_in_both_appcasts_with_each_architecture_its_installer(self):
        self.windows_release('1.0.1')
        self.appcast('windows', '1.0.1')
        for name in ('appcast-windows.xml', 'appcast-windows-beta.xml'):
            with self.subTest(name=name):
                item, = ElementTree.parse(self.root / 'dist' / name).findall('channel/item')
                self.assertEqual(item.findtext(self.SPARKLE + 'version'), '1.0.1')
                self.assertIsNone(item.find(self.SPARKLE + 'channel'))
                enclosures = {enclosure.get(self.SPARKLE + 'os'):
                              (enclosure.get('url'), enclosure.get(self.SPARKLE + 'installerArguments'))
                              for enclosure in item.findall('enclosure')}
                downloads = f'{self.REPOSITORY}/releases/download/v1.0.1/'
                self.assertEqual(enclosures, {
                    'windows-x64': (downloads + 'dewarper-1.0.1-windows-amd64-setup.exe', '/UPDATE'),
                    'windows-arm64': (downloads + 'dewarper-1.0.1-windows-arm64-setup.exe', '/UPDATE')})

    def test_a_windows_prerelease_goes_in_the_beta_appcast_alone(self):
        self.windows_release('1.1.0-beta.1')
        feeds = 'https://raw.githubusercontent.com/o/r/master/updates/'
        published = {feeds + 'appcast-windows.xml': self.published_appcast('1.0.1'),
                     feeds + 'appcast-windows-beta.xml': self.published_appcast('1.0.1', '1.0.1-rc.1')}
        self.appcast('windows', '1.1.0-beta.1', published=published)
        self.assertEqual(self.listed('appcast-windows.xml'), [('1.0.1', None)])
        self.assertEqual(self.listed('appcast-windows-beta.xml'),
                         [('1.1.0-beta.1', None), ('1.0.1', None), ('1.0.1-rc.1', None)])

    def test_the_first_appcasts_start_empty_and_a_second_run_replaces_its_item(self):
        self.windows_release('1.1.0-beta.1')
        for _ in range(2):
            self.appcast('windows', '1.1.0-beta.1')
            self.assertEqual(self.listed('appcast-windows.xml'), [])
            self.assertEqual(self.listed('appcast-windows-beta.xml'), [('1.1.0-beta.1', None)])

    def test_an_archive_link_must_stay_inside_its_folder(self):
        pinned = load('pinned_sources', 'packaging/pinned_sources.py')
        self.assertTrue(pinned._stays_inside(PurePosixPath('a/b/link'), '../c'))
        self.assertTrue(pinned._stays_inside(PurePosixPath('Framework/Headers'), 'Versions/Current/Headers'))
        self.assertFalse(pinned._stays_inside(PurePosixPath('a/link'), '../../c'))


class WindowsLinkageChecks(unittest.TestCase):
    def test_the_installed_programs_have_an_sdk_and_a_build_of_their_own(self):
        targets = load('windows_targets', 'packaging/windows/windows_targets.py')
        root = Path(tempfile.gettempdir())
        with patch.dict(os.environ, {'DEWARPER_WINDOWS_LINKAGE': 'shared'}):
            self.assertEqual(targets.sdk_directory(root, 'arm64').name, 'windows-arm64-shared')
            self.assertEqual(targets.build_directory('arm64').name, 'build-windows-arm64-installed')
        with patch.dict(os.environ, {'DEWARPER_WINDOWS_LINKAGE': 'static'}):
            self.assertEqual(targets.sdk_directory(root, 'arm64').name, 'windows-arm64')
            self.assertEqual(targets.build_directory('arm64').name, 'build-windows-arm64')
        with patch.dict(os.environ, {'DEWARPER_WINDOWS_LINKAGE': 'dynamic'}), \
                self.assertRaises(SystemExit):
            targets.linkage()


class InstallerMessageChecks(unittest.TestCase):
    INSTALLER = ROOT / 'packaging/windows/installer.nsi'
    RUNNING = '%1$s is running from %2$s. Quit it, then run Setup again.'
    GERMAN = {RUNNING: '%1$s läuft aus %2$s: beenden, dann Setup erneut starten ($).'}

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='dewarper-installer-messages-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.strings = load('platform_strings', 'po/platform_strings.py')

    def messages(self, language_files):
        with patch.object(self.strings, 'languages', return_value=['de']), \
                patch.object(self.strings, 'translations',
                             side_effect=lambda language: self.GERMAN):
            self.strings.nsis(language_files, self.root / 'messages.nsh')
        return (self.root / 'messages.nsh').read_text().splitlines()

    def test_the_installer_says_nothing_in_english_alone(self):
        shown = re.findall(r'MessageBox \S+ ("[^"]*")', self.INSTALLER.read_text())
        self.assertEqual(len(shown), 4)
        self.assertEqual([text for text in shown if not re.fullmatch(r'"\$\([^)]+\)"', text)], [])

    def test_each_language_has_its_pages_and_every_message(self):
        for name, code in (('English', 1033), ('German', 1031), ('Greek', 1032)):
            write(self.root / f'languages/{name}.nlf', f"# Header, don't edit\nNLF v6\n# Language ID\n{code}\n")
        lines = self.messages(self.root / 'languages')
        self.assertEqual([line for line in lines if line.startswith('!')],
                         ['!insertmacro MUI_LANGUAGE "English"', '!insertmacro MUI_LANGUAGE "German"'])
        defined = [line for line in lines if line.startswith('LangString ')]
        self.assertEqual(len(defined), 2 * len(self.strings.INSTALLER_MESSAGES))
        self.assertIn('LangString RunningWhenInstalling 1031 "$R0 läuft aus $INSTDIR: beenden, '
                      'dann Setup erneut starten ($$)."', defined)
        self.assertIn('LangString NeedsWindows10 1031 "Dewarper needs Windows 10 or later."', defined)
        for name in self.strings.INSTALLER_MESSAGES:
            self.assertIn(f'$({name})', self.INSTALLER.read_text().replace(
                '$(${MESSAGE})', ' '.join(f'$({name})' for name in ('RunningWhenInstalling',
                                                                    'RunningWhenUninstalling'))))

    @unittest.skipUnless(shutil.which('makensis'), 'NSIS required')
    def test_the_installer_builds_with_every_language_and_no_warning(self):
        defined = subprocess.check_output(['makensis', '-HDRINFO'], text=True)
        language_files = Path(re.search(r'\bNSISDIR=([^,\n]+)', defined)[1]) / 'Contrib/Language files'
        self.messages(language_files)
        write(self.root / 'stage/dewarper.exe', 'program')
        write(self.root / 'files.nsh', '!macro INSTALLED_FILES HANDLE\n'
              '  FileWrite ${HANDLE} "dewarper.exe$\\r$\\n"\n!macroend\n')
        output = self.root / 'dewarper-1.0.0-windows-amd64-setup.exe'
        run = subprocess.run(['makensis', '-V2', '-WX', '-INPUTCHARSET', 'UTF8', '-DVERSION=1.0.0',
                              '-DNUMERIC_VERSION=1.0.0.0', '-DARCH=amd64',
                              f'-DSTAGE={self.root / "stage"}', f'-DOUTPUT={output}',
                              f'-DFILES={self.root / "files.nsh"}',
                              f'-DMESSAGES={self.root / "messages.nsh"}', str(self.INSTALLER)],
                             env=dict(os.environ, LC_ALL='en_US.UTF-8'), capture_output=True,
                             text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertTrue(output.is_file())


if __name__ == '__main__':
    unittest.main()
