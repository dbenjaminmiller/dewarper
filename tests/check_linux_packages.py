#!/usr/bin/env python3
import importlib.util
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    'source_packages', ROOT / 'packaging/linux/source-packages.py')
packages = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packages)


class LinuxPackageChecks(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='dewarper-linux-packages-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def copy_packaging(self):
        folder = self.root / 'packages'
        shutil.copytree(packages.PACKAGES, folder)
        patched = mock.patch.object(packages, 'PACKAGES', folder)
        patched.start()
        self.addCleanup(patched.stop)
        return folder

    def test_packaging_names_the_versions_it_builds(self):
        self.assertEqual({path.name for path in packages.PACKAGES.iterdir()}, set(packages.NAMES))
        for name in packages.NAMES:
            with self.subTest(package=name):
                version, revision = packages.versions(name)
                self.assertTrue(version and revision)

    def test_a_version_left_behind_stops_the_packages(self):
        folder = self.copy_packaging()
        changelog = folder / 'dewarper/debian/changelog'
        changelog.write_text(changelog.read_text().replace('(', '(9.', 1))
        with self.assertRaisesRegex(SystemExit, 'different versions'):
            packages.versions('dewarper')
        spec_file = folder / 'dewarper/dewarper.spec'
        version = changelog.read_text().split('(')[1].split('-')[0]
        spec_file.write_text(spec_file.read_text().replace(version[2:], version, 1))
        with self.assertRaisesRegex(SystemExit, 'packaging is for ' + version):
            packages.versions('dewarper')

    def test_descriptions_are_the_same_in_both_formats(self):
        for name in packages.NAMES:
            with self.subTest(package=name):
                control = (packages.PACKAGES / name / 'debian/control').read_text()
                recipe = (packages.PACKAGES / name / f'{name}.spec').read_text()
                described = re.findall(r'^Summary: +(.+)|^%description.*\n((?:.+\n)+)', recipe, re.MULTILINE)
                texts = [field.split('\n\n')[0].split('\n', 1)
                         for field in control.split('\nDescription: ')[1:]]
                self.assertEqual([summary for summary, _ in texts],
                                 [summary for summary, _ in described if summary])
                self.assertEqual([text.replace('\n ', '\n').strip() for _, text in texts],
                                 [text.strip() for _, text in described if text])

    @unittest.skipUnless(shutil.which('dpkg-source') and shutil.which('dpkg-genchanges'), 'dpkg required')
    def test_each_ubuntu_release_gets_its_unsigned_upload(self):
        archive = self.root / 'dewarper-1.0.0.tar.gz'
        packages.public_source.write_archive(archive, 'dewarper-1.0.0', {'VERSION': (b'1.0.0\n', 0o644)}, 1)
        packages.make_deb('dewarper', '1.0.0', '1', archive, self.root)
        folder = self.root / 'ppa/dewarper'
        for series in packages.SERIES:
            with self.subTest(series=series):
                stem = f'dewarper_1.0.0-1~{series}1'
                changes = (folder / f'{stem}_source.changes').read_text()
                self.assertIn(f'\nDistribution: {series}\n', changes)
                self.assertNotIn('BEGIN PGP', changes + (folder / f'{stem}.dsc').read_text())
                self.assertEqual('orig.tar.gz' in changes, series == packages.SERIES[0])
                with tarfile.open(folder / f'{stem}.debian.tar.xz') as debian:
                    control = debian.extractfile('debian/control').read().decode()
                self.assertEqual('libwxgtk3.0-gtk3-dev' in control, series == 'jammy')


if __name__ == '__main__':
    unittest.main()
