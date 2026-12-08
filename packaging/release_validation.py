from __future__ import annotations

from pathlib import Path
import plistlib
import struct
import xml.etree.ElementTree as ElementTree
import zipfile

from release_version import build_number, numeric_version, prerelease

APPCASTS = ('appcast-macos.xml', 'appcast-windows.xml', 'appcast-windows-beta.xml')
SPARKLE = '{http://www.andymatuschak.org/xml-namespaces/sparkle}'


def windows_machine(binary: bytes, arch: str) -> None:
    if binary[:2] != b'MZ' or len(binary) < 64:
        raise RuntimeError('Invalid Windows executable')
    offset, = struct.unpack_from('<I', binary, 60)
    if binary[offset:offset + 4] != b'PE\0\0':
        raise RuntimeError('Missing PE header')
    machine, = struct.unpack_from('<H', binary, offset + 4)
    if machine != {'amd64': 0x8664, 'arm64': 0xaa64}[arch]:
        raise RuntimeError(f'Windows executable has the wrong architecture for {arch}')


def nsis_installer(path: Path) -> None:
    data = path.read_bytes()
    if data[:2] != b'MZ' or b'NullsoftInst' not in data:
        raise RuntimeError(f'Not an NSIS installer: {path.name}')


def audit_appcasts(directory: Path, version: str) -> None:
    windows = {'windows-x64': f'dewarper-{version}-windows-amd64-setup.exe',
               'windows-arm64': f'dewarper-{version}-windows-arm64-setup.exe'}
    archives = {APPCASTS[0]: ({'': f'dewarper-{version}-macos-universal.zip'}, True),
                APPCASTS[1]: (windows, not prerelease(version)), APPCASTS[2]: (windows, True)}
    if (directory / APPCASTS[1]).is_file() != (directory / APPCASTS[2]).is_file():
        raise RuntimeError(f'{APPCASTS[1]} and {APPCASTS[2]} go together')
    for name, (expected, offered) in archives.items():
        if not (directory / name).is_file():
            continue
        items = ElementTree.parse(directory / name).getroot().findall('channel/item')
        offers = [{enclosure.get(SPARKLE + 'os', ''): enclosure for enclosure in item.findall('enclosure')}
                  for item in items]
        listed = [index for index, enclosures in enumerate(offers) if any(
            enclosure.get('url', '').endswith('/' + archive)
            for enclosure in enclosures.values() for archive in expected.values())]
        if not offered:
            if listed:
                raise RuntimeError(f'{name} offers the pre-release {version}')
            continue
        if listed != [0] or set(offers[0]) != set(expected):
            raise RuntimeError(f'{name} does not offer this release first')
        if name == APPCASTS[0] and (items[0].findtext(SPARKLE + 'channel') == 'beta') != prerelease(version):
            raise RuntimeError(f'{name} puts {version} on the wrong channel')
        for system, archive in expected.items():
            enclosure = offers[0][system]
            if (not enclosure.get('url', '').endswith('/' + archive)
                    or not enclosure.get(SPARKLE + 'edSignature')
                    or enclosure.get('length') != str((directory / archive).stat().st_size)):
                raise RuntimeError(f'{name} offers {archive} unsigned, at another length or address')


def audit_updater(info: dict, names: set[str]) -> None:
    feed, key = info.get('SUFeedURL'), info.get('SUPublicEDKey')
    if bool(feed) != bool(key):
        raise RuntimeError('The macOS app names a feed without its key, or a key without its feed')
    if feed and not str(feed).startswith('https://'):
        raise RuntimeError(f'The macOS app updates from a feed that is not https: {feed}')
    sparkle = 'Dewarper.app/Contents/Frameworks/Sparkle.framework/Versions/B/'
    if sparkle + 'Sparkle' not in names:
        raise RuntimeError('The macOS app has no Sparkle framework')
    if any(name.startswith(sparkle + 'XPCServices') for name in names):
        raise RuntimeError("The macOS app's Sparkle keeps the XPC services only a sandbox needs")


def audit_identities(directory: Path, version: str, epoch: int | None) -> None:
    with zipfile.ZipFile(directory / f'dewarper-{version}-macos-universal.zip') as package:
        info = plistlib.loads(package.read('Dewarper.app/Contents/Info.plist'))
        audit_updater(info, set(package.namelist()))
        if info.get('CFBundleShortVersionString') != numeric_version(version):
            raise RuntimeError('macOS bundle version differs from the release')
        if epoch is not None and info.get('CFBundleVersion') != build_number(epoch):
            raise RuntimeError('macOS bundle build number is not the source commit time')
    for arch in ('amd64', 'arm64'):
        with zipfile.ZipFile(directory / f'dewarper-{version}-windows-{arch}-portable.zip') as package:
            for name in ('autodewarp.exe', 'autodewarp-batch.exe', 'dewarper.exe'):
                windows_machine(package.read(name), arch)
        nsis_installer(directory / f'dewarper-{version}-windows-{arch}-setup.exe')
    audit_appcasts(directory, version)
