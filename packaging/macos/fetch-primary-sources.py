#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

project = Path(__file__).resolve().parents[2]
archives = project / 'output/dependency-sources'
unpacked = archives / 'unpacked'
unpacked.mkdir(parents=True, exist_ok=True)
sources = [
    ('opencv-5.0.0', 'tar.gz', 'https://github.com/opencv/opencv/archive/refs/tags/5.0.0.tar.gz',
     'b0528f5a1d379d59d4701cb28c36e22214cc51cf64594e5b56f2d3e6c0233095'),
    ('ceres-solver-2.2.0', 'tar.gz', 'https://github.com/ceres-solver/ceres-solver/archive/refs/tags/2.2.0.tar.gz',
     '12efacfadbfdc1bbfa203c236e96f4d3c210bed96994288b3ff0c8e7c6f350d4'),
    ('ImageMagick-7.1.2-31', 'tar.gz', 'https://github.com/ImageMagick/ImageMagick/archive/refs/tags/7.1.2-31.tar.gz',
     '34d9cc3acddc3e3c429d23af60eda5ceaac477a8b296ddb9469f773f44a80a5f'),
    ('libheif-1.23.4', 'tar.gz', 'https://github.com/strukturag/libheif/releases/download/v1.23.4/libheif-1.23.4.tar.gz',
     'd0c02b4b0e978f34a1974b6f3eea7975a537bf7a9195ffeea38e7242ff316fdd'),
    ('wxWidgets-3.3.3', 'tar.bz2', 'https://github.com/wxWidgets/wxWidgets/releases/download/v3.3.3/wxWidgets-3.3.3.tar.bz2',
     '81b09d6dd9f1ed9301f8c55a968a488d0491f264dc2bab19a7e407ac67009482'),
]
manifest = []
for folder, extension, url, expected in sources:
    archive = archives / f'{folder}.{extension}'
    if not archive.exists() and folder.startswith('wxWidgets'):
        cached = project / 'output/cross-build/windows-amd64/downloads/wxwidgets.tar'
        if cached.exists() and hashlib.sha256(cached.read_bytes()).hexdigest() == expected:
            shutil.copy2(cached, archive)
    if not archive.exists():
        temporary = archive.with_suffix(archive.suffix + '.download')
        subprocess.run(['curl', '--fail', '--location', '--retry', '2', url,
                        '--output', str(temporary)], check=True)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
            raise SystemExit(f'Source checksum mismatch: {url}')
        temporary.replace(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise SystemExit(f'Source checksum mismatch: {archive}')
    source = unpacked / folder
    if not source.is_dir():
        with tarfile.open(archive) as package:
            for entry in package.getmembers():
                destination = (unpacked / entry.name).resolve()
                if not destination.is_relative_to(unpacked.resolve()):
                    raise SystemExit(f'Unsafe archive member: {entry.name}')
                if entry.issym() or entry.islnk():
                    base = destination.parent if entry.issym() else unpacked
                    if not (base / entry.linkname).resolve().is_relative_to(unpacked.resolve()):
                        raise SystemExit(f'Unsafe archive link: {entry.name}')
            package.extractall(unpacked)
        if not source.is_dir():
            raise SystemExit(f'Unexpected archive root: {archive}')
    manifest.append({'name': folder, 'url': url, 'sha256': expected,
                     'archive': str(archive), 'source_root': str(source)})
ceres = unpacked / 'ceres-solver-2.2.0/CMakeLists.txt'
ceres.write_text(ceres.read_text().replace('find_package(Eigen3 3.3 REQUIRED)',
                                         'find_package(Eigen3 REQUIRED NO_MODULE)'))
(archives / 'macos-primary-sources.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(f'{len(manifest)} verified source archives available')
