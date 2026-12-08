#!/usr/bin/env python3
import hashlib
import shutil
import stat
import subprocess
import tarfile
import zipfile
from pathlib import Path, PurePosixPath


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def download(url, destination, expected):
    destination = Path(destination)
    if destination.exists() and sha256(destination) == expected:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + '.download')
    subprocess.run(['curl', '--fail', '--location', '--retry', '2', '--silent', '--show-error',
                    url, '--output', str(temporary)], check=True)
    actual = sha256(temporary)
    if actual != expected:
        temporary.unlink()
        raise SystemExit(f'Checksum mismatch: {url} (SHA-256 {actual}, pinned {expected})')
    temporary.replace(destination)
    return destination


def _member_name(name, strip):
    parts = PurePosixPath(name).parts
    if name.startswith('/') or '..' in parts:
        raise SystemExit(f'Unsafe archive member: {name}')
    parts = parts[strip:]
    return PurePosixPath(*parts) if parts else None


def _stays_inside(link, target):
    depth = len(PurePosixPath(link).parts) - 1
    for part in PurePosixPath(target).parts:
        depth += -1 if part == '..' else 0 if part == '.' else 1
        if depth < 0:
            return False
    return True


def extract(archive, directory, strip=1, skip=()):
    archive, directory = Path(archive), Path(directory)
    skip = tuple(PurePosixPath(prefix).parts for prefix in skip)

    def skipped(path):
        return any(path.parts[:len(prefix)] == prefix for prefix in skip)

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                path = _member_name(member.filename, strip)
                if path is None or skipped(path):
                    continue
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise SystemExit(f'Link in {archive}: {member.filename}')
                target = directory / path
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.open(member) as stream, open(target, 'wb') as out:
                    shutil.copyfileobj(stream, out)
                if (member.external_attr >> 16) & 0o111:
                    target.chmod(0o755)
        return
    filtered = hasattr(tarfile, 'data_filter')
    with tarfile.open(archive) as source:
        for member in source.getmembers():
            path = _member_name(member.name, strip)
            if path is None or skipped(path):
                continue
            if not (member.isfile() or member.isdir() or member.issym() or member.islnk()):
                continue
            if member.issym() and not filtered and (
                    member.linkname.startswith('/') or not _stays_inside(path, member.linkname)):
                raise SystemExit(f'Unsafe link in {archive}: {member.name} -> {member.linkname}')
            member.name = str(path)
            if member.islnk():
                target = _member_name(member.linkname, strip)
                if target is None:
                    raise SystemExit(f'Unsafe link in {archive}: {member.linkname}')
                member.linkname = str(target)
            if filtered:
                source.extract(member, directory, filter='data')
            else:
                source.extract(member, directory)


def unpack(archive, destination, strip=1, skip=()):
    destination = Path(destination)
    if destination.exists():
        return destination
    temporary = destination.with_name(destination.name + '.unpacking')
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    extract(archive, temporary, strip, skip)
    temporary.rename(destination)
    return destination
