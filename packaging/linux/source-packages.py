#!/usr/bin/env python3
from __future__ import annotations

import argparse
from email.utils import parsedate_to_datetime
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packaging"))
import pinned_sources
import public_source
from release_version import package_version, release_version, source_epoch

PACKAGES = Path(__file__).resolve().parent / "packages"
NAMES = ("dewarper-dawn-onnxruntime", "dewarper")
SERIES = ("jammy", "noble", "resolute", "stonking")
JAMMY_DEPENDENCIES = {"libwxgtk3.2-dev": "libwxgtk3.0-gtk3-dev", "ninja-build": "g++-12, ninja-build"}


def build_script():
    spec = importlib.util.spec_from_file_location(
        "dawn_onnxruntime", ROOT / "packaging/build-dawn-onnxruntime.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def versions(name: str) -> tuple[str, str]:
    changelog = (PACKAGES / name / "debian/changelog").read_text()
    version, revision = re.match(rf"{name} \((.+)-(\d+)\) ", changelog).groups()
    spec = (PACKAGES / name / f"{name}.spec").read_text()
    if re.search(r"^Version: +(.+)$", spec, re.MULTILINE).group(1) != version:
        raise SystemExit(f"{name}.spec and debian/changelog name different versions")
    expected = {"dewarper": package_version(release_version(ROOT)),
                "dewarper-dawn-onnxruntime": build_script().ONNXRUNTIME_VERSION}[name]
    if version != expected:
        raise SystemExit(f"{name}'s packaging is for {version}, not {expected}")
    return version, revision


def changelog_epoch(name: str) -> int:
    changelog = (PACKAGES / name / "debian/changelog").read_text()
    return int(parsedate_to_datetime(re.search(r"^ -- .+>  (.+)$", changelog, re.MULTILINE).group(1))
               .timestamp())


def dawn_onnxruntime_files(downloads: Path) -> dict[str, tuple[bytes, int]]:
    cache = downloads / "dawn-onnxruntime"
    paths = {"packaging/" + name: ROOT / "packaging" / name
             for name in ("build-dawn-onnxruntime.py", "pinned_sources.py",
                          "dawn-onnxruntime/patches/linux/dawn-gcc12.patch")}
    for archive in build_script().linux_archives(cache):
        paths["downloads/" + archive.relative_to(cache).as_posix()] = archive
    return {name: (path.read_bytes(), 0o644) for name, path in paths.items()}


def program_files(downloads: Path) -> dict[str, tuple[bytes, int]]:
    files = public_source.collect(ROOT)
    manifest = json.loads((ROOT / "packaging/numerics/manifest.json").read_text())
    for name, pin in manifest["dependencies"].items():
        archive = pinned_sources.download(pin["url"], downloads / "numerics" / f"{name}.tar.gz",
                                          pin["sha256"])
        files[f"archives/{name}.tar.gz"] = (archive.read_bytes(), 0o644)
    return files


def write_source(name: str, version: str, downloads: Path, output: Path) -> Path:
    if name == "dewarper":
        files, epoch = program_files(downloads), source_epoch(ROOT)
    else:
        files, epoch = dawn_onnxruntime_files(downloads), changelog_epoch(name)
    archive = output / "sources" / f"{name}-{version}.tar.gz"
    public_source.write_archive(archive, f"{name}-{version}", files, epoch)
    return archive


def make_deb(name: str, version: str, revision: str, archive: Path, output: Path) -> None:
    folder = output / "ppa" / name
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    shutil.copyfile(archive, folder / f"{name}_{version}.orig.tar.gz")
    subprocess.run(["tar", "-xzf", archive, "-C", folder], check=True)
    tree = folder / f"{name}-{version}"
    upload = "-sa"
    for series in SERIES:
        shutil.copytree(PACKAGES / name / "debian", tree / "debian", dirs_exist_ok=True)
        uploaded = f"{version}-{revision}~{series}1"
        changelog = tree / "debian/changelog"
        first, rest = changelog.read_text().split("\n", 1)
        changelog.write_text(f"{name} ({uploaded}) {series}; urgency=medium\n{rest}")
        if series == "jammy":
            control = tree / "debian/control"
            text = control.read_text()
            for package, older in JAMMY_DEPENDENCIES.items():
                text = text.replace(package, older)
            control.write_text(text)
        subprocess.run(["dpkg-source", "--build", tree.name], cwd=folder, check=True)
        with open(folder / f"{name}_{uploaded}_source.changes", "w") as changes:
            subprocess.run(["dpkg-genchanges", "-S", upload], cwd=tree, stdout=changes, check=True)
        upload = "-sd"
    shutil.rmtree(tree)


def make_rpm(name: str, archive: Path, output: Path) -> None:
    folder = output / "copr"
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rpmbuild", "-bs", "--define", "_rpmformat 4",
                    "--define", f"_sourcedir {archive.parent}", "--define", f"_srcrpmdir {folder}",
                    "--define", f"_topdir {output / 'rpmbuild'}", PACKAGES / name / f"{name}.spec"],
                   check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("format", choices=["deb", "rpm"])
    parser.add_argument("packages", nargs="*", metavar="PACKAGE", help="default: both")
    parser.add_argument("--output", type=Path, default=ROOT / "build/linux-packages")
    parser.add_argument("--downloads", type=Path, help="the pinned sources (default: in OUTPUT)")
    arguments = parser.parse_args()
    if unknown := set(arguments.packages) - set(NAMES):
        parser.error(f"no such package: {', '.join(sorted(unknown))}")
    output = arguments.output.resolve()
    downloads = (arguments.downloads or output / "downloads").resolve()
    for name in arguments.packages or NAMES:
        version, revision = versions(name)
        archive = write_source(name, version, downloads, output)
        if arguments.format == "deb":
            make_deb(name, version, revision, archive, output)
        else:
            make_rpm(name, archive, output)


if __name__ == "__main__":
    main()
