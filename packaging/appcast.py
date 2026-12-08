#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
from email.utils import formatdate
import os
from pathlib import Path
import plistlib
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import xml.etree.ElementTree as ElementTree
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packaging"))
from release_version import prerelease, release_version  # noqa: E402
import update_hosting  # noqa: E402
import updater_sources  # noqa: E402

SPARKLE = "http://www.andymatuschak.org/xml-namespaces/sparkle"
ElementTree.register_namespace("sparkle", SPARKLE)
WINDOWS_ENCLOSURES = {"amd64": "windows-x64", "arm64": "windows-arm64"}
APPCASTS = {"macos": {"appcast-macos.xml": True},
            "windows": {"appcast-windows.xml": False, "appcast-windows-beta.xml": True}}


def tag(name: str) -> str:
    return f"{{{SPARKLE}}}{name}"


def sparkle_tool(name: str) -> list[str]:
    account = os.environ.get("DEWARPER_UPDATE_KEY_ACCOUNT")
    return [str(updater_sources.fetch("sparkle") / "bin" / name),
            *(["--account", account] if account else [])]


def check_key(public_key: str) -> None:
    printed = subprocess.run([*sparkle_tool("generate_keys"), "-p"], check=True,
                             capture_output=True, text=True).stdout
    if public_key not in printed.split():
        raise SystemExit("The keychain's private key does not match DEWARPER_UPDATE_PUBLIC_KEY: "
                         "the updates it signs would not install")


def check_settings() -> None:
    update_hosting.repository()
    check_key(os.environ.get("DEWARPER_UPDATE_PUBLIC_KEY", ""))
    with tempfile.TemporaryDirectory() as folder:
        scratch = Path(folder) / "scratch"
        scratch.write_bytes(b"Dewarper")
        signature(scratch)


def signature(archive: Path) -> dict[str, str]:
    printed = subprocess.run([*sparkle_tool("sign_update"), str(archive)], check=True,
                             capture_output=True, text=True).stdout
    values = dict(re.findall(r'(sparkle:edSignature|length)="([^"]+)"', printed))
    if set(values) != {"sparkle:edSignature", "length"}:
        raise SystemExit(f"sign_update printed no signature for {archive.name}")
    return {tag("edSignature"): values["sparkle:edSignature"], "length": values["length"]}


def item(version: str, build: str, minimum_system: str, releases: str,
         enclosures: list[dict[str, str]], channel: str | None = None) -> ElementTree.Element:
    element = ElementTree.Element("item")
    notes = os.environ.get("DEWARPER_RELEASE_NOTES")
    for name, text in (("title", f"Dewarper {version}"), ("pubDate", formatdate(usegmt=True)),
                       (tag("version"), build), (tag("shortVersionString"), version),
                       (tag("minimumSystemVersion"), minimum_system), (tag("channel"), channel),
                       (tag("fullReleaseNotesLink"), update_hosting.release_page(version, releases)),
                       ("description", Path(notes).read_text() if notes else None)):
        if text:
            ElementTree.SubElement(element, name).text = text
    for enclosure in enclosures:
        ElementTree.SubElement(element, "enclosure", type="application/octet-stream", **enclosure)
    return element


def macos_item(dist: Path, version: str, releases: str) -> ElementTree.Element:
    archive = dist / f"dewarper-{version}-macos-universal.zip"
    with zipfile.ZipFile(archive) as package:
        info = plistlib.loads(package.read("Dewarper.app/Contents/Info.plist"))
    return item(version, str(info["CFBundleVersion"]), info["LSMinimumSystemVersion"], releases,
                [{"url": update_hosting.downloads(version, releases) + archive.name,
                  **signature(archive)}],
                "beta" if prerelease(version) else None)


def windows_item(dist: Path, version: str, releases: str) -> ElementTree.Element:
    enclosures = []
    for arch, system in WINDOWS_ENCLOSURES.items():
        installer = dist / f"dewarper-{version}-windows-{arch}-setup.exe"
        enclosures.append({"url": update_hosting.downloads(version, releases) + installer.name,
                           tag("os"): system, tag("installerArguments"): "/UPDATE",
                           **signature(installer)})
    return item(version, version, "10.0", releases, enclosures)


def published(url: str) -> bytes | None:
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def appcast(listed: bytes | None, new: ElementTree.Element | None) -> ElementTree.ElementTree:
    if listed:
        root = ElementTree.fromstring(listed)
    else:
        root = ElementTree.Element("rss", version="2.0")
        ElementTree.SubElement(ElementTree.SubElement(root, "channel"), "title").text = "Dewarper"
    channel = root.find("channel")
    if new is not None:
        for old in channel.findall("item"):
            if old.findtext(tag("shortVersionString")) == new.findtext(tag("shortVersionString")):
                channel.remove(old)
        items = channel.findall("item")
        channel.insert(list(channel).index(items[0]) if items else len(channel), new)
    tree = ElementTree.ElementTree(root)
    ElementTree.indent(tree)
    return tree


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("platform", choices=[*APPCASTS, "check"],
                        help="check: before a release, the settings and the keychain's key alone")
    parser.add_argument("--dist", type=Path, help="the release's archives; the appcasts go here")
    parser.add_argument("--previous", type=Path,
                        help="a folder of the published appcasts, instead of fetching them")
    arguments = parser.parse_args()
    if arguments.platform == "check":
        check_settings()
        return
    if not arguments.dist:
        parser.error("the appcasts need --dist")
    public_key = os.environ.get("DEWARPER_UPDATE_PUBLIC_KEY", "")
    releases = update_hosting.repository()
    if not public_key or not releases:
        print(f"No {arguments.platform} appcast: DEWARPER_UPDATE_PUBLIC_KEY and "
              "DEWARPER_UPDATE_REPOSITORY are not both set")
        return
    version = release_version()
    check_key(public_key)
    new = (macos_item if arguments.platform == "macos" else windows_item)(
        arguments.dist, version, releases)
    for name, prereleases in APPCASTS[arguments.platform].items():
        output = arguments.dist / name
        if output.is_file():
            listed = output.read_bytes()
        elif arguments.previous:
            listed = (arguments.previous / name).read_bytes() if (
                arguments.previous / name).is_file() else None
        else:
            listed = published(update_hosting.feed(name, releases))
        offered = copy.deepcopy(new) if prereleases or not prerelease(version) else None
        appcast(listed, offered).write(output, encoding="utf-8", xml_declaration=True)
        print(output, "with" if offered is not None else "without", version)


if __name__ == "__main__":
    main()
