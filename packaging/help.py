#!/usr/bin/env python3
from __future__ import annotations

from html import escape
from pathlib import Path
import plistlib
import re
import subprocess
import sys
import tempfile

TITLE = "Dewarper Help"
SOURCE = Path(__file__).resolve().parents[1] / "resources/help.md"
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
{head}</head>
<body>
<h1>{title}</h1>
{body}</body>
</html>
"""
MALLARD = """<?xml version="1.0" encoding="utf-8"?>
<page xmlns="http://projectmallard.org/1.0/" type="{type}" id="{id}">
<info>{info}</info>
<title>{title}</title>
{body}</page>
"""


def topics() -> list[tuple[str, list[tuple[str, str | list[str]]]]]:
    found = []
    for block in re.split(r"\n{2,}", SOURCE.read_text(encoding="utf-8").strip()):
        if block.startswith("# "):
            found.append((block[2:], []))
        elif block.startswith("## "):
            found[-1][1].append(("heading", block[3:]))
        elif block.startswith("* "):
            found[-1][1].append(("list", [line[2:] for line in block.splitlines()]))
        else:
            found[-1][1].append(("paragraph", block))
    return found


def name(title: str) -> str:
    return re.sub(r"[^a-z]+", "-", title.lower())


def html_body(blocks) -> str:
    body = ""
    for kind, content in blocks:
        if kind == "heading":
            body += f"<h2>{escape(content)}</h2>\n"
        elif kind == "paragraph":
            body += f"<p>{escape(content)}</p>\n"
        else:
            body += "<ul>\n" + "".join(f"<li>{escape(item)}</li>\n" for item in content) + "</ul>\n"
    return body


def write_html(folder: Path, head: str, index_head: str = "") -> list[tuple[str, str]]:
    pages = [(name(title) + ".html", title) for title, _ in topics()]
    links = "".join(f'<li><a href="{file}">{escape(title)}</a></li>\n' for file, title in pages)
    (folder / "index.html").write_text(
        HTML.format(title=TITLE, head=index_head + head, body=f"<ul>\n{links}</ul>\n"), encoding="utf-8")
    for (file, title), (_, blocks) in zip(pages, topics()):
        (folder / file).write_text(
            HTML.format(title=escape(title), head=head, body=html_body(blocks)), encoding="utf-8")
    return pages


def macos(book: Path) -> None:
    pages = book / "Contents/Resources/en.lproj"
    pages.mkdir(parents=True, exist_ok=True)
    write_html(pages, "<style>:root { color-scheme: light dark; } body { font: -apple-system-body; }</style>\n",
               f'<meta name="AppleTitle" content="{TITLE}">\n')
    (book / "Contents/Info.plist").write_bytes(plistlib.dumps({
        "CFBundleDevelopmentRegion": "en", "CFBundleIdentifier": "org.dbmiller.dewarper.help",
        "CFBundleInfoDictionaryVersion": "6.0", "CFBundleName": "Dewarper", "CFBundlePackageType": "BNDL",
        "CFBundleShortVersionString": "1", "CFBundleSignature": "hbwr", "CFBundleVersion": "1",
        "HPDBookAccessPath": "index.html", "HPDBookTitle": TITLE, "HPDBookType": "3"}))


def windows(file: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="dewarper-help-") as temporary:
        folder = Path(temporary)
        pages = write_html(folder, '<style>body { font: 10pt "Segoe UI", sans-serif; }</style>\n')
        entries = "".join(f'<li><object type="text/sitemap"><param name="Name" value="{escape(title)}">'
                          f'<param name="Local" value="{page}"></object>\n' for page, title in pages)
        (folder / "contents.hhc").write_text(f"<html><body><ul>\n{entries}</ul></body></html>\n")
        (folder / "help.hhp").write_text(
            "[OPTIONS]\nCompatibility=1.1 or later\nCompiled file=help.chm\nContents file=contents.hhc\n"
            "Default topic=index.html\nFull-text search=Yes\nLanguage=0x409 English (United States)\n"
            f"Title={TITLE}\n\n[FILES]\nindex.html\n" + "".join(page + "\n" for page, _ in pages))
        subprocess.run(["chmcmd", "help.hhp"], cwd=folder, check=True, stdout=subprocess.DEVNULL)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes((folder / "help.chm").read_bytes())


def mallard_blocks(blocks) -> str:
    body = ""
    for kind, content in blocks:
        if kind == "paragraph":
            body += f"<p>{escape(content)}</p>\n"
        else:
            body += "<list>\n" + "".join(f"<item><p>{escape(item)}</p></item>\n" for item in content) + "</list>\n"
    return body


def linux(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "index.page").write_text(
        MALLARD.format(type="guide", id="index", info="", title=TITLE, body=""), encoding="utf-8")
    for number, (title, blocks) in enumerate(topics()):
        headings = [index for index, (kind, _) in enumerate(blocks) if kind == "heading"]
        body = mallard_blocks(blocks[:headings[0]] if headings else blocks)
        for start, end in zip(headings, headings[1:] + [len(blocks)]):
            heading = blocks[start][1]
            body += (f'<section id="{name(heading)}">\n<title>{escape(heading)}</title>\n'
                     + mallard_blocks(blocks[start + 1:end]) + "</section>\n")
        info = f'<link type="guide" xref="index"/><title type="sort">{number}</title>'
        (folder / (name(title) + ".page")).write_text(
            MALLARD.format(type="topic", id=name(title), info=info, title=escape(title), body=body),
            encoding="utf-8")


def main() -> None:
    systems = {"macos": macos, "windows": windows, "linux": linux}
    if len(sys.argv) != 3 or sys.argv[1] not in systems:
        raise SystemExit("usage: help.py macos|windows|linux OUTPUT")
    systems[sys.argv[1]](Path(sys.argv[2]).resolve())


if __name__ == "__main__":
    main()
