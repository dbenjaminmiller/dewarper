#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PO = ROOT / "po"
TEMPLATE = PO / "dewarper.pot"
sys.path.insert(0, str(PO))
import platform_strings  # noqa: E402

KEYWORDS = [
    "_", "wxPLURAL:1,2", "wxGETTEXT_IN_CONTEXT:1c,2", "wxGETTEXT_IN_CONTEXT_PLURAL:1c,2,3",
    "wxTRANSLATE", "wxTRANSLATE_IN_CONTEXT:1c,2",
    "N_", "translate", "Message", "pluralMessage:1,2", "contextMessage:1c,2", "Error",
]


def languages() -> list[str]:
    found = []
    for line in (PO / "LINGUAS").read_text(encoding="utf-8").splitlines():
        found += line.split("#", 1)[0].split()
    return found


def sources() -> tuple[list[str], list[str]]:
    cpp = []
    for pattern in ("include/dewarper/*.hpp", "src/*.cpp", "src/*.hpp", "src/gui/*.cpp",
                    "src/gui/*.hpp"):
        cpp += [path for path in ROOT.glob(pattern) if path.name != "acknowledgments.hpp"]
    objc = list(ROOT.glob("src/gui/*.mm"))
    relative = lambda paths: sorted(path.relative_to(ROOT).as_posix() for path in paths)  # noqa: E731
    return relative(cpp), relative(objc)


@dataclass
class Entry:
    comments: list[str] = field(default_factory=list)
    context: str | None = None
    msgid: str | None = None
    plural: str | None = None
    translations: list[str] = field(default_factory=list)
    obsolete: bool = False

    @property
    def fuzzy(self) -> bool:
        return any(line.startswith("#,") and "fuzzy" in line for line in self.comments)


ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "a": "\a", "b": "\b", "f": "\f", "v": "\v",
           "\\": "\\", '"': '"', "?": "?", "'": "'"}


def unquote(text: str) -> str:
    result, i = [], 0
    while i < len(text):
        char = text[i]
        if char != "\\" or i + 1 == len(text):
            result.append(char)
            i += 1
            continue
        code = text[i + 1]
        if code in ESCAPES:
            result.append(ESCAPES[code])
            i += 2
        elif code in "01234567":
            digits = re.match(r"[0-7]{1,3}", text[i + 1:]).group()
            result.append(chr(int(digits, 8)))
            i += 1 + len(digits)
        elif code == "x":
            digits = re.match(r"[0-9a-fA-F]*", text[i + 2:]).group()
            result.append(chr(int(digits, 16)))
            i += 2 + len(digits)
        else:
            result.append(code)
            i += 2
    return "".join(result)


def quote(text: str) -> str:
    escaped = (text.replace("\\", "\\\\").replace('"', '\\"').replace("\t", "\\t")
               .replace("\r", "\\r"))
    lines = escaped.split("\n")
    pieces = [line + "\\n" for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
    if len(pieces) <= 1:
        return '"' + "".join(pieces) + '"'
    return '""\n' + "\n".join('"' + piece + '"' for piece in pieces)


KEYWORD = re.compile(r'^(msgctxt|msgid_plural|msgid|msgstr(?:\[(\d+)\])?)\s+"(.*)"\s*$')


def parse(text: str) -> list[Entry]:
    entries: list[Entry] = []
    entry, target = Entry(), None

    def finish():
        nonlocal entry, target
        if entry.msgid is not None:
            entries.append(entry)
        entry, target = Entry(), None

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            finish()
            continue
        if stripped.startswith("#~"):
            entry.obsolete = True
            stripped = stripped[2:].strip()
            if not stripped or stripped.startswith("#"):
                continue
        elif stripped.startswith("#"):
            if entry.msgid is not None and target is not None and not entry.obsolete:
                finish()
            entry.comments.append(stripped)
            continue
        match = KEYWORD.match(stripped)
        if match:
            keyword, index, value = match.group(1), match.group(2), unquote(match.group(3))
            if keyword == "msgctxt" or (keyword == "msgid" and entry.msgid is not None):
                if entry.msgid is not None:
                    finish()
            if keyword == "msgctxt":
                entry.context, target = value, "context"
            elif keyword == "msgid":
                entry.msgid, target = value, "msgid"
            elif keyword == "msgid_plural":
                entry.plural, target = value, "plural"
            else:
                position = int(index) if index is not None else 0
                while len(entry.translations) <= position:
                    entry.translations.append("")
                entry.translations[position] = value
                target = ("translation", position)
        elif stripped.startswith('"') and target is not None:
            value = unquote(stripped[1:-1])
            if target == "context":
                entry.context += value
            elif target == "msgid":
                entry.msgid += value
            elif target == "plural":
                entry.plural += value
            else:
                entry.translations[target[1]] += value
    finish()
    return entries


def write_po(entries: list[Entry]) -> str:
    blocks = []
    for entry in entries:
        lines = list(entry.comments)
        if entry.context is not None:
            lines.append("msgctxt " + quote(entry.context))
        lines.append("msgid " + quote(entry.msgid))
        if entry.plural is not None:
            lines.append("msgid_plural " + quote(entry.plural))
            for index, translation in enumerate(entry.translations):
                lines.append(f"msgstr[{index}] " + quote(translation))
        else:
            lines.append("msgstr " + quote(entry.translations[0] if entry.translations else ""))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def compile_catalog(source: Path, output: Path) -> None:
    pairs = []
    for entry in parse(source.read_text(encoding="utf-8")):
        if entry.obsolete or (entry.fuzzy and entry.msgid):
            continue
        if not entry.translations or not all(entry.translations):
            continue
        key = (entry.context + "\x04" if entry.context is not None else "") + entry.msgid
        if entry.plural is not None:
            key += "\x00" + entry.plural
        pairs.append((key.encode("utf-8"), "\x00".join(entry.translations).encode("utf-8")))
    pairs.sort()
    count = len(pairs)
    originals = 28
    translations = originals + 8 * count
    offset = translations + 8 * count
    tables, data = [b"", b""], b""
    for column in (0, 1):
        for pair in pairs:
            text = pair[column]
            tables[column] += struct.pack("<II", len(text), offset + len(data))
            data += text + b"\x00"
    header = struct.pack("<7I", 0x950412DE, 0, count, originals, translations, 0, offset)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(header + tables[0] + tables[1] + data)


ACCENTED = str.maketrans(
    "AaBbCcDdEeGgHhIiJjKkLlNnOoRrSsTtUuWwYyZz",
    "ÅåƁƀÇçĐđÉéĜĝĤĥÎîĴĵĶķĹĺÑñÖöŘřŠšŢţÜüŴŵÝýŽž")
KEPT = re.compile(r"%(?:%|(?:\d+\$)?[-+ #0']*\d*(?:\.\d*)?(?:hh|h|ll|l|L|q|j|z|t)?"
                  r"[diouxXeEfFgGaAcs])|&.")
POLISH = "nplurals=3; plural=(n==1 ? 0 : n%10>=2 && n%10<=4 && (n%100<10 || n%100>=20) ? 1 : 2);"


def pseudo_text(text: str, marker: str = "") -> str:
    core = text.strip()
    if not core:
        return text
    start = text.index(core)
    pieces, position = [], 0
    for match in KEPT.finditer(core):
        pieces.append(core[position:match.start()].translate(ACCENTED))
        pieces.append(match.group())
        position = match.end()
    pieces.append(core[position:].translate(ACCENTED))
    padding = max(2, round(len(core) * (0.5 if len(core) <= 20 else 0.3)))
    return (text[:start] + "⟦" + "".join(pieces) + "·" * padding + marker + "⟧" +
            text[start + len(core):])


def pseudo_locale(template: Path, output: Path) -> None:
    entries = parse(template.read_text(encoding="utf-8"))
    for entry in entries:
        flags = []
        for line in entry.comments:
            if line.startswith("#,"):
                kept = [flag.strip() for flag in line[2:].split(",") if flag.strip() != "fuzzy"]
                if kept:
                    flags.append("#, " + ", ".join(kept))
            else:
                flags.append(line)
        entry.comments = flags
        if not entry.msgid:
            entry.translations = [
                "Project-Id-Version: Dewarper\nPO-Revision-Date: 2026-10-04 00:00+0000\n"
                "Last-Translator: po/catalogs.py\nLanguage-Team: none\nLanguage: en_XA\n"
                "MIME-Version: 1.0\nContent-Type: text/plain; charset=UTF-8\n"
                f"Content-Transfer-Encoding: 8bit\nPlural-Forms: {POLISH}\n"]
        elif entry.plural is not None:
            entry.translations = [pseudo_text(entry.msgid), pseudo_text(entry.plural, "²"),
                                  pseudo_text(entry.plural, "³")]
        else:
            entry.translations = [pseudo_text(entry.msgid)]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(write_po(entries), encoding="utf-8")


def version() -> str:
    return (ROOT / "VERSION").read_text(encoding="utf-8").strip()


def extract(folder: Path) -> str:
    cpp, objc = sources()
    common = ["--from-code=UTF-8", "--add-location=file",
              "--sort-by-file", "--force-po", "-k"] + [f"--keyword={k}" for k in KEYWORDS]
    parts = []
    for language, files in (("C++", cpp), ("ObjectiveC", objc)):
        part = folder / f"{language}.pot"
        subprocess.run(["xgettext", *common, f"--language={language}", "-o", str(part), *files],
                       cwd=ROOT, check=True)
        parts.append(part)
    platform = folder / "platform.pot"
    platform.write_text(platform_strings.template(), encoding="utf-8")
    parts.append(platform)
    for part in parts:
        text = part.read_text(encoding="utf-8")
        part.write_text(text.replace("charset=CHARSET", "charset=UTF-8"), encoding="utf-8")
    merged = folder / "dewarper.pot"
    subprocess.run(["msgcat", "--sort-by-file", "-o", str(merged), *map(str, parts)],
                   cwd=ROOT, check=True)
    entries = parse(merged.read_text(encoding="utf-8"))
    for entry in entries:
        entry.comments = [line for line in entry.comments
                          if not re.fullmatch(r"#\. #-#-#-#-#  .*  #-#-#-#-#", line)]
    header = entries[0] if entries and entries[0].msgid == "" else Entry(msgid="", translations=[""])
    header.comments = [
        "#, fuzzy",
    ]
    header.translations = [
        f"Project-Id-Version: Dewarper {version()}\n"
        "Report-Msgid-Bugs-To: \n"
        "PO-Revision-Date: YEAR-MO-DA HO:MI+ZONE\n"
        "Last-Translator: FULL NAME <EMAIL@ADDRESS>\n"
        "Language-Team: LANGUAGE <LL@li.org>\n"
        "Language: \n"
        "MIME-Version: 1.0\n"
        "Content-Type: text/plain; charset=UTF-8\n"
        "Content-Transfer-Encoding: 8bit\n"
        "Plural-Forms: nplurals=INTEGER; plural=EXPRESSION;\n"]
    rest = [entry for entry in entries if entry.msgid != ""]
    return write_po([header] + rest)


def messages(text: str) -> str:
    return text.split("\n\n", 1)[1] if "\n\n" in text else ""


def pot(check: bool) -> int:
    with tempfile.TemporaryDirectory() as folder:
        fresh = extract(Path(folder))
    current = TEMPLATE.read_text(encoding="utf-8") if TEMPLATE.exists() else ""
    if messages(fresh) == messages(current) and (check or fresh == current):
        return 0
    if check:
        old = {(e.context, e.msgid) for e in parse(current) if e.msgid}
        new = {(e.context, e.msgid) for e in parse(fresh) if e.msgid}
        for label, items in (("new", new - old), ("gone", old - new)):
            for context, msgid in sorted(items, key=lambda item: (item[0] or "", item[1])):
                print(f"{label}: {msgid!r}" + (f" (context {context!r})" if context else ""))
        print("po/dewarper.pot is out of date: build the dewarper-pot target "
              "(python3 po/catalogs.py pot).")
        return 1
    TEMPLATE.write_text(fresh, encoding="utf-8")
    print(f"Wrote {TEMPLATE.relative_to(ROOT)}")
    return 0


def update() -> int:
    for language in languages():
        subprocess.run(["msgmerge", "--update", "--backup=none", "--previous",
                        str(PO / f"{language}.po"), str(TEMPLATE)], check=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    pot_command = commands.add_parser("pot")
    pot_command.add_argument("--check", action="store_true")
    commands.add_parser("update")
    compile_command = commands.add_parser("compile")
    compile_command.add_argument("source", type=Path)
    compile_command.add_argument("output", type=Path)
    pseudo_command = commands.add_parser("pseudo")
    pseudo_command.add_argument("template", type=Path)
    pseudo_command.add_argument("output", type=Path)
    arguments = parser.parse_args()
    if arguments.command == "pot":
        return pot(arguments.check)
    if arguments.command == "update":
        return update()
    if arguments.command == "compile":
        compile_catalog(arguments.source, arguments.output)
    else:
        pseudo_locale(arguments.template, arguments.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
