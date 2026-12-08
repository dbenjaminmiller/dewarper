#!/usr/bin/env python3
from __future__ import annotations

import locale
import plistlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PO = ROOT / "po"
INFO_PLIST = ROOT / "packaging/macos/Info.plist.in"
DESKTOP = ROOT / "packaging/linux/org.dbmiller.dewarper.desktop"
MIME = ROOT / "packaging/linux/org.dbmiller.dewarper.xml"

WINDOWS_PROGRAMS = {
    "dewarper": None,
    "autodewarp": "Dewarper command-line tool",
    "autodewarp-batch": "Dewarper batch command-line tool",
}
WINDOWS_STRINGS = {
    101: "Dewarper project",
    102: "Correct photographed music and document pages",
}
COPYRIGHT = "\u00a9 2026 Daniel Benjamin Miller"
INSTALLER_MESSAGES = {
    "NeedsWindows10": ("Dewarper needs Windows 10 or later.", ()),
    "NeedsArm64": ("This is Dewarper for ARM64 PCs: install the x64 one on this PC.", ()),
    "Needs64Bit": ("Dewarper needs a 64-bit PC.", ()),
    "RunningWhenInstalling": ("%1$s is running from %2$s. Quit it, then run Setup again.",
                              ("$R0", "$INSTDIR")),
    "RunningWhenUninstalling": ("%1$s is running from %2$s. Quit it, then uninstall Dewarper "
                                "again.", ("$R0", "$INSTDIR")),
}

FOLDER_ACCESS_KEYS = ["NSDesktopFolderUsageDescription", "NSDocumentsFolderUsageDescription",
                      "NSDownloadsFolderUsageDescription", "NSNetworkVolumesUsageDescription",
                      "NSRemovableVolumesUsageDescription"]


def info_plist() -> dict:
    return plistlib.loads(INFO_PLIST.read_bytes())


def info_plist_messages() -> dict[str, str]:
    plist = info_plist()
    messages = {}
    for document in plist.get("CFBundleDocumentTypes", []):
        messages[document["CFBundleTypeName"]] = document["CFBundleTypeName"]
    for declaration in plist.get("UTExportedTypeDeclarations", []):
        messages[declaration["UTTypeDescription"]] = declaration["UTTypeDescription"]
    for key in FOLDER_ACCESS_KEYS:
        if key in plist:
            messages[key] = plist[key]
    return messages


def desktop_comment() -> str:
    return re.search(r"^Comment=(.*)$", DESKTOP.read_text(encoding="utf-8"), re.M).group(1)


def mime_comment() -> str:
    return re.search(r"<comment>(.*?)</comment>", MIME.read_text(encoding="utf-8")).group(1)


def messages() -> list[tuple[str, str]]:
    plist, desktop, mime = (path.relative_to(ROOT).as_posix() for path in (INFO_PLIST, DESKTOP, MIME))
    found = [(english, plist) for english in info_plist_messages().values()]
    found += [(desktop_comment(), desktop), (mime_comment(), mime)]
    found += [(text, "po/platform_strings.py")
              for text in (*filter(None, WINDOWS_PROGRAMS.values()), *WINDOWS_STRINGS.values())]
    found += [(english, "packaging/windows/installer.nsi") for english, _ in INSTALLER_MESSAGES.values()]
    return found


def template() -> str:
    blocks = ['msgid ""\nmsgstr ""\n"Content-Type: text/plain; charset=UTF-8\\n"\n']
    entries: dict[str, list[str]] = {}
    for english, location in messages():
        locations = entries.setdefault(english, [])
        if location not in locations:
            locations.append(location)
    for english, locations in entries.items():
        escaped = english.replace("\\", "\\\\").replace('"', '\\"')
        lines = [f"#: {location}" for location in locations]
        blocks.append("\n".join(lines) + f'\nmsgid "{escaped}"\nmsgstr ""\n')
    return "\n".join(blocks)


def languages() -> list[str]:
    found = []
    for line in (PO / "LINGUAS").read_text(encoding="utf-8").splitlines():
        found += line.split("#", 1)[0].split()
    return found


def translations(language: str) -> dict[str, str]:
    sys.path.insert(0, str(PO))
    import catalogs
    result = {}
    for entry in catalogs.parse((PO / f"{language}.po").read_text(encoding="utf-8")):
        if entry.msgid and entry.context is None and not entry.fuzzy and not entry.obsolete \
                and entry.translations and entry.translations[0]:
            result[entry.msgid] = entry.translations[0]
    return result


def write(output: Path, data: bytes) -> None:
    if output.exists() and output.read_bytes() == data:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)


def infoplist(language: str, output: Path) -> None:
    translated = translations(language)
    strings = {key: translated[english] for key, english in info_plist_messages().items()
               if english in translated}
    write(output, plistlib.dumps(strings, fmt=plistlib.FMT_BINARY, sort_keys=True))


def desktop(output: Path) -> None:
    lines = []
    for line in DESKTOP.read_text(encoding="utf-8").splitlines():
        lines.append(line)
        if line.startswith("Comment="):
            for language in languages():
                translated = translations(language).get(line[len("Comment="):])
                if translated:
                    lines.append(f"Comment[{language}]={translated}")
    write(output, ("\n".join(lines) + "\n").encode("utf-8"))


def mime(output: Path) -> None:
    lines = []
    for line in MIME.read_text(encoding="utf-8").splitlines():
        lines.append(line)
        match = re.match(r"(\s*)<comment>(.*?)</comment>", line)
        if match:
            for language in languages():
                translated = translations(language).get(match.group(2))
                if translated:
                    escaped = (translated.replace("&", "&amp;").replace("<", "&lt;")
                               .replace(">", "&gt;"))
                    lines.append(f'{match.group(1)}<comment xml:lang="{language}">{escaped}</comment>')
    write(output, ("\n".join(lines) + "\n").encode("utf-8"))


def windows_language(language: str) -> int:
    names = {name.lower(): code for code, name in locale.windows_locale.items()
             if code >> 10 and code <= 0xFFFF}
    wanted = language.lower()
    if wanted in names:
        return names[wanted]
    candidates = sorted(code for name, code in names.items() if name.split("_")[0] == wanted)
    if not candidates:
        raise SystemExit(f"No Windows language identifier for {language}")
    return min(candidates, key=lambda code: (code >> 10 != 1, code))


def rc_text(text: str) -> str:
    units = text.encode("utf-16-le")
    escaped = []
    for index in range(0, len(units), 2):
        unit = int.from_bytes(units[index:index + 2], "little")
        if unit == 0x22:
            escaped.append('""')
        elif 0x20 <= unit < 0x7F and unit != 0x5C:
            escaped.append(chr(unit))
        else:
            escaped.append(f"\\x{unit:04X}")
    return 'L"' + "".join(escaped) + '"'


def windows_rc(program: str, release: str, output: Path) -> None:
    numbers = ",".join(release.partition("-")[0].split(".") + ["0"])
    description = WINDOWS_PROGRAMS[program]
    languages_used = [(0x409, {})] + [(windows_language(language), translations(language))
                                      for language in languages()]
    lines = ['#include "application.rc"',
             "VS_VERSION_INFO VERSIONINFO",
             f" FILEVERSION {numbers}",
             f" PRODUCTVERSION {numbers}",
             " FILEFLAGSMASK 0x3fL",
             " FILEFLAGS 0x0L",
             " FILEOS 0x40004L",
             " FILETYPE 0x1L",
             " FILESUBTYPE 0x0L",
             "BEGIN",
             '  BLOCK "StringFileInfo"',
             "  BEGIN"]
    for code, translated in languages_used:
        shown_description = translated.get(description, description) if description else "Dewarper"
        lines += [
            f'    BLOCK "{code:04X}04B0"',
            "    BEGIN",
            f'      VALUE "CompanyName", {rc_text("Daniel Benjamin Miller")}',
            f'      VALUE "FileDescription", {rc_text(shown_description)}',
            f'      VALUE "FileVersion", {rc_text(release)}',
            f'      VALUE "InternalName", {rc_text(program)}',
            f'      VALUE "LegalCopyright", {rc_text(COPYRIGHT)}',
            f'      VALUE "OriginalFilename", {rc_text(program + ".exe")}',
            f'      VALUE "ProductName", {rc_text("Dewarper")}',
            f'      VALUE "ProductVersion", {rc_text(release)}',
            "    END"]
    pairs = ", ".join(f"0x{code:04x}, 1200" for code, _ in languages_used)
    lines += ["  END", '  BLOCK "VarFileInfo"', "  BEGIN", f'    VALUE "Translation", {pairs}',
              "  END", "END"]
    if program == "dewarper":
        for code, translated in languages_used:
            lines += [f"LANGUAGE 0x{code & 0x3FF:02x}, 0x{code >> 10:02x}", "STRINGTABLE", "BEGIN"]
            lines += [f"  {identifier}, {rc_text(translated.get(text, text))}"
                      for identifier, text in WINDOWS_STRINGS.items()]
            lines.append("END")
    write(output, ("\n".join(lines) + "\n").encode("utf-8"))


def nsis_language(code: int, language_files: Path) -> str:
    for file in sorted(language_files.glob("*.nlf")):
        found = re.search(rb"^# Language ID\s*\n(\d+)", file.read_bytes(), re.M)
        if found and int(found[1]) == code:
            return file.stem
    raise SystemExit(f"NSIS has no language file for the Windows language 0x{code:04x}")


def nsis_text(text: str, values: tuple[str, ...]) -> str:
    return '"' + re.sub(r'%(\d)\$s|\$|"', lambda match: values[int(match[1]) - 1] if match[1]
                        else "$$" if match[0] == "$" else '$\\"', text) + '"'


def nsis(language_files: Path, output: Path) -> None:
    languages_used = [(0x409, {})] + [(windows_language(language), translations(language))
                                      for language in languages()]
    lines = [f'!insertmacro MUI_LANGUAGE "{nsis_language(code, language_files)}"'
              for code, _ in languages_used]
    for name, (english, values) in INSTALLER_MESSAGES.items():
        lines += [f"LangString {name} {code} {nsis_text(translated.get(english, english), values)}"
                  for code, translated in languages_used]
    write(output, ("\n".join(lines) + "\n").encode("utf-8"))


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: platform_strings.py infoplist|desktop|mime|windows-rc|nsis ...", file=sys.stderr)
        return 2
    command, arguments = sys.argv[1], sys.argv[2:]
    if command == "infoplist" and len(arguments) == 2:
        infoplist(arguments[0], Path(arguments[1]))
    elif command == "desktop" and len(arguments) == 1:
        desktop(Path(arguments[0]))
    elif command == "mime" and len(arguments) == 1:
        mime(Path(arguments[0]))
    elif command == "windows-rc" and len(arguments) == 3 and arguments[0] in WINDOWS_PROGRAMS:
        windows_rc(arguments[0], arguments[1], Path(arguments[2]))
    elif command == "nsis" and len(arguments) == 2:
        nsis(Path(arguments[0]), Path(arguments[1]))
    else:
        print("usage: platform_strings.py infoplist|desktop|mime|windows-rc|nsis ...", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
