#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "po"))
import catalogs  # noqa: E402

ENFORCED = ROOT / "tests/i18n-enforced.txt"
KEPT = ROOT / "tests/i18n-not-translated.txt"

INTERNAL = re.compile(r"\b(?:(?:std::)?(?:runtime_error|logic_error|invalid_argument|out_of_range|"
                      r"system_error|domain_error|length_error|range_error)|wxLogDebug|wxLogTrace|"
                      r"wxASSERT_MSG|wxFAIL_MSG|wxCHECK_MSG|wxCHECK_RET|assert)\s*\(")
SHORTCUT = re.compile(r"(?:(?:RawCtrl|Ctrl|Alt|Shift|Cmd|Meta|Win)\+)+[\w=,.\-+]+")
NARROW = re.compile(r"\b(?:_|wxPLURAL|wxGETTEXT_IN_CONTEXT|wxGETTEXT_IN_CONTEXT_PLURAL|"
                    r"wxTRANSLATE|wxTRANSLATE_IN_CONTEXT)\s*\((?:[^()\"]|\"(?:[^\"\\]|\\.)*\")*?"
                    r"(?<!\w)\"(?:[^\"\\]|\\.)*[^\x00-\x7f]")


def listed(path: Path) -> list[str]:
    return [line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.split("#", 1)[0].strip()] if path.exists() else []


def kept() -> set[tuple[str, str]]:
    texts = set()
    for line in KEPT.read_text(encoding="utf-8").splitlines() if KEPT.exists() else []:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        literal, _, reason = line.partition("  #")
        if not reason.strip():
            raise SystemExit(f"{KEPT.name}: no reason given for {literal}")
        file = ""
        if literal[0] not in "'\"":
            file, _, literal = literal.partition(": ")
            if not (ROOT / file).is_file():
                raise SystemExit(f"{KEPT.name}: no file {file}")
        texts.add((file, ast.literal_eval(literal)))
    return texts


def reads_as_text(text: str) -> bool:
    core = text.strip()
    if not re.search(r"[A-Za-z]{2}", core) or SHORTCUT.fullmatch(core):
        return False
    if re.search(r"[A-Za-z]{2,}[^\n]*\s+[^\n]*[A-Za-z]{2,}", core):
        return not re.fullmatch(r"[\w.\-/\\*?]+(?:\s+[\w.\-/\\*?]+)*", core) or \
            bool(re.search(r"[A-Z][a-z]|\b[a-z]{2,}\b.*\b[a-z]{2,}\b", core))
    return bool(re.fullmatch(r"&?[A-Z][a-z&]+(?:…|\.\.\.|:)?", core))


def extract(files: list[str], keywords: bool, folder: Path) -> list[tuple[str, int, str]]:
    output = folder / ("marked.pot" if keywords else "all.pot")
    options = (["-k"] + [f"--keyword={keyword}" for keyword in catalogs.KEYWORDS]) if keywords \
        else ["-a"]
    found = []
    for language, chosen in (("C++", [f for f in files if not f.endswith(".mm")]),
                             ("ObjectiveC", [f for f in files if f.endswith(".mm")])):
        if not chosen:
            continue
        subprocess.run(["xgettext", "--from-code=UTF-8", f"--language={language}",
                        "--add-location=full", "--force-po", *options, "-o", str(output), *chosen],
                       cwd=ROOT, check=True, stderr=None if keywords else subprocess.DEVNULL)
        for entry in catalogs.parse(output.read_text(encoding="utf-8")):
            if not entry.msgid:
                continue
            for comment in entry.comments:
                if comment.startswith("#:"):
                    for location in comment[2:].split():
                        file, _, line = location.rpartition(":")
                        found += [(file, int(line), text) for text in
                                  (entry.msgid, entry.plural, entry.context) if text]
    return found


FOLLOWING_LINES = 15


def unmarked(files: list[str]) -> list[tuple[str, int, str]]:
    with tempfile.TemporaryDirectory() as folder:
        everything = extract(files, False, Path(folder))
        starts: dict[tuple[str, str], list[int]] = {}
        for file, line, text in extract(files, True, Path(folder)):
            starts.setdefault((file, text), []).append(line)
    lines = {file: (ROOT / file).read_text(encoding="utf-8").splitlines() for file in files}
    keep = kept()
    results = []
    for file, line, text in everything:
        if any(start <= line <= start + FOLLOWING_LINES for start in starts.get((file, text), [])):
            continue
        if ("", text) in keep or (file, text) in keep or not reads_as_text(text):
            continue
        context = " ".join(lines[file][max(0, line - 2):line])
        if INTERNAL.search(context):
            continue
        results.append((file, line, text))
    return sorted(set(results))


def check_rules() -> list[str]:
    problems = []
    for entry in catalogs.parse((ROOT / "po/dewarper.pot").read_text(encoding="utf-8")):
        for text in filter(None, (entry.msgid, entry.plural)):
            if text != text.strip(" ") or "\t" in text:
                problems.append(f"message with spaces at an end or a tab: {text!r}")
    for path in sorted((ROOT / "src/gui").glob("*.[ch]pp")) + sorted((ROOT / "src/gui").glob("*.mm")):
        source = path.read_text(encoding="utf-8")
        for match in NARROW.finditer(source):
            line = source.count("\n", 0, match.start()) + 1
            problems.append(f"{path.relative_to(ROOT)}:{line}: a narrow non-ASCII message "
                            "literal; write _(L\"…\")")
    for language in catalogs.languages():
        result = subprocess.run(["msgfmt", "--check", "-o", "/dev/null",
                                 str(ROOT / "po" / f"{language}.po")],
                                capture_output=True, text=True)
        if result.returncode:
            problems.append(f"po/{language}.po: {result.stderr.strip()}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", nargs="+", metavar="FILE")
    arguments = parser.parse_args()
    if not all(shutil.which(tool) for tool in ("xgettext", "msgcat", "msgfmt")):
        print("SKIP: GNU gettext (xgettext, msgcat, msgfmt) is not installed")
        return 77
    if arguments.report:
        for file, line, text in unmarked(arguments.report):
            print(f"{file}:{line}: {text!r}")
        return 0
    problems = check_rules()
    enforced = listed(ENFORCED)
    problems += [f"{file}:{line}: not marked for translation: {text!r}"
                 for file, line, text in unmarked(enforced)]
    if subprocess.run([sys.executable, str(ROOT / "po/catalogs.py"), "pot", "--check"],
                      cwd=ROOT).returncode:
        problems.append("po/dewarper.pot is out of date")
    for problem in problems:
        print(problem)
    if problems:
        print(f"{len(problems)} problems with the messages")
        return 1
    print(f"Messages checked: {len(enforced)} files enforced")
    return 0


if __name__ == "__main__":
    sys.exit(main())
