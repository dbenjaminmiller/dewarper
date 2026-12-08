#!/usr/bin/env python3
from native_tools import ANALYSIS_SIZES, diagnostic_file, real_image, supplied
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
import hashlib
import time

from PIL import Image, ImageDraw, ImageFont


def find_font(explicit):
    if explicit:
        return explicit
    for name in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        if Path(name).is_file():
            return name
    raise RuntimeError("Supply --font with a Latin TrueType font")


def text_page(lines, font_path, sparse=False):
    page = Image.new("RGB", (1000, 1400), (245, 245, 245))
    drawing = ImageDraw.Draw(page)
    font = ImageFont.truetype(font_path, 28 if sparse else 30)
    for index, line in enumerate(lines):
        drawing.text((210 if sparse else 85, (550 if sparse else 130) + index * 55),
                     line, font=font, fill=(25, 25, 25))
    return page



def music_page(font_path):
    page = Image.new("RGB", (1000, 1400), (245, 245, 245))
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype(font_path, 24)
    for top in range(150, 1200, 150):
        for line in range(5):
            draw.line((100, top + line * 10, 900, top + line * 10), fill="black", width=2)
        for x in range(160, 900, 90):
            draw.ellipse((x - 6, top + 15, x + 6, top + 23), fill="black")
            draw.line((x + 6, top + 19, x + 6, top - 15), fill="black", width=2)
        draw.text((110, top + 55), "Cantiones sacrae ad quattuor voces",
                  font=font, fill="black")
    return page


def run_checks(args, work):
    font = find_font(args.font)
    fixtures = {
        "french": ["Édition française de musique", "Sonatine pastorale pour violon seul",
                   "Bibliothèque des œuvres originales", "Le château près de la rivière"],
        "german": ["Lieder für Gesang und Klavier", "Über die grünen Hügel hinaus",
                   "Fröhliche Mädchen und große Häuser", "Gedichte aus früheren Jahren"],
        "italian": ["Raccolta di poesie e canzoni", "Perché la città è così tranquilla",
                    "Musica per violino e pianoforte", "Edizione originale dell'autore"],
        "latin": ["Cantiones sacrae ad quattuor voces", "Gloria in excelsis Deo",
                  "Et in terra pax hominibus", "Laudamus te benedicimus te"],
    }
    sources = work / "fixtures"
    sources.mkdir(parents=True, exist_ok=True)
    cases = []

    def add_turns(name, page, mode=None):
        for turns in range(4):
            source = sources / f"{name}-{turns}.tif"
            page.rotate(90 * turns, expand=True).save(source)
            cases.append(dict(name=source.stem, source=source,
                              expected={0: 0, 1: -1, 2: 2, 3: 1}[turns], mode=mode))

    for name, lines in fixtures.items():
        add_turns(name, text_page(lines, font))
    sparse = text_page(["THE PUBLIC LIBRARY", "ARTS AND MUSIC",
                        "Printed in Great Britain"], font, sparse=True)
    for skew in (-5, 0, 5):
        add_turns(f"sparse-{skew}", sparse.rotate(skew, fillcolor=(245, 245, 245)))
    upright = text_page(fixtures["french"] * 4, font)
    stamp = Image.new("RGB", (400, 100), (245, 245, 245))
    drawing = ImageDraw.Draw(stamp)
    drawing.text((4, 5), "Printed in Great Britain", font=ImageFont.truetype(font, 22),
                 fill=(25, 25, 25))
    drawing.text((4, 40), "New York Public Library", font=ImageFont.truetype(font, 22),
                 fill=(25, 25, 25))
    upright.paste(stamp.rotate(90, expand=True), (880, 400))
    add_turns("minority-sideways", upright)
    add_turns("music", music_page(font), "music")
    text_with_inset = text_page(fixtures["french"] * 4, font).rotate(90, expand=True)
    drawing = ImageDraw.Draw(text_with_inset)
    for top in (650, 720, 790):
        for line in range(5):
            drawing.line((1040, top + line * 6, 1350, top + line * 6),
                         fill="black", width=2)
    inset_source = sources / "sideways-prose-with-small-music.tif"
    text_with_inset.save(inset_source)
    cases.append(dict(name=inset_source.stem, source=inset_source, expected=-1))
    cases += [dict(name=f"turned-{degrees}", source=sources / "french-2.tif",
                   expected=turns, degrees=degrees)
              for degrees, turns in ((0, 0), (90, -1), (180, 2), (270, 1))]
    if args.real:
        real = [dict(name="joyce-stamp", source=real_image("joyce-text", "00006.tif"), expected=1)]
        found = supplied([case["source"] for case in real])
        cases += [dict(case, name=f"{case['name']}-{size}", size=size, real=True)
                  for case in real if case["source"] in found for size in ANALYSIS_SIZES]

    def execute(case):
        folder = work / case["name"]
        folder.mkdir(exist_ok=True)
        command = [str(args.cli.resolve()), str(case["source"].resolve()),
                   str((folder / "corrected.tif").resolve()), "--1", "--width", "1800" if case.get("real") else "900",
                   "--diagnostics", str(folder.resolve())]
        if case.get("real"):
            command += ["--analysis-size", str(case["size"])]
        else:
            command.append("--non-crinkled")
        if "degrees" in case:
            command += ["--orientation", str(case["degrees"])]
        result = subprocess.run(command, text=True, capture_output=True)
        (folder / "run.log").write_text(result.stdout + result.stderr)
        row = dict(fixture=case["name"], expected=case["expected"], command=command,
                   returncode=result.returncode)
        if result.returncode:
            row["error"] = result.stderr[-1500:]
            return row
        diagnostic = json.loads((diagnostic_file(folder)).read_text())
        model = diagnostic["model"]
        row.update(quarter_turns=model["input_quarter_turns"], mode=model["mode"],
                   staff_count=model.get("staff_count", 0),
                   worst_line_p90_pixels=diagnostic.get("worst_line_p90_pixels"))
        row["passed"] = (row["quarter_turns"] == case["expected"] and
                         (not case.get("mode") or row["mode"] == case["mode"]))
        if case.get("mode") == "music":
            residual = row["worst_line_p90_pixels"]
            row["passed"] = row["passed"] and residual is not None and residual < 4.
        return row

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(execute, cases))
    report = {"cases": len(cases), "passed": sum(row.get("passed", False) for row in rows),
              "cli": str(args.cli.resolve()),
              "binary_sha256": hashlib.sha256(args.cli.read_bytes()).hexdigest(),
              "elapsed_seconds": time.monotonic() - started, "directions": rows}
    (work / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    assert report["passed"] == report["cases"], [r for r in rows if not r.get("passed")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--font")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        run_checks(args, args.output)
    else:
        with tempfile.TemporaryDirectory(prefix="dewarper-text-orientation-") as folder:
            run_checks(args, Path(folder))


if __name__ == "__main__":
    main()
