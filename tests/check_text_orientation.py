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

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

MAC = "/System/Library/Fonts/"
NOTO_CJK = ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
            "/usr/share/fonts/google-noto-cjk/NotoSerifCJK-Regular.ttc")
DEJAVU = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
TEXT_ROWS = {"korean": 12, "chinese-traditional": 12, "japanese": 12, "arabic": 6}
VERTICAL = {"chinese-traditional": "vertical-chinese", "japanese": "vertical-japanese"}
SCRIPTS = {
    "hebrew": ("rtl", [MAC + "ArialHB.ttc", DEJAVU, "C:/Windows/Fonts/arial.ttf"], [
        "בראשית ברא אלהים את השמים ואת הארץ",
        "והארץ היתה תהו ובהו וחשך על פני תהום",
        "ורוח אלהים מרחפת על פני המים",
        "ויאמר אלהים יהי אור ויהי אור",
        "וירא אלהים את האור כי טוב",
        "ויבדל אלהים בין האור ובין החשך",
        "ויקרא אלהים לאור יום ולחשך קרא לילה",
        "ויהי ערב ויהי בקר יום אחד"]),
    "arabic": ("rtl", [MAC + "Supplemental/DecoTypeNaskh.ttc", DEJAVU,
                       "C:/Windows/Fonts/arial.ttf"], [
        "في البدء خلق الله السماوات والأرض",
        "وكانت الأرض خربة وخالية وعلى وجه الغمر ظلمة",
        "وروح الله يرف على وجه المياه",
        "وقال الله ليكن نور فكان نور",
        "ورأى الله النور أنه حسن",
        "وفصل الله بين النور والظلمة",
        "ودعا الله النور نهارا والظلمة دعاها ليلا",
        "وكان مساء وكان صباح يوما واحدا"]),
    "chinese-simplified": ("ltr", [(MAC + "Supplemental/Songti.ttc", 6),
                                   *((path, 2) for path in NOTO_CJK),
                                   "C:/Windows/Fonts/simsun.ttc"], [
        "道可道，非常道；名可名，非常名。",
        "无名天地之始；有名万物之母。",
        "故常无欲，以观其妙；常有欲，以观其徼。",
        "此两者，同出而异名，同谓之玄。",
        "玄之又玄，众妙之门。",
        "子曰：学而时习之，不亦说乎？",
        "有朋自远方来，不亦乐乎？",
        "人不知而不愠，不亦君子乎？"]),
    "chinese-traditional": ("ltr", [(MAC + "STHeiti Medium.ttc", 0),
                                    *((path, 3) for path in NOTO_CJK),
                                    "C:/Windows/Fonts/mingliu.ttc"], [
        "天地玄黃，宇宙洪荒。日月盈昃，辰宿列張。",
        "寒來暑往，秋收冬藏。閏餘成歲，律呂調陽。",
        "雲騰致雨，露結為霜。金生麗水，玉出崑岡。",
        "劍號巨闕，珠稱夜光。果珍李柰，菜重芥薑。",
        "海鹹河淡，鱗潛羽翔。龍師火帝，鳥官人皇。",
        "始制文字，乃服衣裳。推位讓國，有虞陶唐。",
        "子曰：學而時習之，不亦說乎？",
        "有朋自遠方來，不亦樂乎？"]),
    "japanese": ("ltr", [MAC + "ヒラギノ明朝 ProN.ttc", *((path, 0) for path in NOTO_CJK),
                         "C:/Windows/Fonts/msmincho.ttc"], [
        "吾輩は猫である。名前はまだ無い。",
        "どこで生れたかとんと見当がつかぬ。",
        "何でも薄暗いじめじめした所で",
        "ニャーニャー泣いていた事だけは",
        "記憶している。吾輩はここで始めて",
        "人間というものを見た。",
        "古池や蛙飛び込む水の音",
        "夏草や兵どもが夢の跡"]),
    "korean": ("ltr", [MAC + "AppleSDGothicNeo.ttc", *((path, 1) for path in NOTO_CJK),
                       "C:/Windows/Fonts/malgun.ttf"], [
        "나 보기가 역겨워 가실 때에는",
        "말없이 고이 보내 드리우리다",
        "영변에 약산 진달래꽃",
        "아름 따다 가실 길에 뿌리우리다",
        "가시는 걸음 걸음 놓인 그 꽃을",
        "사뿐히 즈려밟고 가시옵소서",
        "나 보기가 역겨워 가실 때에는",
        "죽어도 아니 눈물 흘리우리다"]),
    "greek": ("ltr", [MAC + "Supplemental/Arial Unicode.ttf", DEJAVU,
                      "C:/Windows/Fonts/arial.ttf"], [
        "Σε γνωρίζω από την κόψη",
        "του σπαθιού την τρομερή,",
        "σε γνωρίζω από την όψη",
        "που με βια μετράει τη γη.",
        "Απ' τα κόκαλα βγαλμένη",
        "των Ελλήνων τα ιερά,",
        "και σαν πρώτα ανδρειωμένη,",
        "χαίρε, ω χαίρε, Ελευθεριά!"]),
    "russian": ("ltr", [MAC + "Supplemental/Times New Roman.ttf", DEJAVU,
                        "C:/Windows/Fonts/times.ttf"], [
        "Все счастливые семьи похожи друг на друга,",
        "каждая несчастливая семья несчастлива",
        "по-своему. Все смешалось в доме Облонских.",
        "Я помню чудное мгновенье:",
        "Передо мной явилась ты,",
        "Как мимолетное виденье,",
        "Как гений чистой красоты.",
        "Мороз и солнце; день чудесный!"]),
}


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



def script_font(candidates):
    for candidate in candidates:
        path, index = candidate if isinstance(candidate, tuple) else (candidate, 0)
        if Path(path).is_file():
            return ImageFont.truetype(path, 32, index=index)
    return None


def script_page(direction, font, lines, vertical=False):
    page = Image.new("RGB", (1000, 1400), (245, 245, 245))
    drawing = ImageDraw.Draw(page)
    if vertical:
        for index, character in enumerate("".join(lines * 2)):
            column, row = divmod(index, 32)
            drawing.text((900 - column * 64, 130 + row * 34), character, font=font,
                         fill=(25, 25, 25), anchor="mt")
        return page
    for index, line in enumerate(lines * 2):
        if direction == "rtl":
            drawing.text((915, 130 + index * 70), line, font=font, fill=(25, 25, 25),
                         anchor="ra", direction="rtl")
        else:
            drawing.text((85, 130 + index * 70), line, font=font, fill=(25, 25, 25))
    return page


def warped(page):
    image = np.asarray(page)
    height, width = image.shape[:2]
    rows, columns = np.indices((height, width), dtype=np.float32)
    rows -= 14. * np.sin(np.pi * columns / width)
    curled = cv2.remap(image, columns, rows, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                       borderValue=(245, 245, 245))
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    leaning = np.float32([[30, 12], [width - 6, 0], [width, height], [12, height - 20]])
    transform = cv2.getPerspectiveTransform(corners, leaning)
    return Image.fromarray(cv2.warpPerspective(curled, transform, (width, height),
                                               borderValue=(245, 245, 245)))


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
                              expected={0: 0, 1: -1, 2: 2, 3: 1}[turns], mode=mode,
                              rows=TEXT_ROWS.get(name)))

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
    unrendered = []
    for name, (direction, fonts, lines) in SCRIPTS.items():
        face = script_font(fonts)
        if not face or (direction == "rtl" and not features.check("raqm")):
            unrendered.append(name)
            continue
        add_turns(name, warped(script_page(direction, face, lines)))
        if name in VERTICAL:
            add_turns(VERTICAL[name], script_page(direction, face, lines, vertical=True))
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
                   text_line_count=model.get("text_line_count", 0),
                   worst_line_p90_pixels=diagnostic.get("worst_line_p90_pixels"))
        row["passed"] = (row["quarter_turns"] == case["expected"] and
                         (not case.get("mode") or row["mode"] == case["mode"]) and
                         row["text_line_count"] >= (case.get("rows") or 0))
        if case.get("mode") == "music":
            residual = row["worst_line_p90_pixels"]
            row["passed"] = row["passed"] and residual is not None and residual < 4.
        return row

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(execute, cases))
    report = {"cases": len(cases), "passed": sum(row.get("passed", False) for row in rows),
              "scripts_without_fonts": unrendered,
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
