from pathlib import Path
import json
import os
import re

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("DEWARPER_LANGUAGE", "en_US")
ANALYSIS_SIZES = (5000, 3000, 2000)


def native_binary() -> Path:
    configured = os.environ.get("DEWARPER_EXECUTABLE")
    if configured:
        return Path(configured).resolve()
    build = os.environ.get("DEWARPER_BUILD_DIR")
    if build:
        return (Path(build) / "autodewarp").resolve()
    for directory in ("build", "build-gui", "build-release"):
        candidate = ROOT / directory / "autodewarp"
        if candidate.is_file():
            return candidate
    raise SystemExit("No autodewarp build found: set DEWARPER_EXECUTABLE or DEWARPER_BUILD_DIR")


def native_tool(name: str) -> Path:
    return native_binary().parent / name


def work_root() -> Path:
    configured = os.environ.get("DEWARPER_TEST_WORK")
    if configured:
        return Path(configured).absolute()
    try:
        return native_binary().parent / "checks"
    except SystemExit:
        raise SystemExit("No scratch folder: set DEWARPER_TEST_WORK, DEWARPER_BUILD_DIR "
                         "or DEWARPER_EXECUTABLE") from None


def work_dir(name: str) -> Path:
    return work_root() / name


def diagnostic_file(folder: Path, artifact: str = 'report.json') -> Path:
    folder, name = Path(folder), Path(artifact)
    pattern = re.compile(r'(.+)\.' + re.escape(name.stem) +
                         r'(?:-(\d+))?' + re.escape(name.suffix))
    matches = []
    if folder.is_dir():
        for path in folder.iterdir():
            match = pattern.fullmatch(path.name)
            if match and path.is_file():
                matches.append((match[1], int(match[2] or 1), path))
    if len({prefix for prefix, _, _ in matches}) > 1:
        raise ValueError(f'Multiple sources have {artifact} in {folder}')
    return max(matches, key=lambda item: item[1])[2] if matches else folder / artifact


def real_image(collection: str, name: str) -> Path:
    manifest = json.loads((Path(__file__).with_name("real_images.json")).read_text())
    return Path(manifest[collection]["root"]) / name


def supplied(photographs: list[Path]) -> set[Path]:
    found = {path for path in photographs if path.is_file()}
    for path in photographs:
        if path not in found:
            print(f"skipped: {path} is missing", flush=True)
    if not found:
        raise SystemExit(77)
    return found
