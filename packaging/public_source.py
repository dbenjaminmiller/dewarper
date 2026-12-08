from __future__ import annotations

import gzip
import io
import json
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile

TOP_LEVEL_FILES = {
    ".clang-format", ".gitattributes", ".gitignore", "CHANGELOG", "CMakeLists.txt",
    "CMakePresets.json", "Makefile", "README.md", "VERSION",
}
LEGAL_FILES = ("LICENSE*", "LICENCE*", "COPYING*", "COPYRIGHT*", "NOTICE*")
SOURCE_DIRECTORIES = ("src", "include", "cmake", "po", "resources", "packaging",
                      "third_party/nanosvg", "third_party/core-math", "third_party/models")
NOTICE_MANIFEST = "packaging/licenses/manifest.json"
KEPT_TEXTS = {"resources/help.md", "resources/ocr/readme.md", "third_party/core-math/README.md"}
OMITTED_NAMES = {".DS_Store", "__pycache__", ".pytest_cache", ".ruff_cache"}
OMITTED_SUFFIXES = {".pyc", ".pyo", ".a", ".so", ".dylib", ".dll", ".exe",
                    ".o", ".obj", ".jpg", ".jpeg", ".jp2", ".tif", ".tiff",
                    ".pdf", ".zip", ".gz", ".xz", ".bz2"}
PROSE_SUFFIXES = {".md", ".rst", ".html"}
PORTABLE_JSON = {"packaging/dependency-inventory.json", NOTICE_MANIFEST}
PRIVATE_PATH = re.compile(r"/(?:Users|Volumes|home)/[^\s\"']+")
CREDENTIAL = re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
                        r"(?:gh[pousr]_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16})")


def checkout_roots(root: Path) -> list[Path]:
    roots = [root]
    frozen = root / ".release-source.json"
    if frozen.is_file():
        roots.append(Path(json.loads(frozen.read_text())["origin"]))
    git = root / ".git"
    if git.is_file():
        gitdir = (root / git.read_text().strip().removeprefix("gitdir:").strip()).resolve()
        if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
            roots.append(gitdir.parent.parent.parent)
    return roots


def project_relative(value: str, roots: list[Path]) -> str:
    for root in roots:
        if value.startswith(str(root) + "/"):
            return value[len(str(root)) + 1:]
    return value


def notice_paths(manifest: bytes, roots: list[Path]) -> set[str]:
    paths = {NOTICE_MANIFEST, "packaging/licenses/upstream-sources.json"}
    for entry in json.loads(manifest):
        if entry.get("copy"):
            paths.add(entry["copy"])
        for value in [entry.get("source", ""), *entry.get("copyright_sources", [])]:
            value = project_relative(value, roots)
            if value.startswith("packaging/licenses/"):
                paths.add(value)
    return paths


def is_prose(relative: PurePosixPath) -> bool:
    return relative.suffix.lower() in PROSE_SUFFIXES or relative.name.lower().startswith("readme")


def is_source(relative: PurePosixPath, notices: set[str], fixtures: bool = False) -> bool:
    if any(part in OMITTED_NAMES or part.startswith(".") for part in relative.parts[1:]):
        return False
    if not fixtures and relative.suffix.lower() in OMITTED_SUFFIXES:
        return False
    if relative.parts[:2] == ("packaging", "licenses"):
        return relative.as_posix() in notices
    if "notices" in relative.parts or relative.as_posix() in KEPT_TEXTS:
        return True
    return not is_prose(relative)


def portable(name: str, data: bytes, roots: list[Path]) -> bytes:
    if name not in PORTABLE_JSON:
        return data

    def relative(item):
        if isinstance(item, dict):
            return {key: relative(value) for key, value in item.items()}
        if isinstance(item, list):
            return [relative(value) for value in item]
        if isinstance(item, str):
            return project_relative(item, roots)
        return item

    return (json.dumps(relative(json.loads(data)), indent=2) + "\n").encode()


def check(name: str, data: bytes) -> None:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    if PRIVATE_PATH.search(text):
        raise RuntimeError(f"Private local path found in {name}")
    if CREDENTIAL.search(text):
        raise RuntimeError(f"Possible credential material found in {name}")


def is_archived(root: Path, path: Path, notices: set[str]) -> bool:
    relative = path.relative_to(root)
    if path.is_symlink() or not path.is_file():
        return False
    if relative.parts[0] == "packaging" and relative.name == "verify.py":
        return False
    return is_source(relative, notices)


def collect(root: Path) -> dict[str, tuple[bytes, int]]:
    roots = checkout_roots(root)
    notices = notice_paths((root / NOTICE_MANIFEST).read_bytes(), roots)
    paths = {root / name for name in TOP_LEVEL_FILES if (root / name).is_file()}
    for name in SOURCE_DIRECTORIES:
        paths.update(path for path in (root / name).rglob("*") if is_archived(root, path, notices))
    paths.update(path for pattern in LEGAL_FILES
                 for path in root.glob(pattern) if path.is_file())
    files = {}
    for path in sorted(paths):
        relative = path.relative_to(root).as_posix()
        data = portable(relative, path.read_bytes(), roots)
        check(relative, data)
        executable = path.stat().st_mode & stat.S_IXUSR
        files[relative] = (data, 0o755 if executable else 0o644)
    return files


def write_archive(path: Path, name: str, files: dict[str, tuple[bytes, int]], epoch: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=epoch, compresslevel=9) as compressed:
            with tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as archive:
                for relative, (data, mode) in sorted(files.items()):
                    info = tarfile.TarInfo(name + "/" + relative)
                    info.size, info.mode, info.mtime = len(data), mode, epoch
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    archive.addfile(info, io.BytesIO(data))
    temporary.replace(path)
