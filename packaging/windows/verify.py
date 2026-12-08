#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import zipfile

from windows_targets import build_directory, system_library

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codec_fixtures import FORMATS, materialize
from release_version import release_version

EXECUTABLES = ("autodewarp.exe", "autodewarp-batch.exe", "dewarper.exe")
ARCHIVE_MEMBERS = {*EXECUTABLES, "COPYING", "ACKNOWLEDGMENTS"}


def load_target_check():
    specification = importlib.util.spec_from_file_location(
        "check_target", Path(__file__).with_name("check-target.py"))
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def windows_path(path: Path) -> str:
    return "Z:" + str(path.resolve()).replace("/", "\\")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_payload(payload: Path, root: Path, *, archive: Path | None = None,
                    build: Path | None = None) -> dict:
    if archive is not None:
        archive = archive.resolve()
        digest = sha256(archive)
        with zipfile.ZipFile(archive) as contents:
            members = contents.infolist()
            names = [member.filename for member in members]
            if len(names) != len(ARCHIVE_MEMBERS) or set(names) != ARCHIVE_MEMBERS:
                raise RuntimeError("Windows ZIP must contain exactly five unique root files: "
                                   + ", ".join(sorted(ARCHIVE_MEMBERS)))
            for member in members:
                kind = stat.S_IFMT(member.external_attr >> 16)
                if member.is_dir() or member.external_attr & 0x10 or kind not in (0, stat.S_IFREG):
                    raise RuntimeError(f"Windows ZIP member is not a regular file: {member.filename}")
            payload.mkdir()
            for member in members:
                with contents.open(member) as source, (payload / member.filename).open("xb") as out:
                    shutil.copyfileobj(source, out)
        if sha256(archive) != digest:
            raise RuntimeError("Windows ZIP changed during verification")
        return {"kind": "archive", "path": str(archive), "sha256": digest}
    if build is None:
        raise ValueError("a Windows archive or build directory is required")
    payload.mkdir()
    for filename in EXECUTABLES:
        shutil.copy2(build / filename, payload / filename)
    shutil.copy2(root / "COPYING", payload / "COPYING")
    return {"kind": "build", "path": str(build.resolve())}


def wine_environment(work: Path) -> dict:
    environment = {
        key: value for key, value in os.environ.items()
        if not key.startswith(("MAGICK_", "WINE"))
    }
    environment["WINEPREFIX"] = str(work / "wine-prefix")
    environment["WINEDEBUG"] = "-all"
    environment["WINEDLLOVERRIDES"] = "winemac.drv=d;winemenubuilder.exe=d;mscoree=;mshtml="
    return environment


def extract_installer(installer: Path, payload: Path, objdump: str) -> dict:
    digest = sha256(installer)
    subprocess.run(["7zz", "x", "-y", "-bso0", "-bsp0", "-x!$PLUGINSDIR", "-o" + str(payload),
                    str(installer)], check=True)
    if sha256(installer) != digest:
        raise RuntimeError("Windows installer changed during verification")
    required = {*EXECUTABLES, "COPYING", "ACKNOWLEDGMENTS", "WinSparkle.dll", "models"}
    missing = required - {path.name for path in payload.iterdir()}
    if missing:
        raise RuntimeError(f"The installer lacks {sorted(missing)}")
    present = {path.name.lower() for path in payload.glob("*.dll")}
    for binary in sorted([*payload.glob("*.exe"), *payload.glob("*.dll")]):
        listing = subprocess.check_output([objdump, "-p", str(binary)], text=True)
        for name in re.findall(r"DLL Name: (\S+)", listing):
            if name.lower() not in present and not system_library(name):
                raise RuntimeError(f"{binary.name} loads {name}, which the installer does not install")
    return {"kind": "installer", "path": str(installer.resolve()), "sha256": digest}


def verify_installation(args, installer: Path, work: Path, root: Path, report: dict) -> None:
    environment = wine_environment(work)

    def wine(*command: str) -> subprocess.CompletedProcess:
        result = subprocess.run([args.wine, *command], env=environment, capture_output=True,
                                text=True, errors="replace", timeout=600)
        subprocess.run([args.wine + "server", "-w"], env=environment, timeout=600)
        return result

    uninstall = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\Dewarper"
    if wine("reg", "query", uninstall).returncode == 0:
        raise RuntimeError("A fresh Wine prefix already has Dewarper's uninstall entry")
    profile = next((work / "wine-prefix/drive_c/users").glob("*/AppData"))
    installed = profile / "Local/Programs/Dewarper"
    shortcut = profile / "Roaming/Microsoft/Windows/Start Menu/Programs/Dewarper.lnk"
    stray = installed / "not-dewarpers.txt"
    stray.parent.mkdir(parents=True)
    stray.write_text("The installer must leave this file alone.\n")
    wine(str(installer), "/S")
    entry = wine("reg", "query", uninstall).stdout
    if not (installed / "dewarper.exe").is_file() or not shortcut.is_file() or "DisplayVersion" not in entry:
        raise RuntimeError("The installer did not install Dewarper, its Start menu shortcut and its uninstall entry")
    if not stray.is_file():
        raise RuntimeError("The installer removed a file it had not installed")
    report["installation"] = {"folder": sorted(path.name for path in installed.iterdir()),
                              "uninstall_entry": entry.strip()}
    try:
        loaded = subprocess.run([args.wine, str(installed / "dewarper.exe")],
                                env={**environment, "WINEDEBUG": "+loaddll"}, cwd=installed,
                                capture_output=True, timeout=60).stderr.decode(errors="replace")
    except subprocess.TimeoutExpired as running:
        loaded = (running.stderr or b"").decode(errors="replace")
    subprocess.run([args.wine + "server", "-k"], env=environment, timeout=120)
    if not re.search(r'Programs\\+Dewarper\\+WinSparkle\.dll" at \S+: native', loaded):
        raise RuntimeError("The installed dewarper.exe did not load the WinSparkle.dll beside it")
    report["installation"]["gui_loads_winsparkle"] = True
    verify_runtime(args, installed, work, root, report)
    listed = installed / "installed-files.txt"
    (installed / "retired.dll").write_bytes(b"MZ")
    listed.write_bytes(listed.read_bytes() + b"retired.dll\r\n")
    wine(str(installer), "/S")
    if (installed / "retired.dll").exists() or not stray.is_file() or not (installed / "dewarper.exe").is_file():
        raise RuntimeError("The update kept a file its previous version installed, or removed another")
    report["update"] = "removed a retired file, kept a file it had not installed"
    wine(str(installed / "uninstall.exe"), "/S")
    left = sorted(path.name for path in installed.iterdir())
    if left != [stray.name] or shortcut.exists() or wine("reg", "query", uninstall).returncode == 0:
        raise RuntimeError(f"The uninstaller left {left}, the shortcut or the uninstall entry, "
                           "or removed a file it had not installed")
    report["uninstallation"] = ("removed what it installed, the shortcut and the uninstall entry, "
                                "and kept a file it had not installed")


def verify_runtime(args, payload: Path, work: Path, root: Path, report: dict) -> None:
    environment = wine_environment(work)

    def run_cli(arguments: list[str], name: str,
                program: str = "autodewarp.exe") -> subprocess.CompletedProcess:
        result = subprocess.run(
            [args.wine, str(payload / program), *arguments],
            env=environment, cwd=payload, capture_output=True, text=True,
            errors="replace", timeout=180,
        )
        (work / (name + ".log")).write_text(result.stdout + result.stderr)
        if result.returncode != 0:
            raise RuntimeError(f"{name} failed with status {result.returncode}; see {work / (name + '.log')}")
        return result

    report["wine"] = subprocess.check_output([args.wine, "--version"], text=True).strip()
    release = release_version(root)
    for program, log_prefix, report_key in (("autodewarp", "", "version"),
                                             ("autodewarp-batch", "batch-", "batch_version")):
        help_result = run_cli(["--help"], log_prefix + "help", program + ".exe")
        if f"Usage: {program} " not in help_result.stdout:
            raise RuntimeError(f"The command-line help did not identify {program}")
        expected_version = program + " " + release
        version = run_cli(["--version"], log_prefix + "version", program + ".exe").stdout.strip()
        if version != expected_version:
            raise RuntimeError(f"Unexpected release banner: {version!r}; expected {expected_version!r}")
        report[report_key] = version

    inputs = work / "inputs 日本語 é"
    outputs = work / "outputs 日本語 é"
    inputs.mkdir()
    outputs.mkdir()
    for source in materialize(inputs, FORMATS, stem="白紙"):
        extension = source.suffix[1:]
        output = outputs / ("補正-" + extension + ".tif")
        run_cli(
            [windows_path(source), windows_path(output), "--width", "128",
             "--1", "--non-music", "--non-crinkled"],
            "import-" + extension,
        )
        metadata = subprocess.check_output(
            [args.magick, "identify", "-format", "%w %h %C", str(output)], text=True
        ).strip()
        if metadata != "128 192 LZW":
            raise RuntimeError(f"Unexpected {extension} output geometry/compression: {metadata}")
        report["imports"].append({"format": extension, "metadata": metadata, "result": "pass"})
        print(f"{extension}: {metadata}", flush=True)
    exports = work / "batch 日本語 é"
    sources = [inputs / ("白紙." + extension) for extension in FORMATS]
    run_cli(["--output-dir", windows_path(exports), "--width", "128",
             "--1", "--non-music", "--non-crinkled", *map(windows_path, sources)],
            "batch", "autodewarp-batch.exe")
    written = sorted(exports.iterdir())
    if len(written) != len(sources) or not all(path.name.endswith(".tif") for path in written):
        raise RuntimeError(f"Unexpected autodewarp-batch exports: {[path.name for path in written]}")
    for output in written:
        metadata = subprocess.check_output(
            [args.magick, "identify", "-format", "%w %h %C", str(output)], text=True
        ).strip()
        if metadata != "128 192 LZW":
            raise RuntimeError(f"Unexpected batch export geometry/compression: {output.name}: {metadata}")
    report["batch"] = {"formats": list(FORMATS), "exports": len(written),
                       "metadata": "128 192 LZW", "result": "pass"}
    print(f"autodewarp-batch: {len(written)} exports", flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path,
                        help="Release ZIP to validate and extract; never reads build executables")
    source.add_argument("--installer", type=Path,
                        help="Release installer to inspect, then install and uninstall under Wine")
    source.add_argument("--build", type=Path,
                        help="Development build tree (default: build-windows-ARCH in the build root)")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--wine", default="wine")
    parser.add_argument("--magick", default="magick")
    parser.add_argument("--arch", choices=("amd64", "arm64"), default="amd64",
                        help="Target architecture of the executables (Wine runs only amd64)")
    parser.add_argument("--objdump", help="llvm-objdump for the import/PE-version check")
    parser.add_argument("--target-check-only", action="store_true",
                        help="Only check PE versions and imports against the minimum Windows")
    args = parser.parse_args(argv)
    if args.arch != "amd64" and not args.target_check_only:
        parser.error("Wine execution checks require --arch amd64; use --target-check-only")
    if args.archive is None and args.installer is None:
        args.build = args.build or build_directory(args.arch)
    root = Path(__file__).resolve().parents[2]
    work = args.work.resolve()
    try:
        work.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("--work must be a new directory so older resources cannot affect the check")
    payload = work / "portable 日本語 é"
    report = {"architecture": args.arch, "status": "started", "runtime_checks": "not_run",
              "gui_runtime": "not_run", "imports": []}
    try:
        target_check = load_target_check()
        objdump = args.objdump or target_check.find_objdump(args.arch)
        report["source"] = (extract_installer(args.installer, payload, objdump) if args.installer
                            else prepare_payload(payload, root, archive=args.archive, build=args.build))
        report["payload"] = {path.name: sha256(path) for path in sorted(payload.iterdir())
                             if path.is_file()}
        target_reports = [target_check.check_executable(payload / name, args.arch, objdump)
                          for name in EXECUTABLES]
        (work / "target-check.json").write_text(json.dumps(target_reports, indent=2) + "\n")
        violations = [f"{Path(item['file']).name}: {violation}"
                      for item in target_reports for violation in item["violations"]]
        if violations:
            raise RuntimeError("Minimum Windows check failed:\n" + "\n".join(violations))
        print(f"{target_reports[0]['target']} import and PE-version check: pass", flush=True)
        if not args.target_check_only:
            report["runtime_checks"] = "started"
            if args.installer:
                verify_installation(args, args.installer.resolve(), work, root, report)
            else:
                verify_runtime(args, payload, work, root, report)
            report["runtime_checks"] = "passed"
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        if report["runtime_checks"] == "started":
            report["runtime_checks"] = "failed"
        raise
    finally:
        (work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(work / "report.json")


if __name__ == "__main__":
    main()
