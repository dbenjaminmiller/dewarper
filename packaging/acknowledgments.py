from __future__ import annotations

from pathlib import Path

INTRODUCTION = "Dewarper uses the following components."


def declaration(text: str, delimiter: str = "dewarper_notice", wrap: bool = False) -> str:
    if f'){delimiter}"' in text:
        raise RuntimeError(f"The notices contain the C++ raw string delimiter {delimiter}")
    separator = "\n    " if wrap else " "
    return f'inline constexpr const char kLibraryAcknowledgments[] ={separator}R"{delimiter}({text}){delimiter}";\n'


def write_if_changed(path: Path, content: str) -> None:
    if not path.is_file() or path.read_bytes() != content.encode("utf-8"):
        path.write_text(content, encoding="utf-8")


def write(folder: Path, text: str, header: str, header_path: Path | None = None) -> None:
    write_if_changed(folder / "ACKNOWLEDGMENTS", text)
    write_if_changed(header_path or folder / "acknowledgments.hpp", header)
