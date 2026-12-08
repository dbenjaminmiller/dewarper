import base64
import hashlib
from pathlib import Path

FIXTURES = Path(__file__).with_name("codec-fixtures")
FORMATS = ("png", "jpg", "tif", "jp2", "miff", "heic", "avif", "webp", "exr")


def check_format(data: bytes, extension: str) -> None:
    signatures = {
        "png": (b"\x89PNG\r\n\x1a\n",),
        "jpg": (b"\xff\xd8\xff",),
        "tif": (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"),
        "jp2": (b"\x00\x00\x00\x0cjP  \r\n\x87\n",),
        "miff": (b"id=ImageMagick",),
        "exr": (b"\x76\x2f\x31\x01",),
    }
    if extension in signatures:
        matches = data.startswith(signatures[extension])
    elif extension == "webp":
        matches = data.startswith(b"RIFF") and data[8:12] == b"WEBP"
    elif extension in {"heic", "avif"}:
        matches = data[4:8] == b"ftyp" and data[8:12] == extension.encode("ascii")
    else:
        raise ValueError(f"Unknown fixture format: {extension}")
    if not matches:
        raise ValueError(f"Fixture bytes are not {extension}")


def materialize(directory: Path, formats=FORMATS, *, stem="blank") -> list[Path]:
    if not stem or Path(stem).name != stem or stem in {".", ".."}:
        raise ValueError("Fixture stem must be a single filename")
    checksums = dict(line.split()[::-1]
                     for line in (FIXTURES / "SHA256SUMS").read_text().splitlines())
    inputs = []
    for extension in formats:
        if extension not in FORMATS:
            raise ValueError(f"Unknown fixture format: {extension}")
        name = f"blank.{extension}"
        encoded = (FIXTURES / (name + ".base64")).read_bytes()
        data = base64.b64decode(b"".join(encoded.split()), validate=True)
        if hashlib.sha256(data).hexdigest() != checksums[name]:
            raise ValueError(f"Fixture checksum mismatch: {name}")
        check_format(data, extension)
        inputs.append((directory / f"{stem}.{extension}", data))
    directory.mkdir(parents=True, exist_ok=True)
    for path, data in inputs:
        path.write_bytes(data)
    return [path for path, _ in inputs]
