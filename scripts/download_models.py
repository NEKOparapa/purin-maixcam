"""Install the pinned Qualcomm float YAMNet export and its external weights."""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_YAMNET_URL = (
    "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/"
    "yamnet/releases/v0.69.0/yamnet-onnx-float.zip"
)
RELEASE_SHA256 = "c474976813fb7bd2ae433ba954c72804a2455fbbac91efdb73db9ea9a1cbc872"


def install(data: bytes, out: Path, digest: str) -> None:
    if hashlib.sha256(data).hexdigest() != digest.lower():
        raise ValueError("Unexpected SHA-256, leaving the installed files unchanged")
    if data.startswith(b"PK"):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            prefix = "yamnet-onnx-float/"
            labels = archive.read(prefix + "labels.txt")
            names = labels.decode().splitlines()
            if len(names) != 521 or names[132] != "Music" or names[277] != "Wind":
                raise ValueError("Incompatible YAMNet class map")
            files = {
                "yamnet.data": archive.read(prefix + "yamnet_onnx/yamnet.data"),
                "yamnet-labels.txt": labels,
                out.name: archive.read(prefix + "yamnet_onnx/yamnet.onnx"),
            }
    else:
        files = {out.name: data}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as directory:
        for name, content in files.items():
            (Path(directory) / name).write_bytes(content)
        for name in files:
            (Path(directory) / name).replace(out.parent / name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_YAMNET_URL)
    parser.add_argument("--sha256", default=RELEASE_SHA256, help="Trusted digest for custom URL")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models" / "yamnet.onnx",
    )
    args = parser.parse_args()
    try:
        req = urllib.request.Request(args.url, headers={"User-Agent": "purin-maixcam/0.1"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read(32 * 1024 * 1024)
        install(data, args.output.resolve(), args.sha256)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        print(f"Model installation failed: {exc}", file=sys.stderr)
        return 1
    print(f"Verified and installed YAMNet: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
