# Adapted from github.com/ggldnl/mjlab (src/mjlab/datasets, Apache-2.0); modified.
"""Download and extract the original Ubisoft LAFAN BVH archive.

Run:
  pixi run -e datasets download --dataset lafan
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

import tyro

ARCHIVE_URL = (
  "https://github.com/ubisoft/ubisoft-laforge-animation-dataset/"
  "raw/610f0658a561c7ef208c396f5d3439844bd3459b/lafan1/lafan1.zip"
)
ARCHIVE_SHA256 = "ea918082b500a5d158e9d3aa39039df04cd42e25f5c02fe8f7e88e8e9365a977"
DEFAULT_DIR = Path("data") / "lafan"


def extract(archive: Path, output_dir: Path, overwrite: bool = False) -> int:
  """Extract BVH files without trusting paths stored in the archive."""
  count = 0
  with zipfile.ZipFile(archive) as source:
    for member in source.infolist():
      if member.is_dir() or Path(member.filename).suffix.lower() != ".bvh":
        continue
      destination = output_dir / "raw" / Path(member.filename).name
      if destination.exists() and not overwrite:
        continue
      destination.parent.mkdir(parents=True, exist_ok=True)
      with source.open(member) as src, destination.open("wb") as dst:
        shutil.copyfileobj(src, dst)
      count += 1
  return count


def main(
  output_dir: Path = DEFAULT_DIR,
  url: str = ARCHIVE_URL,
  keep_archive: bool = False,
  overwrite: bool = False,
) -> None:
  """Download the official archive and extract its BVH performances."""
  raw_dir = output_dir / "raw"
  if not overwrite and raw_dir.is_dir() and any(raw_dir.glob("*.bvh")):
    print(f"LAFAN: BVH files already in {raw_dir}")
    return

  archive = output_dir / "lafan1.zip"
  if overwrite or not archive.is_file():
    output_dir.mkdir(parents=True, exist_ok=True)
    partial = archive.with_suffix(".zip.part")
    try:
      with urllib.request.urlopen(url) as response, partial.open("wb") as output:
        shutil.copyfileobj(response, output)
      partial.replace(archive)
    except Exception as error:
      partial.unlink(missing_ok=True)
      raise RuntimeError(f"Could not download LAFAN from {url}: {error}") from error
  with archive.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
  if digest != ARCHIVE_SHA256:
    raise RuntimeError(f"{archive}: sha256 {digest}, expected {ARCHIVE_SHA256}")
  extracted = extract(archive, output_dir, overwrite)
  if not keep_archive:
    archive.unlink(missing_ok=True)
  print(f"LAFAN: extracted {extracted} BVH files under {raw_dir}")


if __name__ == "__main__":
  tyro.cli(main, config=(tyro.conf.AvoidSubcommands, tyro.conf.FlagConversionOff,
                         tyro.conf.UsePythonSyntaxForLiteralCollections))
