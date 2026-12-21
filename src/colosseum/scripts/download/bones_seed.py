"""Download a pinned BONES-SEED Uniform release with content verification.

Accept the dataset conditions on Hugging Face, then run:
  pixi run -e datasets download --dataset bones-seed

``soma_uniform.tar.gz`` is kept compressed on disk; ``extract`` unpacks
requested BVH takes on demand.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

REPOSITORY = "bones-studio/seed"
DATASET_URL = f"https://huggingface.co/datasets/{REPOSITORY}"
REVISION = "2f59b2077b9da34dd4e43618e705c7cb962c9a66"
DEFAULT_DIR = Path("data") / "bones-seed"

# (relative path, size, hash algorithm, expected digest).
FILES = (
  ("README.md", 16901, "git-sha1",
   "3bafc6a6de418d1f9269d71141d8c9c37180cbab"),
  ("LICENSE.md", 21781, "git-sha1",
   "a76739044205e2171bcfef654af57c34b2c7f476"),
  ("metadata/seed_metadata_v004.parquet", 4499876, "sha256",
   "7cbe5624f91ae19af3feee69cff74b2cf553fb26367c8edc4b674c3d8ea97e7d"),
  ("metadata/seed_metadata_v002_temporal_labels.jsonl", 58447630, "sha256",
   "302da3c319bbed4f712fa22a4d71b5288493911140cd72579e29de2ac324d634"),
  ("soma_shapes/soma_base_fit_mhr_params.npz", 1877, "sha256",
   "61f0b96c8386a19d44823faf4399816642b7e20691ed5b398c7402921090096e"),
  ("soma_shapes/soma_base_rig/soma_base_skel_minimal.bvh", 23062, "git-sha1",
   "4df9986a019ae6c21649f3a151d875749f1b0b9c"),
  ("soma_shapes/soma_base_rig/soma_base_skel_minimal.usd", 3471219, "git-sha1",
   "459c0108d110feb999317352111f4a6d3bbb9d94"),
  ("soma_uniform.tar.gz", 45188088297, "sha256",
   "0c1fd91628d2644d0d7c0b735ae64faa5fa79834280bc1ce7860a871e55f912c"),
)


def extract(members: list[str], bones_dir: Path = DEFAULT_DIR) -> None:
  """Extract ``members`` (relative to ``bones_dir``) from ``soma_uniform.tar.gz`` in one pass."""
  archive = bones_dir / "soma_uniform.tar.gz"
  if not members or not archive.is_file():
    return
  subprocess.run(["tar", "xzf", archive.name, *members], cwd=bones_dir, check=True)


def verify(path: Path, size: int, algorithm: str, expected: str, *, full_hash: bool = True) -> None:
  if path.is_symlink() or not path.is_file():
    raise ValueError(f"Expected a regular file: {path}")
  if path.stat().st_size != size:
    raise ValueError(f"{path}: size mismatch; expected {size}")
  if not full_hash:
    return
  digest = hashlib.sha256() if algorithm == "sha256" else hashlib.sha1()
  if algorithm == "git-sha1":
    digest.update(f"blob {size}\0".encode())
  with path.open("rb") as stream:
    for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
      digest.update(block)
  if digest.hexdigest() != expected:
    raise ValueError(f"{path}: {algorithm} mismatch")
  print(f"Verified: {path}", flush=True)


def authenticate(prompt_login: bool) -> None:
  from huggingface_hub import auth_check, get_token, login
  from huggingface_hub.errors import DeviceCodeError, HfHubHTTPError

  access_instructions = f"Review and accept the dataset conditions at {DATASET_URL}."
  if not get_token():
    if not prompt_login or not sys.stdin.isatty():
      raise SystemExit(
        f"BONES-SEED requires Hugging Face authentication.\n{access_instructions}\n"
        "Set HF_TOKEN with read access, or run from an interactive terminal."
      )
    print(
      f"\n==> Log in to Hugging Face for BONES-SEED\n{access_instructions}\n"
      "Log in with the same account.",
      flush=True,
    )
    try:
      login(add_to_git_credential=False)
    except (DeviceCodeError, HfHubHTTPError, ValueError) as error:
      raise SystemExit(f"BONES-SEED: Hugging Face login failed. {error}") from None

  try:
    auth_check(REPOSITORY, repo_type="dataset", token=True)
  except HfHubHTTPError as error:
    if error.response.status_code not in (401, 403):
      raise
    raise SystemExit(
      f"Hugging Face denied BONES-SEED access.\n{access_instructions}\n"
      "Rerun with a saved login or HF_TOKEN from the same account with read access."
    ) from None


def main(
  output_dir: Path = DEFAULT_DIR,
  metadata_only: bool = False,
  prompt_login: bool = True,
  verify_existing: bool = False,
) -> None:
  """Download the pinned BONES-SEED Uniform release into ``output_dir``."""
  selected = tuple(
    entry for entry in FILES
    if not metadata_only or entry[0] != "soma_uniform.tar.gz"
  )

  for relative, size, algorithm, expected in selected:
    destination = output_dir / relative
    if destination.exists() or destination.is_symlink():
      verify(destination, size, algorithm, expected, full_hash=verify_existing)

  missing = [entry for entry in selected if not (output_dir / entry[0]).exists()]
  if not missing:
    print(f"BONES-SEED: {len(selected)} files already in {output_dir}")
    return

  from huggingface_hub import hf_hub_download

  authenticate(prompt_login)
  print(f"Dataset: {REPOSITORY}@{REVISION}", flush=True)
  for relative, size, algorithm, expected in missing:
    destination = output_dir / relative
    downloaded = Path(hf_hub_download(
      repo_id=REPOSITORY,
      repo_type="dataset",
      revision=REVISION,
      filename=relative,
      local_dir=output_dir,
      token=True,
    ))
    if downloaded.resolve() != destination.resolve():
      raise RuntimeError(f"Unexpected download destination: {downloaded}")
    verify(destination, size, algorithm, expected, full_hash=True)
  shutil.rmtree(output_dir / ".cache", ignore_errors=True)
  print(f"Complete: {len(selected)} verified files at {output_dir}", flush=True)


if __name__ == "__main__":
  import tyro

  tyro.cli(main, config=(tyro.conf.AvoidSubcommands, tyro.conf.FlagConversionOff,
                         tyro.conf.UsePythonSyntaxForLiteralCollections))
