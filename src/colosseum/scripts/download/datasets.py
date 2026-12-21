"""Maintainer entry point to download raw datasets from upstream; remaining flags belong to the selected downloader."""
import argparse
from pathlib import Path
import runpy
import sys


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, add_help=False)
  parser.add_argument("--dataset", required=True,
                      choices=("lafan", "bones-seed"))
  if not sys.argv[1:] or sys.argv[1:] in (["--help"], ["-h"]):
    parser.print_help()
    return
  args, remaining = parser.parse_known_args()
  scripts = Path(__file__).resolve().parent
  sys.path.insert(0, str(scripts.parents[2]))
  modules = {"lafan": "lafan", "bones-seed": "bones_seed"}
  script = scripts / (modules[args.dataset] + ".py")
  sys.argv = [str(script), *remaining]
  runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
  main()
