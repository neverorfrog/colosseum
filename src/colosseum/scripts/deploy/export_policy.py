"""Copy a registered policy into a deployment checkout that follows the manifest interface.

The deploy code loads <model-path>/rl/<robot>/<file> (+ <file>.manifest.yaml), where <file> is
models.yaml[<robot>][<slot>] and models.yaml is found by name under <config-root>: the same
paths it receives as SPQR_MODEL_PATH and SPQR_CONFIG_ROOT.

  pixi run python -m colosseum.scripts.deploy.export_policy --policy t1-locomotion \
      --version oct27 --model-path <checkout>/models --config-root <checkout>/config --slot Locomotion

Without --config-root/--slot it only copies the files.
"""

import argparse
import shutil
from pathlib import Path

import yaml

from colosseum.utils.model_registry import MODELS_DIR, ModelRegistry


def export_policy(policy: str, version: str, model_path: Path, config_root: Path | None, slot: str | None) -> Path:
  if (config_root is None) != (slot is None):
    raise ValueError("--config-root and --slot go together: both select the policy, neither only copies it")
  entry = ModelRegistry.get(policy, version)
  if entry is None:
    raise KeyError(f"No registered model {policy}/{version}")
  source = MODELS_DIR / policy / entry["file"]
  manifest = source.with_suffix(".manifest.yaml")
  for artifact in (source, manifest):
    if not artifact.is_file():
      raise FileNotFoundError(f"{artifact} not found")
  # Found before copying, so a wrong --config-root leaves the checkout untouched.
  models_yamls = sorted(config_root.rglob("models.yaml")) if slot else []
  if slot and len(models_yamls) != 1:
    raise FileNotFoundError(f"Expected exactly one models.yaml under {config_root}, found {models_yamls}")

  robot = policy.split("-", 1)[0]
  relative = Path(policy) / version / source.name
  target = model_path / "rl" / robot / relative
  target.parent.mkdir(parents=True, exist_ok=True)
  shutil.copy2(source, target)
  shutil.copy2(manifest, target.with_suffix(".manifest.yaml"))
  print(f"Copied {policy}/{version} to {target}")

  if slot:
    config = yaml.safe_load(models_yamls[0].read_text()) or {}
    config.setdefault(robot, {})[slot] = relative.as_posix()
    models_yamls[0].write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Selected {robot}.{slot} = {relative} in {models_yamls[0]}")
  return target


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--policy", required=True)
  parser.add_argument("--version", required=True)
  parser.add_argument("--model-path", type=Path, required=True, help="The checkout's SPQR_MODEL_PATH")
  parser.add_argument("--config-root", type=Path, help="The checkout's SPQR_CONFIG_ROOT")
  parser.add_argument("--slot", help="Body-policy slot to select in models.yaml (e.g. Locomotion)")
  args = parser.parse_args()
  config_root = args.config_root.expanduser() if args.config_root else None
  export_policy(args.policy, args.version, args.model_path.expanduser(), config_root, args.slot)


if __name__ == "__main__":
  main()
