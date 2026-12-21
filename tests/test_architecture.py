"""Architecture and entry-point guardrails (no GPU required)."""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "src" / "colosseum"


def iter_py_files() -> list[Path]:
  return sorted(p for p in PKG.rglob("*.py") if "__pycache__" not in p.parts)


def imported_modules(path: Path) -> set[str]:
  tree = ast.parse(path.read_text(), filename=str(path))
  mods: set[str] = set()
  for node in ast.walk(tree):
    if isinstance(node, ast.Import):
      mods.update(alias.name for alias in node.names)
    elif isinstance(node, ast.ImportFrom) and node.module:
      mods.add(node.module)
  return mods


def test_core_never_imports_tools() -> None:
  offenders = []
  for path in iter_py_files():
    rel = path.relative_to(PKG)
    if rel.parts[0] == "tools":
      continue
    bad = sorted(m for m in imported_modules(path) if m == "colosseum.tools" or m.startswith("colosseum.tools."))
    if bad:
      offenders.append(f"{rel}: {bad}")
  assert not offenders, "Core/scripts must not import colosseum.tools:\n" + "\n".join(offenders)


def test_scripts_are_leaf_only() -> None:
  offenders = []
  for path in iter_py_files():
    rel = path.relative_to(PKG)
    if rel.parts[0] == "scripts":
      continue
    bad = sorted(m for m in imported_modules(path) if m == "colosseum.scripts" or m.startswith("colosseum.scripts."))
    if bad:
      offenders.append(f"{rel}: {bad}")
  assert not offenders, "Nothing outside scripts/ may import colosseum.scripts:\n" + "\n".join(offenders)


def test_core_never_imports_task_mdp() -> None:
  offenders = []
  for path in iter_py_files():
    rel = path.relative_to(PKG)
    if rel.parts[0] in ("tasks", "scripts", "tools"):
      continue
    for mod in imported_modules(path):
      if re.match(r"^colosseum\.tasks\.[^.]+\.mdp(?:\.|$)", mod):
        offenders.append(f"{rel} imports {mod}")
  assert not offenders, "Core must not import task-local mdp/:\n" + "\n".join(offenders)


def test_locomotion_mdp_is_locomotion_only() -> None:
  offenders = []
  for path in iter_py_files():
    rel = path.relative_to(PKG)
    if rel.parts[:2] == ("tasks", "locomotion"):
      continue
    for mod in imported_modules(path):
      if mod == "colosseum.tasks.locomotion.mdp" or mod.startswith("colosseum.tasks.locomotion.mdp."):
        offenders.append(f"{rel} imports {mod}")
  assert not offenders, "tasks/locomotion/mdp/ must only be used by locomotion:\n" + "\n".join(offenders)


def test_pixi_modules_import() -> None:
  pixi = (ROOT / "pixi.toml").read_text()
  modules = sorted(set(re.findall(r"python -m (colosseum\.[a-zA-Z0-9_.]+)", pixi)))
  assert modules, "Expected python -m colosseum.* tasks in pixi.toml"
  for mod in modules:
    importlib.import_module(mod)
