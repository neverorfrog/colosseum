#!/usr/bin/env bash
# Bootstrap an existing checkout.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./setup.sh [options]

Initialize submodules, install the locked Pixi training environment, and verify the
Python installation.
Requires Git, Linux x86-64, and an NVIDIA driver supporting CUDA 12.0+.
Installs Pixi with curl if it is missing (curl is required for this step).

Options:
  --retarget        Also install the retargeting environment (SOMA, OmniRetarget).
  --omniretarget    Alias for --retarget.
  --docs            Also install the documentation environment.
  --skip-submodules Skip submodule initialization/update.
  -h, --help        Show this help.

Re-run after a failure; existing environments are reused.
EOF
}

die() { printf 'setup: %s\n' "$*" >&2; exit 1; }
step() { printf '\n==> %s\n' "$*"; }

retarget=false
docs=false
skip_submodules=false
while (($#)); do
  case "$1" in
    --omniretarget|--retarget) retarget=true; shift ;;
    --docs) docs=true; shift ;;
    --skip-submodules) skip_submodules=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown option: $1 (see --help)" ;;
  esac
done

command -v git >/dev/null || die 'Git is required.'
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || die 'The Pixi workspace requires Linux x86-64.'
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$repo_root"
[[ -f pixi.toml ]] || die 'Run this script from a complete colosseum checkout.'
git rev-parse --is-inside-work-tree >/dev/null
trap 'printf "\nsetup: Failed at line %s. Fix the error above and re-run ./setup.sh with the same options.\n" "$LINENO" >&2' ERR

if ! command -v pixi >/dev/null; then
  pixi_bin_dir=${PIXI_BIN_DIR:-${PIXI_HOME:-$HOME/.pixi}/bin}
  export PATH="$pixi_bin_dir:$PATH"
  if ! command -v pixi >/dev/null; then
    command -v curl >/dev/null || die 'curl is required to install Pixi.'
    step 'Install Pixi'
    curl -fsSL https://pixi.sh/install.sh | sh
    command -v pixi >/dev/null || die "Pixi installation finished but pixi was not found in $pixi_bin_dir."
  fi
fi

if ! "$skip_submodules"; then
  step 'Initialize recursive Git submodules at the committed revisions'
  git submodule sync --recursive
  git submodule update --init --recursive
fi

step 'Install the locked training environment'
pixi install --locked -e default
if "$retarget"; then
  step 'Install the locked retargeting environment (SOMA and OmniRetarget)'
  pixi install --locked -e retarget
fi
if "$docs"; then
  step 'Install the locked documentation environment'
  pixi install --locked -e docs
fi

step 'Verify Python imports'
pixi run --locked -e default python -c 'import colosseum, mjlab; print("colosseum and mjlab: OK")'
printf '\nSetup complete. Run commands with pixi run (see docs/guide/setup.md).\n'
