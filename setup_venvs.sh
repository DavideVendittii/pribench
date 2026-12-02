#!/usr/bin/env bash
# Create (or rebuild) the project virtual environments.
#
#   ./setup_venvs.sh [bench|vllm|all] [--recreate]
#
#   bench  .venv          <- requirements.txt       the benchmark harness (default)
#   vllm   ~/vllm-env     <- pip install vllm       only for self-hosted models (several GB)
#   all    both
#
# --recreate  delete the venv first. A venv whose activate script points at a
#             different path (e.g. after moving the folder) is rebuilt automatically.
#
# Env overrides: PYTHON=python3.13 ./setup_venvs.sh bench
#                VLLM_VENV=/some/path (default: ~/vllm-env; keep `vllm_command` in configs/experiment.yaml in sync)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PYTHON="${PYTHON:-python3}"

target="bench"
recreate=0
for arg in "$@"; do
  case "$arg" in
    bench|vllm|all) target="$arg" ;;
    --recreate|-f)      recreate=1 ;;
    -h|--help)          sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $arg (try --help)" >&2; exit 2 ;;
  esac
done

command -v "$PYTHON" >/dev/null || { echo "python not found: $PYTHON" >&2; exit 1; }

# make_venv <venv dir>: create it, or rebuild it if --recreate or if it was made at another path
make_venv() {
  local venv="$1"
  if [[ -d "$venv" ]]; then
    if (( recreate )); then
      echo "==> removing $venv"; rm -rf "$venv"
    elif ! grep -qF "$venv" "$venv/bin/activate" 2>/dev/null; then
      echo "==> $venv is stale (created at another path); rebuilding"; rm -rf "$venv"
    fi
  fi
  if [[ ! -d "$venv" ]]; then
    echo "==> creating $venv with $("$PYTHON" --version 2>&1)"
    "$PYTHON" -m venv "$venv"
  fi
}

# build_venv <venv dir> <requirements file>
build_venv() {
  local venv req
  venv="$(realpath -m "$1")"; req="$2"
  [[ -f "$req" ]] || { echo "missing requirements file: $req" >&2; exit 1; }
  make_venv "$venv"
  echo "==> installing $req"
  "$venv/bin/python" -m pip install --upgrade pip
  "$venv/bin/python" -m pip install -r "$req"
  echo "==> done: source $venv/bin/activate"
}

build_vllm() {
  local venv
  venv="$(realpath -m "${VLLM_VENV:-$HOME/vllm-env}")"
  make_venv "$venv"
  if "$venv/bin/python" -m pip show vllm >/dev/null 2>&1; then
    echo "==> vllm already installed: $("$venv/bin/vllm" --version 2>&1 | tail -n 1)"
  else
    echo "==> installing vllm (large download)"
    "$venv/bin/python" -m pip install --upgrade pip uv
    "$venv/bin/uv" pip install --python "$venv/bin/python" vllm
  fi
  echo "==> vllm command: $venv/bin/vllm"
}

if [[ "$target" == bench || "$target" == all ]]; then build_venv "$ROOT/.venv" "$ROOT/requirements.txt"; fi
if [[ "$target" == vllm  || "$target" == all ]]; then build_vllm; fi
