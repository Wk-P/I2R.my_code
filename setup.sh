#!/usr/bin/env bash
# One-step dev setup on Linux / WSL2: .venv with the pinned packages (torch cu128), editable install, self-check.
# (The Docker lab deployment is deploy/install.sh.)
#
#   ./setup.sh              create / update .venv, then quick self-check + a short training run (~2 min)
#   ./setup.sh --no-train   skip the training run
#   ./setup.sh --recreate   delete .venv first
#
# Needs: an NVIDIA driver >= 570 for CUDA 12.8 (CPU-only works too) and uv (recommended,
# https://docs.astral.sh/uv/) or python3.12 with venv. First run downloads ~3 GB (PyTorch).
set -euo pipefail
cd "$(dirname "$0")"
train=1; recreate=0
for a in "$@"; do case "$a" in --no-train) train=0;; --recreate) recreate=1;; *) sed -n '2,10p' "$0"; exit 1;; esac; done
say() { printf '\n== %s\n' "$*"; }
py=.venv/bin/python
have_uv=0; command -v uv >/dev/null && have_uv=1
[ "$recreate" = 1 ] && [ -d .venv ] && { say "removing .venv"; rm -rf .venv; }

say "1/3 Python 3.12 environment (.venv)"
if [ ! -x "$py" ]; then
  if [ "$have_uv" = 1 ]; then uv venv .venv --python 3.12 --seed
  elif command -v python3.12 >/dev/null; then python3.12 -m venv .venv
  else echo "need uv (curl -LsSf https://astral.sh/uv/install.sh | sh) or python3.12 (sudo apt install python3.12-venv)"; exit 1; fi
fi
"$py" --version

say "2/3 packages (requirements.txt, torch 2.10.0+cu128) + editable install of src/"
if [ "$have_uv" = 1 ]; then
  uv pip install --python "$py" -r requirements.txt --index-strategy unsafe-best-match
  uv pip install --python "$py" -e . --no-deps
else
  "$py" -m pip install -r requirements.txt
  "$py" -m pip install -e . --no-deps
fi

say "3/3 self-check"
if [ "$train" = 1 ]; then "$py" src/scripts/selfcheck.py --train; else "$py" src/scripts/selfcheck.py; fi
printf '\nready. activate with: source .venv/bin/activate\n'
