#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

dataset=work/1080p/colmap
checkpoint=work/1080p/training/trained_model_params.npz
if [[ ! -f "$dataset/sparse/cameras.bin" || ! -f "$checkpoint" ]]; then
  printf 'The full-resolution COLMAP dataset and 1080p checkpoint are required.\n' >&2
  exit 1
fi
sam=.tools/sam2-official
weights=.tools/sam2-weights/sam2.1_hiera_base_plus.pt
mkdir -p .tools/sam2-weights work/chair-only/logs
if [[ ! -d "$sam/.git" ]]; then
  git clone --filter=blob:none --no-checkout https://github.com/facebookresearch/sam2.git "$sam"
fi
git -C "$sam" checkout --detach 2b90b9f5ceec907a1c18123530e92e794ad901a4
patch="$PWD/scripts/sam2-mps-video.patch"
if ! git -C "$sam" apply --reverse --check "$patch" 2>/dev/null; then
  git -C "$sam" apply "$patch"
fi
if ! .venv/bin/python -c 'import torch, sam2' 2>/dev/null; then
  SAM2_BUILD_CUDA=0 uv pip install --python .venv/bin/python "./$sam"
fi
if [[ ! -s "$weights" ]]; then
  curl --fail --location --retry 2 --output "$weights.tmp" https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt
  mv "$weights.tmp" "$weights"
fi

PYTHONPATH=scripts .venv/bin/python -c 'from pipeline_state import start; start()'
.venv/bin/python -u scripts/segment_chair.py --prepare
PYTHONPATH="$sam" PYTORCH_ENABLE_MPS_FALLBACK=1 \
  .venv/bin/python -u scripts/segment_chair.py 2>&1 | tee work/chair-only/logs/masks.log
PYTHONPATH="$sam" PYTORCH_ENABLE_MPS_FALLBACK=1 \
  .venv/bin/python -u scripts/track_chair.py 2>&1 | tee work/chair-only/logs/track.log
.venv/bin/python -u scripts/refine_chair.py 2>&1 | tee work/chair-only/logs/refine.log
.venv/bin/python -u scripts/export_scene.py --add-chair work/chair-only/training
