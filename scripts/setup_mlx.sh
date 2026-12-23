#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
    ""|--x4) ;;
    -h|--help)
        echo 'Usage: ./scripts/setup_mlx.sh [--x4]'
        echo 'Use --x4 to also install COLMAP-Metal for dual-lens Insta360 input.'
        exit 0 ;;
    *) echo 'Usage: ./scripts/setup_mlx.sh [--x4]' >&2; exit 2 ;;
esac
if [[ $# -gt 1 ]]; then
    echo 'Usage: ./scripts/setup_mlx.sh [--x4]' >&2
    exit 2
fi

if ! xcrun metal --version >/dev/null 2>&1; then
  xcodebuild -downloadComponent MetalToolchain
fi

gsplat_dir=.tools/gsplat-mlx
spz_dir="$gsplat_dir/submodules/spz"
if [[ ! -d "$gsplat_dir/.git" ]]; then
  mkdir -p .tools
  git clone --filter=blob:none --no-checkout https://github.com/a1091150/gsplat-mlx.git "$gsplat_dir"
fi
git -C "$gsplat_dir" checkout --detach 3c947a6d4d5a1df4a17096b03c0ac4d39032311a
# Studio starts from RGB training and continues directly from that
# checkpoint. Apply the pinned loader here even on a clean installation.
patch="$PWD/scripts/gsplat-mlx-1080p.patch"
if ! git -C "$gsplat_dir" apply --reverse --check "$patch" 2>/dev/null; then
  git -C "$gsplat_dir" apply --check "$patch"
  git -C "$gsplat_dir" apply "$patch"
fi
if [[ ! -d "$spz_dir/.git" ]]; then
  mkdir -p "$(dirname "$spz_dir")"
  git clone --filter=blob:none --no-checkout https://github.com/nianticlabs/spz.git "$spz_dir"
fi
# Niantic v3.0.0 exposes SH precision in Python. Keep writing SPZ file format v3.
spz_commit=5bf2945de1a003cee07133b1e495fe9c6ffdc7e7
if ! git -C "$spz_dir" cat-file -e "$spz_commit^{commit}" 2>/dev/null; then
  git -C "$spz_dir" fetch origin "$spz_commit"
fi
git -C "$spz_dir" checkout --detach "$spz_commit"

if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.11 .venv
fi
source .venv/bin/activate
# The MLX and extension wheels must use the same nanobind ABI.
uv pip install mlx==0.31.1 nanobind==2.10.2 setuptools wheel cmake opencv-python==5.0.0.93 pillow plyfile scipy pycolmap==4.2.1 tyro
uv pip install onnx==1.17.0
python scripts/person_detector.py --prepare
uv pip install torch==2.15.0 transformers==4.57.6 safetensors==0.8.0
python scripts/person_edges.py --prepare
export CMAKE_BUILD_PARALLEL_LEVEL=8
uv pip install --no-build-isolation --reinstall --no-deps "./$gsplat_dir"
# Older and newer bindings both identify as Python package 1.1.0.
uv pip install --reinstall --no-deps "./$spz_dir"
python -c 'import spz; p = spz.PackOptions(); p.version = 3; p.sh1_bits = p.sh_rest_bits = 8'
PYTHONPATH="$gsplat_dir/scripts/test" python -c 'import gsplat_core, mlx.core as mx, spz; from train_360_points_multiview_3dgs_mlx import load_sh_checkpoint; print(mx.default_device())'
if [[ "${1:-}" == "--x4" ]]; then
  ./scripts/setup_colmap_metal.sh
fi
