#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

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
if [[ ! -d "$spz_dir/.git" ]]; then
  mkdir -p "$(dirname "$spz_dir")"
  git clone --filter=blob:none --no-checkout https://github.com/nianticlabs/spz.git "$spz_dir"
fi
git -C "$spz_dir" checkout --detach ef094fd1a96ca6ff414d72d7904ee4f4f6d97be9

if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.11 .venv
fi
source .venv/bin/activate
# The MLX and extension wheels must use the same nanobind ABI.
uv pip install mlx==0.31.1 nanobind==2.10.2 setuptools wheel cmake opencv-python pillow plyfile scipy pycolmap tyro
export CMAKE_BUILD_PARALLEL_LEVEL=8
uv pip install --no-build-isolation --reinstall --no-deps "./$gsplat_dir"
uv pip install "./$spz_dir"
python -c 'import gsplat_core, mlx.core as mx, spz; print(mx.default_device())'
