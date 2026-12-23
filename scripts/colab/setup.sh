#!/usr/bin/env bash
# Install GPU-native wheels without changing the interpreter used by Colab/Drive.
set -euo pipefail

if [[ "$(uname -sm)" != 'Linux x86_64' ]]; then
  echo 'Use this installer on Linux x86_64 with NVIDIA. Apple Silicon setup is in README.md.' >&2
  exit 1
fi
if ! command -v nvidia-smi >/dev/null; then
  echo 'An NVIDIA driver and nvidia-smi are required. On Colab select an L4 or A100 runtime.' >&2
  exit 1
fi
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
if [[ -d /content && -w /content && ( -n "${COLAB_RELEASE_TAG:-}" || -n "${COLAB_GPU:-}" || -d /content/drive ) ]]; then
  default_dir=/content/splat-env
else
  default_dir="$project_dir/.venv-nvidia"
fi
env_dir=${SPLAT_ENV_DIR:-"$default_dir"}
mkdir -p "$(dirname -- "$env_dir")"
env_dir=$(cd "$(dirname -- "$env_dir")" && printf '%s/%s' "$PWD" "$(basename -- "$env_dir")")
runtime_python="$env_dir/bin/python"
capability=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | xargs)
if [[ ! "$capability" =~ ^[0-9]+\.[0-9]+$ ]]; then
  echo 'An NVIDIA CUDA device is required.' >&2
  exit 1
fi
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then
  if [[ $EUID -ne 0 ]] || ! command -v apt-get >/dev/null; then
    echo 'Install FFmpeg with ffprobe on your system and re-run setup.' >&2
    exit 1
  fi
  apt-get -qq update
  DEBIAN_FRONTEND=noninteractive apt-get -qq install -y ffmpeg
fi

if (( ${capability%%.*} < 10 )); then
  # The upstream wheel has native SASS through Hopper. Closely matched binary
  # versions avoid compiling gsplat for every new Colab session.
  if ! command -v uv >/dev/null; then
    # Do not modify the notebook's Python environment or a Linux system Python.
    bootstrap=$(mktemp -d)
    trap 'rm -rf -- "$bootstrap"' EXIT
    python3 -m pip -q install --no-deps --target "$bootstrap" uv
    export PATH="$bootstrap/bin:$PATH"
  fi
  if [[ ! -x "$runtime_python" ]]; then
    uv venv --python 3.10 "$env_dir"
  elif ! "$runtime_python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 10))'; then
    echo "Set SPLAT_ENV_DIR to a new directory for this Python 3.10 worker." >&2
    exit 1
  fi
  package_installer=(uv pip install --python "$runtime_python")
  pytorch=https://download-r2.pytorch.org/whl/cu124
  gsplat=https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3
  uv pip install --python "$runtime_python" \
    "$pytorch/torch-2.4.0%2Bcu124-cp310-cp310-linux_x86_64.whl#sha256=2cb28155635e3d3d0be198e3f3e7457a1d7b99e8c2eedc73fe22fab574d11a4c" \
    "$pytorch/torchvision-0.19.0%2Bcu124-cp310-cp310-linux_x86_64.whl#sha256=82cf10450537aeb9584ceaf53633f177bb809d563c5d64526f4b9be7668b2769" \
    "$gsplat/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-linux_x86_64.whl#sha256=01e1fd63dc69c9945e70158c818c3bb07fedf4aabcf020e6608d264cf27cc5dd" \
    'numpy==1.26.4' scipy pillow 'plyfile==1.1.3' 'opencv-python-headless==4.11.0.86' \
    'pycolmap-cuda12==4.2.1' 'cuda-toolkit[cudart,curand]==12.4.0' \
    packaging 'setuptools<81' ninja
else
  # Blackwell requires sm_100 or later. Conda-forge's gsplat CUDA 12.9
  # binary covers these GPUs while retaining the same training API.
  export MAMBA_ROOT_PREFIX="${SPLAT_MAMBA_DIR:-$(dirname -- "$env_dir")/splat-mamba}"
  mamba="$MAMBA_ROOT_PREFIX/bin/micromamba"
  if [[ ! -x "$mamba" ]]; then
    mkdir -p "$MAMBA_ROOT_PREFIX"
    archive=$(mktemp)
    trap 'rm -f "$archive"' EXIT
    curl -fsSL --retry 3 https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.3.3-0.tar.bz2 -o "$archive"
    echo "e7274528ceb9c20d048a428d6c22d7e02e268f8ffb762c4c365422347c8b8ba2  $archive" | sha256sum -c -
    tar -xjf "$archive" -C "$MAMBA_ROOT_PREFIX" bin/micromamba
  fi
  action=create
  if [[ -d "$env_dir/conda-meta" ]]; then action=install; fi
  "$mamba" "$action" -y -p "$env_dir" --override-channels -c conda-forge \
    'python=3.12' 'cuda-version=12.9' 'pytorch=2.10.0=cuda*' \
    'torchvision=0.25=cuda*' 'gsplat=1.5.3=py312hdada2d0_7' numpy scipy pillow plyfile pip \
    packaging 'setuptools<81' ninja
  "$runtime_python" -m pip install 'pycolmap-cuda12==4.2.1' 'opencv-python-headless==4.11.0.86'
  package_installer=("$runtime_python" -m pip install)
  # Colab temporary disk is also needed for the frame cache.
  "$mamba" clean --tarballs -y
fi

# Build the same compact viewer codec as the Mac exporter. PLY is always kept.
if ! CMAKE_BUILD_PARALLEL_LEVEL=2 "${package_installer[@]}" --no-deps \
    'spz @ git+https://github.com/nianticlabs/spz.git@ef094fd1a96ca6ff414d72d7904ee4f4f6d97be9'; then
  echo "SPZ codec unavailable; the offline viewer will use the trained PLY." >&2
fi

"$runtime_python" - <<'PY'
import cv2
import gsplat
import pycolmap
import scipy
import torch
import torchvision
from gsplat import rasterization

if not (torch.cuda.is_available() and pycolmap.has_cuda):
    raise RuntimeError("CUDA preflight failed for PyTorch or PyCOLMAP")
print(f"PyTorch {torch.__version__}, gsplat {gsplat.__version__}, "
      f"PyCOLMAP {pycolmap.__version__}, GPU {torch.cuda.get_device_name()}", flush=True)
device = torch.device("cuda")
means = torch.tensor([[0., 0., 2.]], device=device, requires_grad=True)
image, alpha, _ = rasterization(
    means, torch.tensor([[1., 0., 0., 0.]], device=device),
    torch.full((1, 3), 0.1, device=device), torch.ones(1, device=device),
    torch.ones((1, 3), device=device), torch.eye(4, device=device)[None],
    torch.tensor([[[20., 0., 16.], [0., 20., 16.], [0., 0., 1.]]], device=device),
    width=32, height=32,
)
image.sum().backward()
if not (alpha.max().item() > 0 and torch.isfinite(means.grad).all().item()):
    raise RuntimeError("GPU rasterization/gradient preflight failed")
print("CUDA rasterization and backpropagation passed.", flush=True)
PY
printf 'Studio Python: %s\n' "$runtime_python"
