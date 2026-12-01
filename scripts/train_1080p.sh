#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

base="${1:-work}"
output="${2:-$base/1080p}"
steps="${3:-2400}"
checkpoint="$base/training/trained_model_params.npz"
if [[ ! -f "$checkpoint" || ! -f "$base/sparse/0/images.bin" ]]; then
  printf 'The baseline MLX checkpoint and original COLMAP reconstruction are required.\n' >&2
  exit 1
fi
if [[ -e "$output/training/training_summary.json" ]]; then
  printf 'Choose a new output directory to keep the existing 1080p result.\n' >&2
  exit 1
fi

mkdir -p "$output"/{colmap,training,logs}
if [[ ! -f "$output/colmap/sparse/images.bin" ]]; then
  colmap image_undistorter --image_path "$base/frames" --input_path "$base/sparse/0" \
    --output_path "$output/colmap" --output_type COLMAP --max_image_size 1920 \
    > "$output/logs/undistort.log" 2>&1
fi

tool_dir=.tools/gsplat-mlx
patch="$PWD/scripts/gsplat-mlx-1080p.patch"
if ! git -C "$tool_dir" apply --reverse --check "$patch" 2>/dev/null; then
  git -C "$tool_dir" apply "$patch"
fi

{
  time -p .venv/bin/python -u "$tool_dir/scripts/test/train_360_points_multiview_3dgs_mlx.py" \
    --data "$output/colmap" --out-dir "$output/training" --data-factor 1 \
    --width 1920 --height 1080 --no-normalize-world-space --init-model-npz "$checkpoint" \
    --test-every 12 --eval-max-frames 9 --no-write-train-comparisons \
    --steps "$steps" --means-lr 4e-5 --scales-lr 0.003 --opacities-lr 0.03 --sh0-lr 0.0015 \
    --refine-start-iter 180 --refine-stop-iter 1650 --refine-every 140 \
    --refine-grow-grad2d 0.00014 --refine-reset-every 10000 \
    --mlx-cache-limit-gb 2 --log-interval 100
} 2>&1 | tee "$output/logs/training.log"
