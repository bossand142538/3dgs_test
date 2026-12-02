#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

workdir="${1:?Usage: train_preview.sh WORK_DIRECTORY [STEPS] [--metal-ssim|--reference-ssim]}"
steps="${2:-2700}"
refine_stop=2050
if (( steps > 510 && steps - 350 < refine_stop )); then
  refine_stop=$(( steps - 350 ))
fi
if [[ ! -f "$workdir/colmap/sparse/cameras.bin" && ! -f "$workdir/colmap/sparse/0/cameras.bin" ]]; then
  printf 'The COLMAP training dataset is missing.\n' >&2
  exit 1
fi
trainer=.tools/gsplat-mlx
patch="$PWD/scripts/gsplat-mlx-1080p.patch"
if ! git -C "$trainer" apply --reverse --check "$patch" 2>/dev/null; then
  git -C "$trainer" apply "$patch"
fi
case "${3:-}" in
  ""|--metal-ssim) entrypoint="scripts/train_preview_metal_ssim.py" ;;
  --reference-ssim) entrypoint="$trainer/scripts/test/train_360_points_multiview_3dgs_mlx.py" ;;
  *) echo "Unknown preview trainer option: $3" >&2; exit 2 ;;
esac
mkdir -p "$workdir"/{training,logs}
{
  time -p .venv/bin/python -u "$entrypoint" \
    --data "$workdir/colmap" --out-dir "$workdir/training" --data-factor 1 \
    --width "${SCENE_WIDTH:-960}" --height "${SCENE_HEIGHT:-540}" --no-normalize-world-space --no-write-train-comparisons \
    --test-every 12 --eval-max-frames 10 --steps "$steps" --sh-degree-interval 550 \
    --refine-start-iter 160 --refine-stop-iter "$refine_stop" --refine-every 90 --refine-reset-every 1400 \
    --mlx-cache-limit-gb 2 --log-interval 100
} 2>&1 | tee "$workdir/logs/training.log"
