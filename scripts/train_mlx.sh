#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

workdir="${1:-work}"
steps="${2:-4200}"
if [[ ! -f "$workdir/colmap/sparse/cameras.bin" && ! -f "$workdir/colmap/sparse/0/cameras.bin" ]]; then
  printf 'The COLMAP training dataset is missing.\n' >&2
  exit 1
fi
mkdir -p "$workdir"/{training,logs}
.venv/bin/python -u .tools/gsplat-mlx/scripts/test/train_360_points_multiview_3dgs_mlx.py \
  --data "$workdir/colmap" --out-dir "$workdir/training" --data-factor 1 \
  --width 960 --height 540 --no-normalize-world-space \
  --test-every 12 --eval-max-frames 9 --steps "$steps" --sh-degree-interval 700 \
  --refine-start-iter 200 --refine-stop-iter 3500 --refine-reset-every 2000 \
  --mlx-cache-limit-gb 3 --log-interval 100 2>&1 | tee "$workdir/logs/training.log"
