#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

video="${1:-input.mp4}"
output="${2:-work}"
if [[ -e "$output" ]]; then
  printf 'Use a new output directory so earlier reconstructions stay intact.\n' >&2
  exit 1
fi
mkdir -p "$output"/{frames,sparse,logs,colmap}
if [[ -n "${SCENE_FPS:-}" ]]; then
  ffmpeg -nostdin -hide_banner -loglevel error -protocol_whitelist file -format_whitelist mov,matroska,webm \
    -i "$video" -map 0:V:0 -vf "fps=$SCENE_FPS,scale=1600:1600:force_original_aspect_ratio=decrease:force_divisible_by=2" \
    -frames:v 160 -q:v 2 "$output/frames/frame_%05d.jpg"
else
  ffmpeg -hide_banner -loglevel error -i "$video" -vf fps=5 -q:v 2 "$output/frames/frame_%05d.jpg"
fi
colmap feature_extractor --database_path "$output/database.db" --image_path "$output/frames" \
  --ImageReader.single_camera 1 --ImageReader.camera_model SIMPLE_RADIAL \
  --SiftExtraction.use_gpu 0 --SiftExtraction.num_threads 8 \
  --SiftExtraction.max_image_size 1600 --SiftExtraction.max_num_features 6144 \
  > "$output/logs/features.log" 2>&1
colmap sequential_matcher --database_path "$output/database.db" \
  --SiftMatching.use_gpu 0 --SiftMatching.num_threads 8 --SequentialMatching.overlap 10 \
  > "$output/logs/match.log" 2>&1
colmap mapper --database_path "$output/database.db" --image_path "$output/frames" \
  --output_path "$output/sparse" --Mapper.num_threads 8 > "$output/logs/map.log" 2>&1

best_model=
best_count=0
for model in "$output"/sparse/*; do
  [[ -f "$model/images.bin" ]] || continue
  stats="$(colmap model_analyzer --path "$model" 2>&1)"
  count="$(awk '/Registered images:/ { print $NF }' <<< "$stats")"
  if (( count > best_count )); then
    best_count="$count"
    best_model="$model"
  fi
done
if (( best_count < 2 )); then
  printf 'COLMAP could not register multiple frames. Inspect %s/logs/map.log.\n' "$output" >&2
  exit 1
fi

colmap model_analyzer --path "$best_model" 2>&1 | tee "$output/logs/reconstruction.log"
colmap image_undistorter --image_path "$output/frames" --input_path "$best_model" \
  --output_path "$output/colmap" --output_type COLMAP --max_image_size 1600 \
  > "$output/logs/undistort.log" 2>&1
