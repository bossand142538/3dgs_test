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
if [[ -d "$video" ]]; then
  # A sampled sequence keeps its original frame numbers, including temporal gaps.
  cp "$video"/frame_*.jpg "$output/frames/"
elif [[ -n "${SCENE_FPS:-}" ]]; then
  limit=()
  if [[ -n "${SCENE_FRAME_LIMIT:-}" ]]; then limit=(-frames:v "$SCENE_FRAME_LIMIT"); fi
  ffmpeg -nostdin -hide_banner -loglevel error -protocol_whitelist file -format_whitelist mov,matroska,webm \
    -i "$video" -map 0:V:0 -vf "${SCENE_FRAME_FILTER:-fps=$SCENE_FPS},scale='min(1600,iw)':'min(1600,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2" \
    -fps_mode vfr ${limit[@]+"${limit[@]}"} -q:v 2 "$output/frames/frame_%05d.jpg"
else
  ffmpeg -hide_banner -loglevel error -i "$video" -vf fps=5 -q:v 2 "$output/frames/frame_%05d.jpg"
fi
metal_bin=${SCENE_COLMAP_METAL:-.tools/colmap-metal-deps/build/src/colmap/exe/colmap}
backend=${SCENE_SFM_BACKEND:-auto}
case "$backend" in
  auto) if [[ -x "$metal_bin" ]]; then backend=metal; else backend=cpu; fi ;;
  cpu|metal) ;;
  *) echo "SCENE_SFM_BACKEND must be auto, metal or cpu" >&2; exit 2 ;;
esac
binary=colmap
if [[ "$backend" == metal ]]; then
  binary="$metal_bin"
  extract=(--FeatureExtraction.use_gpu 1 --FeatureExtraction.num_threads 8 --FeatureExtraction.max_image_size 1600)
  match=(--FeatureMatching.use_gpu 1 --FeatureMatching.num_threads 8)
else
  extract=(--SiftExtraction.use_gpu 0 --SiftExtraction.num_threads 8 --SiftExtraction.max_image_size 1600)
  match=(--SiftMatching.use_gpu 0 --SiftMatching.num_threads 8)
  options="$("$binary" feature_extractor -h 2>&1)"
  if [[ "$options" == *FeatureExtraction.use_gpu* ]]; then
    extract=(--FeatureExtraction.use_gpu 0 --FeatureExtraction.num_threads 8 --FeatureExtraction.max_image_size 1600)
    match=(--FeatureMatching.use_gpu 0 --FeatureMatching.num_threads 8)
  fi
fi
echo "SfM feature backend: $backend"
"$binary" feature_extractor --database_path "$output/database.db" --image_path "$output/frames" \
  --ImageReader.single_camera 1 --ImageReader.camera_model SIMPLE_RADIAL \
  "${extract[@]}" --SiftExtraction.max_num_features 6144 \
  > "$output/logs/features.log" 2>&1
if [[ "$backend" == metal && ! -d "$video" ]]; then
  # The Metal sequential matcher uses offsets 1, 2, 4, ... for overlap 10.
  # Submit that same graph in batches instead of launching work per image.
  (cd "$output/frames" && export LC_ALL=C && printf '%s\n' frame_*.jpg) | awk '{
    names[NR] = $0
  } END {
    for (i = 1; i <= NR; i++)
      for (d = 1; d <= 512 && i + d <= NR; d *= 2)
        print names[i], names[i + d]
  }' > "$output/pairs.txt"
  "$binary" matches_importer --database_path "$output/database.db" \
    --match_type pairs --match_list_path "$output/pairs.txt" "${match[@]}" \
    > "$output/logs/match.log" 2>&1
else
  "$binary" sequential_matcher --database_path "$output/database.db" \
    "${match[@]}" --SequentialMatching.overlap 10 > "$output/logs/match.log" 2>&1
fi
"$binary" mapper --database_path "$output/database.db" --image_path "$output/frames" \
  --output_path "$output/sparse" --Mapper.num_threads 8 > "$output/logs/map.log" 2>&1

best_model=
best_count=0
for model in "$output"/sparse/*; do
  [[ -f "$model/images.bin" ]] || continue
  stats="$("$binary" model_analyzer --path "$model" 2>&1)"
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
echo "sparse/$(basename "$best_model")" > "$output/sparse-model.txt"

"$binary" model_analyzer --path "$best_model" 2>&1 | tee "$output/logs/reconstruction.log"
if [[ -n "${SPLAT_STUDIO_LIVE_DIR:-}" ]]; then
  .venv/bin/python scripts/live_scene.py "$best_model" "$SPLAT_STUDIO_LIVE_DIR" || echo "Could not publish camera preview" >&2
fi
"$binary" image_undistorter --image_path "$output/frames" --input_path "$best_model" \
  --output_path "$output/colmap" --output_type COLMAP --max_image_size 1600 \
  > "$output/logs/undistort.log" 2>&1
