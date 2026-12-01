#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
room=work/room
mkdir -p "$room"/{sparse,colmap,logs}
if [[ ! -f "$room/database.db" ]]; then
  cp work/database.db "$room/database.db"
fi

publish() {
  PYTHONPATH=scripts .venv/bin/python -c 'import sys; from room_pipeline import publish; publish("cameras", "running", sys.argv[1], current=int(sys.argv[2]), total=4)' "$1" "$2"
}

publish "กำลังสกัดจุด SIFT จากเฟรมที่เพิ่ม" 0
colmap feature_extractor --database_path "$room/database.db" --image_path "$room/frames" \
  --image_list_path "$room/additions.txt" --ImageReader.existing_camera_id 1 \
  --SiftExtraction.use_gpu 0 --SiftExtraction.num_threads 8 \
  --SiftExtraction.max_image_size 1600 --SiftExtraction.max_num_features 6144 > "$room/logs/features.log" 2>&1
publish "กำลังจับคู่เฟรมใหม่กับเฟรมใกล้เคียง" 1
colmap sequential_matcher --database_path "$room/database.db" --SiftMatching.use_gpu 0 \
  --SiftMatching.num_threads 8 --SequentialMatching.overlap 12 > "$room/logs/match.log" 2>&1
publish "กำลังหาตำแหน่งกล้องใหม่ในพิกัดโมเดลเดิม" 2
colmap image_registrator --database_path "$room/database.db" --input_path work/sparse/0 \
  --output_path "$room/sparse" --Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_extra_params 0 \
  --Mapper.abs_pose_max_error 4 --Mapper.abs_pose_min_num_inliers 35 \
  --Mapper.num_threads 8 > "$room/logs/registration.log" 2>&1
publish "กำลังแก้ความบิดเบือนเลนส์ของภาพสำหรับเทรน" 3
colmap image_undistorter --image_path "$room/frames" --input_path "$room/sparse" \
  --output_path "$room/colmap" --output_type COLMAP --max_image_size 1920 > "$room/logs/undistort.log" 2>&1
.venv/bin/python scripts/verify_room_cameras.py
