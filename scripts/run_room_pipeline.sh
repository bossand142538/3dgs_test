#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
room=work/room
if [[ ! -f work/1080p/training/trained_model_params.npz || ! -f work/sparse/0/images.bin ]]; then
  printf 'The COLMAP reconstruction and full-scene 1080p checkpoint are required.\n' >&2
  exit 1
fi

export PYTHONPATH=scripts
mkdir -p "$room"/{decoded,frames,sparse,colmap,depth,logs,training}
PYTHONPATH=scripts .venv/bin/python -c 'from room_pipeline import start; start()'
if [[ ! -f "$room/decoded/native_000001.jpg" ]]; then
  ffmpeg -hide_banner -loglevel error -i input.mp4 -map 0:v:0 -fps_mode passthrough -q:v 2 "$room/decoded/native_%06d.jpg"
fi
.venv/bin/python -u scripts/select_room_frames.py 2>&1 | tee "$room/logs/frames.log"
if ! ./scripts/register_room_cameras.sh; then
  .venv/bin/python -c 'from room_pipeline import publish; publish("cameras","error","COLMAP หยุดระหว่างลงทะเบียนกล้อง ตรวจ log ใน work/room/logs")'
  exit 1
fi
.venv/bin/python -u scripts/room_depth.py 2>&1 | tee "$room/logs/depth.log"
.venv/bin/python -u scripts/refine_room.py 2>&1 | tee "$room/logs/refine.log"
.venv/bin/python -u scripts/export_scene.py --add-room "$room/training"
