#!/usr/bin/env bash
set -eu
here="$1"
bin="${SCENE_COLMAP_METAL:-.tools/colmap-metal-deps/build/src/colmap/exe/colmap}"
db="$here/sfm/features.db"
"$bin" rig_configurator --database_path "$db" --rig_config_path "$here/sfm/calibrated-rig.json" > "$here/logs/rig.log" 2>&1
"$bin" matches_importer --database_path "$db" --match_list_path "$here/sfm/pairs.txt" --match_type pairs --FeatureMatching.use_gpu 1 --FeatureMatching.num_threads 7 --TwoViewGeometry.filter_stationary_matches 1 > "$here/logs/match.log" 2>&1
if [[ "${2:-}" == --match-only ]]; then exit 0; fi
# Ceres counts two images for each pose in this calibrated rig.
set --
if "$bin" mapper -h 2>&1 | grep -q -- '--Mapper.ba_max_num_images_direct_sparse_cpu_solver'; then
    set -- --Mapper.ba_max_num_images_direct_sparse_cpu_solver 2000
fi
"$bin" mapper "$@" --database_path "$db" --image_path "$here/sfm/images" --output_path "$here/sfm/sparse" --Mapper.num_threads 8 --Mapper.ba_refine_sensor_from_rig 1 --Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_extra_params 0 --Mapper.ba_global_frames_ratio 1.25 --Mapper.ba_global_points_ratio 1.3 --Mapper.ba_global_max_num_iterations 35 --Mapper.ba_global_max_refinements 2 --Mapper.random_seed 21 > "$here/logs/map.log" 2>&1
