#!/usr/bin/env bash
set -euo pipefail

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace_root="$(cd -- "${script_dir}/../../../.." && pwd)"
python_bin="${LR_ASD_PYTHON:-/home/huteng/anaconda3/envs/lr-asd/bin/python}"
input_video="$(realpath -e "${1:-${workspace_root}/works/lxf_test/media/lxf_test.mp4}")"
output_dir="$(realpath -m "${2:-/all/yiran03-disk1/public_home/xiongyuxiang/tmp2/results/lxf_test/lxf_test_person_asd_pipeline}")"
lr_asd_weight="${LR_ASD_WEIGHT:-${workspace_root}/models/LR-ASD/pretrain_AVA.model}"
yolo_weight="${YOLO_WEIGHT:-${workspace_root}/models/YOLO11/yolo11n.pt}"
device="${YOLO_DEVICE:-0}"

lr_asd_project="${workspace_root}/works/LR-ASD"
yolo_project="${workspace_root}/works/yolo11n_person"
lr_asd_result="${output_dir}/lr_asd"
person_result="${output_dir}/person_aggregation"
continuous_result="${output_dir}/continuous_tracks"
attachment_result="${output_dir}/asd_track_attachment"
person_asd_result="${output_dir}/person_asd_results"

for path in "${input_video}" "${lr_asd_weight}" "${yolo_weight}"; do
  [[ -f "${path}" ]] || { printf 'Required file not found: %s\n' "${path}" >&2; exit 1; }
done
[[ -x "${python_bin}" ]] || { printf 'Python interpreter not found: %s\n' "${python_bin}" >&2; exit 1; }
command -v ffmpeg >/dev/null || { printf 'ffmpeg is required.\n' >&2; exit 1; }
[[ ! -e "${output_dir}" ]] || { printf 'Refusing to overwrite existing pipeline output: %s\n' "${output_dir}" >&2; exit 1; }

mkdir -p "${output_dir}"
run_stage() {
  printf '\n===== %s =====\n' "$1"
  shift
  "$@"
}

run_stage "LR-ASD face tracks and raw ASD logits" \
  bash "${lr_asd_project}/experiments/lxf_test_ava/run_inference.sh" \
  "${lr_asd_result}" "${input_video}" "${lr_asd_weight}"

run_stage "YOLO11n person detection and ByteTrack" \
  "${python_bin}" "${yolo_project}/experiments/lxf_test_occupant_aggregation/run_person_tracking.py" \
  --input-video "${input_video}" --weights "${yolo_weight}" \
  --tracker "${yolo_project}/experiments/lxf_test_occupant_aggregation/bytetrack_cabin.yaml" \
  --output-dir "${person_result}" --confidence 0.15 --image-size 640 --device "${device}"

run_stage "Video-local occupant aggregation" \
  "${python_bin}" "${yolo_project}/experiments/lxf_test_occupant_aggregation/aggregate_occupants.py" \
  --tracking-result "${person_result}" --face-result "${lr_asd_result}"

run_stage "Continuous person trajectories" \
  "${python_bin}" "${yolo_project}/experiments/lxf_test_continuous_tracks/reconstruct_continuous_tracks.py" \
  --input-video "${input_video}" --aggregation-result "${person_result}" --output-dir "${continuous_result}"

run_stage "Attach ASD face tracks to person trajectories" \
  "${python_bin}" "${yolo_project}/experiments/lxf_test_asd_track_attachment/attach_asd_tracks.py" \
  --input-video "${input_video}" --asd-result "${lr_asd_result}" \
  --continuous-result "${continuous_result}" --output-dir "${attachment_result}"

run_stage "Export ASD scores by person" \
  "${python_bin}" "${script_dir}/export_person_asd_results.py" \
  --attachment-result "${attachment_result}" --output-dir "${person_asd_result}"

run_stage "Overlay person and ASD face boxes" \
  "${python_bin}" "${yolo_project}/experiments/lxf_test_asd_track_attachment/render_person_asd_overlay.py" \
  --input-video "${input_video}" --asd-result "${lr_asd_result}" \
  --continuous-result "${continuous_result}" --attachment-result "${attachment_result}" --output-dir "${attachment_result}"

run_stage "Validate end-to-end output contract" \
  "${python_bin}" "${script_dir}/validate_pipeline.py" \
  --input-video "${input_video}" --lr-asd-result "${lr_asd_result}" --person-result "${person_result}" \
  --continuous-result "${continuous_result}" --attachment-result "${attachment_result}" \
  --person-asd-result "${person_asd_result}" --output-dir "${output_dir}"

printf '\nPipeline completed successfully: %s\n' "${output_dir}"
