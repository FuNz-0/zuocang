#!/usr/bin/env bash
set -euo pipefail

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "${script_dir}/../.." && pwd)"
python_bin="${YOLO11N_PERSON_PYTHON:-/home/huteng/anaconda3/envs/lr-asd/bin/python}"
input_video="${1:-/home/huteng/xiongyuxiang/tmp2/works/lxf_test/media/lxf_test.mp4}"
weights="${2:-/all/yiran03-disk1/public_home/xiongyuxiang/tmp2/models/YOLO11/yolo11n.pt}"
output_dir="${3:-/all/yiran03-disk1/public_home/xiongyuxiang/tmp2/results/yolo11n_person/lxf_test_occupant_aggregation}"

if [[ ! -x "${python_bin}" ]]; then
  printf 'Python interpreter not found: %s\n' "${python_bin}" >&2
  exit 1
fi
if [[ ! -f "${input_video}" || ! -f "${weights}" ]]; then
  printf 'Input video or weights are missing.\n' >&2
  exit 1
fi
if [[ -e "${output_dir}/tracked_persons.mp4" ]]; then
  printf 'Refusing to overwrite existing output: %s\n' "${output_dir}" >&2
  exit 1
fi

mkdir -p "${output_dir}"
cd "${project_root}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${python_bin}" \
  experiments/lxf_test_occupant_aggregation/run_person_tracking.py \
  --input-video "${input_video}" \
  --weights "${weights}" \
  --tracker "${script_dir}/bytetrack_cabin.yaml" \
  --output-dir "${output_dir}" \
  --confidence "${YOLO11N_PERSON_CONFIDENCE:-0.15}" \
  --image-size "${YOLO11N_PERSON_IMAGE_SIZE:-640}" \
  --device "${YOLO11N_PERSON_DEVICE:-0}"
