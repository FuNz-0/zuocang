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
tracking_result="${1:-/all/yiran03-disk1/public_home/xiongyuxiang/tmp2/results/yolo11n_person/lxf_test_occupant_aggregation}"
face_result="${2:-/all/yiran03-disk1/public_home/xiongyuxiang/tmp2/results/LR-ASD/lxf_test_ava}"

if [[ ! -x "${python_bin}" ]]; then
  printf 'Python interpreter not found: %s\n' "${python_bin}" >&2
  exit 1
fi
if [[ ! -f "${tracking_result}/tracklets.tsv" || ! -f "${face_result}/pywork/tracks.pckl" ]]; then
  printf 'Tracking or face-track input is missing.\n' >&2
  exit 1
fi
if [[ -e "${tracking_result}/occupant_aggregation.md" ]]; then
  printf 'Refusing to overwrite existing aggregation output: %s\n' "${tracking_result}" >&2
  exit 1
fi

cd "${project_root}"
"${python_bin}" experiments/lxf_test_occupant_aggregation/aggregate_occupants.py \
  --tracking-result "${tracking_result}" \
  --face-result "${face_result}"
