#!/usr/bin/env bash
set -euo pipefail

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "${script_dir}/../.." && pwd)"
workspace_root="$(cd -- "${project_root}/../.." && pwd)"
default_results_root="$(cd -- "${workspace_root}/.." && pwd)/asd-pipeline-results"
python_bin="${LR_ASD_PYTHON:-python}"
input_video="${2:-${workspace_root}/works/funz_test/media/funz_test.mp4}"
result_dir="${1:-${RESULTS_ROOT:-${default_results_root}}/LR-ASD/funz_test_ava}"
pretrain_model="${3:-${project_root}/weight/pretrain_AVA.model}"
face_detector="${FACE_DETECTOR:-s3fd}"
face_det_model_root="${FACE_DET_MODEL_ROOT:-}"
face_det_model_name="${FACE_DET_MODEL_NAME:-}"
face_det_conf="${FACE_DET_CONF:-0.9}"
crop_sr="${CROP_SR:-none}"
crop_sr_model_root="${CROP_SR_MODEL_ROOT:-}"
crop_sr_model_name="${CROP_SR_MODEL_NAME:-}"
crop_sr_min_upf="${CROP_SR_MIN_UPF:-0.0}"
crop_lossless="${CROP_LOSSLESS:-0}"
video_name="funz_test"
runtime_dir=""

if [[ "${python_bin}" == */* ]]; then
  [[ -x "${python_bin}" ]] || {
    printf 'LR-ASD Python interpreter not found: %s\n' "${python_bin}" >&2
    exit 1
  }
elif ! command -v "${python_bin}" >/dev/null; then
  printf 'LR-ASD Python interpreter not found: %s\n' "${python_bin}" >&2
  exit 1
fi
if [[ ! -f "${input_video}" ]]; then
  printf 'Input video not found: %s\n' "${input_video}" >&2
  exit 1
fi
if [[ ! -f "${pretrain_model}" ]]; then
  printf 'ASD weight not found: %s\n' "${pretrain_model}" >&2
  exit 1
fi
if [[ -e "${result_dir}" ]]; then
  printf 'Refusing to overwrite existing result directory: %s\n' "${result_dir}" >&2
  exit 1
fi

runtime_dir="$(mktemp -d "${TMPDIR:-/tmp}/lr-asd-${video_name}.XXXXXX")"
cleanup() {
  [[ -z "${runtime_dir}" ]] || rm -rf "${runtime_dir}"
}
trap cleanup EXIT

ln -s "${input_video}" "${runtime_dir}/${video_name}.mp4"
mkdir -p "$(dirname -- "${result_dir}")"

cd "${project_root}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${python_bin}" Columbia_test.py \
  --videoName "${video_name}" \
  --videoFolder "${runtime_dir}" \
  --pretrainModel "${pretrain_model}" \
  --nDataLoaderThread "${LR_ASD_FFMPEG_THREADS:-1}" \
  --faceDetector "${face_detector}" \
  --faceDetModelRoot "${face_det_model_root}" \
  --faceDetModelName "${face_det_model_name}" \
  --faceDetConf "${face_det_conf}" \
  --cropSR "${crop_sr}" \
  --cropSRModelRoot "${crop_sr_model_root}" \
  --cropSRModelName "${crop_sr_model_name}" \
  --cropSRMinUpf "${crop_sr_min_upf}" \
  --cropLossless "${crop_lossless}" \
  ${FACEDET_SCALE:+--facedetScale "${FACEDET_SCALE}"} \
  2>&1 | tee "${runtime_dir}/inference.log"

mv "${runtime_dir}/${video_name}" "${result_dir}"
mv "${runtime_dir}/inference.log" "${result_dir}/inference.log"

printf 'LR-ASD result: %s\n' "${result_dir}"
