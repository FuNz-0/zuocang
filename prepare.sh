#!/usr/bin/env bash
# Prepare 1124_infer_batch so start.sh can run after moving this directory to a
# new machine. The script creates a uv virtualenv inside this directory,
# installs Python deps there, and downloads all model weights into
# 1124_infer_batch/models. It never creates symlinks for weights.
set -Eeuo pipefail

PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$PROJECT/.." && pwd)"
VENV_DIR="${VENV_DIR:-$PROJECT/.venv}"
PYTHON_BIN="${PYTHON_BIN:-$VENV_DIR/bin/python}"
SKIP_PYTHON=0
SKIP_WEIGHTS=0
SKIP_VALIDATE=0
FORCE_DOWNLOAD=0
HF_TOKEN_ARG=""

usage() {
  cat <<'EOF'
Usage: bash 1124_infer_batch/prepare.sh [options]

Options:
  --skip-python       Do not install Python packages; only download/validate weights.
  --skip-weights      Do not download model weights; only install deps/validate.
  --force-download    Re-download weights even if target files already exist.
  --hf-token TOKEN    Hugging Face token for gated downloads (or set HF_TOKEN).
  --no-validate       Skip final import/path validation.
  --copy-assets       Deprecated no-op; prepare now always downloads real files, no symlinks.
  -h, --help          Show this help.

Environment:
  VENV_DIR            Virtualenv directory. Default: 1124_infer_batch/.venv.
  PYTHON_BIN          Python executable to prepare. Default: $VENV_DIR/bin/python.
  HF_TOKEN            Hugging Face token for Qwen/pyannote downloads.
  HF_ENDPOINT         Optional Hugging Face endpoint/mirror, e.g. https://hf-mirror.com.
  PIP_INDEX_URL       Optional pip mirror.

Downloads into 1124_infer_batch/models:
  Qwen3-ASR-1.7B
  Qwen3-ForcedAligner-0.6B
  speaker-diarization-community-1
  LR-ASD/pretrain_AVA.model
  LR-ASD/sfd_face.pth
  YOLO11/yolo11n.pt

After prepare succeeds:
  bash 1124_infer_batch/start.sh run
EOF
}

while (($#)); do
  case "$1" in
    --skip-python) SKIP_PYTHON=1; shift ;;
    --skip-weights) SKIP_WEIGHTS=1; shift ;;
    --force-download) FORCE_DOWNLOAD=1; shift ;;
    --hf-token)
      (($# >= 2)) || { echo '--hf-token requires a value' >&2; exit 2; }
      HF_TOKEN_ARG="$2"; shift 2 ;;
    --hf-token=*) HF_TOKEN_ARG="${1#--hf-token=}"; shift ;;
    --copy-assets) echo '[prepare] --copy-assets is deprecated and ignored; prepare downloads real files now.' >&2; shift ;;
    --no-validate) SKIP_VALIDATE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# When a HF mirror is set via HF_ENDPOINT, the Xet CDN (e.g. us.aws.cdn.hf.co) is not
# proxied by the mirror and connections get reset. Disable the Xet download backend so
# huggingface_hub falls back to the regular resolve path, which honors HF_ENDPOINT.
# On machines with direct HF access (HF_ENDPOINT unset/default), Xet stays enabled.
if [[ -n "${HF_ENDPOINT:-}" && "${HF_ENDPOINT%/}" != "https://huggingface.co" ]]; then
  export HF_HUB_DISABLE_XET=1
fi

log() { printf '\n[prepare] %s\n' "$*"; }
fail() { printf '\n[prepare][ERROR] %s\n' "$*" >&2; exit 1; }

# Portable file size in bytes: BSD stat (macOS) has no -c; GNU stat (Linux) has no -f %z.
file_size() {
  if [[ "$(uname -s)" == Darwin ]]; then stat -f '%z' "$1"; else stat -c '%s' "$1"; fi
}

create_venv_if_needed() {
  if [[ -x "$PYTHON_BIN" ]]; then
    return
  fi
  log "Python not found at $PYTHON_BIN; creating uv environment under $VENV_DIR"
  mkdir -p "$(dirname "$VENV_DIR")"
  if command -v uv >/dev/null 2>&1; then
    uv venv "$VENV_DIR" --python "${PYTHON_VERSION:-3.11}"
  else
    python3 -m venv "$VENV_DIR"
  fi
}

pip_install() {
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$PYTHON_BIN" "$@"
  else
    "$PYTHON_BIN" -m pip install "$@"
  fi
}

create_venv_if_needed
[[ -x "$PYTHON_BIN" ]] || fail "Python executable not found: $PYTHON_BIN"

mkdir -p "$PROJECT/models" "$PROJECT/.prepare"

write_requirements() {
  cat > "$PROJECT/.prepare/requirements-runtime.txt" <<'EOF'
# Direct runtime dependencies for 1124_infer_batch.
# Torch and torchaudio are installed separately to preserve the CUDA wheel suffix.
accelerate==1.12.0
opencv-python==4.11.0.86
ultralytics==8.4.48
qwen-asr==0.0.6
qwen-omni-utils==0.0.9
python_speech_features==0.6
scipy==1.17.1
numpy==2.2.6
transformers==4.57.6
huggingface_hub==0.36.2
safetensors==0.8.0
librosa==0.11.0
soundfile==0.14.0
pandas==3.0.5
scikit-learn==1.9.0
PyYAML==6.0.3
pillow==12.2.0
requests==2.34.2
tqdm==4.67.3
pyannote.audio==4.0.7
torchcodec==0.9.1
EOF
}

install_python_deps() {
  write_requirements
  log "Installing Python dependencies into: $PYTHON_BIN"
  pip_install --upgrade pip setuptools wheel

  local torch_version torch_base torch_suffix torch_index torchaudio_spec
  torch_version="$($PYTHON_BIN - <<'PY'
try:
    import torch
    print(torch.__version__)
except Exception:
    print('')
PY
)"
  if [[ -n "$torch_version" ]]; then
    torch_base="${torch_version%%+*}"
    torch_suffix=""
    [[ "$torch_version" == *+* ]] && torch_suffix="${torch_version#*+}"
    torchaudio_spec="torchaudio==${torch_base}"
    if [[ -n "$torch_suffix" && "$torch_suffix" == cu* ]]; then
      torch_index="https://download.pytorch.org/whl/${torch_suffix}"
      torchaudio_spec="torchaudio==${torch_base}+${torch_suffix}"
      log "Installing matching torchaudio: $torchaudio_spec"
      pip_install --index-url "$torch_index" "$torchaudio_spec" || \
        pip_install "torchaudio==${torch_base}"
    else
      log "Installing matching torchaudio: $torchaudio_spec"
      pip_install "$torchaudio_spec"
    fi
  else
    log "Torch missing; installing torch/torchvision/torchaudio 2.9.1 from default pip index"
    pip_install 'torch==2.9.1' 'torchvision==0.24.1' 'torchaudio==2.9.1'
  fi

  pip_install -r "$PROJECT/.prepare/requirements-runtime.txt"
}

remove_symlink_target() {
  local path="$1"
  if [[ -L "$path" ]]; then
    rm -f -- "$path"
    log "Removed old symlink: $path"
  fi
}

ensure_file_downloaded() {
  local target="$1" min_bytes="$2" label="$3"
  shift 3
  remove_symlink_target "$target"
  if [[ "$FORCE_DOWNLOAD" == 0 && -f "$target" && "$(file_size "$target")" -ge "$min_bytes" ]]; then
    log "$label already present: $target"
    return
  fi
  mkdir -p "$(dirname "$target")"
  log "Downloading $label -> $target"
  "$PYTHON_BIN" - "$target" "$min_bytes" "$label" "$@" <<'PY'
from __future__ import annotations
import os
from pathlib import Path
import sys
import tempfile
import urllib.request

target = Path(sys.argv[1])
min_bytes = int(sys.argv[2])
label = sys.argv[3]
urls = sys.argv[4:]
timeout = int(os.environ.get('PREPARE_DOWNLOAD_TIMEOUT', '30'))
last_error = None
for url in urls:
    tmp = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=target.name + '.', dir=target.parent)
        os.close(fd)
        tmp = Path(tmp_name)
        print(f'  trying {url}', flush=True)
        req = urllib.request.Request(url, headers={'User-Agent': '1124-infer-batch-prepare/1.0'})
        with urllib.request.urlopen(req, timeout=timeout) as response, tmp.open('wb') as out:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                out.write(block)
        size = tmp.stat().st_size
        if size < min_bytes:
            raise RuntimeError(f'downloaded file too small: {size} < {min_bytes}')
        os.replace(tmp, target)
        print(f'  ok: {target} ({size} bytes)', flush=True)
        raise SystemExit(0)
    except Exception as exc:
        last_error = exc
        if tmp and tmp.exists():
            tmp.unlink()
        print(f'  failed: {type(exc).__name__}: {exc}', flush=True)
print('\n[prepare][需要手动下载] ' + label, file=sys.stderr)
print(f'  自动下载失败，已尝试 {len(urls)} 个地址。', file=sys.stderr)
print(f'  最后错误: {type(last_error).__name__}: {last_error}', file=sys.stderr)
print('  请手动下载该文件，并放到以下路径:', file=sys.stderr)
print(f'    {target}', file=sys.stderr)
print('  建议来源（用浏览器打开任一，或挂 VPN）:', file=sys.stderr)
for _u in urls:
    print(f'    - {_u}', file=sys.stderr)
print(f'  文件最小要求: {min_bytes} 字节。', file=sys.stderr)
print('  放好文件后重新运行:  bash prepare.sh', file=sys.stderr)
print('  （已下载完成的文件会自动跳过，无需重来。）', file=sys.stderr)
raise SystemExit(1)
PY
}

download_hf_snapshot() {
  local repo_id="$1" target="$2" label="$3" required_file="$4" token_mode="${5:-optional}"
  remove_symlink_target "$target"
  if [[ "$FORCE_DOWNLOAD" == 0 && -f "$target/$required_file" ]]; then
    log "$label already present: $target"
    return
  fi
  local token="${HF_TOKEN_ARG:-${HF_TOKEN:-}}"
  if [[ "$token_mode" == required && -z "$token" ]]; then
    fail "$label requires HF_TOKEN or --hf-token"
  fi
  mkdir -p "$target"
  log "Downloading $label from Hugging Face: $repo_id -> $target"
  HF_TOKEN="$token" "$PYTHON_BIN" - "$repo_id" "$target" <<'PY'
from __future__ import annotations
import os
from pathlib import Path
import sys
from huggingface_hub import snapshot_download

repo_id, target = sys.argv[1], Path(sys.argv[2])
token = os.environ.get('HF_TOKEN') or None
try:
    path = snapshot_download(
        repo_id=repo_id,
        repo_type='model',
        token=token,
        local_dir=str(target),
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    files = [p for p in target.rglob('*') if p.is_file()]
    print(f'  downloaded_to={path}')
    print(f'  file_count={len(files)}')
    print(f'  size_bytes={sum(p.stat().st_size for p in files)}')
except Exception as exc:
    endpoint = os.environ.get('HF_ENDPOINT') or 'https://huggingface.co'
    print('\n[prepare][需要手动下载] ' + repo_id, file=sys.stderr)
    print(f'  自动从 Hugging Face 下载失败: {type(exc).__name__}: {exc}', file=sys.stderr)
    print('  请手动下载整个仓库，并把所有文件放到以下目录:', file=sys.stderr)
    print(f'    {target}', file=sys.stderr)
    print('  浏览/下载（浏览器或挂 VPN）:', file=sys.stderr)
    print(f'    - {endpoint}/{repo_id}', file=sys.stderr)
    if endpoint.rstrip('/') != 'https://huggingface.co':
        print(f'    - https://huggingface.co/{repo_id}', file=sys.stderr)
    print(f'  或克隆:  git clone {endpoint}/{repo_id} {target}', file=sys.stderr)
    print('  放好文件后重新运行:  bash prepare.sh', file=sys.stderr)
    raise SystemExit(1)
PY
}

download_hf_file() {
  local repo_id="$1" filename="$2" target="$3" label="$4" min_bytes="$5"
  remove_symlink_target "$target"
  if [[ "$FORCE_DOWNLOAD" == 0 && -f "$target" && "$(file_size "$target")" -ge "$min_bytes" ]]; then
    log "$label already present: $target"
    return
  fi
  mkdir -p "$(dirname "$target")"
  log "Downloading $label from Hugging Face: $repo_id/$filename -> $target"
  "$PYTHON_BIN" - "$repo_id" "$filename" "$target" "$min_bytes" <<'PY'
from __future__ import annotations
from pathlib import Path
import os
import shutil
import sys
from huggingface_hub import hf_hub_download

repo_id, filename, target, min_bytes = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
try:
    path = Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type='model', token=os.environ.get('HF_TOKEN') or None))
    if path.stat().st_size < min_bytes:
        raise RuntimeError(f'downloaded file too small: {path.stat().st_size} < {min_bytes}')
    shutil.copyfile(path, target)
    print(f'  ok: {target} ({target.stat().st_size} bytes)')
except Exception as exc:
    endpoint = os.environ.get('HF_ENDPOINT') or 'https://huggingface.co'
    print('\n[prepare][需要手动下载] ' + filename, file=sys.stderr)
    print(f'  自动从 Hugging Face 下载失败: {type(exc).__name__}: {exc}', file=sys.stderr)
    print(f'  请手动下载 "{filename}"（来自仓库 "{repo_id}"），并放到以下路径:', file=sys.stderr)
    print(f'    {target}', file=sys.stderr)
    print('  来源（浏览器或挂 VPN）:', file=sys.stderr)
    print(f'    - {endpoint}/{repo_id}/resolve/main/{filename}', file=sys.stderr)
    print(f'  文件最小要求: {min_bytes} 字节。', file=sys.stderr)
    print('  放好文件后重新运行:  bash prepare.sh', file=sys.stderr)
    raise SystemExit(1)
PY
}

prepare_weights() {
  log "Preparing model weights under $PROJECT/models (real files only; no symlinks)"

  download_hf_snapshot "Qwen/Qwen3-ASR-1.7B" \
    "$PROJECT/models/Qwen3-ASR-1.7B" "Qwen3-ASR-1.7B" "config.json" optional
  download_hf_snapshot "Qwen/Qwen3-ForcedAligner-0.6B" \
    "$PROJECT/models/Qwen3-ForcedAligner-0.6B" "Qwen3-ForcedAligner-0.6B" "config.json" optional
  download_hf_snapshot "pyannote/speaker-diarization-community-1" \
    "$PROJECT/models/speaker-diarization-community-1" "pyannote Community-1" "config.yaml" required

  ensure_file_downloaded "$PROJECT/models/LR-ASD/pretrain_AVA.model" 3000000 "LR-ASD pretrain_AVA.model" \
    "https://gh-proxy.com/https://github.com/Junhua-Liao/LR-ASD/raw/main/weight/pretrain_AVA.model" \
    "https://gh-proxy.com/https://github.com/Junhua-Liao/LR-ASD/raw/master/weight/pretrain_AVA.model" \
    "https://raw.githubusercontent.com/Junhua-Liao/LR-ASD/main/weight/pretrain_AVA.model" \
    "https://raw.githubusercontent.com/Junhua-Liao/LR-ASD/master/weight/pretrain_AVA.model"

  # sfd_face.pth lives in a small community repo that hf-mirror 302-redirects to the
  # blocked Xet/LFS CDN (us.aws.cdn.hf.co). Fetch via gh-proxy (follows the redirect
  # server-side) or from the canonical S3FD source instead of hf_hub_download.
  ensure_file_downloaded "$PROJECT/models/LR-ASD/sfd_face.pth" 80000000 "S3FD face detector weight" \
    "https://gh-proxy.com/https://huggingface.co/irishavmishra/s3fd-face-detector/resolve/main/sfd_face.pth" \
    "https://www.adrianbulat.com/downloads/python-face-alignment/model/s3fd.pth" \
    "https://gh-proxy.com/https://www.adrianbulat.com/downloads/python-face-alignment/model/s3fd.pth"

  ensure_file_downloaded "$PROJECT/models/YOLO11/yolo11n.pt" 5000000 "YOLO11 yolo11n.pt" \
    "https://gh-proxy.com/https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt" \
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"

  # Validate external code still used by the runtime pipeline. Weight files are all inside 1124.
  local pipe="$PROJECT/pipeline"
  for file in \
    "$pipe/works/LR-ASD/Columbia_test.py" \
    "$pipe/works/yolo11n_person/experiments/huawei_test_occupant_aggregation/run_person_tracking.py" \
    "$pipe/works/yolo11n_person/experiments/huawei_test_occupant_aggregation/aggregate_occupants.py" \
    "$pipe/works/yolo11n_person/experiments/huawei_test_continuous_tracks/reconstruct_continuous_tracks.py" \
    "$pipe/works/yolo11n_person/experiments/huawei_test_asd_track_attachment/attach_asd_tracks.py" \
    "$pipe/works/huawei_test/experiments/huawei_test_person_asd_pipeline/export_person_asd_results.py"; do
    [[ -f "$file" ]] || fail "Required internal pipeline code missing: $file"
  done
}

validate_prepare() {
  log "Validating Python imports and model paths"
  "$PYTHON_BIN" - <<'PY'
import importlib.util
required = [
    'torch', 'torchaudio', 'cv2', 'ultralytics', 'qwen_asr',
    'python_speech_features', 'scipy', 'numpy', 'transformers',
    'huggingface_hub', 'pyannote.audio', 'torchcodec',
]
missing = []
for name in required:
    try:
        if importlib.util.find_spec(name) is None:
            missing.append(name)
    except Exception as exc:
        missing.append(f'{name} ({type(exc).__name__}: {exc})')
if missing:
    raise SystemExit('Missing imports: ' + ', '.join(missing))
import torch
print('torch=', torch.__version__, 'cuda_available=', torch.cuda.is_available())
PY
  "$PYTHON_BIN" - <<PY
from pathlib import Path
project = Path('$PROJECT')
files = [
    project / 'models/Qwen3-ASR-1.7B/config.json',
    project / 'models/Qwen3-ForcedAligner-0.6B/config.json',
    project / 'models/speaker-diarization-community-1/config.yaml',
    project / 'models/speaker-diarization-community-1/segmentation/pytorch_model.bin',
    project / 'models/speaker-diarization-community-1/embedding/pytorch_model.bin',
    project / 'models/speaker-diarization-community-1/plda/plda.npz',
    project / 'models/LR-ASD/pretrain_AVA.model',
    project / 'models/LR-ASD/sfd_face.pth',
    project / 'models/YOLO11/yolo11n.pt',
]
missing = [str(p) for p in files if (not p.is_file()) or p.is_symlink()]
if missing:
    raise SystemExit('Missing real model files (symlinks are not allowed):\n' + '\n'.join(missing))
print('model files ok')
PY
  bash "$PROJECT/start.sh" run --dry-run >/dev/null
  log "Validation passed. You can now run: bash $PROJECT/start.sh run"
}

if [[ "$SKIP_PYTHON" == 0 ]]; then
  install_python_deps
else
  log "Skipping Python dependency installation"
fi
if [[ "$SKIP_WEIGHTS" == 0 ]]; then
  prepare_weights
else
  log "Skipping model weight preparation"
fi
if [[ "$SKIP_VALIDATE" == 0 ]]; then
  validate_prepare
else
  log "Skipping validation"
fi

log "Prepare complete."
