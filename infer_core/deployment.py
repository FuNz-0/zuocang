"""Startup deployment lifecycle. This module imports no GPU libraries at import time."""
from __future__ import annotations

import contextlib
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as handle:
            json.dump(value, handle, indent=2, ensure_ascii=True)
            handle.write('\n')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def cache_key(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


@contextlib.contextmanager
def working_directory(path):
    old = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class EngineCache:
    """Locked, atomic engine publication; never exports beside source weights."""

    def __init__(self, root: Path):
        self.root = root

    def get_or_build(self, spec, builder):
        import fcntl
        self.root.mkdir(parents=True, exist_ok=True)
        key = cache_key(spec)
        engine = self.root / (key + '.engine')
        metadata = self.root / (key + '.json')
        with (self.root / (key + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if engine.is_file() and metadata.is_file():
                try:
                    saved = json.loads(metadata.read_text())
                    if saved['spec'] == spec and saved['sha256'] == sha256(engine):
                        return engine
                except (ValueError, KeyError):
                    pass
            with tempfile.TemporaryDirectory(prefix=key + '.', dir=self.root) as tmp:
                artifact = Path(builder(Path(tmp)))
                if not artifact.is_file() or artifact.stat().st_size == 0:
                    raise RuntimeError('Exporter produced no engine')
                staged = Path(tmp) / 'publish.engine'
                shutil.copyfile(artifact, staged)
                digest = sha256(staged)
                os.replace(staged, engine)
                atomic_json(metadata, {'spec': spec, 'sha256': digest,
                                       'status': 'BUILT', 'quality_verified': False})
        return engine


class DeploymentManager:
    """All components load before warmup; no inference access until all pass.

    READY means functional smoke checks passed, not dataset-level equivalence.
    A failed startup clears every model and preserves a FAILED report.
    """

    def __init__(self, components, report: Path, environment=None):
        self.components = components
        self.report = report
        self.ready = False
        self.states = {name: {'state': 'NEW', 'backend': component.backend}
                       for name, component in components.items()}
        self.environment = environment or {}

    def save(self):
        atomic_json(self.report, {'ready': self.ready, 'nodes': self.states,
                                 'environment': self.environment,
                                 'quality_verified': False,
                                 'readiness_scope': 'load_and_functional_warmup',
                                 'disabled_nodes': ['M2_crop_enhancement']})

    def start(self):
        if self.ready or any(state["state"] != "NEW" for state in self.states.values()):
            raise RuntimeError("Deployment managers are single-use; create a new manager to restart")
        current = None
        started = time.perf_counter()
        try:
            for phase, method in [('PREPARING', 'prepare'), ('LOADING', 'load'),
                                  ('WARMING', 'warmup')]:
                for current, component in self.components.items():
                    self.states[current]['state'] = phase
                    self.save()
                    before = time.perf_counter()
                    getattr(component, method)()
                    self.states[current][method + '_seconds'] = time.perf_counter() - before
                    self.states[current]['state'] = {'prepare': 'PREPARED', 'load': 'LOADED',
                                                     'warmup': 'WARMED'}[method]
            for state in self.states.values():
                state['state'] = 'READY'
            self.ready = True
            self.environment['startup_seconds'] = time.perf_counter() - started
            self.save()
        except BaseException as exc:
            self.ready = False
            if current:
                self.states[current].update(state='FAILED', error=f'{type(exc).__name__}: {exc}')
            for component in reversed(list(self.components.values())):
                try:
                    component.close()
                except Exception:
                    pass
            for name in self.states:
                if name != current:
                    self.states[name]['state'] = 'RELEASED'
            self.save()
            raise
        return self

    def get(self, name):
        if not self.ready:
            raise RuntimeError('Deployment has not passed the all-model READY gate')
        return self.components[name].model

    def close(self):
        self.ready = False
        for component in reversed(list(self.components.values())):
            try:
                component.close()
            except Exception:
                pass
        for state in self.states.values():
            if state['state'] != 'FAILED':
                state['state'] = 'CLOSED'
        self.save()


class Component:
    backend = 'torch'
    model = None

    def prepare(self):
        pass

    def close(self):
        self.model = None
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


class PyannoteComponent(Component):
    def __init__(self, cfg):
        self.cfg = cfg
        self.backend = 'community1'

    def prepare(self):
        return

    def load(self):
        from .pyannote_diarization import Community1Diarizer
        self.model = Community1Diarizer.from_pretrained(
            model=self.cfg.diarization_model, token=os.environ.get('HF_TOKEN'),
            device=self.cfg.diarization_device, offline=self.cfg.diarization_offline)

    def warmup(self):
        # Community-1 has no cheap synthetic warmup path in pyannote.audio 4.x;
        # loading the pipeline is the readiness check. Real audio is decoded per job.
        return


class FaceComponent(Component):
    def __init__(self, cfg):
        self.cfg = cfg
        self.columbia = None

    def load(self):
        from .face_detect_multivideo_batch import load_columbia
        from types import SimpleNamespace
        self.columbia = load_columbia(self.cfg.root, self.cfg.pipe)
        with working_directory(self.cfg.pipe / 'works/LR-ASD'):
            self.model = self.columbia.build_face_detector(SimpleNamespace(
                faceDetector='s3fd', faceDetModelRoot='', faceDetModelName=''))

    def warmup(self):
        import numpy as np
        import torch
        frame = np.zeros((544, 960, 3), dtype=np.uint8)
        # Same-size batch tests the real batched implementation, not single-image fallback.
        size = min(2, self.cfg.face_batch)
        result = self.model.detect_faces_batch([frame] * size, conf_th=.9, scales=[.25])
        if len(result) != size or any(not np.isfinite(x).all() for x in result):
            raise RuntimeError('Invalid face detector warmup output')
        torch.cuda.synchronize()


class ASDComponent(Component):
    def __init__(self, cfg):
        self.cfg = cfg

    def load(self):
        import torch
        root = self.cfg.pipe / 'works/LR-ASD'
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from ASD import ASD
        with working_directory(root):
            self.model = ASD()
            # Original loadParameters silently skips missing/shape-mismatched weights.
            weights = torch.load(self.cfg.asd_weight, map_location='cpu', weights_only=True)
            weights = {key.removeprefix('module.'): value for key, value in weights.items()}
            self.model.load_state_dict(weights, strict=True)
            self.model.eval()
            # Training optimizer/scheduler are not needed by inference.
            self.model.optim = None
            self.model.scheduler = None

    def warmup(self):
        import numpy as np
        import torch
        with torch.inference_mode():
            for frames in (25, 150):
                audio = torch.zeros((1, frames * 4, 13), device='cuda')
                video = torch.zeros((1, frames, 112, 112), device='cuda')
                a = self.model.model.forward_audio_frontend(audio)
                v = self.model.model.forward_visual_frontend(video)
                out = self.model.model.forward_audio_visual_backend(a, v)
                score = self.model.lossAV(out, labels=None)
                if len(score) != frames or not np.isfinite(score).all():
                    raise RuntimeError('Invalid LR-ASD warmup output')
        torch.cuda.synchronize()


class YoloComponent(Component):
    def __init__(self, cfg, environment):
        self.cfg = cfg
        self.environment = environment
        self.backend = cfg.yolo_backend
        self.artifact = cfg.yolo_weight

    def prepare(self):
        if self.backend != 'tensorrt':
            return
        from ultralytics import YOLO
        import tensorrt as trt
        if not trt.Builder(trt.Logger(trt.Logger.ERROR)).platform_has_fast_fp16:
            raise RuntimeError('Selected TensorRT FP16 requires native fast FP16 support')
        spec = {'weights': sha256(self.cfg.yolo_weight), 'environment': self.environment,
                'export_version': 1, 'size': self.cfg.image_size, 'batch': self.cfg.yolo_batch,
                'half': True, 'dynamic': True, 'rect': False, 'nms': False}

        def build(tmp):
            weight = tmp / 'model.pt'
            shutil.copyfile(self.cfg.yolo_weight, weight)
            exporter = YOLO(str(weight), task='detect')
            try:
                return exporter.export(format='engine', device=0, half=True, dynamic=True,
                                       batch=self.cfg.yolo_batch, imgsz=self.cfg.image_size,
                                       simplify=False, nms=False, workspace=2, verbose=False)
            finally:
                del exporter
                gc.collect()
                import torch
                torch.cuda.empty_cache()

        self.artifact = EngineCache(self.cfg.cache).get_or_build(spec, build)

    def load(self):
        from ultralytics import YOLO
        self.model = YOLO(str(self.artifact), task='detect')
        # YOLO(engine_path) is lazy: instantiate its actual runtime before ASR
        # allocates KV cache, so all model residency participates in startup.
        from ultralytics.models.yolo.detect import DetectionPredictor
        predictor = DetectionPredictor(overrides={
            'device': '0', 'imgsz': self.cfg.image_size, 'rect': False,
            'half': self.backend == 'tensorrt', 'save': False, 'verbose': False})
        predictor.setup_model(model=self.model.model, verbose=False)
        self.model.predictor = predictor

    def warmup(self):
        import numpy as np
        import torch
        image = np.zeros((self.cfg.image_size, self.cfg.image_size, 3), dtype=np.uint8)
        for size in sorted({1, self.cfg.yolo_batch}):
            result = self.model.predict(source=[image] * size, imgsz=self.cfg.image_size,
                                        device='0', classes=[0], rect=False, verbose=False)
            if len(result) != size or any(not torch.isfinite(r.boxes.data).all() for r in result):
                raise RuntimeError('Invalid YOLO warmup output')
        torch.cuda.synchronize()


class AlignerComponent(Component):
    def __init__(self, cfg):
        self.cfg = cfg

    def load(self):
        import torch
        from qwen_asr import Qwen3ForcedAligner
        from .align_speaker_occupant import patch_qwen_processor_use_fast_false
        patch_qwen_processor_use_fast_false()
        self.model = Qwen3ForcedAligner.from_pretrained(
            str(self.cfg.aligner_model), dtype=getattr(torch, self.cfg.dtype), device_map='cuda:0')

    def warmup(self):
        import numpy as np
        import torch
        result = self.model.align(audio=[(np.zeros(16000, dtype=np.float32), 16000)],
                                  text=['hello'], language=['English'])
        if len(result) != 1 or not result[0].items:
            raise RuntimeError('Forced aligner warmup returned no tokens')
        for item in result[0].items:
            if not np.isfinite([item.start_time, item.end_time]).all() or item.end_time < item.start_time:
                raise RuntimeError('Forced aligner warmup returned invalid timestamps')
        torch.cuda.synchronize()


class ASRComponent(Component):
    def __init__(self, cfg, aligner):
        self.cfg, self.aligner = cfg, aligner
        self.backend = cfg.asr_backend

    def load(self):
        import torch
        from qwen_asr import Qwen3ASRModel
        from .align_speaker_occupant import patch_qwen_processor_use_fast_false
        patch_qwen_processor_use_fast_false()
        common = dict(max_inference_batch_size=self.cfg.asr_batch, max_new_tokens=256)
        if self.backend == 'vllm':
            self.model = Qwen3ASRModel.LLM(
                str(self.cfg.asr_model), gpu_memory_utilization=self.cfg.vllm_memory,
                tensor_parallel_size=1, dtype=self.cfg.dtype, **common)
        else:
            self.model = Qwen3ASRModel.from_pretrained(
                str(self.cfg.asr_model), dtype=getattr(torch, self.cfg.dtype),
                device_map='cuda:0', **common)
        # Share the separately deployed aligner; never load it twice.
        self.model.forced_aligner = self.aligner.model

    def warmup(self):
        import numpy as np
        import torch
        from .transcribe_batch import rows_to_chars
        result = self.model.transcribe(audio=[(np.zeros(16000, dtype=np.float32), 16000)],
                                       language=['Chinese'], return_time_stamps=True)
        if len(result) != 1:
            raise RuntimeError('Invalid ASR warmup result count')
        rows_to_chars(result[0])
        torch.cuda.synchronize()


def preflight(cfg):
    """No installing or downloading dependencies as a side effect."""
    project = Path(__file__).resolve().parents[1]
    required = [cfg.asd_weight, cfg.yolo_weight,
                project / 'models/LR-ASD/sfd_face.pth',
                cfg.pipe / 'works/LR-ASD/Columbia_test.py',
                cfg.asr_model / 'config.json', cfg.aligner_model / 'config.json']
    yolo = cfg.pipe / 'works/yolo11n_person/experiments'
    required += [yolo / 'huawei_test_occupant_aggregation' / name for name in (
        'run_person_tracking.py', 'aggregate_occupants.py', 'bytetrack_cabin.yaml')]
    required += [yolo / 'huawei_test_continuous_tracks/reconstruct_continuous_tracks.py',
                 yolo / 'huawei_test_asd_track_attachment/attach_asd_tracks.py',
                 cfg.pipe / 'works/huawei_test/experiments/huawei_test_person_asd_pipeline/export_person_asd_results.py']
    if getattr(cfg, 'use_pyannote', False):
        required += [Path(cfg.diarization_model) / 'config.yaml']
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    for directory in (cfg.asr_model, cfg.aligner_model):
        if not any(directory.glob('*.safetensors')) and not any(directory.glob('pytorch_model*.bin')):
            raise FileNotFoundError(f'No local model weights in {directory}')
        for index in directory.glob('*.index.json'):
            manifest = json.loads(index.read_text())
            for shard in set(manifest.get('weight_map', {}).values()):
                if not (directory / shard).is_file():
                    raise FileNotFoundError(directory / shard)
    modules = ['torch', 'cv2', 'ultralytics', 'qwen_asr', 'python_speech_features', 'scipy']
    if getattr(cfg, 'use_pyannote', False):
        modules += ['pyannote', 'torchcodec']
    if cfg.yolo_backend == 'tensorrt':
        modules += ['tensorrt', 'onnx']
    if cfg.asr_backend == 'vllm':
        modules += ['vllm']
    missing = [module for module in modules if importlib.util.find_spec(module) is None]
    if missing:
        raise RuntimeError('Missing required packages (no auto-install): ' + ', '.join(missing))
    if shutil.which('ffmpeg') is None:
        raise RuntimeError('ffmpeg is required')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('No usable CUDA GPU; deployment cannot be marked READY')
    torch.cuda.set_device(0)
    if cfg.dtype == 'bfloat16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('GPU does not support bfloat16; explicitly choose --dtype float16')
    free, total = torch.cuda.mem_get_info()
    if free / 2**30 < cfg.min_free_gb:
        raise RuntimeError(f'Free VRAM {free / 2**30:.2f} GiB is below configured minimum')
    versions = {}
    for name in ('torch', 'ultralytics', 'qwen-asr', 'transformers', 'pyannote.audio', 'torchcodec', 'tensorrt', 'vllm', 'onnx'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {'gpu': torch.cuda.get_device_name(0), 'capability': list(torch.cuda.get_device_capability(0)),
            'cuda': torch.version.cuda, 'total_vram': total, 'versions': versions,
            'python': sys.version.split()[0],
            'driver': (Path('/proc/driver/nvidia/version').read_text().strip()
                       if Path('/proc/driver/nvidia/version').is_file() else 'unknown')}



def deploy(cfg, report):
    try:
        environment = preflight(cfg)
    except BaseException as exc:
        atomic_json(report, {'ready': False, 'state': 'PREFLIGHT_FAILED',
                             'error': f'{type(exc).__name__}: {exc}'})
        raise
    aligner = AlignerComponent(cfg)
    components = {}
    if getattr(cfg, 'use_pyannote', False):
        components['M0_diarization'] = PyannoteComponent(cfg)
    components.update({'M1_face': FaceComponent(cfg), 'M3_lr_asd': ASDComponent(cfg),
                       'M4_yolo': YoloComponent(cfg, environment), 'M5b_aligner': aligner,
                       'M5a_asr': ASRComponent(cfg, aligner)})
    return DeploymentManager(components, report, environment).start()
