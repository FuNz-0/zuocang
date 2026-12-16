"""Single-process resident models; external subprocesses are deterministic stages only."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from .deployment import atomic_json, deploy, preflight


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be >= 1')
    return number


def parser():
    project = Path(__file__).resolve().parents[1]
    root = project.parent
    p = argparse.ArgumentParser(description='Deploy models once, then run resident batch inference.')
    p.add_argument('--video', nargs='+', help='input videos, required for inference')
    p.add_argument('--segments', nargs='+', help='optional: one shared or one diarization TSV per video; omitted runs pyannote')
    p.add_argument('--out', type=Path, help='new run directory, required except for --check')
    p.add_argument('--pipe', type=Path, default=project / 'pipeline')
    p.add_argument('--asr-model', type=Path, default=project / 'models/Qwen3-ASR-1.7B')
    p.add_argument('--aligner-model', type=Path, default=project / 'models/Qwen3-ForcedAligner-0.6B')
    p.add_argument('--diarization-backend', choices=['auto', 'input', 'pyannote'], default='auto',
                   help='auto uses --segments when supplied, otherwise pyannote Community-1')
    p.add_argument('--diarization-model', type=Path, default=project / 'models/speaker-diarization-community-1')
    p.add_argument('--diarization-mode', choices=['complete', 'non_conflict'], default='complete',
                   help='complete preserves overlaps; non_conflict uses the exclusive pyannote timeline')
    p.add_argument('--diarization-device', choices=['auto', 'cpu', 'cuda'], default='cuda')
    p.add_argument('--diarization-offline', action='store_true', default=True,
                   help='use local Hugging Face cache only (default for this offline inference tree)')
    p.add_argument('--diarization-streaming', action='store_true', help='decode pyannote crops on demand')
    p.add_argument('--num-speakers', type=positive, default=None)
    p.add_argument('--min-speakers', type=positive, default=None)
    p.add_argument('--max-speakers', type=positive, default=None)
    p.add_argument('--cache', type=Path, default=project / '.engine_cache')
    p.add_argument('--gpu', type=positive_gpu, default='0', help='one GPU ID in the current CUDA visibility namespace')
    p.add_argument('--yolo-backend', choices=['torch', 'tensorrt'], default='torch')
    p.add_argument('--asr-backend', choices=['torch', 'vllm'], default='torch')
    p.add_argument('--dtype', choices=['float16', 'bfloat16', 'float32'], default='bfloat16')
    p.add_argument('--asr-batch', type=positive, default=2)
    p.add_argument('--face-batch', type=positive, default=8)
    p.add_argument('--lr-asd-batch', type=positive, default=8)
    p.add_argument('--yolo-batch', type=positive, default=8)
    p.add_argument('--image-size', type=positive, default=640)
    p.add_argument('--videos-per-group', type=positive, default=2,
                   help='bound concurrent video files/features; long videos still need host RAM')
    p.add_argument('--vllm-memory', type=float, default=.35,
                   help='explicit vLLM GPU memory fraction; shared with visual models and aligner')
    p.add_argument('--min-free-gb', type=float, default=0,
                   help='optional startup free VRAM threshold; not a memory reservation')
    p.add_argument('--cpu-mode', choices=['legacy', 'fast'], default='fast',
                   help='fast: frame-major feature crops and in-process postprocessing')
    p.add_argument('--render-debug', action='store_true', help='retain debug renders in fast mode')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='validate assets/dependencies/GPU without loading models')
    mode.add_argument('--deploy-only', action='store_true', help='load/warmup all models, report, then exit')
    return p


def positive_gpu(value):
    if not str(value).isdigit():
        raise argparse.ArgumentTypeError('expected one nonnegative GPU index')
    return str(value)


def normalize(a):
    a.root = Path(__file__).resolve().parents[2]
    for name in ('pipe', 'asr_model', 'aligner_model', 'cache', 'diarization_model'):
        setattr(a, name, getattr(a, name).expanduser().resolve())
    project = Path(__file__).resolve().parents[1]
    local_asd = project / 'models/LR-ASD/pretrain_AVA.model'
    local_yolo = project / 'models/YOLO11/yolo11n.pt'
    a.asd_weight = local_asd if local_asd.is_file() else a.pipe / 'models/LR-ASD/pretrain_AVA.model'
    a.yolo_weight = local_yolo if local_yolo.is_file() else a.pipe / 'models/YOLO11/yolo11n.pt'
    if not 0 < a.vllm_memory < 1:
        raise ValueError('--vllm-memory must be between 0 and 1')
    if a.min_free_gb < 0:
        raise ValueError('--min-free-gb must be >= 0')
    if a.image_size % 32:
        raise ValueError('--image-size must be a multiple of 32')
    if a.num_speakers is not None and (a.min_speakers is not None or a.max_speakers is not None):
        raise ValueError('--num-speakers cannot be combined with --min-speakers/--max-speakers')
    a.use_pyannote = a.diarization_backend == 'pyannote' or (a.diarization_backend == 'auto' and not a.segments)
    if not a.check and a.out is None:
        raise ValueError('--out is required')
    if a.out:
        a.out = a.out.expanduser().resolve()
        if a.out.exists():
            raise FileExistsError(f'Refusing existing run directory: {a.out}')
    return a


def configure_environment(gpu):
    # Resolve user index inside a pre-existing allocation; never expose an unallocated GPU.
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        choices = [part.strip() for part in visible.split(',') if part.strip() and part.strip() != '-1']
        if int(gpu) >= len(choices):
            raise ValueError('--gpu is outside CUDA_VISIBLE_DEVICES allocation')
        gpu = choices[int(gpu)]
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu
    os.environ.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                       'YOLO_AUTOINSTALL': 'false', 'CROP_SR': 'none',
                       'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                       'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'})


def build_jobs(a):
    if not a.video:
        raise ValueError('--video is required for inference')
    videos = [Path(path).expanduser().resolve() for path in a.video]
    if a.segments:
        segments = [Path(path).expanduser().resolve() for path in a.segments]
        if len(segments) == 1:
            segments *= len(videos)
        if len(segments) != len(videos):
            raise ValueError('--segments must have one path or one path per video')
    else:
        if a.diarization_backend == 'input':
            raise ValueError('--segments is required when --diarization-backend=input')
        segments = [None] * len(videos)
    jobs = []
    from .align_speaker_occupant import load_segments
    for index, (video, segment) in enumerate(zip(videos, segments), 1):
        if not video.is_file():
            raise FileNotFoundError(video)
        name = ''.join(c if c.isalnum() or c in '._-' else '_' for c in video.stem)
        out = a.out if len(videos) == 1 else a.out / f'{index:04d}_{name}'
        generated_segments = segment is None
        if generated_segments:
            segment = out / 'diarization' / 'speaker_segments.tsv'
        else:
            if not segment.is_file():
                raise FileNotFoundError(segment)
            parsed, _ = load_segments(segment)
            if not parsed:
                raise ValueError(f'No diarization segments: {segment}')
        jobs.append(SimpleNamespace(index=index, video=video, segments=segment, generated_segments=generated_segments, out=out,
                                    chars=out / 'asr_chars.tsv', lr=out / 'lr_asd',
                                    persons=out / 'person_aggregation', analysis=out / 'analysis_result'))
    return jobs


def write_manifest(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fields, delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)
    return path


def postprocess(a, job):
    from .stages import (InferPaths, run_occupant_aggregation, run_continuous_tracks,
                         run_attach_faces, run_export_person_asd, run_speaker_alignment)
    cfg = InferPaths(root=a.root, pipe=a.pipe, python_bin=Path(sys.executable),
                     input_video=job.video, output_dir=job.out, segments_tsv=job.segments,
                     analysis_out=job.analysis, lr_asd_weight=a.asd_weight,
                     yolo_weight=a.yolo_weight, precomputed_chars_tsv=job.chars)
    from .cpu_timing import stage_timer
    for name, stage in zip(('03_occupant_aggregation', '04_continuous_tracks', '05_attach_asd',
                            '06_export_asd', '07_speaker_alignment'),
                           (run_occupant_aggregation, run_continuous_tracks, run_attach_faces,
                            run_export_person_asd, run_speaker_alignment)):
        with stage_timer(a.out / 'cpu_time.csv', name, job.index):
            stage(cfg)


def ensure_diarization_segments(a, manager, group, cache):
    if not any(job.generated_segments for job in group):
        return
    from .align_speaker_occupant import load_segments
    from .pyannote_diarization import copy_segments, run_diarization
    for job in group:
        if not job.generated_segments:
            continue
        key = str(job.video)
        if key in cache:
            copy_segments(cache[key], job.segments)
        else:
            print(f'===== [{job.index}] speaker diarization (pyannote Community-1) =====', flush=True)
            generated = run_diarization(SimpleNamespace(
                audio=job.video, output_dir=job.out / 'diarization',
                model=a.diarization_model,
                token=os.environ.get('HF_TOKEN'), device=a.diarization_device,
                offline=a.diarization_offline, mode=a.diarization_mode,
                streaming=a.diarization_streaming, num_speakers=a.num_speakers,
                min_speakers=a.min_speakers, max_speakers=a.max_speakers,
                ffmpeg_bin=None, infer_time_csv=a.out / 'infer_time.csv'),
                diarizer=manager.get('M0_diarization'))
            cache[key] = generated
        parsed, _ = load_segments(job.segments)
        if not parsed:
            raise ValueError(f'No diarization segments generated for {job.video}')


def run_pipeline(a, manager, jobs):
    # Imports occur only after environment selection and the all-model READY gate.
    if not manager.ready:
        raise RuntimeError('Cannot submit video before all models are READY')
    from . import (transcribe_batch, face_detect_multivideo_batch, lr_asd_multivideo_batch,
                   yolo_multivideo_batch, lr_asd_prepare_video, lr_asd_track_crop)
    from .cpu_timing import stage_timer
    from .cpu_postprocess import Postprocessor
    timing = a.out / 'cpu_time.csv'
    fast = a.cpu_mode == 'fast'
    processor = Postprocessor(a.pipe, render=a.render_debug) if fast else None
    manifests = a.out / 'manifests'
    os.environ['INFER_TIME_CSV'] = str(a.out / 'infer_time.csv')
    diarization_cache = {}
    for offset in range(0, len(jobs), a.videos_per_group):
        group = jobs[offset:offset + a.videos_per_group]
        group_id = f'{offset // a.videos_per_group:04d}'
        for job in group:
            job.out.mkdir(parents=True, exist_ok=True)
        ensure_diarization_segments(a, manager, group, diarization_cache)
        path = write_manifest(manifests / f'{group_id}_asr.tsv', ['input_video', 'chars_tsv'],
                              [{'input_video': j.video, 'chars_tsv': j.chars} for j in group])
        transcribe_batch.main(SimpleNamespace(manifest=path, batch_size=a.asr_batch,
                              asr_model=str(a.asr_model), aligner_model=str(a.aligner_model)),
                              model=manager.get('M5a_asr'))
        for job in group:
            with stage_timer(timing, 'prepare_video', job.index, group_id):
                lr_asd_prepare_video.main(SimpleNamespace(input_video=job.video, lr_asd_dir=job.lr, threads=1))
        path = write_manifest(manifests / f'{group_id}_face.tsv', ['video_id', 'pyframes_dir', 'faces_pckl'],
                              [{'video_id': j.index, 'pyframes_dir': j.lr / 'pyframes',
                                'faces_pckl': j.lr / 'pywork/faces.pckl'} for j in group])
        face_detect_multivideo_batch.main(SimpleNamespace(
            manifest=path, batch_size=a.face_batch, face_detector='s3fd',
            face_det_conf=.9, facedet_scale=.25, infer_time_csv=a.out / 'infer_time.csv'),
            detector=manager.get('M1_face'))
        for job in group:
            with stage_timer(timing, 'track_and_crop', job.index, group_id):
                lr_asd_track_crop.main(SimpleNamespace(lr_asd_dir=job.lr, crop_sr='none',
                                      crop_lossless=1, threads=1,
                                      crop_format='features' if fast else 'legacy'),
                                      col=manager.components['M1_face'].columbia)
        path = write_manifest(manifests / f'{group_id}_asd.tsv', ['video_id', 'pycrop_dir', 'scores_pckl'],
                              [{'video_id': j.index, 'pycrop_dir': j.lr / 'pycrop',
                                'scores_pckl': j.lr / 'pywork/scores.pckl'} for j in group])
        lr_asd_multivideo_batch.main(SimpleNamespace(
            manifest=path, lr_asd_root=a.pipe / 'works/LR-ASD', pretrain_model=str(a.asd_weight),
            batch_size=a.lr_asd_batch, infer_time_csv=a.out / 'infer_time.csv'),
            model=manager.get('M3_lr_asd'))
        path = write_manifest(manifests / f'{group_id}_yolo.tsv', ['video_id', 'input_video', 'person_dir'],
                              [{'video_id': j.index, 'input_video': j.video, 'person_dir': j.persons} for j in group])
        yolo_multivideo_batch.main(SimpleNamespace(
            manifest=path, pipe=a.pipe, weights=manager.components['M4_yolo'].artifact,
            tracker=a.pipe / 'works/yolo11n_person/experiments/huawei_test_occupant_aggregation/bytetrack_cabin.yaml',
            batch_size=a.yolo_batch, confidence=.15, image_size=a.image_size, device='0',
            infer_time_csv=a.out / 'infer_time.csv'), model=manager.get('M4_yolo'))
        for job in group:
            print(f"===== [{job.index}] CPU postprocessing ({a.cpu_mode}) =====", flush=True)
            if processor is not None:
                processor.run(job, timing)
            else:
                postprocess(a, job)
    write_manifest(a.out / 'batch_summary.tsv', ['index', 'video', 'result_tsv', 'infer_time_csv'],
                   [{'index': j.index, 'video': j.video,
                     'result_tsv': j.analysis / 'speaker_occupant_overlap_detail.tsv',
                     'infer_time_csv': a.out / 'infer_time.csv'} for j in jobs])


def main(argv=None):
    a = normalize(parser().parse_args(argv))
    configure_environment(a.gpu)
    if a.check:
        print(json.dumps(preflight(a), indent=2))
        return
    jobs = [] if a.deploy_only else build_jobs(a)
    # Exclusive directory creation prevents concurrent runs from sharing outputs.
    a.out.mkdir(parents=True, exist_ok=False)
    atomic_json(a.out / 'run_config.json', {key: str(value) if isinstance(value, Path) else value
                                          for key, value in vars(a).items()})
    started = time.perf_counter()
    manager = None
    status = {'state': 'DEPLOYING'}
    atomic_json(a.out / 'run_status.json', status)
    try:
        manager = deploy(a, a.out / 'deployment.json')
        status['deployment_seconds'] = time.perf_counter() - started
        before = time.perf_counter()
        if not a.deploy_only:
            status['state'] = 'RUNNING'
            atomic_json(a.out / 'run_status.json', status)
            run_pipeline(a, manager, jobs)
        status.update(state='DEPLOYMENT_CHECK_PASSED' if a.deploy_only else 'COMPLETED',
                      inference_seconds=time.perf_counter() - before)
    except BaseException as exc:
        status.update(state='FAILED', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        status['total_seconds'] = time.perf_counter() - started
        atomic_json(a.out / 'run_status.json', status)
        if manager is not None:
            manager.close()
