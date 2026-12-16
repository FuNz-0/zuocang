#!/usr/bin/env python3
"""Cross-video batched LR-ASD scoring over existing pycrop clips.

Input manifest TSV columns:
  video_id,pycrop_dir,scores_pckl

Each pycrop_dir must contain 00000.avi/00000.wav ... produced by LR-ASD crop stage.
This script batches chunks from all videos/face tracks that share identical
(duration, audio-shape, video-shape), runs one LR-ASD model, and scatters scores
back to each video's scores.pckl format.
"""
from __future__ import annotations

import argparse
import csv
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import python_speech_features
import torch
from scipy.io import wavfile


def append_infer_time(path: Path, start_ts: float, model: str, output: str, note: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not path.exists()) or path.stat().st_size == 0
    end_ts = time.time()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(["node_id", "node_name", "model", "start_time", "end_time", "elapsed_s", "status", "output", "note"])
        writer.writerow(["M3", "lr_asd_multivideo_batch", model, time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(start_ts)), time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(end_ts)), f"{end_ts - start_ts:.3f}", "ok", output, note])


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Cross-video batched LR-ASD scoring.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--lr-asd-root", required=True)
    ap.add_argument("--pretrain-model", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--infer-time-csv", default=None)
    return ap.parse_args()


def read_video_feature(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        face = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = cv2.resize(face, (224, 224))
        face = face[56:168, 56:168]
        frames.append(face)
    cap.release()
    return np.asarray(frames)


def main(args=None, model=None) -> None:
    args = args or parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    lr_root = Path(args.lr_asd_root).resolve()
    sys.path.insert(0, str(lr_root))
    cwd = os.getcwd()
    os.chdir(lr_root)
    try:
        from ASD import ASD  # noqa

        jobs = []
        with Path(args.manifest).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                pycrop = Path(row["pycrop_dir"])
                scores = Path(row["scores_pckl"])
                scores.parent.mkdir(parents=True, exist_ok=True)
                if scores.exists():
                    raise FileExistsError(scores)
                features = None
                if (pycrop / 'features.json').exists():
                    try:
                        from .cpu_crops import read_feature_manifest
                    except ImportError:
                        from cpu_crops import read_feature_manifest
                    features = read_feature_manifest(pycrop)
                    files = [pycrop / row['video'] for row in features]
                else:
                    files = sorted(pycrop.glob("*.avi"))
                    if any(pycrop.glob('*.npy')):
                        raise ValueError(f'Incomplete feature cache: {pycrop}')
                jobs.append({"video_id": row["video_id"], "pycrop": pycrop, "scores": scores, "files": files, "features": features})

        started = time.time()
        if model is None:
            model = ASD()
            model.loadParameters(args.pretrain_model)
            model.eval()
        duration_set = [1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6]

        clips = []
        for job_idx, job in enumerate(jobs):
            for track_idx, avi in enumerate(job["files"]):
                if job['features'] is not None:
                    row = job['features'][track_idx]
                    audio = np.load(job['pycrop'] / row['audio'], mmap_mode='r', allow_pickle=False)
                    rate = row['sample_rate']
                    video_feat = np.load(avi, mmap_mode='r', allow_pickle=False)
                    if video_feat.dtype != np.uint8 or video_feat.ndim != 3 or video_feat.shape[1:] != (112, 112):
                        raise ValueError(f'Invalid video features: {avi}')
                else:
                    rate, audio = wavfile.read(str(avi.with_suffix('.wav')))
                    video_feat = read_video_feature(avi)
                if rate != 16000 or audio.ndim != 1:
                    raise ValueError(f"Expected mono 16 kHz crop audio: {avi}")
                audio_feat = python_speech_features.mfcc(audio, 16000, numcep=13, winlen=0.025, winstep=0.010)
                frames = min(audio_feat.shape[0] // 4, len(video_feat))
                if frames < 1:
                    raise ValueError(f"Empty audio/video crop: {avi}")
                length = frames / 25.0
                audio_feat = audio_feat[: frames * 4, :]
                video_feat = video_feat[: frames, :, :]
                clips.append({"job_idx": job_idx, "track_idx": track_idx, "audio": audio_feat, "video": video_feat, "length": length, "by_duration": {}})

        for duration_pos, duration in enumerate(duration_set):
            tasks_by_shape = defaultdict(list)
            for clip_idx, clip in enumerate(clips):
                batch_count = int(np.ceil(clip["length"] / duration))
                clip["by_duration"][duration_pos] = [[] for _ in range(batch_count)]
                for chunk_idx in range(batch_count):
                    a = clip["audio"][chunk_idx * duration * 100:(chunk_idx + 1) * duration * 100, :]
                    v = clip["video"][chunk_idx * duration * 25:(chunk_idx + 1) * duration * 25, :, :]
                    tasks_by_shape[(a.shape, v.shape)].append((clip_idx, duration_pos, chunk_idx, a, v))
            with torch.no_grad():
                for _shape, tasks in tasks_by_shape.items():
                    for start in range(0, len(tasks), args.batch_size):
                        batch = tasks[start:start + args.batch_size]
                        input_a = torch.FloatTensor(np.stack([x[3] for x in batch], axis=0)).cuda()
                        input_v = torch.FloatTensor(np.stack([x[4] for x in batch], axis=0)).cuda()
                        emb_a = model.model.forward_audio_frontend(input_a)
                        emb_v = model.model.forward_visual_frontend(input_v)
                        out = model.model.forward_audio_visual_backend(emb_a, emb_v)
                        score = model.lossAV.forward(out, labels=None)
                        if len(score) != sum(x[4].shape[0] for x in batch):
                            raise RuntimeError("LR-ASD returned an unexpected score count")
                        offset = 0
                        for clip_idx, dpos, chunk_idx, _a, v in batch:
                            n = v.shape[0]
                            clips[clip_idx]["by_duration"][dpos][chunk_idx] = list(score[offset:offset + n])
                            offset += n

        scores_by_job = [[] for _ in jobs]
        for clip in clips:
            duration_scores = []
            for duration_pos in range(len(duration_set)):
                flat = []
                for part in clip["by_duration"][duration_pos]:
                    flat.extend(part)
                duration_scores.append(flat)
            arr = np.asarray(duration_scores, dtype=float)
            final = np.round(np.mean(arr, axis=0), 1).astype(float)
            scores_by_job[clip["job_idx"]].append(final)

        for job, scores in zip(jobs, scores_by_job):
            with job["scores"].open("wb") as handle:
                pickle.dump(scores, handle)
            print(f"{job['video_id']}: wrote {len(scores)} track scores -> {job['scores']}")
        if args.infer_time_csv:
            append_infer_time(Path(args.infer_time_csv), started, args.pretrain_model, str(Path(args.manifest)), note=f"videos={len(jobs)}; clips={len(clips)}; batch_size={args.batch_size}")
    finally:
        os.chdir(cwd)


if __name__ == "__main__":
    main()
