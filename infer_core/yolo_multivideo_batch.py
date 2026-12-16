#!/usr/bin/env python3
"""Cross-video batched YOLO person detection with per-video ByteTrack state."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.trackers import BYTETracker
from ultralytics.trackers.basetrack import BaseTrack
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml


def load_tracking_helpers(root: Path, pipe: Path | None = None):
    path = (pipe or root / "0731-asd-pipeline") / "works/yolo11n_person/experiments/huawei_test_occupant_aggregation/run_person_tracking.py"
    spec = importlib.util.spec_from_file_location("run_person_tracking_helpers", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def append_infer_time(path: Path, start_ts: float, model: str, output: str, note: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not path.exists()) or path.stat().st_size == 0
    end_ts = time.time()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(["node_id", "node_name", "model", "start_time", "end_time", "elapsed_s", "status", "output", "note"])
        writer.writerow([
            "M4", "person_detection_multivideo_batch", model,
            time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(start_ts)),
            time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(end_ts)),
            f"{end_ts - start_ts:.3f}", "ok", output, note,
        ])


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Cross-video batched YOLO + per-video ByteTrack.")
    ap.add_argument("--manifest", required=True, help="TSV: video_id,input_video,person_dir")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tracker", required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--confidence", type=float, default=0.15)
    ap.add_argument("--image-size", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--infer-time-csv", default=None)
    return ap.parse_args()


def read_manifest(path: Path):
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            rows.append({"video_id": row["video_id"], "input_video": Path(row["input_video"]), "person_dir": Path(row["person_dir"])})
    return rows


def main(args=None, model=None) -> None:
    args = args or parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    root = Path(__file__).resolve().parents[2]
    helpers = load_tracking_helpers(root, getattr(args, "pipe", None))
    jobs = read_manifest(Path(args.manifest))
    for job in jobs:
        if not job["input_video"].is_file():
            raise FileNotFoundError(job["input_video"])
        job["person_dir"].mkdir(parents=True, exist_ok=True)
        for name in ["person_track_detections.tsv", "tracklets.tsv", "tracklet_features.npz", "tracking_summary.md", "tracking_metadata.json"]:
            out = job["person_dir"] / name
            if out.exists():
                raise FileExistsError(out)

    if model is None:
        model = YOLO(str(args.weights))
    tracker_cfg = IterableSimpleNamespace(**YAML.load(check_yaml(str(args.tracker))))
    started = time.time()

    states = []
    try:
        for job in jobs:
            cap = cv2.VideoCapture(str(job["input_video"]))
            if not cap.isOpened():
                raise RuntimeError(f"Unable to open {job['input_video']}")
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not np.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
                cap.release()
                raise ValueError(f"Invalid video metadata: {job['input_video']}")
            det_path = job["person_dir"] / "person_track_detections.tsv"
            handle = det_path.open("w", newline="", encoding="utf-8")
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["frame_index", "time_s", "track_id", "x1", "y1", "x2", "y2", "confidence", "center_x_norm", "center_y_norm", "width_norm", "height_norm"])
            states.append({
                **job, "cap": cap, "fps": fps, "width": width, "height": height, "frame_count": frame_count,
                "id_counter": 0, "frame_index": 0, "done": False, "writer_handle": handle, "writer": writer,
                "tracker": BYTETracker(args=tracker_cfg, frame_rate=int(round(fps))),
                "track_records": defaultdict(lambda: {"frames": [], "scores": [], "centers_x": [], "centers_y": [], "widths": [], "heights": [], "appearance_sum": np.zeros(64, dtype=float), "appearance_count": 0}),
            })

        def collect_batch():
            items = []
            while len(items) < args.batch_size and any(not s["done"] for s in states):
                progressed = False
                for s in states:
                    if s["done"] or len(items) >= args.batch_size:
                        continue
                    ok, frame = s["cap"].read()
                    if not ok:
                        s["done"] = True
                        continue
                    items.append((s, s["frame_index"], frame))
                    s["frame_index"] += 1
                    progressed = True
                if not progressed:
                    break
            return items

        while True:
            items = collect_batch()
            if not items:
                break
            frames = [it[2] for it in items]
            results = model.predict(source=frames, classes=[0], conf=args.confidence, imgsz=args.image_size, device=args.device, verbose=False, rect=False)
            if len(results) != len(items):
                raise RuntimeError("YOLO returned an incomplete batch")
            for (s, frame_index, frame), result in zip(items, results):
                det = result.boxes.cpu().numpy()
                old_counter = BaseTrack._count
                BaseTrack._count = s["id_counter"]
                try:
                    tracks = s["tracker"].update(det, frame)
                    s["id_counter"] = BaseTrack._count
                finally:
                    BaseTrack._count = old_counter
                if len(tracks) > 0:
                    keep = tracks[:, -1].astype(int)
                    result = result[keep]
                    result.update(boxes=torch.as_tensor(tracks[:, :-1]))
                boxes = result.boxes
                if boxes is None or boxes.id is None:
                    continue
                coords = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                ids = boxes.id.int().cpu().numpy()
                for xyxy, conf, track_id in zip(coords, confs, ids):
                    x1, y1, x2, y2 = xyxy.tolist()
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    bw, bh = x2 - x1, y2 - y1
                    track_id = int(track_id)
                    s["writer"].writerow([frame_index, f"{frame_index / s['fps']:.3f}", track_id, f"{x1:.3f}", f"{y1:.3f}", f"{x2:.3f}", f"{y2:.3f}", f"{float(conf):.6f}", f"{cx / s['width']:.6f}", f"{cy / s['height']:.6f}", f"{bw / s['width']:.6f}", f"{bh / s['height']:.6f}"])
                    rec = s["track_records"][track_id]
                    rec["frames"].append(frame_index); rec["scores"].append(float(conf)); rec["centers_x"].append(cx); rec["centers_y"].append(cy); rec["widths"].append(bw); rec["heights"].append(bh)
                    if len(rec["frames"]) % 10 == 1:
                        app = helpers.crop_appearance_feature(frame, xyxy)
                        if app is not None:
                            rec["appearance_sum"] += app; rec["appearance_count"] += 1

        elapsed = time.time() - started
        for s in states:
            s["cap"].release(); s["writer_handle"].close()
            helpers.write_tracklet_outputs(s["track_records"], s["width"], s["height"], s["fps"], s["person_dir"] / "tracklets.tsv", s["person_dir"] / "tracklet_features.npz")
            helpers.write_summary(s["person_dir"] / "tracking_summary.md", s["track_records"], s["frame_index"], s["fps"], elapsed, args.confidence, args.image_size)
            metadata = {"input_video": str(s["input_video"]), "weights": str(args.weights), "tracker": str(args.tracker), "confidence": args.confidence, "image_size": args.image_size, "device": str(args.device), "frames_processed": s["frame_index"], "frame_rate": s["fps"], "track_ids": len(s["track_records"]), "wall_clock_seconds": elapsed, "multivideo_batch_size": args.batch_size}
            (s["person_dir"] / "tracking_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            print(f"{s['video_id']}: processed {s['frame_index']} frames with {len(s['track_records'])} short track IDs")
        if args.infer_time_csv:
            append_infer_time(Path(args.infer_time_csv), started, str(args.weights), str(Path(args.manifest)), note=f"videos={len(jobs)}; batch_size={args.batch_size}")
    finally:
        for state in states:
            state["cap"].release()
            state["writer_handle"].close()


if __name__ == "__main__":
    main()
