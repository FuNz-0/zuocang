#!/usr/bin/env python3
"""Cross-video batched S3FD face detection for LR-ASD pyframes."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import pickle
import time
import tempfile
from pathlib import Path

import cv2


def load_columbia(root: Path, pipe: Path | None = None):
    lr_root = (pipe or root / "0731-asd-pipeline") / "works/LR-ASD"
    path = lr_root / "Columbia_test.py"
    cwd = os.getcwd()
    os.chdir(lr_root)
    sys_path_added = False
    import sys
    if str(lr_root) not in sys.path:
        sys.path.insert(0, str(lr_root))
        sys_path_added = True
    try:
        spec = importlib.util.spec_from_file_location("columbia_batch", path)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        old_argv = __import__('sys').argv
        # Columbia_test.py executes argument parsing and tries to resolve
        # <videoFolder>/<videoName>.* at import time.  Provide a harmless
        # temporary dummy file so we can import helper functions without running
        # main().
        with tempfile.TemporaryDirectory() as tmpdir:
            dummy = Path(tmpdir) / "dummy.mp4"
            dummy.touch()
            __import__('sys').argv = [str(path), '--videoFolder', tmpdir, '--videoName', 'dummy']
            try:
                spec.loader.exec_module(mod)
            finally:
                __import__('sys').argv = old_argv
    finally:
        os.chdir(cwd)
    return mod


def append_infer_time(path: Path, start_ts: float, model: str, output: str, note: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not path.exists()) or path.stat().st_size == 0
    end_ts = time.time()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(["node_id", "node_name", "model", "start_time", "end_time", "elapsed_s", "status", "output", "note"])
        writer.writerow(["M1", "face_detection_multivideo_batch", model, time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(start_ts)), time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(end_ts)), f"{end_ts - start_ts:.3f}", "ok", output, note])


def parse_args():
    ap = argparse.ArgumentParser(description="Cross-video batched face detection.")
    ap.add_argument("--manifest", required=True, help="TSV: video_id,pyframes_dir,faces_pckl")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--face-detector", default="s3fd")
    ap.add_argument("--face-det-conf", type=float, default=0.9)
    ap.add_argument("--facedet-scale", type=float, default=0.25)
    ap.add_argument("--infer-time-csv", default=None)
    return ap.parse_args()


def main(args=None, detector=None) -> None:
    args = args or parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if detector is None:
        root = Path(__file__).resolve().parents[2]
        pipe = getattr(args, "pipe", root / "0731-asd-pipeline")
        col = load_columbia(root, Path(pipe))
        det_args = type("Args", (), {"faceDetector": args.face_detector, "faceDetModelRoot": "", "faceDetModelName": ""})()
        cwd = os.getcwd()
        os.chdir(Path(pipe) / "works/LR-ASD")
        try:
            detector = col.build_face_detector(det_args)
        finally:
            os.chdir(cwd)
    det = detector
    use_batch = hasattr(det, "detect_faces_batch")
    jobs = []
    with Path(args.manifest).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            pyframes = Path(row["pyframes_dir"])
            faces = Path(row["faces_pckl"])
            faces.parent.mkdir(parents=True, exist_ok=True)
            if faces.exists():
                raise FileExistsError(faces)
            flist = sorted(pyframes.glob("*.jpg"))
            jobs.append({"video_id": row["video_id"], "flist": flist, "faces": faces, "dets": [[] for _ in flist], "idx": 0})
    started = time.time()
    while any(job["idx"] < len(job["flist"]) for job in jobs):
        items = []
        for job in jobs:
            while job["idx"] < len(job["flist"]) and len(items) < args.batch_size:
                fidx = job["idx"]
                image = cv2.imread(str(job["flist"][fidx]))
                if image is None:
                    raise ValueError(f"Cannot decode frame: {job['flist'][fidx]}")
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                items.append((job, fidx, image))
                job["idx"] += 1
            if len(items) >= args.batch_size:
                break
        if not items:
            break
        images = [it[2] for it in items]
        if use_batch:
            batch_boxes = det.detect_faces_batch(images, conf_th=args.face_det_conf, scales=[args.facedet_scale])
        else:
            batch_boxes = [det.detect_faces(img, conf_th=args.face_det_conf, scales=[args.facedet_scale]) for img in images]
        if len(batch_boxes) != len(items):
            raise RuntimeError("Face detector returned an incomplete batch")
        for (job, fidx, _), boxes in zip(items, batch_boxes):
            for bbox in boxes:
                job["dets"][fidx].append({"frame": fidx, "bbox": (bbox[:-1]).tolist(), "conf": bbox[-1]})
    for job in jobs:
        with job["faces"].open("wb") as handle:
            pickle.dump(job["dets"], handle)
        print(f"{job['video_id']}: wrote faces for {len(job['dets'])} frames -> {job['faces']}")
    if args.infer_time_csv:
        append_infer_time(Path(args.infer_time_csv), started, args.face_detector, str(Path(args.manifest)), note=f"videos={len(jobs)}; batch_size={args.batch_size}")


if __name__ == "__main__":
    main()
