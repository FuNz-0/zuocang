#!/usr/bin/env python3
import argparse
import csv
import json
import os
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def append_infer_time(node_id, node_name, model_name, start_ts, output_path='', status='ok', note=''):
    path = os.environ.get('INFER_TIME_CSV')
    if not path:
        return
    end_ts = time.time()
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    write_header = (not os.path.exists(path)) or os.path.getsize(path) == 0
    with open(path, 'a', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(['node_id', 'node_name', 'model', 'start_time', 'end_time', 'elapsed_s', 'status', 'output', 'note'])
        writer.writerow([
            node_id, node_name, model_name,
            time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(start_ts)),
            time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(end_ts)),
            f'{end_ts - start_ts:.3f}', status, output_path, note,
        ])


def parse_args():
    parser = argparse.ArgumentParser(description="Create YOLO11n ByteTrack person tracklets.")
    parser.add_argument("--input-video", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--tracker", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("YOLO_BATCH", "1")), help="YOLO input batch size; ByteTrack state remains sequential")
    return parser.parse_args()


def crop_appearance_feature(frame, coordinates):
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = coordinates
    left = max(0, min(frame_width - 1, int(np.floor(x1))))
    top = max(0, min(frame_height - 1, int(np.floor(y1))))
    right = max(left + 1, min(frame_width, int(np.ceil(x2))))
    bottom = max(top + 1, min(frame_height, int(np.ceil(y2))))
    crop = frame[top:bottom, left:right]
    if crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256]).flatten()
    histogram_sum = histogram.sum()
    if histogram_sum <= 0:
        return None
    return histogram / histogram_sum


def mux_audio(video_only_path, input_video_path, output_path):
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise RuntimeError("ffmpeg is required to mux input audio into the tracked video.")
    command = [
        ffmpeg_path,
        "-y",
        "-i",
        str(video_only_path),
        "-i",
        str(input_video_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)


def write_tracklet_outputs(track_records, frame_width, frame_height, fps, tracklets_path, features_path):
    feature_rows = []
    track_ids = []
    with tracklets_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow([
            "track_id", "frames", "start_frame", "end_frame", "start_s", "end_s", "duration_s",
            "mean_confidence", "median_center_x_norm", "median_center_y_norm", "median_width_norm",
            "median_height_norm", "appearance_samples",
        ])
        for track_id in sorted(track_records):
            record = track_records[track_id]
            frame_indices = np.asarray(record["frames"], dtype=int)
            scores = np.asarray(record["scores"], dtype=float)
            centers_x = np.asarray(record["centers_x"], dtype=float)
            centers_y = np.asarray(record["centers_y"], dtype=float)
            widths = np.asarray(record["widths"], dtype=float)
            heights = np.asarray(record["heights"], dtype=float)
            appearance_count = record["appearance_count"]
            if appearance_count:
                appearance = record["appearance_sum"] / appearance_count
            else:
                appearance = np.zeros(64, dtype=float)
            row = [
                track_id,
                len(frame_indices),
                int(frame_indices.min()),
                int(frame_indices.max()),
                f"{frame_indices.min() / fps:.3f}",
                f"{(frame_indices.max() + 1) / fps:.3f}",
                f"{len(frame_indices) / fps:.3f}",
                f"{scores.mean():.6f}",
                f"{np.median(centers_x) / frame_width:.6f}",
                f"{np.median(centers_y) / frame_height:.6f}",
                f"{np.median(widths) / frame_width:.6f}",
                f"{np.median(heights) / frame_height:.6f}",
                appearance_count,
            ]
            writer.writerow(row)
            feature_rows.append(np.concatenate([
                np.array([
                    np.median(centers_x) / frame_width,
                    np.median(centers_y) / frame_height,
                    np.median(widths) / frame_width,
                    np.median(heights) / frame_height,
                    scores.mean(),
                    len(frame_indices) / fps,
                ], dtype=float),
                appearance,
            ]))
            track_ids.append(track_id)
    np.savez_compressed(features_path, track_ids=np.asarray(track_ids, dtype=int), features=np.asarray(feature_rows, dtype=float))


def write_summary(output_path, track_records, frame_count, fps, elapsed_seconds, confidence, image_size):
    durations = [len(record["frames"]) / fps for record in track_records.values()]
    long_track_count = sum(duration >= 10 for duration in durations)
    lines = [
        "# YOLO11n ByteTrack Person Tracklets",
        "",
        f"- Frames processed: {frame_count}",
        f"- Frame rate: {fps:.3f}",
        f"- Detection confidence: {confidence:.2f}",
        f"- Inference image size: {image_size}",
        "- Tracker: ByteTrack with `track_buffer=90` frames",
        f"- Short track IDs: {len(track_records)}",
        f"- Track IDs lasting at least 10 s: {long_track_count}",
        f"- Wall-clock time: {elapsed_seconds:.2f} s",
        f"- Throughput: {frame_count / elapsed_seconds:.2f} frames/s" if elapsed_seconds else "- Throughput: n/a",
        "",
        "Track IDs are not yet occupant identities. The next stage clusters these short tracklets into a video-specific number of persistent occupants.",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    for path in (args.input_video, args.weights, args.tracker):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    video_only_path = args.output_dir / "tracked_persons_video_only.mp4"
    video_path = args.output_dir / "tracked_persons.mp4"
    detections_path = args.output_dir / "person_track_detections.tsv"
    tracklets_path = args.output_dir / "tracklets.tsv"
    features_path = args.output_dir / "tracklet_features.npz"
    summary_path = args.output_dir / "tracking_summary.md"
    metadata_path = args.output_dir / "tracking_metadata.json"
    outputs = [video_only_path, video_path, detections_path, tracklets_path, features_path, summary_path, metadata_path]
    existing_outputs = [path for path in outputs if path.exists()]
    if existing_outputs:
        raise FileExistsError(f"Refusing to overwrite outputs: {existing_outputs}")

    capture = cv2.VideoCapture(str(args.input_video))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {args.input_video}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(video_only_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_width, frame_height))
    if not writer.isOpened():
        raise RuntimeError(f"Unable to create output video: {video_only_path}")

    yolo_started_at = time.time()
    model = YOLO(str(args.weights))
    track_records = defaultdict(lambda: {
        "frames": [], "scores": [], "centers_x": [], "centers_y": [], "widths": [], "heights": [],
        "appearance_sum": np.zeros(64, dtype=float), "appearance_count": 0,
    })
    started_at = time.perf_counter()
    frame_index = 0

    tracker_ready = False

    def handle_result(result, frame, frame_index, writer_tsv):
        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            coordinates_values = boxes.xyxy.cpu().numpy()
            confidence_values = boxes.conf.cpu().numpy()
            track_id_values = boxes.id.int().cpu().numpy()
            for coordinates, confidence_value, track_id in zip(coordinates_values, confidence_values, track_id_values):
                x1, y1, x2, y2 = coordinates.tolist()
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                width = x2 - x1
                height = y2 - y1
                track_id = int(track_id)
                writer_tsv.writerow([
                    frame_index, f"{frame_index / fps:.3f}", track_id,
                    f"{x1:.3f}", f"{y1:.3f}", f"{x2:.3f}", f"{y2:.3f}", f"{confidence_value:.6f}",
                    f"{center_x / frame_width:.6f}", f"{center_y / frame_height:.6f}",
                    f"{width / frame_width:.6f}", f"{height / frame_height:.6f}",
                ])
                record = track_records[track_id]
                record["frames"].append(frame_index)
                record["scores"].append(float(confidence_value))
                record["centers_x"].append(center_x)
                record["centers_y"].append(center_y)
                record["widths"].append(width)
                record["heights"].append(height)
                if len(record["frames"]) % 10 == 1:
                    appearance = crop_appearance_feature(frame, coordinates)
                    if appearance is not None:
                        record["appearance_sum"] += appearance
                        record["appearance_count"] += 1
        annotated_frame = result.plot()
        cv2.putText(annotated_frame, f"frame={frame_index} time={frame_index / fps:.2f}s", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(annotated_frame)

    with detections_path.open("w", newline="", encoding="utf-8") as handle:
        writer_tsv = csv.writer(handle, delimiter="\t")
        writer_tsv.writerow(["frame_index", "time_s", "track_id", "x1", "y1", "x2", "y2", "confidence", "center_x_norm", "center_y_norm", "width_norm", "height_norm"])
        batch_size = max(1, int(args.batch_size))
        if batch_size == 1:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                result = model.track(
                    source=frame,
                    persist=True,
                    tracker=str(args.tracker),
                    classes=[0],
                    conf=args.confidence,
                    imgsz=args.image_size,
                    device=args.device,
                    verbose=False,
                )[0]
                handle_result(result, frame, frame_index, writer_tsv)
                frame_index += 1
        else:
            # True batched YOLO input. Tracking callbacks are intentionally not used
            # for the batch; detections are fed sequentially to one ByteTrack instance
            # so video temporal state is preserved.
            from ultralytics.trackers import BYTETracker
            from ultralytics.utils import IterableSimpleNamespace, YAML
            from ultralytics.utils.checks import check_yaml

            tracker_cfg = IterableSimpleNamespace(**YAML.load(check_yaml(str(args.tracker))))
            tracker = BYTETracker(args=tracker_cfg, frame_rate=int(round(fps)))
            while True:
                frames = []
                indices = []
                for _ in range(batch_size):
                    success, frame = capture.read()
                    if not success:
                        break
                    frames.append(frame)
                    indices.append(frame_index)
                    frame_index += 1
                if not frames:
                    break
                results = model.predict(
                    source=frames,
                    classes=[0],
                    conf=args.confidence,
                    imgsz=args.image_size,
                    device=args.device,
                    verbose=False,
                )
                for result, frame, idx in zip(results, frames, indices):
                    det = result.boxes.cpu().numpy()
                    tracks = tracker.update(det, frame)
                    if len(tracks) > 0:
                        keep = tracks[:, -1].astype(int)
                        result = result[keep]
                        result.update(boxes=torch.as_tensor(tracks[:, :-1]))
                    handle_result(result, frame, idx, writer_tsv)

    elapsed_seconds = time.perf_counter() - started_at
    capture.release()
    writer.release()
    mux_audio(video_only_path, args.input_video, video_path)
    write_tracklet_outputs(track_records, frame_width, frame_height, fps, tracklets_path, features_path)
    write_summary(summary_path, track_records, frame_index, fps, elapsed_seconds, args.confidence, args.image_size)
    metadata = {
        "input_video": str(args.input_video), "weights": str(args.weights), "tracker": str(args.tracker),
        "confidence": args.confidence, "image_size": args.image_size, "device": str(args.device),
        "frames_processed": frame_index, "frame_rate": fps, "track_ids": len(track_records), "wall_clock_seconds": elapsed_seconds,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    append_infer_time('M4', 'person_detection', str(args.weights), yolo_started_at, str(detections_path), note='YOLO11n model inference plus ByteTrack association loop')
    print(f"Processed {frame_index} frames with {len(track_records)} short track IDs.")


if __name__ == "__main__":
    main()
