#!/usr/bin/env python3
import argparse
import csv
import os
import pickle
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import cv2
import numpy as np


OCCUPANT_COLORS = {
    "occupant_1": (0, 145, 255),
    "occupant_2": (0, 210, 0),
    "occupant_3": (255, 125, 0),
}
ACTIVE_FACE_COLOR = (0, 220, 0)
INACTIVE_FACE_COLOR = (0, 55, 255)


def parse_args():
    parser = argparse.ArgumentParser(description="Render continuous person boxes and LR-ASD face boxes together.")
    parser.add_argument("--input-video", type=Path, required=True)
    parser.add_argument("--asd-result", type=Path, required=True)
    parser.add_argument("--continuous-result", type=Path, required=True)
    parser.add_argument("--attachment-result", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--face-fps", type=float, default=25.0)
    return parser.parse_args()


def load_pickle(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def read_person_tracks(path):
    by_frame = defaultdict(dict)
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            by_frame[int(row["frame_index"])][row["occupant_id"]] = {
                "bbox": np.array([float(row[key]) for key in ("x1", "y1", "x2", "y2")], dtype=float),
                "status": row["status"],
            }
    return by_frame


def read_track_attachments(path):
    attachments = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["assignment_status"] == "attached":
                attachments[int(row["face_track_id"])] = row["attached_occupant_id"]
    return attachments


def face_track_lookup(face_tracks, scores):
    lookups = []
    for item, track_scores in zip(face_tracks, scores):
        frames = np.asarray(item["track"]["frame"], dtype=int)
        boxes = np.asarray(item["track"]["bbox"], dtype=float)
        track_scores = np.asarray(track_scores, dtype=float)
        frame_lookup = {}
        for index, (frame_index, box) in enumerate(zip(frames, boxes)):
            score = None if index >= len(track_scores) else float(track_scores[index])
            frame_lookup[int(frame_index)] = (box, score)
        lookups.append(frame_lookup)
    return lookups


def draw_person_box(frame, item, occupant_id):
    color = OCCUPANT_COLORS[occupant_id]
    x1, y1, x2, y2 = (int(round(value)) for value in item["bbox"])
    if item["status"] == "detected":
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    else:
        step, length = (10, 6) if item["status"] == "interpolated" else (7, 2)
        for start, end, fixed, horizontal in ((x1, x2, y1, True), (x1, x2, y2, True), (y1, y2, x1, False), (y1, y2, x2, False)):
            for position in range(start, end, step):
                finish = min(position + length, end)
                first = (position, fixed) if horizontal else (fixed, position)
                second = (finish, fixed) if horizontal else (fixed, finish)
                cv2.line(frame, first, second, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"{occupant_id} {item['status']}", (x1, max(20, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA)


def draw_face_box(frame, box, score, face_track_id, occupant_id):
    x1, y1, x2, y2 = (int(round(value)) for value in box)
    color = ACTIVE_FACE_COLOR if score is not None and score >= 0 else INACTIVE_FACE_COLOR
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    score_text = "n/a" if score is None else f"{score:+.1f}"
    label = f"F{face_track_id}->{occupant_id} ASD={score_text}"
    label_y = min(frame.shape[0] - 7, y2 + 16)
    cv2.rectangle(frame, (x1, label_y - 14), (min(frame.shape[1] - 1, x1 + 175), label_y + 3), (0, 0, 0), -1)
    cv2.putText(frame, label, (x1 + 2, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)


def mux_audio(video_only_path, input_video_path, output_path):
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise RuntimeError("ffmpeg is required to preserve audio.")
    command = [
        ffmpeg_path, "-y", "-i", str(video_only_path), "-i", str(input_video_path),
        "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-shortest",
        "-movflags", "+faststart", str(output_path),
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)


def write_contact_sheet(samples, output_path):
    columns = 4
    rows = int(np.ceil(len(samples) / columns))
    height, width = samples[0].shape[:2]
    sheet = np.zeros((rows * height, columns * width, 3), dtype=np.uint8)
    for index, sample in enumerate(samples):
        row, column = divmod(index, columns)
        sheet[row * height:(row + 1) * height, column * width:(column + 1) * width] = sample
    cv2.imwrite(str(output_path), sheet)


def write_guide(path):
    path.write_text(
        "# Person and LR-ASD Overlay\n\n"
        "- Orange, green, and blue person boxes identify `occupant_1`, `occupant_2`, and `occupant_3`.\n"
        "- Solid person box: selected YOLO observation (`detected`). Dashed: bounded interpolation. Dotted: prediction or motion-gated continuation.\n"
        "- Green face box: LR-ASD logit is at least zero. Red face box: LR-ASD logit is below zero.\n"
        "- Each face label has the form `F<face-track-id>-><occupant-id> ASD=<raw-logit>`.\n"
        "- Face-track IDs and occupant labels are video-local tracking labels, not real-world identities.\n",
        encoding="utf-8",
    )


def main():
    args = parse_args()
    required = [
        args.input_video, args.asd_result / "pywork" / "tracks.pckl", args.asd_result / "pywork" / "scores.pckl",
        args.continuous_result / "continuous_tracks.tsv", args.attachment_result / "face_track_to_person_trajectory.tsv",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    video_only_path = args.output_dir / "person_asd_overlay_video_only.mp4"
    video_path = args.output_dir / "person_asd_overlay.mp4"
    contact_sheet_path = args.output_dir / "person_asd_overlay_contact_sheet.jpg"
    guide_path = args.output_dir / "person_asd_overlay_guide.md"
    outputs = [video_only_path, video_path, contact_sheet_path, guide_path]
    existing = [path for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite outputs: {existing}")
    person_by_frame = read_person_tracks(args.continuous_result / "continuous_tracks.tsv")
    attachments = read_track_attachments(args.attachment_result / "face_track_to_person_trajectory.tsv")
    face_lookups = face_track_lookup(
        load_pickle(args.asd_result / "pywork" / "tracks.pckl"),
        load_pickle(args.asd_result / "pywork" / "scores.pckl"),
    )
    capture = cv2.VideoCapture(str(args.input_video))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open {args.input_video}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(video_only_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Unable to create {video_only_path}")
    sample_indices = set(np.linspace(0, frame_count - 1, 12, dtype=int).tolist())
    samples = []
    frame_index = 0
    while True:
        success, frame = capture.read()
        if not success:
            break
        for occupant_id, item in person_by_frame[frame_index].items():
            draw_person_box(frame, item, occupant_id)
        nearest_face_frame = int(round(frame_index * args.face_fps / fps))
        for face_track_id, lookup in enumerate(face_lookups):
            if face_track_id not in attachments or nearest_face_frame not in lookup:
                continue
            face_box, score = lookup[nearest_face_frame]
            draw_face_box(frame, face_box, score, face_track_id, attachments[face_track_id])
        cv2.rectangle(frame, (8, 8), (918, 37), (0, 0, 0), -1)
        cv2.putText(frame, "person: orange/green/blue | solid=detected dashed=interpolated dotted=predicted | face: green ASD>=0, red ASD<0", (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(frame)
        if frame_index in sample_indices:
            samples.append(cv2.resize(frame, (480, 272), interpolation=cv2.INTER_AREA))
        frame_index += 1
    capture.release()
    writer.release()
    mux_audio(video_only_path, args.input_video, video_path)
    write_contact_sheet(samples, contact_sheet_path)
    write_guide(guide_path)
    print(f"Rendered {frame_index} frames with {len(attachments)} attached face tracks.")


if __name__ == "__main__":
    main()
