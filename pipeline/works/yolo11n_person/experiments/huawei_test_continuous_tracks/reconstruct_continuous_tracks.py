#!/usr/bin/env python3
import argparse
import csv
import json
import os
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import cv2
import numpy as np


GEOMETRY_SCALES = np.array([0.20, 0.15, 0.20, 0.25], dtype=float)
SHORT_GAP_FRAMES = 30
MEDIAN_WINDOW = 5
MAX_CENTER_STEP_PX = np.array([25.0, 20.0], dtype=float)
MAX_SIZE_STEP_PX = np.array([45.0, 35.0], dtype=float)
OCCUPANT_COLORS = {
    "occupant_1": (0, 145, 255),
    "occupant_2": (0, 210, 0),
    "occupant_3": (255, 125, 0),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Create one continuous, state-labelled person trajectory per occupant.")
    parser.add_argument("--input-video", type=Path, required=True)
    parser.add_argument("--aggregation-result", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_occupants(path):
    occupants = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            occupants[row["occupant_id"]] = np.array([
                float(row["center_x_norm"]), float(row["center_y_norm"]),
                float(row["width_norm"]), float(row["height_norm"]),
            ], dtype=float)
    return occupants


def read_assignments(path):
    assignments = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            assignments[int(row["track_id"])] = row
    return assignments


def read_candidates(path, assignments):
    candidates = defaultdict(lambda: defaultdict(list))
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            assignment = assignments.get(int(row["track_id"]))
            if assignment is None or assignment["status"] not in {"anchor", "assigned"}:
                continue
            occupant_id = assignment["occupant_id"]
            if not occupant_id:
                continue
            candidates[occupant_id][int(row["frame_index"])].append({
                "track_id": int(row["track_id"]),
                "track_status": assignment["status"],
                "bbox": np.array([float(row[key]) for key in ("x1", "y1", "x2", "y2")], dtype=float),
                "confidence": float(row["confidence"]),
            })
    return candidates


def geometry_from_box(box, frame_width, frame_height):
    x1, y1, x2, y2 = box
    return np.array([
        (x1 + x2) / (2 * frame_width), (y1 + y2) / (2 * frame_height),
        (x2 - x1) / frame_width, (y2 - y1) / frame_height,
    ], dtype=float)


def choose_candidate(candidates, prototype, previous_box, frame_width, frame_height):
    anchors = [item for item in candidates if item["track_status"] == "anchor"]
    pool = anchors or candidates
    previous_geometry = None
    if previous_box is not None:
        previous_geometry = geometry_from_box(previous_box, frame_width, frame_height)
    scored = []
    for item in pool:
        geometry = geometry_from_box(item["bbox"], frame_width, frame_height)
        prototype_distance = float(np.linalg.norm((geometry - prototype) / GEOMETRY_SCALES))
        continuity_distance = 0.0 if previous_geometry is None else float(
            np.linalg.norm((geometry - previous_geometry) / GEOMETRY_SCALES)
        )
        score = 0.70 * prototype_distance + 0.20 * continuity_distance + 0.10 * (1.0 - item["confidence"])
        scored.append((score, item))
    return min(scored, key=lambda item: item[0])[1]


def select_observations(occupants, candidates, frame_count, frame_width, frame_height):
    observations = {}
    for occupant_id, prototype in occupants.items():
        chosen = {}
        previous_box = None
        for frame_index in range(frame_count):
            frame_candidates = candidates[occupant_id].get(frame_index, [])
            if not frame_candidates:
                continue
            item = choose_candidate(frame_candidates, prototype, previous_box, frame_width, frame_height)
            chosen[frame_index] = item
            previous_box = item["bbox"]
        observations[occupant_id] = chosen
    return observations


def clamp_box(box, frame_width, frame_height):
    x1, y1, x2, y2 = box
    x1 = float(np.clip(x1, 0, frame_width - 2))
    y1 = float(np.clip(y1, 0, frame_height - 2))
    x2 = float(np.clip(x2, x1 + 1, frame_width - 1))
    y2 = float(np.clip(y2, y1 + 1, frame_height - 1))
    return np.array([x1, y1, x2, y2], dtype=float)


def robust_velocity(boxes, statuses, start_frame, direction, frame_width, frame_height):
    if direction > 0:
        indices = [index for index in range(max(0, start_frame - 15), start_frame) if statuses[index] == "detected"]
    else:
        indices = [index for index in range(start_frame + 1, min(len(boxes), start_frame + 16)) if statuses[index] == "detected"]
    deltas = []
    for first, second in zip(indices, indices[1:]):
        if second - first <= 3:
            deltas.append((boxes[second] - boxes[first]) / (second - first))
    if len(deltas) < 3:
        return np.zeros(4, dtype=float)
    velocity = np.median(np.asarray(deltas), axis=0)
    limit = np.array([frame_width * 0.015, frame_height * 0.015, frame_width * 0.015, frame_height * 0.015])
    return np.clip(velocity, -limit, limit)


def fill_trajectory(chosen, frame_count, frame_width, frame_height):
    boxes = np.full((frame_count, 4), np.nan, dtype=float)
    statuses = np.full(frame_count, "missing", dtype=object)
    source_ids = np.full(frame_count, "", dtype=object)
    confidences = np.full(frame_count, np.nan, dtype=float)
    for frame_index, item in chosen.items():
        boxes[frame_index] = clamp_box(item["bbox"], frame_width, frame_height)
        statuses[frame_index] = "detected"
        source_ids[frame_index] = str(item["track_id"])
        confidences[frame_index] = item["confidence"]

    observed = np.flatnonzero(statuses == "detected")
    if len(observed) == 0:
        raise RuntimeError("No reliable observations were available for an occupant.")
    boundaries = [-1, *observed.tolist(), frame_count]
    for left, right in zip(boundaries, boundaries[1:]):
        gap_start, gap_end = left + 1, right - 1
        gap_length = gap_end - gap_start + 1
        if gap_length <= 0:
            continue
        bounded = left >= 0 and right < frame_count
        if bounded and gap_length <= SHORT_GAP_FRAMES:
            for frame_index in range(gap_start, gap_end + 1):
                ratio = (frame_index - left) / (right - left)
                boxes[frame_index] = clamp_box((1 - ratio) * boxes[left] + ratio * boxes[right], frame_width, frame_height)
                statuses[frame_index] = "interpolated"
            continue
        if left >= 0:
            base_index = left
            velocity = robust_velocity(boxes, statuses, left, 1, frame_width, frame_height)
            for frame_index in range(gap_start, gap_end + 1):
                boxes[frame_index] = clamp_box(boxes[base_index] + velocity * (frame_index - base_index), frame_width, frame_height)
                statuses[frame_index] = "predicted"
        else:
            base_index = right
            velocity = robust_velocity(boxes, statuses, right, -1, frame_width, frame_height)
            for frame_index in range(gap_end, gap_start - 1, -1):
                boxes[frame_index] = clamp_box(boxes[base_index] - velocity * (base_index - frame_index), frame_width, frame_height)
                statuses[frame_index] = "predicted"
    return boxes, statuses, source_ids, confidences


def temporal_median(boxes):
    radius = MEDIAN_WINDOW // 2
    smoothed = np.empty_like(boxes)
    for frame_index in range(len(boxes)):
        lower = max(0, frame_index - radius)
        upper = min(len(boxes), frame_index + radius + 1)
        smoothed[frame_index] = np.median(boxes[lower:upper], axis=0)
    return smoothed


def enforce_motion_limit(boxes, statuses, source_ids, confidences, frame_width, frame_height):
    constrained = boxes.copy()
    statuses = statuses.copy()
    source_ids = source_ids.copy()
    confidences = confidences.copy()
    for frame_index in range(1, len(constrained)):
        previous = geometry_from_box(constrained[frame_index - 1], 1, 1)
        current = geometry_from_box(constrained[frame_index], 1, 1)
        previous_pixels = previous
        current_pixels = current
        delta = current_pixels - previous_pixels
        limits = np.concatenate([MAX_CENTER_STEP_PX, MAX_SIZE_STEP_PX])
        if np.all(np.abs(delta) <= limits):
            continue
        constrained_pixels = previous_pixels + np.clip(delta, -limits, limits)
        center_x, center_y, width, height = constrained_pixels
        constrained[frame_index] = clamp_box(np.array([
            center_x - width / 2, center_y - height / 2,
            center_x + width / 2, center_y + height / 2,
        ]), frame_width, frame_height)
        if statuses[frame_index] != "interpolated":
            statuses[frame_index] = "predicted"
        source_ids[frame_index] = ""
        confidences[frame_index] = np.nan
    return constrained, statuses, source_ids, confidences


def draw_dashed_rectangle(frame, box, color, style):
    x1, y1, x2, y2 = (int(round(value)) for value in box)
    if style == "solid":
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        return
    step, segment, thickness = (10, 6, 2) if style == "dashed" else (7, 2, 2)
    for start, end, fixed, horizontal in ((x1, x2, y1, True), (x1, x2, y2, True), (y1, y2, x1, False), (y1, y2, x2, False)):
        for position in range(start, end, step):
            segment_end = min(position + segment, end)
            first = (position, fixed) if horizontal else (fixed, position)
            second = (segment_end, fixed) if horizontal else (fixed, segment_end)
            cv2.line(frame, first, second, color, thickness, cv2.LINE_AA)


def draw_label(frame, text, box, color):
    x1, y1 = (int(round(value)) for value in box[:2])
    (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    text_y = max(height + 8, y1 - 6)
    cv2.rectangle(frame, (x1, text_y - height - 5), (x1 + width + 6, text_y + 3), (0, 0, 0), -1)
    cv2.putText(frame, text, (x1 + 3, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)


def mux_audio(video_only_path, input_video_path, output_path):
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise RuntimeError("ffmpeg is required to mux input audio.")
    command = [
        ffmpeg_path, "-y", "-i", str(video_only_path), "-i", str(input_video_path),
        "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-shortest",
        "-movflags", "+faststart", str(output_path),
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)


def write_tracks(path, trajectories, fps):
    fields = [
        "occupant_id", "frame_index", "time_s", "x1", "y1", "x2", "y2", "status",
        "source_track_id", "source_confidence", "raw_x1", "raw_y1", "raw_x2", "raw_y2",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for occupant_id in sorted(trajectories):
            item = trajectories[occupant_id]
            for frame_index, box in enumerate(item["smoothed_boxes"]):
                raw_box = item["raw_boxes"][frame_index]
                writer.writerow({
                    "occupant_id": occupant_id, "frame_index": frame_index, "time_s": f"{frame_index / fps:.3f}",
                    "x1": f"{box[0]:.3f}", "y1": f"{box[1]:.3f}", "x2": f"{box[2]:.3f}", "y2": f"{box[3]:.3f}",
                    "status": item["statuses"][frame_index], "source_track_id": item["source_ids"][frame_index],
                    "source_confidence": "" if np.isnan(item["confidences"][frame_index]) else f"{item['confidences'][frame_index]:.6f}",
                    "raw_x1": f"{raw_box[0]:.3f}", "raw_y1": f"{raw_box[1]:.3f}",
                    "raw_x2": f"{raw_box[2]:.3f}", "raw_y2": f"{raw_box[3]:.3f}",
                })


def coverage_rows(trajectories, fps):
    rows = []
    for occupant_id in sorted(trajectories):
        item = trajectories[occupant_id]
        counts = Counter(item["statuses"])
        shifts = np.linalg.norm(
            (item["smoothed_boxes"][1:, :2] + item["smoothed_boxes"][1:, 2:]) / 2
            - (item["smoothed_boxes"][:-1, :2] + item["smoothed_boxes"][:-1, 2:]) / 2,
            axis=1,
        )
        non_detected = np.flatnonzero(item["statuses"] != "detected")
        runs = []
        current = []
        for frame_index in non_detected:
            if current and frame_index != current[-1] + 1:
                runs.append(current)
                current = []
            current.append(frame_index)
        if current:
            runs.append(current)
        rows.append({
            "occupant_id": occupant_id, "frames": len(item["statuses"]),
            "detected_frames": counts["detected"], "interpolated_frames": counts["interpolated"],
            "predicted_frames": counts["predicted"], "missing_frames": counts["missing"],
            "detected_coverage_pct": 100 * counts["detected"] / len(item["statuses"]),
            "longest_filled_gap_frames": max((len(run) for run in runs), default=0),
            "longest_filled_gap_s": max((len(run) for run in runs), default=0) / fps,
            "p95_center_shift_px": float(np.percentile(shifts, 95)), "max_center_shift_px": float(shifts.max()),
        })
    return rows


def write_coverage_tsv(path, rows):
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.3f}" if isinstance(value, float) else value for key, value in row.items()})


def write_summary(path, rows, fps):
    lines = [
        "# Continuous Occupant Tracks",
        "",
        "## Method",
        "",
        "- Uses only `anchor` and `assigned` ByteTrack fragments from the prior video-local occupant aggregation; `review` and `noise` fragments are discarded.",
        "- For each occupant and frame, anchor detections take precedence. When there are multiple candidates, selection uses relative geometry, prior-frame continuity, and YOLO confidence.",
        f"- A bounded missing run of at most {SHORT_GAP_FRAMES} frames ({SHORT_GAP_FRAMES / fps:.2f} s) is linearly interpolated and labelled `interpolated`.",
        "- Longer runs and leading/trailing runs use one-sided robust constant-velocity extrapolation, clipped to a conservative per-frame motion limit, and are labelled `predicted`.",
        "- A selected detection that would make the box center or size jump beyond the conservative per-frame limit is rejected for that frame; its motion-limited continuation is labelled `predicted` until a compatible detection resumes.",
        f"- Coordinates are then passed through a centered {MEDIAN_WINDOW}-frame median filter to suppress isolated detector jumps. The state labels and raw source boxes remain unchanged in `continuous_tracks.tsv`.",
        "",
        "## State Meaning",
        "",
        "- `detected`: selected YOLO person observation; source ByteTrack ID and confidence are retained.",
        "- `interpolated`: no observation, but the gap is bounded by two observations and short enough for linear interpolation.",
        "- `predicted`: no observation; one-sided extrapolation only. It is a continuity aid, not visual evidence for ASD or identity.",
        "- `missing`: no box could be generated. It is supported by the schema even if zero for this video.",
        "",
        "## Coverage",
        "",
        "| Occupant | Detected | Interpolated | Predicted | Missing | Detected coverage | Longest filled gap | P95 center shift | Max center shift |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['occupant_id']} | {row['detected_frames']} | {row['interpolated_frames']} | {row['predicted_frames']} | {row['missing_frames']} | "
            f"{row['detected_coverage_pct']:.2f}% | {row['longest_filled_gap_frames']} frames ({row['longest_filled_gap_s']:.2f} s) | "
            f"{row['p95_center_shift_px']:.2f} px | {row['max_center_shift_px']:.2f} px |"
        )
    lines.extend([
        "",
        "`continuous_tracks.mp4` shows exactly one box per video-local occupant on every frame: solid outlines are detected, dashed outlines interpolated, and dotted outlines predicted. Colors identify the same video-local occupants as the preceding aggregation experiment; they are not persistent identities across videos.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_video(input_video, output_video, trajectories, fps, frame_width, frame_height, sample_indices):
    capture = cv2.VideoCapture(str(input_video))
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_width, frame_height))
    if not writer.isOpened():
        raise RuntimeError(f"Unable to create {output_video}")
    samples = []
    frame_index = 0
    while True:
        success, frame = capture.read()
        if not success:
            break
        for occupant_id in sorted(trajectories):
            item = trajectories[occupant_id]
            status = item["statuses"][frame_index]
            color = OCCUPANT_COLORS.get(occupant_id, (255, 255, 255))
            style = {"detected": "solid", "interpolated": "dashed", "predicted": "dotted"}.get(status, "dotted")
            draw_dashed_rectangle(frame, item["smoothed_boxes"][frame_index], color, style)
            draw_label(frame, f"{occupant_id} {status}", item["smoothed_boxes"][frame_index], color)
        cv2.rectangle(frame, (8, 8), (805, 37), (0, 0, 0), -1)
        cv2.putText(frame, f"frame={frame_index} time={frame_index / fps:.2f}s | solid=detected dashed=interpolated dotted=predicted", (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(frame)
        if frame_index in sample_indices:
            samples.append(cv2.resize(frame, (480, 272), interpolation=cv2.INTER_AREA))
        frame_index += 1
    capture.release()
    writer.release()
    return samples


def write_contact_sheet(samples, output_path):
    columns = 4
    rows = int(np.ceil(len(samples) / columns))
    height, width = samples[0].shape[:2]
    sheet = np.zeros((rows * height, columns * width, 3), dtype=np.uint8)
    for index, sample in enumerate(samples):
        row, column = divmod(index, columns)
        sheet[row * height:(row + 1) * height, column * width:(column + 1) * width] = sample
    cv2.imwrite(str(output_path), sheet)


def main():
    args = parse_args()
    required = [
        args.input_video, args.aggregation_result / "person_track_detections.tsv",
        args.aggregation_result / "tracklet_to_occupant.tsv", args.aggregation_result / "occupant_summary.tsv",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = [
        args.output_dir / "continuous_tracks.tsv", args.output_dir / "coverage_summary.tsv",
        args.output_dir / "continuous_tracks_video_only.mp4", args.output_dir / "continuous_tracks.mp4",
        args.output_dir / "contact_sheet.jpg", args.output_dir / "summary.md", args.output_dir / "metadata.json",
    ]
    existing = [path for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite outputs: {existing}")
    capture = cv2.VideoCapture(str(args.input_video))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open {args.input_video}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    occupants = read_occupants(args.aggregation_result / "occupant_summary.tsv")
    assignments = read_assignments(args.aggregation_result / "tracklet_to_occupant.tsv")
    candidates = read_candidates(args.aggregation_result / "person_track_detections.tsv", assignments)
    observations = select_observations(occupants, candidates, frame_count, frame_width, frame_height)
    trajectories = {}
    for occupant_id, chosen in observations.items():
        raw_boxes, statuses, source_ids, confidences = fill_trajectory(chosen, frame_count, frame_width, frame_height)
        raw_boxes, statuses, source_ids, confidences = enforce_motion_limit(
            raw_boxes, statuses, source_ids, confidences, frame_width, frame_height
        )
        trajectories[occupant_id] = {
            "raw_boxes": raw_boxes, "smoothed_boxes": temporal_median(raw_boxes), "statuses": statuses,
            "source_ids": source_ids, "confidences": confidences,
        }
    write_tracks(args.output_dir / "continuous_tracks.tsv", trajectories, fps)
    rows = coverage_rows(trajectories, fps)
    write_coverage_tsv(args.output_dir / "coverage_summary.tsv", rows)
    write_summary(args.output_dir / "summary.md", rows, fps)
    sample_indices = set(np.linspace(0, frame_count - 1, 8, dtype=int).tolist())
    for item in trajectories.values():
        sample_indices.update(np.flatnonzero(item["statuses"] != "detected").tolist())
    sample_indices = set(sorted(sample_indices)[:12])
    samples = render_video(args.input_video, args.output_dir / "continuous_tracks_video_only.mp4", trajectories, fps, frame_width, frame_height, sample_indices)
    mux_audio(args.output_dir / "continuous_tracks_video_only.mp4", args.input_video, args.output_dir / "continuous_tracks.mp4")
    write_contact_sheet(samples, args.output_dir / "contact_sheet.jpg")
    metadata = {
        "input_video": str(args.input_video), "aggregation_result": str(args.aggregation_result),
        "frames": frame_count, "fps": fps, "width": frame_width, "height": frame_height,
        "short_gap_frames": SHORT_GAP_FRAMES, "median_window_frames": MEDIAN_WINDOW,
        "max_center_step_px": MAX_CENTER_STEP_PX.tolist(), "max_size_step_px": MAX_SIZE_STEP_PX.tolist(),
        "accepted_tracklet_statuses": ["anchor", "assigned"], "discarded_tracklet_statuses": ["review", "noise"],
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {frame_count * len(trajectories)} trajectory rows for {len(trajectories)} occupants.")


if __name__ == "__main__":
    main()
