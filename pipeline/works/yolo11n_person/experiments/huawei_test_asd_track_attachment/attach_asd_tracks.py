#!/usr/bin/env python3
import argparse
import csv
import json
import os
import pickle
from collections import Counter, defaultdict
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import cv2
import numpy as np


STATE_WEIGHTS = {"detected": 1.0, "interpolated": 0.5, "predicted": 0.25}
OCCUPANT_COLORS = {
    "occupant_1": (0, 145, 255),
    "occupant_2": (0, 210, 0),
    "occupant_3": (255, 125, 0),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Attach LR-ASD face-track fragments to continuous person trajectories.")
    parser.add_argument("--input-video", type=Path, required=True)
    parser.add_argument("--asd-result", type=Path, required=True)
    parser.add_argument("--continuous-result", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--face-fps", type=float, default=25.0)
    return parser.parse_args()


def read_person_tracks(path):
    by_frame = defaultdict(dict)
    occupants = set()
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            frame_index = int(row["frame_index"])
            occupant_id = row["occupant_id"]
            by_frame[frame_index][occupant_id] = {
                "bbox": np.array([float(row[key]) for key in ("x1", "y1", "x2", "y2")], dtype=float),
                "status": row["status"],
            }
            occupants.add(occupant_id)
    return by_frame, sorted(occupants)


def load_pickle(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def select_occupant(face_box, person_items):
    center_x = (face_box[0] + face_box[2]) / 2
    center_y = (face_box[1] + face_box[3]) / 2
    candidates = []
    for occupant_id, item in person_items.items():
        x1, y1, x2, y2 = item["bbox"]
        if x1 <= center_x <= x2 and y1 <= center_y <= y2:
            area = (x2 - x1) * (y2 - y1)
            candidates.append((area, occupant_id, item))
    if not candidates:
        return None, 0
    _, occupant_id, item = min(candidates, key=lambda candidate: candidate[0])
    return (occupant_id, item), len(candidates)


def attach_tracks(face_tracks, scores, person_by_frame, target_fps, face_fps, frame_count):
    frame_rows = []
    track_rows = []
    samples_by_video_frame = defaultdict(list)
    for face_track_id, (face_item, track_scores) in enumerate(zip(face_tracks, scores)):
        face_frames = np.asarray(face_item["track"]["frame"], dtype=int)
        face_boxes = np.asarray(face_item["track"]["bbox"], dtype=float)
        track_scores = np.asarray(track_scores, dtype=float)
        votes = Counter()
        weighted_votes = Counter()
        state_counts = Counter()
        matched_frames = 0
        for index, (face_frame, face_box) in enumerate(zip(face_frames, face_boxes)):
            video_frame = int(np.clip(round(face_frame * target_fps / face_fps), 0, frame_count - 1))
            selected, candidate_count = select_occupant(face_box, person_by_frame[video_frame])
            asd_score = "" if index >= len(track_scores) else f"{track_scores[index]:.6f}"
            row = {
                "face_track_id": face_track_id, "face_frame_index": int(face_frame),
                "face_time_s": f"{face_frame / face_fps:.3f}", "video_frame_index": video_frame,
                "video_time_s": f"{video_frame / target_fps:.3f}",
                "face_x1": f"{face_box[0]:.3f}", "face_y1": f"{face_box[1]:.3f}",
                "face_x2": f"{face_box[2]:.3f}", "face_y2": f"{face_box[3]:.3f}",
                "asd_logit": asd_score, "covering_person_count": candidate_count,
                "occupant_id": "", "person_track_status": "", "person_x1": "", "person_y1": "", "person_x2": "", "person_y2": "",
                "evidence_weight": "0.000",
            }
            if selected is not None:
                occupant_id, item = selected
                weight = STATE_WEIGHTS[item["status"]]
                votes[occupant_id] += 1
                weighted_votes[occupant_id] += weight
                state_counts[item["status"]] += 1
                matched_frames += 1
                row.update({
                    "occupant_id": occupant_id, "person_track_status": item["status"],
                    "person_x1": f"{item['bbox'][0]:.3f}", "person_y1": f"{item['bbox'][1]:.3f}",
                    "person_x2": f"{item['bbox'][2]:.3f}", "person_y2": f"{item['bbox'][3]:.3f}",
                    "evidence_weight": f"{weight:.3f}",
                })
                samples_by_video_frame[video_frame].append(row)
            frame_rows.append(row)
        if weighted_votes:
            occupant_id, weighted_score = weighted_votes.most_common(1)[0]
            vote_count = votes[occupant_id]
            weighted_fraction = weighted_score / sum(weighted_votes.values())
            vote_fraction = vote_count / matched_frames
        else:
            occupant_id, weighted_score, vote_count, weighted_fraction, vote_fraction = "", 0.0, 0, 0.0, 0.0
        coverage = matched_frames / len(face_frames)
        assignment_status = "attached" if coverage >= 0.80 and weighted_fraction >= 0.80 else "review"
        track_rows.append({
            "face_track_id": face_track_id, "face_frames": len(face_frames), "score_frames": len(track_scores),
            "start_s": face_frames[0] / face_fps, "end_s": (face_frames[-1] + 1) / face_fps,
            "matched_face_frames": matched_frames, "match_coverage": coverage,
            "attached_occupant_id": occupant_id, "assignment_status": assignment_status,
            "winning_vote_count": vote_count, "winning_vote_fraction": vote_fraction,
            "winning_weighted_score": weighted_score, "winning_weighted_fraction": weighted_fraction,
            "detected_frames": state_counts["detected"], "interpolated_frames": state_counts["interpolated"],
            "predicted_frames": state_counts["predicted"], "occupant_votes": dict(votes),
            "occupant_weighted_votes": {key: round(value, 3) for key, value in weighted_votes.items()},
        })
    return frame_rows, track_rows, samples_by_video_frame


def write_tsv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def write_inverse_summary(path, track_rows, occupants):
    groups = defaultdict(list)
    for row in track_rows:
        if row["assignment_status"] == "attached":
            groups[row["attached_occupant_id"]].append(row)
    rows = []
    for occupant_id in occupants:
        attached = groups[occupant_id]
        rows.append({
            "occupant_id": occupant_id, "attached_face_tracks": len(attached),
            "face_track_ids": ",".join(str(row["face_track_id"]) for row in attached),
            "face_track_frames": sum(row["face_frames"] for row in attached),
            "detected_evidence_frames": sum(row["detected_frames"] for row in attached),
            "interpolated_evidence_frames": sum(row["interpolated_frames"] for row in attached),
            "predicted_evidence_frames": sum(row["predicted_frames"] for row in attached),
        })
    write_tsv(path, rows)
    return rows


def draw_person_box(frame, item, occupant_id):
    color = OCCUPANT_COLORS[occupant_id]
    box = tuple(int(round(value)) for value in item["bbox"])
    x1, y1, x2, y2 = box
    style = item["status"]
    if style == "detected":
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    else:
        for position in range(x1, x2, 10):
            cv2.line(frame, (position, y1), (min(position + 5, x2), y1), color, 1, cv2.LINE_AA)
            cv2.line(frame, (position, y2), (min(position + 5, x2), y2), color, 1, cv2.LINE_AA)
        for position in range(y1, y2, 10):
            cv2.line(frame, (x1, position), (x1, min(position + 5, y2)), color, 1, cv2.LINE_AA)
            cv2.line(frame, (x2, position), (x2, min(position + 5, y2)), color, 1, cv2.LINE_AA)
    cv2.putText(frame, f"{occupant_id} {style}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)


def render_contact_sheet(input_video, person_by_frame, samples_by_video_frame, track_rows, target_fps, output_path):
    midpoint_frames = []
    for row in track_rows:
        if row["assignment_status"] != "attached":
            continue
        midpoint_time = (row["start_s"] + row["end_s"]) / 2
        midpoint_frames.append(int(round(midpoint_time * target_fps)))
    sample_indices = sorted(set(midpoint_frames))
    if len(sample_indices) > 12:
        sample_indices = np.linspace(0, len(sample_indices) - 1, 12, dtype=int)
        sample_indices = sorted({midpoint_frames[index] for index in sample_indices})
    capture = cv2.VideoCapture(str(input_video))
    samples = []
    for frame_index in sample_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = capture.read()
        if not success:
            continue
        for occupant_id, item in person_by_frame[frame_index].items():
            draw_person_box(frame, item, occupant_id)
        for face_row in samples_by_video_frame.get(frame_index, []):
            occupant_id = face_row["occupant_id"]
            x1, y1, x2, y2 = (int(round(float(face_row[key]))) for key in ("face_x1", "face_y1", "face_x2", "face_y2"))
            color = OCCUPANT_COLORS[occupant_id]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"F{face_row['face_track_id']} -> {occupant_id}", (x1, min(frame.shape[0] - 8, y2 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)
        cv2.rectangle(frame, (8, 8), (702, 36), (0, 0, 0), -1)
        cv2.putText(frame, f"frame={frame_index} time={frame_index / target_fps:.2f}s | face track -> person trajectory", (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
        samples.append(cv2.resize(frame, (480, 272), interpolation=cv2.INTER_AREA))
    capture.release()
    columns = 4
    rows = int(np.ceil(len(samples) / columns))
    sheet = np.zeros((rows * 272, columns * 480, 3), dtype=np.uint8)
    for index, sample in enumerate(samples):
        row, column = divmod(index, columns)
        sheet[row * 272:(row + 1) * 272, column * 480:(column + 1) * 480] = sample
    cv2.imwrite(str(output_path), sheet)


def write_report(path, track_rows, inverse_rows, face_fps, target_fps):
    status_counts = Counter(row["assignment_status"] for row in track_rows)
    lines = [
        "# LR-ASD Face-Track Attachment to Continuous Person Tracks",
        "",
        "## Method",
        "",
        f"- LR-ASD face frames at {face_fps:.0f} fps are mapped to the nearest original-video frame at {target_fps:.0f} fps by timestamp.",
        "- A face frame votes for the continuous person box containing its center. If multiple boxes cover the center, the smallest covering box wins.",
        "- Evidence weights are `detected=1.00`, `interpolated=0.50`, and `predicted=0.25`. The latter two preserve continuity information but are not equal to a visual observation.",
        "- A face-track fragment is `attached` when at least 80% of its face frames match and its winning weighted vote fraction is at least 80%; otherwise it is labelled `review`.",
        "- This attaches detector fragments to video-local person trajectories. It is not cross-video identity recognition.",
        "",
        "## Result",
        "",
        f"- Face-track fragments: {len(track_rows)}.",
        f"- Attached: {status_counts['attached']}; review: {status_counts['review']}.",
        "",
        "| Face track | Time (s) | Attached person trajectory | Match coverage | Weighted vote | Evidence states (D/I/P) |",
        "| ---: | --- | --- | ---: | ---: | --- |",
    ]
    for row in track_rows:
        lines.append(
            f"| {row['face_track_id']} | {row['start_s']:.2f}-{row['end_s']:.2f} | {row['attached_occupant_id'] or 'none'} ({row['assignment_status']}) | "
            f"{row['match_coverage']:.3f} | {row['winning_weighted_fraction']:.3f} | "
            f"{row['detected_frames']}/{row['interpolated_frames']}/{row['predicted_frames']} |"
        )
    lines.extend(["", "## Reverse Summary", "", "| Person trajectory | Face fragments | Face-track IDs | D/I/P evidence frames |", "| --- | ---: | --- | --- |"])
    for row in inverse_rows:
        lines.append(
            f"| {row['occupant_id']} | {row['attached_face_tracks']} | {row['face_track_ids'] or 'none'} | "
            f"{row['detected_evidence_frames']}/{row['interpolated_evidence_frames']}/{row['predicted_evidence_frames']} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    required = [
        args.input_video, args.asd_result / "pywork" / "tracks.pckl", args.asd_result / "pywork" / "scores.pckl",
        args.continuous_result / "continuous_tracks.tsv",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        args.output_dir / "face_frame_to_person_trajectory.tsv", args.output_dir / "face_track_to_person_trajectory.tsv",
        args.output_dir / "person_trajectory_face_summary.tsv", args.output_dir / "attachment_report.md",
        args.output_dir / "attachment_contact_sheet.jpg", args.output_dir / "metadata.json",
    ]
    existing = [path for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite outputs: {existing}")
    capture = cv2.VideoCapture(str(args.input_video))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open {args.input_video}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    target_fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    person_by_frame, occupants = read_person_tracks(args.continuous_result / "continuous_tracks.tsv")
    face_tracks = load_pickle(args.asd_result / "pywork" / "tracks.pckl")
    scores = load_pickle(args.asd_result / "pywork" / "scores.pckl")
    if len(face_tracks) != len(scores):
        raise ValueError("LR-ASD tracks and scores have different lengths.")
    frame_rows, track_rows, samples_by_video_frame = attach_tracks(
        face_tracks, scores, person_by_frame, target_fps, args.face_fps, frame_count
    )
    write_tsv(args.output_dir / "face_frame_to_person_trajectory.tsv", frame_rows)
    write_tsv(args.output_dir / "face_track_to_person_trajectory.tsv", track_rows)
    inverse_rows = write_inverse_summary(args.output_dir / "person_trajectory_face_summary.tsv", track_rows, occupants)
    write_report(args.output_dir / "attachment_report.md", track_rows, inverse_rows, args.face_fps, target_fps)
    render_contact_sheet(args.input_video, person_by_frame, samples_by_video_frame, track_rows, target_fps, args.output_dir / "attachment_contact_sheet.jpg")
    metadata = {
        "input_video": str(args.input_video), "asd_result": str(args.asd_result),
        "continuous_result": str(args.continuous_result), "face_fps": args.face_fps,
        "target_fps": target_fps, "video_frames": frame_count, "state_weights": STATE_WEIGHTS,
        "attachment_thresholds": {"match_coverage": 0.80, "weighted_vote_fraction": 0.80},
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    attached = sum(row["assignment_status"] == "attached" for row in track_rows)
    print(f"Attached {attached}/{len(track_rows)} face-track fragments across {len(frame_rows)} face frames.")


if __name__ == "__main__":
    main()
