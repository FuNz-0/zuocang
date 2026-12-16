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


def read_tsv(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def main():
    parser = argparse.ArgumentParser(description="Validate the person-classified ASD pipeline output contract.")
    parser.add_argument("--input-video", type=Path, required=True)
    parser.add_argument("--lr-asd-result", type=Path, required=True)
    parser.add_argument("--person-result", type=Path, required=True)
    parser.add_argument("--continuous-result", type=Path, required=True)
    parser.add_argument("--attachment-result", type=Path, required=True)
    parser.add_argument("--person-asd-result", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    required = [
        args.input_video, args.lr_asd_result / "pywork" / "tracks.pckl", args.lr_asd_result / "pywork" / "scores.pckl",
        args.person_result / "occupant_summary.tsv", args.continuous_result / "continuous_tracks.tsv",
        args.attachment_result / "face_track_to_person_trajectory.tsv", args.attachment_result / "face_frame_to_person_trajectory.tsv",
        args.attachment_result / "person_asd_overlay.mp4", args.person_asd_result / "person_asd_scores.tsv",
        args.person_asd_result / "person_asd_summary.tsv",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    capture = cv2.VideoCapture(str(args.input_video))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open {args.input_video}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    with (args.lr_asd_result / "pywork" / "tracks.pckl").open("rb") as handle:
        face_tracks = pickle.load(handle)
    with (args.lr_asd_result / "pywork" / "scores.pckl").open("rb") as handle:
        scores = pickle.load(handle)
    if len(face_tracks) != len(scores):
        raise RuntimeError("LR-ASD tracks and score arrays disagree.")
    continuous_rows = read_tsv(args.continuous_result / "continuous_tracks.tsv")
    rows_by_person = defaultdict(list)
    for row in continuous_rows:
        rows_by_person[row["occupant_id"]].append(row)
    if not rows_by_person or any(len(rows) != frame_count for rows in rows_by_person.values()):
        raise RuntimeError("Continuous trajectories do not provide one row per video frame for every occupant.")
    if any(row["status"] == "missing" for row in continuous_rows):
        raise RuntimeError("Continuous trajectory contains missing frames.")
    attachment_rows = read_tsv(args.attachment_result / "face_track_to_person_trajectory.tsv")
    frame_attachment_rows = read_tsv(args.attachment_result / "face_frame_to_person_trajectory.tsv")
    if len(attachment_rows) != len(face_tracks):
        raise RuntimeError("Attachment table does not cover every LR-ASD face track.")
    person_asd_rows = read_tsv(args.person_asd_result / "person_asd_scores.tsv")
    if not person_asd_rows:
        raise RuntimeError("No person-classified ASD scores were exported.")
    review_count = sum(row["assignment_status"] != "attached" for row in attachment_rows)
    result = {
        "validation_status": "passed", "input_video": str(args.input_video), "video_frames": frame_count,
        "video_fps": fps, "estimated_occupants": len(rows_by_person), "lr_asd_face_tracks": len(face_tracks),
        "lr_asd_face_frames": sum(len(item["track"]["frame"]) for item in face_tracks),
        "face_attachment_rows": len(frame_attachment_rows), "attachment_review_tracks": review_count,
        "person_asd_score_rows": len(person_asd_rows),
        "person_asd_rows_by_occupant": dict(Counter(row["occupant_id"] for row in person_asd_rows)),
    }
    json_path = args.output_dir / "pipeline_validation.json"
    report_path = args.output_dir / "pipeline_report.md"
    if json_path.exists() or report_path.exists():
        raise FileExistsError("Refusing to overwrite pipeline validation outputs.")
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(
        "# End-to-End Person-Classified ASD Pipeline\n\n"
        "## Validation\n\n"
        f"- Status: **{result['validation_status']}**.\n"
        f"- Input video: {frame_count} frames at {fps:.3f} fps.\n"
        f"- Video-local person trajectories: {len(rows_by_person)}, each covering every input frame with no `missing` state.\n"
        f"- LR-ASD face tracks: {len(face_tracks)}; LR-ASD face frames: {result['lr_asd_face_frames']}.\n"
        f"- Face-track attachment rows: {len(frame_attachment_rows)}; tracks requiring review: {review_count}.\n"
        f"- Person-classified ASD logit rows: {len(person_asd_rows)}.\n\n"
        "## Final Outputs\n\n"
        "- `continuous_tracks/continuous_tracks.tsv`: one state-labelled person trajectory per occupant and video frame.\n"
        "- `person_asd_results/person_asd_scores.tsv`: raw LR-ASD logits grouped by video-local person trajectory, with hard-evidence flags.\n"
        "- `asd_track_attachment/person_asd_overlay.mp4`: audio-preserving visual check of person boxes, ASD face boxes, logits, and associations.\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
