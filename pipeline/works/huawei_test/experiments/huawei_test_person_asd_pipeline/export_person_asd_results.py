#!/usr/bin/env python3
import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np


def write_tsv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Export time-aligned LR-ASD logits grouped by video-local person trajectory.")
    parser.add_argument("--attachment-result", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source = args.attachment_result / "face_frame_to_person_trajectory.tsv"
    if not source.is_file():
        raise FileNotFoundError(source)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = [args.output_dir / "person_asd_scores.tsv", args.output_dir / "person_asd_summary.tsv"]
    if any(path.exists() for path in output_paths):
        raise FileExistsError("Refusing to overwrite person ASD outputs.")
    rows_by_person = defaultdict(list)
    with source.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if not row["occupant_id"] or not row["asd_logit"]:
                continue
            output_row = {
                "occupant_id": row["occupant_id"], "video_frame_index": row["video_frame_index"],
                "video_time_s": row["video_time_s"], "face_track_id": row["face_track_id"],
                "face_frame_index": row["face_frame_index"], "asd_logit": row["asd_logit"],
                "person_track_status": row["person_track_status"], "hard_visual_evidence": str(row["person_track_status"] == "detected").lower(),
            }
            rows_by_person[output_row["occupant_id"]].append(output_row)
    if not rows_by_person:
        raise RuntimeError("No attached ASD score rows were found.")
    all_rows = []
    summary_rows = []
    for occupant_id in sorted(rows_by_person):
        rows = sorted(rows_by_person[occupant_id], key=lambda row: (float(row["video_time_s"]), int(row["face_track_id"])))
        write_tsv(args.output_dir / f"{occupant_id}_asd_scores.tsv", rows)
        all_rows.extend(rows)
        scores = np.asarray([float(row["asd_logit"]) for row in rows], dtype=float)
        summary_rows.append({
            "occupant_id": occupant_id, "asd_score_rows": len(rows),
            "face_track_ids": ",".join(sorted({row["face_track_id"] for row in rows}, key=int)),
            "start_s": f"{float(rows[0]['video_time_s']):.3f}", "end_s": f"{float(rows[-1]['video_time_s']):.3f}",
            "mean_logit": f"{scores.mean():.6f}", "median_logit": f"{np.median(scores):.6f}",
            "positive_logit_pct": f"{100 * np.mean(scores >= 0):.3f}",
            "hard_visual_evidence_rows": sum(row["hard_visual_evidence"] == "true" for row in rows),
        })
    write_tsv(args.output_dir / "person_asd_scores.tsv", all_rows)
    write_tsv(args.output_dir / "person_asd_summary.tsv", summary_rows)
    print(f"Exported {len(all_rows)} ASD score rows for {len(summary_rows)} person trajectories.")


if __name__ == "__main__":
    main()
