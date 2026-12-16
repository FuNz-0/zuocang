#!/usr/bin/env python3
"""Extract per-occupant ASD logit at each video frame from a pipeline run.

Reads  <run_dir>/person_asd_results/person_asd_scores.tsv  and writes a wide
pivot table: one row per video frame, one column per occupant, value = the
aggregated (max by default) ASD logit for that occupant at that frame.

Empty cell = that occupant's face was not detected/scored at that frame
(a real gap, not interpolated). Same frame seen by multiple face-track
fragments is reduced to one value via --agg (max | mean).

Usage:
  python3 extract_asd_per_frame.py [run_dir] [--output PATH] [--agg max]
  python3 extract_asd_per_frame.py ../results/lxf_test/lxf_test_person_asd_pipeline_60s
"""
import argparse
import csv
import json
import os
from collections import defaultdict


def repo_root_of(script_path):
    # script lives at <repo>/works/lxf_test/experiments/lxf_test_person_asd_pipeline/
    return os.path.abspath(os.path.join(script_path, *([".."] * 4)))


def read_fps(run_dir):
    for sub in ("continuous_tracks/metadata.json", "pipeline_validation.json"):
        p = os.path.join(run_dir, sub)
        if os.path.isfile(p):
            try:
                d = json.load(open(p))
                for k in ("fps", "video_fps", "frame_rate"):
                    if k in d and d[k]:
                        return float(d[k])
            except Exception:
                pass
    return 30.0


def main():
    default_run = os.path.join(
        repo_root_of(__file__), "..", "results", "lxf_test", "lxf_test_person_asd_pipeline"
    )
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="?", default=default_run,
                    help="pipeline output dir (default: %(default)s)")
    ap.add_argument("-o", "--output", help="output TSV (default: <run_dir>/person_asd_results/asd_per_frame_all_occupants.tsv)")
    ap.add_argument("--agg", choices=["max", "mean"], default="max",
                    help="how to combine multiple face-track rows for the same (occupant, frame)")
    args = ap.parse_args()

    scores_path = os.path.join(args.run_dir, "person_asd_results", "person_asd_scores.tsv")
    if not os.path.isfile(scores_path):
        raise SystemExit(f"person_asd_scores.tsv not found under: {args.run_dir}")
    out_path = args.output or os.path.join(args.run_dir, "person_asd_results", "asd_per_frame_all_occupants.tsv")
    fps = read_fps(args.run_dir)

    best = defaultdict(dict)   # occupant -> {frame: value (max or running-mean state)}
    sumlog = defaultdict(dict)  # for mean
    cnt = defaultdict(dict)
    max_frame = 0
    n_rows = 0
    with open(scores_path, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            o = r["occupant_id"]
            fi = int(r["video_frame_index"])
            lg = float(r["asd_logit"])
            n_rows += 1
            max_frame = max(max_frame, fi)
            if args.agg == "max":
                if fi not in best[o] or lg > best[o][fi]:
                    best[o][fi] = lg
            else:  # mean
                sumlog[o][fi] = sumlog[o].get(fi, 0.0) + lg
                cnt[o][fi] = cnt[o].get(fi, 0) + 1
    if args.agg == "mean":
        for o in sumlog:
            for fi in sumlog[o]:
                best[o][fi] = sumlog[o][fi] / cnt[o][fi]

    occ = sorted(best)
    n_frames = max_frame + 1
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["video_frame_index", "time_s"] + occ)
        written = 0
        for fi in range(n_frames):
            vals = [best[o].get(fi, "") for o in occ]
            if any(v != "" for v in vals):
                w.writerow([fi, f"{fi / fps:.3f}"] + [f"{v:.3f}" if v != "" else "" for v in vals])
                written += 1

    print(f"input : {scores_path}")
    print(f"output: {out_path}")
    print(f"agg   : {args.agg} | fps: {fps} | frames axis: {n_frames} | rows written: {written}")
    for o in occ:
        nv = len(best[o])
        pos = sum(1 for v in best[o].values() if v >= 0)
        print(f"  {o}: {nv}/{n_frames} frames with value ({100 * nv / n_frames:.1f}%), "
              f"logit>=0 (speaking) {pos} frames = {pos / fps:.1f}s")


if __name__ == "__main__":
    main()
