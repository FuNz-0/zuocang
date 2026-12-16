#!/usr/bin/env python3
"""Read-only diff of two person-ASD pipeline outputs (baseline vs variant).

Keys rows by (occupant_id, video_frame_index) and splits them into shared /
variant-only / baseline-only, then reports the logit distribution, temporal
clustering and paired per-frame delta of each set. Reads only
`person_asd_scores.tsv`; writes nothing into the pipeline result directories.
"""
import argparse
import csv
import os
from collections import Counter, defaultdict
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

HIST_EDGES = np.arange(-6.0, 6.5, 0.5)


def write_tsv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def load_scores(results_dir):
    """Return {(occupant_id, video_frame_index): record} plus the duplicate-key count."""
    source = Path(results_dir) / "person_asd_scores.tsv"
    if not source.is_file():
        raise FileNotFoundError(source)
    by_key = {}
    duplicates = 0
    with source.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            key = (row["occupant_id"], int(row["video_frame_index"]))
            record = {
                "time_s": float(row["video_time_s"]),
                "logit": float(row["asd_logit"]),
                "face_track_id": row["face_track_id"],
                "person_track_status": row["person_track_status"],
            }
            previous = by_key.get(key)
            if previous is None:
                by_key[key] = record
            else:
                # Two face tracks attached to the same person in the same frame.
                # Keep the speaking-most one; the count is reported so it cannot hide.
                duplicates += 1
                if record["logit"] > previous["logit"]:
                    by_key[key] = record
    return by_key, duplicates


def logit_stats(values):
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return {"n": 0}
    p1, p5, p25, p50, p75, p95, p99 = np.percentile(array, [1, 5, 25, 50, 75, 95, 99])
    return {
        "n": int(array.size), "mean": float(array.mean()), "std": float(array.std()),
        "min": float(array.min()), "p1": float(p1), "p5": float(p5), "p25": float(p25),
        "median": float(p50), "p75": float(p75), "p95": float(p95), "p99": float(p99),
        "max": float(array.max()), "positive_pct": 100.0 * float((array >= 0).mean()),
    }


def stats_row(label, values):
    stats = logit_stats(values)
    if not stats["n"]:
        return {"set": label, "n": 0}
    return {"set": label, "n": stats["n"], "positive_pct": f"{stats['positive_pct']:.2f}",
            "mean": f"{stats['mean']:.4f}", "std": f"{stats['std']:.4f}",
            "min": f"{stats['min']:.3f}", "p5": f"{stats['p5']:.3f}", "p25": f"{stats['p25']:.3f}",
            "median": f"{stats['median']:.3f}", "p75": f"{stats['p75']:.3f}",
            "p95": f"{stats['p95']:.3f}", "max": f"{stats['max']:.3f}"}


def merge_segments(items, gap_tolerance):
    """Group frame records into runs separated by more than `gap_tolerance` frames.

    The ASD stage runs at 25 fps over a 30 fps source, so consecutive scored
    frames are 1-2 source frames apart even with no gap at all.
    """
    segments = []
    for item in items:
        if segments and item["frame"] - segments[-1][-1]["frame"] <= gap_tolerance:
            segments[-1].append(item)
        else:
            segments.append([item])
    return segments


def _group_by(rows, key_fn):
    grouped = defaultdict(list)
    for row in rows:
        grouped[key_fn(row)].append(row)
    return grouped


def markdown_table(rows, columns):
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(str(row.get(column, "")) for column in columns) + " |" for row in rows]
    return "\n".join([header, divider] + body)


def main():
    parser = argparse.ArgumentParser(description="Diff the scored frame sets of two person-ASD pipeline runs.")
    parser.add_argument("--baseline", type=Path, required=True, help="person_asd_results dir of the baseline run")
    parser.add_argument("--variant", type=Path, required=True, help="person_asd_results dir of the variant run")
    parser.add_argument("--baseline-name", default="baseline")
    parser.add_argument("--variant-name", default="variant")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gap-tolerance", type=int, default=3,
                        help="max frame gap kept inside one segment (default 3)")
    parser.add_argument("--top-segments", type=int, default=20)
    args = parser.parse_args()

    baseline, baseline_duplicates = load_scores(args.baseline)
    variant, variant_duplicates = load_scores(args.variant)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    occupants = sorted({key[0] for key in baseline} | {key[0] for key in variant})
    shared_keys = sorted(set(baseline) & set(variant))
    variant_only_keys = sorted(set(variant) - set(baseline))
    baseline_only_keys = sorted(set(baseline) - set(variant))

    # --- 1. frame-set sizes per occupant ---
    counts_rows = []
    for occupant in occupants:
        n_base = sum(1 for key in baseline if key[0] == occupant)
        n_variant = sum(1 for key in variant if key[0] == occupant)
        n_shared = sum(1 for key in shared_keys if key[0] == occupant)
        counts_rows.append({
            "occupant_id": occupant, "baseline_rows": n_base, "variant_rows": n_variant,
            "delta_rows": n_variant - n_base, "shared": n_shared,
            "variant_only": n_variant - n_shared, "baseline_only": n_base - n_shared,
        })
    counts_rows.append({
        "occupant_id": "TOTAL", "baseline_rows": len(baseline), "variant_rows": len(variant),
        "delta_rows": len(variant) - len(baseline), "shared": len(shared_keys),
        "variant_only": len(variant_only_keys), "baseline_only": len(baseline_only_keys),
    })
    write_tsv(args.output_dir / "frame_set_counts.tsv", counts_rows)

    # --- 2. logit distribution of each set ---
    distribution_rows = [
        stats_row(f"variant_only ({args.variant_name})", [variant[key]["logit"] for key in variant_only_keys]),
        stats_row(f"shared ({args.variant_name})", [variant[key]["logit"] for key in shared_keys]),
        stats_row(f"shared ({args.baseline_name})", [baseline[key]["logit"] for key in shared_keys]),
        stats_row(f"baseline_only ({args.baseline_name})", [baseline[key]["logit"] for key in baseline_only_keys]),
    ]
    for occupant in occupants:
        keys = [key for key in variant_only_keys if key[0] == occupant]
        if keys:
            distribution_rows.append(stats_row(f"variant_only / {occupant}", [variant[key]["logit"] for key in keys]))
        keys = [key for key in shared_keys if key[0] == occupant]
        if keys:
            distribution_rows.append(stats_row(f"shared / {occupant} ({args.variant_name})",
                                               [variant[key]["logit"] for key in keys]))
    write_tsv(args.output_dir / "logit_distribution.tsv", distribution_rows)

    # --- 3. histogram, variant-only vs shared ---
    def histogram(values):
        array = np.clip(np.asarray(values, dtype=float), HIST_EDGES[0] + 1e-9, HIST_EDGES[-1] - 1e-9)
        counts, _ = np.histogram(array, bins=HIST_EDGES)
        return counts

    variant_only_hist = histogram([variant[key]["logit"] for key in variant_only_keys])
    shared_hist = histogram([variant[key]["logit"] for key in shared_keys])
    histogram_rows = []
    for index in range(len(HIST_EDGES) - 1):
        histogram_rows.append({
            "bin_low": f"{HIST_EDGES[index]:.1f}", "bin_high": f"{HIST_EDGES[index + 1]:.1f}",
            "variant_only_n": int(variant_only_hist[index]),
            "variant_only_pct": f"{100.0 * variant_only_hist[index] / max(variant_only_hist.sum(), 1):.2f}",
            "shared_n": int(shared_hist[index]),
            "shared_pct": f"{100.0 * shared_hist[index] / max(shared_hist.sum(), 1):.2f}",
        })
    write_tsv(args.output_dir / "logit_histogram.tsv", histogram_rows)

    # --- 4. temporal clustering of the variant-only frames ---
    by_occupant = defaultdict(list)
    for key in variant_only_keys:
        by_occupant[key[0]].append({"frame": key[1], **variant[key]})
    segment_rows = []
    for occupant in sorted(by_occupant):
        items = sorted(by_occupant[occupant], key=lambda item: item["frame"])
        for segment in merge_segments(items, args.gap_tolerance):
            logits = np.asarray([item["logit"] for item in segment], dtype=float)
            segment_rows.append({
                "occupant_id": occupant, "n_frames": len(segment),
                "start_s": f"{segment[0]['time_s']:.3f}", "end_s": f"{segment[-1]['time_s']:.3f}",
                "duration_s": f"{segment[-1]['time_s'] - segment[0]['time_s']:.3f}",
                "start_frame": segment[0]["frame"], "end_frame": segment[-1]["frame"],
                "mean_logit": f"{logits.mean():.4f}", "max_logit": f"{logits.max():.4f}",
                "positive_pct": f"{100.0 * float((logits >= 0).mean()):.2f}",
                "face_track_ids": ",".join(sorted({item["face_track_id"] for item in segment}, key=int)),
            })
    segment_rows.sort(key=lambda row: -row["n_frames"])
    write_tsv(args.output_dir / "variant_only_segments.tsv", segment_rows)

    # --- 5. paired per-frame delta on the shared frames (same frame, different crop) ---
    delta_rows = []
    for occupant in occupants + ["TOTAL"]:
        keys = shared_keys if occupant == "TOTAL" else [key for key in shared_keys if key[0] == occupant]
        if not keys:
            continue
        base_logits = np.asarray([baseline[key]["logit"] for key in keys], dtype=float)
        variant_logits = np.asarray([variant[key]["logit"] for key in keys], dtype=float)
        delta = variant_logits - base_logits
        base_positive = base_logits >= 0
        variant_positive = variant_logits >= 0
        delta_rows.append({
            "occupant_id": occupant, "n_shared": len(keys),
            "mean_delta": f"{delta.mean():.4f}", "median_delta": f"{np.median(delta):.4f}",
            "mean_abs_delta": f"{np.abs(delta).mean():.4f}",
            "identical_pct": f"{100.0 * float((np.abs(delta) < 1e-6).mean()):.2f}",
            "baseline_positive_pct": f"{100.0 * float(base_positive.mean()):.2f}",
            "variant_positive_pct": f"{100.0 * float(variant_positive.mean()):.2f}",
            "flip_neg_to_pos": int((~base_positive & variant_positive).sum()),
            "flip_pos_to_neg": int((base_positive & ~variant_positive).sum()),
        })
    write_tsv(args.output_dir / "shared_frame_delta.tsv", delta_rows)

    # --- 5b. shared frames whose speaking decision flipped ---
    flip_rows = []
    for key in shared_keys:
        base_logit = baseline[key]["logit"]
        variant_logit = variant[key]["logit"]
        if (base_logit >= 0) == (variant_logit >= 0):
            continue
        flip_rows.append({
            "occupant_id": key[0], "video_frame_index": key[1],
            "video_time_s": f"{variant[key]['time_s']:.3f}",
            "direction": "neg_to_pos" if variant_logit >= 0 else "pos_to_neg",
            "baseline_logit": f"{base_logit:.4f}", "variant_logit": f"{variant_logit:.4f}",
            "delta": f"{variant_logit - base_logit:.4f}",
            "baseline_face_track_id": baseline[key]["face_track_id"],
            "variant_face_track_id": variant[key]["face_track_id"],
            "same_face_track": str(baseline[key]["face_track_id"] == variant[key]["face_track_id"]).lower(),
        })
    write_tsv(args.output_dir / "shared_frame_flips.tsv", flip_rows)

    flip_segment_rows = []
    for (occupant, direction), group in sorted(
            _group_by(flip_rows, lambda row: (row["occupant_id"], row["direction"])).items()):
        items = sorted(({"frame": row["video_frame_index"], "time_s": float(row["video_time_s"]),
                         "delta": float(row["delta"])} for row in group), key=lambda item: item["frame"])
        for segment in merge_segments(items, args.gap_tolerance):
            deltas = np.asarray([item["delta"] for item in segment], dtype=float)
            flip_segment_rows.append({
                "occupant_id": occupant, "direction": direction, "n_frames": len(segment),
                "start_s": f"{segment[0]['time_s']:.3f}", "end_s": f"{segment[-1]['time_s']:.3f}",
                "duration_s": f"{segment[-1]['time_s'] - segment[0]['time_s']:.3f}",
                "mean_delta": f"{deltas.mean():.4f}", "max_abs_delta": f"{np.abs(deltas).max():.4f}",
            })
    flip_segment_rows.sort(key=lambda row: -row["n_frames"])
    write_tsv(args.output_dir / "shared_frame_flip_segments.tsv", flip_segment_rows)

    # Largest magnitude shifts among shared frames, flipped or not.
    largest_delta_rows = sorted(
        ({"occupant_id": key[0], "video_frame_index": key[1],
          "video_time_s": f"{variant[key]['time_s']:.3f}",
          "baseline_logit": f"{baseline[key]['logit']:.4f}",
          "variant_logit": f"{variant[key]['logit']:.4f}",
          "delta": f"{variant[key]['logit'] - baseline[key]['logit']:.4f}"} for key in shared_keys),
        key=lambda row: -abs(float(row["delta"])))[:args.top_segments]
    write_tsv(args.output_dir / "shared_frame_largest_delta.tsv", largest_delta_rows)

    # --- 6. person_track_status of the variant-only frames ---
    status_rows = []
    for occupant in occupants:
        variant_only_status = Counter(variant[key]["person_track_status"]
                                      for key in variant_only_keys if key[0] == occupant)
        shared_status = Counter(variant[key]["person_track_status"]
                                for key in shared_keys if key[0] == occupant)
        for status in sorted(set(variant_only_status) | set(shared_status)):
            status_rows.append({
                "occupant_id": occupant, "person_track_status": status,
                "variant_only_n": variant_only_status.get(status, 0),
                "variant_only_pct": f"{100.0 * variant_only_status.get(status, 0) / max(sum(variant_only_status.values()), 1):.2f}",
                "shared_n": shared_status.get(status, 0),
                "shared_pct": f"{100.0 * shared_status.get(status, 0) / max(sum(shared_status.values()), 1):.2f}",
            })
    write_tsv(args.output_dir / "variant_only_track_status.tsv", status_rows)

    # --- report ---
    top_segments = segment_rows[:args.top_segments]
    total_variant_only_frames = sum(row["n_frames"] for row in segment_rows)
    lines = [
        f"# ASD 帧集合差集：{args.variant_name} vs {args.baseline_name}",
        "",
        f"- baseline: `{args.baseline}`（{len(baseline)} 帧，重复键 {baseline_duplicates}）",
        f"- variant:  `{args.variant}`（{len(variant)} 帧，重复键 {variant_duplicates}）",
        f"- 键为 `(occupant_id, video_frame_index)`；同键多行时取 logit 最大者。",
        f"- 段合并容差 {args.gap_tolerance} 帧（源视频 30 fps、ASD 25 fps，正常间隔已是 1–2 帧）。",
        "",
        "## 1. 帧集合规模",
        "",
        markdown_table(counts_rows, ["occupant_id", "baseline_rows", "variant_rows", "delta_rows",
                                     "shared", "variant_only", "baseline_only"]),
        "",
        "## 2. logit 分布",
        "",
        markdown_table(distribution_rows, ["set", "n", "positive_pct", "mean", "std",
                                           "min", "p5", "p25", "median", "p75", "p95", "max"]),
        "",
        "判据：新增帧若只是安静时段，其分布应与共有帧的负半部相似；若模型在难帧上崩掉，"
        "应出现明显更左的重尾（p5/min 显著更低、median 显著更负）。",
        "",
        "## 3. logit 直方图（新增帧 vs 共有帧，均取 variant 侧）",
        "",
        markdown_table([row for row in histogram_rows if int(row["variant_only_n"]) or int(row["shared_n"])],
                       ["bin_low", "bin_high", "variant_only_n", "variant_only_pct", "shared_n", "shared_pct"]),
        "",
        "## 4. 新增帧的时间聚集性",
        "",
        f"共 {len(segment_rows)} 段、{total_variant_only_frames} 帧。最长 {len(top_segments)} 段：",
        "",
        markdown_table(top_segments, ["occupant_id", "n_frames", "start_s", "end_s", "duration_s",
                                      "mean_logit", "max_logit", "positive_pct", "face_track_ids"]),
        "",
        "判据：少数几段长区间 → 该乘员那几段大概率确实沉默；碎散分布在原有说话段周围 → "
        "更像逐帧漏检被补回，此时仍全负则偏负嫌疑大。上表 `start_s`/`end_s` 可直接用于人工核验取点。",
        "",
        "## 5. 共有帧的逐帧 logit 差（同帧、不同裁剪框）",
        "",
        markdown_table(delta_rows, ["occupant_id", "n_shared", "mean_delta", "median_delta",
                                    "mean_abs_delta", "identical_pct", "baseline_positive_pct",
                                    "variant_positive_pct", "flip_neg_to_pos", "flip_pos_to_neg"]),
        "",
        "帧集合完全相同的乘员上，这里的非零差异只可能来自裁剪框的位置与尺寸。",
        "",
        "## 5b. 两边都检出人脸、但说话判定翻转的帧",
        "",
        f"共 {len(flip_rows)} 帧翻转（占共有帧 "
        f"{100.0 * len(flip_rows) / max(len(shared_keys), 1):.2f}%），合并为 {len(flip_segment_rows)} 段。"
        f"最长 {min(args.top_segments, len(flip_segment_rows))} 段：",
        "",
        markdown_table(flip_segment_rows[:args.top_segments],
                       ["occupant_id", "direction", "n_frames", "start_s", "end_s", "duration_s",
                        "mean_delta", "max_abs_delta"]),
        "",
        "逐帧清单见 `shared_frame_flips.tsv`（含两侧 logit、两侧 face_track_id 与是否同一条轨迹）。"
        "这一组是同一帧、同一个人、两边都检到脸，判定却不同——差异只能来自裁剪框，"
        "是「框质量影响 ASD」最干净的证据，也最值得人工核验：`start_s` 直接拿去对 overlay。",
        "",
        f"绝对差最大的 {len(largest_delta_rows)} 帧（不限于翻转）见 `shared_frame_largest_delta.tsv`。",
        "",
        "## 6. 新增帧的 person_track_status",
        "",
        markdown_table(status_rows, ["occupant_id", "person_track_status", "variant_only_n",
                                     "variant_only_pct", "shared_n", "shared_pct"]),
        "",
        "`detected` 表示 YOLO 在该帧有硬证据；新增帧若集中在插值帧上，说明那些时段人本就被遮挡。",
        "",
    ]
    (args.output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"shared={len(shared_keys)} variant_only={len(variant_only_keys)} "
          f"baseline_only={len(baseline_only_keys)} segments={len(segment_rows)}")
    print(f"flips={len(flip_rows)} in {len(flip_segment_rows)} segments")
    print(f"Wrote report.md and 9 TSVs to {args.output_dir}")


if __name__ == "__main__":
    main()
