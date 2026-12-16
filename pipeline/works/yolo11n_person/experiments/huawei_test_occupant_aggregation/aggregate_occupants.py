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

import numpy as np


GEOMETRY_SCALES = np.array([0.20, 0.15, 0.20, 0.25], dtype=float)
ANCHOR_MERGE_DISTANCE = 0.50


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate YOLO person tracklets into video-specific occupants.")
    parser.add_argument("--tracking-result", type=Path, required=True)
    parser.add_argument("--face-result", type=Path, required=True)
    return parser.parse_args()


def read_tracklets(path, feature_path):
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    features = np.load(feature_path)
    features_by_id = {int(track_id): vector for track_id, vector in zip(features["track_ids"], features["features"])}
    for row in rows:
        row["track_id"] = int(row["track_id"])
        row["frames"] = int(row["frames"])
        row["start_frame"] = int(row["start_frame"])
        row["end_frame"] = int(row["end_frame"])
        row["start_s"] = float(row["start_s"])
        row["end_s"] = float(row["end_s"])
        row["duration_s"] = float(row["duration_s"])
        row["mean_confidence"] = float(row["mean_confidence"])
        row["appearance_samples"] = int(row["appearance_samples"])
        row["feature"] = np.asarray(features_by_id[row["track_id"]], dtype=float)
        row["geometry"] = row["feature"][:4]
        row["appearance"] = row["feature"][6:]
    return rows


def geometry_distance(first_geometry, second_geometry):
    return float(np.linalg.norm((first_geometry - second_geometry) / GEOMETRY_SCALES))


def appearance_distance(first_appearance, second_appearance):
    first_norm = float(np.linalg.norm(first_appearance))
    second_norm = float(np.linalg.norm(second_appearance))
    if first_norm == 0 or second_norm == 0:
        return 1.0
    similarity = float(np.dot(first_appearance, second_appearance) / (first_norm * second_norm))
    return max(0.0, 1.0 - similarity)


def find_anchor_groups(anchor_rows):
    adjacency = {row["track_id"]: set() for row in anchor_rows}
    for index, first_row in enumerate(anchor_rows):
        for second_row in anchor_rows[index + 1 :]:
            if geometry_distance(first_row["geometry"], second_row["geometry"]) <= ANCHOR_MERGE_DISTANCE:
                adjacency[first_row["track_id"]].add(second_row["track_id"])
                adjacency[second_row["track_id"]].add(first_row["track_id"])
    groups = []
    visited = set()
    for track_id in adjacency:
        if track_id in visited:
            continue
        stack = [track_id]
        group = []
        visited.add(track_id)
        while stack:
            current = stack.pop()
            group.append(current)
            for neighbor in adjacency[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)
        groups.append(sorted(group))
    return groups


def build_occupants(anchor_groups, rows_by_id):
    occupants = []
    for anchor_ids in anchor_groups:
        anchor_rows = [rows_by_id[track_id] for track_id in anchor_ids]
        weights = np.asarray([row["frames"] for row in anchor_rows], dtype=float)
        geometry = np.average(np.asarray([row["geometry"] for row in anchor_rows]), axis=0, weights=weights)
        appearance = np.average(np.asarray([row["appearance"] for row in anchor_rows]), axis=0, weights=weights)
        occupants.append({"anchor_ids": anchor_ids, "geometry": geometry, "appearance": appearance, "anchor_frames": int(weights.sum())})
    occupants.sort(key=lambda item: item["geometry"][0])
    areas = np.asarray([occupant["geometry"][2] * occupant["geometry"][3] for occupant in occupants])
    median_area = float(np.median(areas))
    for index, occupant in enumerate(occupants, start=1):
        occupant["occupant_id"] = f"occupant_{index}"
        occupant["inferred_depth"] = "rear_candidate" if occupant["geometry"][2] * occupant["geometry"][3] < median_area * 0.65 else "front_candidate"
    return occupants


def assign_tracklets(rows, occupants):
    assignments = []
    anchor_to_occupant = {
        anchor_id: occupant["occupant_id"]
        for occupant in occupants
        for anchor_id in occupant["anchor_ids"]
    }
    for row in rows:
        candidate_scores = []
        for occupant in occupants:
            geometry_score = geometry_distance(row["geometry"], occupant["geometry"])
            appearance_score = appearance_distance(row["appearance"], occupant["appearance"])
            combined_score = 0.75 * geometry_score + 0.25 * appearance_score
            candidate_scores.append((combined_score, geometry_score, appearance_score, occupant["occupant_id"]))
        candidate_scores.sort()
        best_score, best_geometry_score, best_appearance_score, best_occupant = candidate_scores[0]
        second_score = candidate_scores[1][0] if len(candidate_scores) > 1 else float("inf")
        margin = second_score - best_score
        if row["track_id"] in anchor_to_occupant:
            assigned_occupant = anchor_to_occupant[row["track_id"]]
            status = "anchor"
        elif row["duration_s"] < 0.5 and row["mean_confidence"] < 0.35:
            assigned_occupant = ""
            status = "noise"
        elif best_score <= 1.50 and margin >= 0.08:
            assigned_occupant = best_occupant
            status = "assigned"
        else:
            assigned_occupant = best_occupant
            status = "review"
        assignments.append({
            "track_id": row["track_id"], "occupant_id": assigned_occupant, "best_candidate": best_occupant,
            "status": status, "combined_distance": best_score, "geometry_distance": best_geometry_score,
            "appearance_distance": best_appearance_score, "margin_to_second": margin,
        })
    return assignments


def read_person_detections(path):
    detections_by_frame = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            detections_by_frame[int(row["frame_index"])].append({
                "track_id": int(row["track_id"]), "x1": float(row["x1"]), "y1": float(row["y1"]),
                "x2": float(row["x2"]), "y2": float(row["y2"]), "confidence": float(row["confidence"]),
            })
    return detections_by_frame


def associate_face_tracks(face_result, detections_by_frame, assignments_by_id):
    with (face_result / "pywork" / "tracks.pckl").open("rb") as handle:
        face_tracks = pickle.load(handle)
    rows = []
    for face_track_id, face_item in enumerate(face_tracks):
        frames = np.asarray(face_item["track"]["frame"], dtype=int)
        boxes = np.asarray(face_item["track"]["bbox"], dtype=float)
        votes = Counter()
        matched_frames = 0
        for frame_index, face_box in zip(frames, boxes):
            person_frame = int(round(frame_index * 30 / 25))
            center_x = (face_box[0] + face_box[2]) / 2
            center_y = (face_box[1] + face_box[3]) / 2
            candidates = []
            for detection in detections_by_frame.get(person_frame, []):
                assignment = assignments_by_id.get(detection["track_id"])
                if assignment is None or assignment["status"] == "noise" or not assignment["occupant_id"]:
                    continue
                if detection["x1"] <= center_x <= detection["x2"] and detection["y1"] <= center_y <= detection["y2"]:
                    area = (detection["x2"] - detection["x1"]) * (detection["y2"] - detection["y1"])
                    candidates.append((area, assignment["occupant_id"]))
            if candidates:
                candidates.sort()
                votes[candidates[0][1]] += 1
                matched_frames += 1
        if votes:
            occupant_id, vote_count = votes.most_common(1)[0]
            vote_fraction = vote_count / matched_frames
        else:
            occupant_id, vote_count, vote_fraction = "", 0, 0.0
        rows.append({
            "face_track_id": face_track_id, "face_frames": len(frames), "start_s": frames[0] / 25,
            "end_s": (frames[-1] + 1) / 25, "matched_frames": matched_frames,
            "match_coverage": matched_frames / len(frames), "occupant_id": occupant_id,
            "vote_count": vote_count, "vote_fraction": vote_fraction, "votes": dict(votes),
        })
    return rows


def write_outputs(result_dir, anchor_threshold, anchor_rows, occupants, assignments, face_rows):
    k_path = result_dir / "k_inference.tsv"
    assignment_path = result_dir / "tracklet_to_occupant.tsv"
    occupant_path = result_dir / "occupant_summary.tsv"
    face_path = result_dir / "face_track_to_occupant.tsv"
    report_path = result_dir / "occupant_aggregation.md"
    metadata_path = result_dir / "occupant_aggregation_metadata.json"
    with k_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["method", "anchor_duration_threshold_s", "anchor_track_ids", "estimated_k", "merge_distance_threshold"])
        writer.writerow(["long_stable_tracklets_with_geometry_merge", f"{anchor_threshold:.3f}", ",".join(str(row["track_id"]) for row in anchor_rows), len(occupants), ANCHOR_MERGE_DISTANCE])
    with assignment_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(assignments[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(assignments)
    assignments_by_occupant = defaultdict(list)
    for assignment in assignments:
        if assignment["occupant_id"]:
            assignments_by_occupant[assignment["occupant_id"]].append(assignment)
    with occupant_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["occupant_id", "inferred_depth", "anchor_track_ids", "anchor_frames", "center_x_norm", "center_y_norm", "width_norm", "height_norm", "assigned_tracklets", "anchor_tracklets"])
        for occupant in occupants:
            occupant_assignments = assignments_by_occupant[occupant["occupant_id"]]
            anchor_count = sum(assignment["status"] == "anchor" for assignment in occupant_assignments)
            geometry = occupant["geometry"]
            writer.writerow([
                occupant["occupant_id"], occupant["inferred_depth"], ",".join(map(str, occupant["anchor_ids"])), occupant["anchor_frames"],
                f"{geometry[0]:.6f}", f"{geometry[1]:.6f}", f"{geometry[2]:.6f}", f"{geometry[3]:.6f}",
                len(occupant_assignments), anchor_count,
            ])
    with face_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["face_track_id", "face_frames", "start_s", "end_s", "matched_frames", "match_coverage", "occupant_id", "vote_count", "vote_fraction", "occupant_votes"])
        for row in face_rows:
            writer.writerow([
                row["face_track_id"], row["face_frames"], f"{row['start_s']:.3f}", f"{row['end_s']:.3f}",
                row["matched_frames"], f"{row['match_coverage']:.6f}", row["occupant_id"], row["vote_count"],
                f"{row['vote_fraction']:.6f}", json.dumps(row["votes"], sort_keys=True),
            ])
    status_counts = Counter(assignment["status"] for assignment in assignments)
    face_associated = sum(bool(row["occupant_id"]) for row in face_rows)
    depth_counts = Counter(occupant["inferred_depth"] for occupant in occupants)
    face_groups = defaultdict(list)
    for row in face_rows:
        if row["occupant_id"]:
            face_groups[row["occupant_id"]].append(row["face_track_id"])
    lines = [
        "# Video-Specific Occupant Aggregation",
        "",
        "## Estimated Occupant Count",
        "",
        f"- Stable-anchor duration threshold: {anchor_threshold:.2f} s (one third of this video).",
        f"- Stable anchor track IDs: {', '.join(str(row['track_id']) for row in anchor_rows)}.",
        f"- Estimated persistent occupants: **K={len(occupants)}**.",
        f"- Inferred depth distribution from relative box area: {depth_counts['front_candidate']} front candidates and {depth_counts['rear_candidate']} rear candidates.",
        "- The estimate merges stable anchors only when their normalized center and box scale are sufficiently similar; no fixed pixel seat regions are used.",
        "",
        "## Occupants",
        "",
        "| Occupant | Inferred depth | Anchor track IDs | Normalized center | Normalized size | Assigned short tracklets |",
        "| --- | --- | --- | --- | --- | ---: |",
    ]
    for occupant in occupants:
        geometry = occupant["geometry"]
        lines.append(
            f"| {occupant['occupant_id']} | {occupant['inferred_depth']} | {', '.join(map(str, occupant['anchor_ids']))} | "
            f"({geometry[0]:.3f}, {geometry[1]:.3f}) | ({geometry[2]:.3f}, {geometry[3]:.3f}) | "
            f"{len(assignments_by_occupant[occupant['occupant_id']])} |")
    lines.extend([
        "",
        "## Assignment Status",
        "",
        f"- Anchor tracklets: {status_counts['anchor']}",
        f"- Automatically assigned short tracklets: {status_counts['assigned']}",
        f"- Review tracklets: {status_counts['review']}",
        f"- Noise tracklets: {status_counts['noise']}",
        f"- LR-ASD face tracks with an occupant association: {face_associated}/{len(face_rows)}",
        "",
        "## LR-ASD Face-Track Crosscheck",
        "",
    ])
    for occupant in occupants:
        lines.append(f"- {occupant['occupant_id']}: face track IDs {', '.join(map(str, face_groups[occupant['occupant_id']]))}.")
    lines.extend([
        "",
        "`occupant_1..occupant_K` are video-local visual classes ordered from left to right by normalized anchor center. They are not verified real-world identities. `review` and `noise` prevent weak detector fragments from artificially increasing K.",
        "`front_candidate` and `rear_candidate` are inferred from relative person-box area inside this video and are not camera-calibrated seat labels.",
    ])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    metadata_path.write_text(json.dumps({
        "estimated_k": len(occupants), "anchor_threshold_seconds": anchor_threshold,
        "anchor_track_ids": [row["track_id"] for row in anchor_rows], "status_counts": dict(status_counts),
        "face_tracks_associated": face_associated, "face_tracks_total": len(face_rows),
        "inferred_depth": {occupant["occupant_id"]: occupant["inferred_depth"] for occupant in occupants},
    }, indent=2) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    tracklets_path = args.tracking_result / "tracklets.tsv"
    features_path = args.tracking_result / "tracklet_features.npz"
    detections_path = args.tracking_result / "person_track_detections.tsv"
    metadata_path = args.tracking_result / "tracking_metadata.json"
    for path in (tracklets_path, features_path, detections_path, metadata_path, args.face_result / "pywork" / "tracks.pckl"):
        if not path.is_file():
            raise FileNotFoundError(path)
    rows = read_tracklets(tracklets_path, features_path)
    rows_by_id = {row["track_id"]: row for row in rows}
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    video_duration = metadata["frames_processed"] / metadata["frame_rate"]
    anchor_threshold = video_duration / 3
    anchor_rows = [row for row in rows if row["duration_s"] >= anchor_threshold]
    if not anchor_rows:
        raise RuntimeError("No stable anchor tracklets found.")
    anchor_groups = find_anchor_groups(anchor_rows)
    occupants = build_occupants(anchor_groups, rows_by_id)
    assignments = assign_tracklets(rows, occupants)
    assignments_by_id = {assignment["track_id"]: assignment for assignment in assignments}
    detections_by_frame = read_person_detections(detections_path)
    face_rows = associate_face_tracks(args.face_result, detections_by_frame, assignments_by_id)
    write_outputs(args.tracking_result, anchor_threshold, anchor_rows, occupants, assignments, face_rows)
    print(f"Estimated K={len(occupants)} from {len(anchor_rows)} stable anchors and associated {len(face_rows)} face tracks.")


if __name__ == "__main__":
    main()
