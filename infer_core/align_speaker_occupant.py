#!/usr/bin/env python3
"""Concise speaker -> occupant -> text alignment.

This is the inference-only rewrite of ASD_0828.py. It supports two modes:
1) run Qwen3-ASR + ForcedAligner inline;
2) consume a cached chars TSV produced by transcribe_chars.py for parallel runs.
"""
from __future__ import annotations

import argparse
import csv
import os
import math
from statistics import median
import time
from collections import defaultdict
from pathlib import Path

try:
    from .intervals import intersect, merge_intervals, total_len
except ImportError:  # allow direct execution by file path
    from intervals import intersect, merge_intervals, total_len

LOGIT_THRESHOLD = 0.0


def patch_qwen_processor_use_fast_false() -> None:
    """Force Qwen tokenizer/processor to use the slow tokenizer.

    Some local Qwen3-ASR tokenizer files fail when Transformers tries to build
    a fast tokenizer (BPE token out of vocabulary, e.g. `ĠHuawei`).  The slow
    tokenizer is valid for this model and matches previous successful runs.
    """
    import transformers
    import qwen_asr.inference.qwen3_asr as qwen3_asr

    original = transformers.AutoProcessor.from_pretrained
    if getattr(original, "_resident_slow_processor", False):
        return

    def patched(*args, **kwargs):
        kwargs.setdefault('use_fast', False)
        return original(*args, **kwargs)

    patched._resident_slow_processor = True
    transformers.AutoProcessor.from_pretrained = patched
    qwen3_asr.AutoProcessor.from_pretrained = patched
CHAR_MERGE_GAP = 0.1

def append_infer_time(node_id: str, node_name: str, model_name: str, start_ts: float, output_path: str = '', status: str = 'ok', note: str = '') -> None:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Align diarization speakers to visual occupants and ASR text.")
    parser.add_argument("--audio", required=True, help="input audio/video for Qwen3-ASR")
    parser.add_argument("--segments", required=True, help="speaker diarization TSV with speaker,time_range")
    parser.add_argument("--asd-dir", required=True, help="directory containing person_asd_scores.tsv")
    parser.add_argument("--out-dir", required=True, help="output directory")
    parser.add_argument("--chars-tsv", default=None, help="optional cached ASR char TSV: start_s,end_s,text")
    parser.add_argument("--write-chars-tsv", default=None, help="optional path to save inline ASR chars")
    parser.add_argument("--asr-model", default="Qwen3-ASR-1.7B")
    parser.add_argument("--aligner-model", default="Qwen3-ForcedAligner-0.6B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    return parser.parse_args()


def torch_dtype(name: str):
    import torch
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def transcribe_chars(audio: str, asr_model: str, aligner_model: str, device: str, dtype_name: str) -> list[tuple[float, float, str]]:
    from qwen_asr import Qwen3ASRModel

    patch_qwen_processor_use_fast_false()
    dtype = torch_dtype(dtype_name)
    load_start = time.time()
    model = Qwen3ASRModel.from_pretrained(
        asr_model,
        dtype=dtype,
        device_map=device,
        max_inference_batch_size=32,
        max_new_tokens=256,
        forced_aligner=aligner_model,
        forced_aligner_kwargs={"dtype": dtype, "device_map": device},
    )
    infer_start = time.time()
    results = model.transcribe(audio=[audio], language=["Chinese"], return_time_stamps=True)
    append_infer_time('M5', 'asr_and_forced_alignment', f'{asr_model}+{aligner_model}', infer_start, note='model load excluded; includes ASR decode and forced alignment')
    chars: list[tuple[float, float, str]] = []
    for result in results:
        ts = result.time_stamps
        items = ts.items if hasattr(ts, "items") else list(ts)
        for item in items:
            text = item.text
            if text.startswith("<|"):
                continue
            chars.append((float(item.start_time), float(item.end_time), text))
    return sorted(chars, key=lambda item: (item[0], item[1]))


def write_chars(path: Path, chars: list[tuple[float, float, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["start_s", "end_s", "text"])
        for start, end, text in chars:
            writer.writerow([f"{start:.6f}", f"{end:.6f}", text])


def read_chars(path: Path) -> list[tuple[float, float, str]]:
    chars: list[tuple[float, float, str]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            chars.append((float(row["start_s"]), float(row["end_s"]), row["text"]))
    return sorted(chars, key=lambda item: (item[0], item[1]))


def get_chars(args: argparse.Namespace) -> list[tuple[float, float, str]]:
    if args.chars_tsv:
        return read_chars(Path(args.chars_tsv))
    chars = transcribe_chars(args.audio, args.asr_model, args.aligner_model, args.device, args.dtype)
    if args.write_chars_tsv:
        write_chars(Path(args.write_chars_tsv), chars)
    return chars


def load_segments(path: Path):
    by_speaker: dict[str, list[tuple[float, float]]] = defaultdict(list)
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            start, end = row["time_range"].replace("s", "").split(" -> ")
            s, e = float(start), float(end)
            if not math.isfinite(s) or not math.isfinite(e) or e <= s or s < 0:
                raise ValueError(f"Invalid diarization interval: {row['time_range']}")
            by_speaker[row["speaker"]].append((s, e))
            rows.append((row["speaker"], row["time_range"], s, e))
    return {speaker: merge_intervals(spans) for speaker, spans in by_speaker.items()}, rows


def load_asd_scores(path: Path):
    data: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    timestamps = set()
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            t, logit = float(row["video_time_s"]), float(row["asd_logit"])
            if not math.isfinite(t) or not math.isfinite(logit):
                raise ValueError("ASD timestamps and logits must be finite")
            data[row["occupant_id"]].append((t, logit, row["person_track_status"]))
            timestamps.add(t)
    times = sorted(timestamps)
    deltas = [b - a for a, b in zip(times, times[1:]) if b > a]
    fps = 1.0 / median(deltas) if deltas else 25.0
    for frames in data.values():
        frames.sort(key=lambda frame: frame[0])
    return dict(data), fps


def build_units(chars: list[tuple[float, float, str]]):
    """Merge zero-length characters into a single neighboring unit when unambiguous."""
    n = len(chars)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i, (start, end, _) in enumerate(chars):
        if start != end:
            continue
        prev = chars[i - 1] if i > 0 else None
        nxt = chars[i + 1] if i + 1 < n else None
        prev_match = prev is not None and prev[1] == end
        next_match = nxt is not None and nxt[0] == end
        if prev_match and not next_match:
            union(i, i - 1)
        elif next_match and not prev_match:
            union(i, i + 1)

    groups: dict[int, list[tuple[float, float, str]]] = defaultdict(list)
    for i, item in enumerate(chars):
        groups[find(i)].append(item)
    return [((items[0][0], items[-1][1]), "".join(text for _, _, text in items)) for _, items in sorted(groups.items())]


def text_in_range(units, start: float, end: float) -> str:
    return "".join(text for (unit_start, unit_end), text in units if start <= (unit_start + unit_end) / 2 < end)


def greedy_assignment(coverage: dict[str, dict[str, float]]) -> dict[str, str]:
    taken: set[str] = set()
    assignment: dict[str, str] = {}
    for speaker in sorted(coverage, key=lambda s: (-max(coverage[s].values(), default=0.0), s)):
        ranked = sorted(coverage[speaker].items(), key=lambda item: (-item[1], item[0]))
        occupant = next((candidate for candidate, score in ranked
                         if score > 0 and candidate not in taken), "(none)")
        assignment[speaker] = occupant
        if occupant != "(none)":
            taken.add(occupant)
    return assignment


def align(args: argparse.Namespace) -> Path:
    segments, segment_rows = load_segments(Path(args.segments))
    chars = get_chars(args)
    units = build_units(chars)
    asr_speech = merge_intervals([(s, e) for s, e, _ in chars], CHAR_MERGE_GAP)

    asd_data, fps = load_asd_scores(Path(args.asd_dir) / "person_asd_scores.tsv")
    frame_width = 1.0 / fps
    occupant_active = {
        occupant: merge_intervals((t, t + frame_width) for t, logit, _ in frames if logit > LOGIT_THRESHOLD)
        for occupant, frames in asd_data.items()
    }
    speaker_speech = {speaker: merge_intervals(intersect(intervals, asr_speech)) for speaker, intervals in segments.items()}
    coverage = {}
    for speaker, speech in speaker_speech.items():
        speech_len = total_len(speech)
        coverage[speaker] = {
            occupant: (total_len(intersect(speech, active)) / speech_len if speech_len > 0 else 0.0)
            for occupant, active in occupant_active.items()
        }
    assignment = greedy_assignment(coverage)

    non_empty_segments = []
    for row_id, (speaker, _time_range, start, end) in enumerate(segment_rows):
        if text_in_range(units, start, end):
            non_empty_segments.append((row_id, start, end, speaker))

    edges = sorted(set(point for row in non_empty_segments for point in (row[1], row[2])))
    atomic = []
    for start, end in zip(edges, edges[1:]):
        if end <= start:
            continue
        active = frozenset(i for i, (_, s, e, _) in enumerate(non_empty_segments) if s <= start and e >= end)
        if not active:
            continue
        if atomic and atomic[-1][2] == active and atomic[-1][1] == start:
            atomic[-1] = (atomic[-1][0], end, active)
        else:
            atomic.append((start, end, active))

    out_rows = []
    for start, end, active in atomic:
        if len(active) == 1:
            idx = next(iter(active))
            speaker = non_empty_segments[idx][3]
            occupant = assignment[speaker]
        else:
            speaker = "/".join(sorted({non_empty_segments[idx][3] for idx in active}))
            candidate_occupants = sorted({assignment[non_empty_segments[idx][3]] for idx in active})
            peaks = []
            for occupant_id in candidate_occupants:
                vals = [logit for t, logit, _ in asd_data.get(occupant_id, []) if start <= t < end]
                if vals and max(vals) > LOGIT_THRESHOLD:
                    peaks.append((occupant_id, max(vals)))
            occupant = max(peaks, key=lambda item: item[1])[0] if peaks else "(none)"
        text = text_in_range(units, start, end)
        if text:
            out_rows.append((start, end, speaker, occupant, text))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "speaker_occupant_overlap_detail.tsv"
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["time_range", "speaker", "occupant_id", "asr_text"])
        for start, end, speaker, occupant, text in sorted(out_rows, key=lambda row: row[0]):
            writer.writerow([f"{start:.2f}s -> {end:.2f}s", speaker, occupant, text])

    print(f"Qwen chars: {len(chars)}")
    print("mapping: " + ", ".join(f"{speaker}->{assignment[speaker]}" for speaker in sorted(assignment)))
    print(f"wrote {len(out_rows)} rows -> {out_path}")
    return out_path


def main() -> None:
    align(parse_args())


if __name__ == "__main__":
    main()
