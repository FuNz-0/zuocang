#!/usr/bin/env python3
"""Batch Qwen3-ASR + ForcedAligner for many videos with one model load."""
from __future__ import annotations

import argparse
import csv
import os
import math
import time
from pathlib import Path

import torch
from qwen_asr import Qwen3ASRModel


def patch_qwen_processor_use_fast_false() -> None:
    """Force Qwen tokenizer/processor to use the slow tokenizer.

    Some local Qwen3-ASR tokenizer files fail when Transformers tries to build
    a fast tokenizer (BPE token out of vocabulary, e.g. `ĠHuawei`).  The slow
    tokenizer is valid for this model and matches previous successful runs.
    """
    import transformers
    import qwen_asr.inference.qwen3_asr as qwen3_asr

    original = transformers.AutoProcessor.from_pretrained

    def patched(*args, **kwargs):
        kwargs.setdefault('use_fast', False)
        return original(*args, **kwargs)

    transformers.AutoProcessor.from_pretrained = patched
    qwen3_asr.AutoProcessor.from_pretrained = patched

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

try:
    from .align_speaker_occupant import write_chars
except ImportError:
    from align_speaker_occupant import write_chars


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch-transcribe many audio/video files to char TSVs.")
    parser.add_argument("--manifest", required=True, help="TSV/CSV with input_video,chars_tsv")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--asr-model", default="Qwen3-ASR-1.7B")
    parser.add_argument("--aligner-model", default="Qwen3-ForcedAligner-0.6B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    return parser.parse_args()


def dialect(path: Path) -> str:
    return "excel" if path.suffix.lower() == ".csv" else "excel-tab"


def torch_dtype(name: str):
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def read_jobs(path: Path) -> list[tuple[str, Path]]:
    jobs: list[tuple[str, Path]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, dialect=dialect(path)):
            audio = row.get("input_video") or row.get("audio")
            out = row.get("chars_tsv") or row.get("out")
            if not audio or not out:
                raise ValueError("manifest must contain input_video and chars_tsv columns")
            out_path = Path(out)
            if out_path.exists():
                raise FileExistsError(out_path)
            jobs.append((audio, out_path))
    return jobs


def rows_to_chars(result) -> list[tuple[float, float, str]]:
    chars = []
    ts = result.time_stamps
    if ts is None:
        if getattr(result, "text", "").strip():
            raise ValueError("ASR returned text without required timestamps")
        return []
    items = ts.items if hasattr(ts, "items") else list(ts)
    for item in items:
        text = item.text
        if text.startswith("<|"):
            continue
        start, end = float(item.start_time), float(item.end_time)
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end < start:
            raise ValueError("Invalid ASR token timestamp")
        chars.append((start, end, text))
    return sorted(chars, key=lambda item: (item[0], item[1]))


def main(args=None, model=None) -> None:
    args = args or parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    jobs = read_jobs(Path(args.manifest))
    if model is None:
        patch_qwen_processor_use_fast_false()
        dtype = torch_dtype(args.dtype)
        model = Qwen3ASRModel.from_pretrained(
            args.asr_model,
            dtype=dtype,
            device_map=args.device,
            max_inference_batch_size=32,
            max_new_tokens=256,
            forced_aligner=args.aligner_model,
            forced_aligner_kwargs={"dtype": dtype, "device_map": args.device},
        )
    total = 0
    batch_infer_start = time.time()
    for offset in range(0, len(jobs), args.batch_size):
        chunk = jobs[offset:offset + args.batch_size]
        audios = [audio for audio, _ in chunk]
        results = model.transcribe(audio=audios, language=["Chinese"] * len(audios), return_time_stamps=True)
        if len(results) != len(chunk):
            raise RuntimeError(f"expected {len(chunk)} ASR results, got {len(results)}")
        for result, (_, out_path) in zip(results, chunk):
            chars = rows_to_chars(result)
            write_chars(out_path, chars)
            total += len(chars)
            print(f"wrote {len(chars)} chars -> {out_path}")
    append_infer_time('M5', 'asr_and_forced_alignment_batch', f'{args.asr_model}+{args.aligner_model}', batch_infer_start, str(Path(args.manifest)), note=f'batch_size={args.batch_size}; files={len(jobs)}')
    print(f"batch ASR complete: {len(jobs)} files, {total} chars")


if __name__ == "__main__":
    main()
