#!/usr/bin/env python3
"""Run Qwen3-ASR + ForcedAligner only and cache character timestamps."""
from __future__ import annotations

import argparse
from pathlib import Path

try:
    from .align_speaker_occupant import transcribe_chars, write_chars
except ImportError:
    from align_speaker_occupant import transcribe_chars, write_chars


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcribe audio/video to cached char-level TSV.")
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True, help="output TSV: start_s,end_s,text")
    parser.add_argument("--asr-model", default="Qwen3-ASR-1.7B")
    parser.add_argument("--aligner-model", default="Qwen3-ForcedAligner-0.6B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    chars = transcribe_chars(args.audio, args.asr_model, args.aligner_model, args.device, args.dtype)
    write_chars(out, chars)
    print(f"wrote {len(chars)} chars -> {out}")


if __name__ == "__main__":
    main()
