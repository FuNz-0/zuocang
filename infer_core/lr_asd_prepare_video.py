#!/usr/bin/env python3
"""Prepare LR-ASD workspace for one video: video.avi, audio.wav, pyframes."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-video", required=True)
    ap.add_argument("--lr-asd-dir", required=True)
    ap.add_argument("--threads", type=int, default=1)
    return ap.parse_args()


def run(cmd):
    subprocess.run([str(x) for x in cmd], check=True)


def main(args=None):
    args = args or parse_args()
    inp = Path(args.input_video)
    out = Path(args.lr_asd_dir)
    pyavi = out / "pyavi"
    pyframes = out / "pyframes"
    pywork = out / "pywork"
    pycrop = out / "pycrop"
    for d in [pyavi, pyframes, pywork, pycrop]:
        d.mkdir(parents=True, exist_ok=True)
    video_avi = pyavi / "video.avi"
    audio_wav = pyavi / "audio.wav"
    if video_avi.exists() or audio_wav.exists() or any(pyframes.glob("*.jpg")):
        raise FileExistsError(f"refuse to overwrite prepared LR-ASD workspace: {out}")
    run(["ffmpeg", "-y", "-i", inp, "-qscale:v", "2", "-threads", args.threads, "-async", "1", "-r", "25", video_avi, "-loglevel", "panic"])
    run(["ffmpeg", "-y", "-i", video_avi, "-qscale:a", "0", "-ac", "1", "-vn", "-threads", args.threads, "-ar", "16000", audio_wav, "-loglevel", "panic"])
    run(["ffmpeg", "-y", "-i", video_avi, "-qscale:v", "2", "-threads", args.threads, "-f", "image2", pyframes / "%06d.jpg", "-loglevel", "panic"])
    print(f"prepared LR-ASD workspace: {out}")


if __name__ == "__main__":
    main()
