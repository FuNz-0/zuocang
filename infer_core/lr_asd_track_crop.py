#!/usr/bin/env python3
"""Run LR-ASD face tracking and crop creation after faces.pckl exists."""
from __future__ import annotations

import argparse
import importlib.util
import os
import pickle
import sys
import tempfile
from pathlib import Path


def load_columbia(root: Path, pipe: Path | None = None):
    lr_root = (pipe or root / "0731-asd-pipeline") / "works/LR-ASD"
    path = lr_root / "Columbia_test.py"
    cwd = os.getcwd()
    os.chdir(lr_root)
    sys_path_added = False
    import sys
    if str(lr_root) not in sys.path:
        sys.path.insert(0, str(lr_root))
        sys_path_added = True
    try:
        spec = importlib.util.spec_from_file_location("columbia_track_crop", path)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        old_argv = sys.argv
        with tempfile.TemporaryDirectory() as tmpdir:
            dummy = Path(tmpdir) / "dummy.mp4"
            dummy.touch()
            sys.argv = [str(path), '--videoFolder', tmpdir, '--videoName', 'dummy']
            try:
                spec.loader.exec_module(mod)
            finally:
                sys.argv = old_argv
    finally:
        os.chdir(cwd)
    return mod


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr-asd-dir", required=True)
    ap.add_argument("--crop-sr", default="none")
    ap.add_argument("--crop-lossless", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--crop-format", choices=["legacy", "features"], default="legacy")
    return ap.parse_args()


def main(args_in=None, col=None):
    args_in = args_in or parse_args()
    root = Path(__file__).resolve().parents[2]
    if col is None:
        col = load_columbia(root, getattr(args_in, "pipe", None))
    lr = Path(args_in.lr_asd_dir)
    pyframes = lr / "pyframes"
    pywork = lr / "pywork"
    pycrop = lr / "pycrop"
    pyavi = lr / "pyavi"
    faces_path = pywork / "faces.pckl"
    tracks_path = pywork / "tracks.pckl"
    if not faces_path.is_file():
        raise FileNotFoundError(faces_path)
    if tracks_path.exists():
        raise FileExistsError(tracks_path)
    with faces_path.open("rb") as handle:
        faces = pickle.load(handle)
    ns = type("Args", (), {})()
    ns.pyframesPath = str(pyframes)
    ns.pyworkPath = str(pywork)
    ns.pycropPath = str(pycrop)
    ns.audioFilePath = str(pyavi / "audio.wav")
    ns.nDataLoaderThread = args_in.threads
    ns.numFailedDet = 10
    ns.minTrack = 10
    ns.minFaceSize = 1
    ns.cropScale = 0.40
    ns.cropSR = args_in.crop_sr
    ns.cropSRModelRoot = ""
    ns.cropSRModelName = ""
    ns.cropSRMinUpf = 0.0
    ns.cropLossless = args_in.crop_lossless
    all_tracks, vid_tracks = [], []
    if len(faces) >= ns.minTrack:
        all_tracks.extend(col.track_shot(ns, faces))
    if getattr(args_in, 'crop_format', 'legacy') == 'features':
        try:
            from .cpu_crops import write_features
        except ImportError:
            from cpu_crops import write_features
        vid_tracks = write_features(ns, all_tracks)
    else:
        for idx, track in enumerate(all_tracks):
            vid_tracks.append(col.crop_video(ns, track, str(pycrop / f"{idx:05d}")))
    with tracks_path.open("wb") as handle:
        pickle.dump(vid_tracks, handle)
    print(f"created {len(vid_tracks)} face tracks/crops -> {lr}")


if __name__ == "__main__":
    main()
