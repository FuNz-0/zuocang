"""Phase 0b: is occupant_2's shadow detail destroyed by the SOURCE, or by the
LR-ASD preprocessing?

For sampled frames of the dark tracks, extract the same face patch from
  (a) pyframes/*.jpg   -- what the pipeline actually fed the detector/cropper
  (b) the source mp4   -- decoded losslessly at the same timestamp
and compare recoverable shadow detail.

If (b) >> (a): the fix is free (change the preprocessing, no model needed).
If (b) ~= (a): the detail is gone at capture/encode time -> needs enhancement.

Usage: python phase0_shadow.py <pipeline_dir> <source_mp4> [--tracks 2,4] [--n 16]
"""
import argparse
import glob
import json
import os
import pickle
import subprocess
import tempfile

import cv2
import numpy as np


def levels(patch):
    """How many distinct luma values actually survive in the patch."""
    return int(np.unique(patch).size)


def detail(patch):
    """Raw Laplacian variance -- absolute high-frequency energy."""
    return float(cv2.Laplacian(patch.astype(np.float64), cv2.CV_64F).var())


def lift_gamma(patch, gamma=0.45):
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(patch, lut)


def lift_clahe(patch):
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(patch)


def measure(patch):
    """Detail now, and detail after a purely tonal lift (no new information).

    A tonal lift cannot invent detail -- it only rescales what is there. So the
    gain tells us how much real signal is hiding in the crushed shadows.
    """
    return dict(
        luma_mean=round(float(patch.mean()), 2),
        luma_std=round(float(patch.std()), 2),
        distinct_levels=levels(patch),
        frac_below_16=round(float((patch < 16).mean()), 4),
        detail_raw=round(detail(patch), 3),
        detail_gamma=round(detail(lift_gamma(patch)), 3),
        detail_clahe=round(detail(lift_clahe(patch)), 3),
    )


def extract_source_frame(src, t, tmpdir, tag):
    """Decode one frame from the source at time t, lossless PNG."""
    out = os.path.join(tmpdir, f"{tag}.png")
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.4f}", "-i", src,
           "-frames:v", "1", "-pix_fmt", "rgb24", out]
    if subprocess.call(cmd) != 0 or not os.path.exists(out):
        return None
    img = cv2.imread(out)
    os.remove(out)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pipeline_dir")
    ap.add_argument("source_mp4")
    ap.add_argument("--tracks", default="2,4")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--fps", type=float, default=25.0, help="pipeline fps")
    a = ap.parse_args()

    lr = os.path.join(a.pipeline_dir, "lr_asd")
    flist = sorted(glob.glob(os.path.join(lr, "pyframes", "*.jpg")))
    tracks = pickle.load(open(os.path.join(lr, "pywork", "tracks.pckl"), "rb"))
    want = [int(x) for x in a.tracks.split(",")]

    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        for ti in want:
            t = tracks[ti]
            frames = np.asarray(t["track"]["frame"])
            bbox = np.asarray(t["track"]["bbox"], dtype=np.float64)
            step = max(1, len(frames) // a.n)
            rows_pipe, rows_src, deltas = [], [], []
            for i in range(0, len(frames), step):
                fi = int(frames[i])
                if fi >= len(flist):
                    continue
                pipe_img = cv2.imread(flist[fi])
                src_img = extract_source_frame(a.source_mp4, fi / a.fps, tmp, f"t{ti}f{fi}")
                if pipe_img is None or src_img is None:
                    continue
                if src_img.shape[:2] != pipe_img.shape[:2]:
                    src_img = cv2.resize(src_img, (pipe_img.shape[1], pipe_img.shape[0]))
                H, W = pipe_img.shape[:2]
                x0, y0 = int(max(bbox[i, 0], 0)), int(max(bbox[i, 1], 0))
                x1, y1 = int(min(bbox[i, 2], W)), int(min(bbox[i, 3], H))
                if x1 - x0 < 8 or y1 - y0 < 8:
                    continue
                pp = cv2.cvtColor(pipe_img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                sp = cv2.cvtColor(src_img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                mp_, ms = measure(pp), measure(sp)
                rows_pipe.append(mp_)
                rows_src.append(ms)
                deltas.append(ms["detail_gamma"] - mp_["detail_gamma"])

            def agg(rows, k):
                return round(float(np.median([r[k] for r in rows])), 3) if rows else None

            report[f"track_{ti}"] = dict(
                n_sampled=len(rows_pipe),
                pipeline={k: agg(rows_pipe, k) for k in rows_pipe[0]} if rows_pipe else {},
                source={k: agg(rows_src, k) for k in rows_src[0]} if rows_src else {},
                median_detail_gamma_gain_source_over_pipeline=round(float(np.median(deltas)), 3) if deltas else None,
            )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
