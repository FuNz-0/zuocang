"""Phase 0: quantify the degradation of funz_test as seen by the LR-ASD pipeline.

Read-only. Consumes an existing pipeline output dir (pyframes + pywork/tracks.pckl
+ pycrop) and reports:
  A. face box size distribution -> upsample factor into the 224x224 ASD crop
  B. frame-level degradation (blur, noise, exposure, colour/IR, JPEG size)
  C. the actual 112x112 tensor the ASD visual branch sees

Usage: python phase0_degradation.py <pipeline_dir> [--stride N] [--json out.json]
"""
import argparse
import glob
import json
import os
import pickle
import sys

import cv2
import numpy as np

CROP_SCALE = 0.40          # Columbia_test.py --cropScale
CROP_SIDE_MULT = 2 + 2 * CROP_SCALE   # crop region side = 2.8 * s
ASD_RESIZE = 224           # crop_video writes 224x224
ASD_INPUT = 112            # evaluate_network centre-crops 112x112


def pct(a, ps=(1, 5, 25, 50, 75, 95, 99)):
    a = np.asarray(a, dtype=np.float64)
    return {f"p{p}": round(float(np.percentile(a, p)), 2) for p in ps}


def noise_sigma(gray):
    """Immerkaer (1996) fast noise variance estimate."""
    h, w = gray.shape
    if h < 3 or w < 3:
        return float("nan")
    m = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(gray.astype(np.float64), -1, m)
    # drop the 1px border, which filter2D fills by replication
    conv = conv[1:-1, 1:-1]
    return float(np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (6.0 * conv.size))


def sharpness(gray):
    """Laplacian variance, plus a contrast-normalised variant.

    Raw Laplacian variance scales with local contrast, so a dark or flat patch
    looks 'blurry' even when it is in focus. The normalised form divides it out.
    """
    g = gray.astype(np.float64)
    lap = cv2.Laplacian(g, cv2.CV_64F)
    lv = float(lap.var())
    denom = float(g.var()) + 1e-6
    return lv, lv / denom


def analyse_frames(pyframes, stride):
    flist = sorted(glob.glob(os.path.join(pyframes, "*.jpg")))
    if not flist:
        sys.exit(f"no frames under {pyframes}")
    sel = flist[::stride]
    rows = []
    for f in sel:
        img = cv2.imread(f)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lv, lvn = sharpness(gray)
        b, g, r = img[:, :, 0].astype(np.int16), img[:, :, 1].astype(np.int16), img[:, :, 2].astype(np.int16)
        # mean abs channel spread: ~0 means the frame is effectively greyscale (IR)
        chroma = float(np.mean((np.abs(b - g) + np.abs(r - g)) / 2.0))
        rows.append(dict(
            file=os.path.basename(f), bytes=os.path.getsize(f),
            mean=float(gray.mean()), std=float(gray.std()),
            lap_var=lv, lap_var_norm=lvn,
            noise_sigma=noise_sigma(gray), chroma=chroma,
            clip_low=float((gray < 16).mean()), clip_high=float((gray > 239).mean()),
        ))
    h, w = cv2.imread(flist[0]).shape[:2]
    return flist, sel, rows, (w, h)


def analyse_tracks(tracks, flist, stride):
    """Face box size + per-face sharpness/noise, sampled on the same stride."""
    per_track = []
    all_s, all_upf = [], []
    face_rows = []
    for ti, t in enumerate(tracks):
        s = np.asarray(t["proc_track"]["s"], dtype=np.float64)
        frames = np.asarray(t["track"]["frame"])
        bbox = np.asarray(t["track"]["bbox"], dtype=np.float64)
        bw = bbox[:, 2] - bbox[:, 0]
        bh = bbox[:, 3] - bbox[:, 1]
        crop_side = CROP_SIDE_MULT * s
        upf = ASD_RESIZE / np.maximum(crop_side, 1e-6)
        all_s.append(s)
        all_upf.append(upf)
        per_track.append(dict(
            track=ti, n_frames=int(len(frames)),
            frame_first=int(frames[0]), frame_last=int(frames[-1]),
            box_w=pct(bw, (5, 50, 95)), box_h=pct(bh, (5, 50, 95)),
            s=pct(s, (5, 50, 95)),
            crop_side_px=pct(crop_side, (5, 50, 95)),
            upsample_factor=pct(upf, (5, 50, 95)),
            frac_upsampled=round(float((upf > 1.0).mean()), 4),
        ))
        # sample real face patches for blur/noise at native resolution
        for i in range(0, len(frames), stride):
            fi = int(frames[i])
            if fi >= len(flist):
                continue
            img = cv2.imread(flist[fi])
            if img is None:
                continue
            H, W = img.shape[:2]
            x0 = int(max(bbox[i, 0], 0)); y0 = int(max(bbox[i, 1], 0))
            x1 = int(min(bbox[i, 2], W)); y1 = int(min(bbox[i, 3], H))
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            patch = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            lv, lvn = sharpness(patch)
            face_rows.append(dict(track=ti, frame=fi, side=int(min(x1 - x0, y1 - y0)),
                                  lap_var=lv, lap_var_norm=lvn,
                                  noise_sigma=noise_sigma(patch),
                                  mean=float(patch.mean())))
    return per_track, np.concatenate(all_s), np.concatenate(all_upf), face_rows


def analyse_crops(pycrop, stride):
    """Measure the 112x112 centre crop that the ASD visual branch actually reads."""
    out = []
    for avi in sorted(glob.glob(os.path.join(pycrop, "*.avi"))):
        cap = cv2.VideoCapture(avi)
        lvs, lvns, sigs, n = [], [], [], 0
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0 and frame is not None:
                g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                o = (ASD_RESIZE - ASD_INPUT) // 2
                c = g[o:o + ASD_INPUT, o:o + ASD_INPUT]
                lv, lvn = sharpness(c)
                lvs.append(lv); lvns.append(lvn); sigs.append(noise_sigma(c))
                n += 1
            idx += 1
        cap.release()
        if n:
            out.append(dict(crop=os.path.basename(avi), n_sampled=n, n_frames=idx,
                            lap_var=round(float(np.mean(lvs)), 2),
                            lap_var_norm=round(float(np.mean(lvns)), 4),
                            noise_sigma=round(float(np.mean(sigs)), 3)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pipeline_dir")
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    lr = os.path.join(a.pipeline_dir, "lr_asd")
    if not os.path.isdir(lr):
        lr = a.pipeline_dir
    pyframes = os.path.join(lr, "pyframes")
    pycrop = os.path.join(lr, "pycrop")
    tracks = pickle.load(open(os.path.join(lr, "pywork", "tracks.pckl"), "rb"))

    flist, sel, frows, (W, H) = analyse_frames(pyframes, a.stride)
    per_track, all_s, all_upf, face_rows = analyse_tracks(tracks, flist, a.stride)
    crops = analyse_crops(pycrop, a.stride)

    def col(rows, k):
        return np.array([r[k] for r in rows], dtype=np.float64)

    rep = dict(
        source=dict(pipeline_dir=a.pipeline_dir, stride=a.stride,
                    resolution=[W, H], n_frames=len(flist), n_sampled=len(sel),
                    n_tracks=len(tracks), crop_scale=CROP_SCALE),
        A_face_size=dict(
            note="upsample_factor = 224 / (2.8*s); >1 means crop_video is enlarging",
            s_halfbox_px=pct(all_s), face_box_px=pct(2 * all_s),
            upsample_factor=pct(all_upf),
            frac_person_frames_upsampled=round(float((all_upf > 1.0).mean()), 4),
            n_person_frames=int(all_s.size),
            per_track=per_track,
        ),
        B_frame_quality=dict(
            jpeg_bytes=pct(col(frows, "bytes")),
            luma_mean=pct(col(frows, "mean")), luma_std=pct(col(frows, "std")),
            lap_var=pct(col(frows, "lap_var")),
            lap_var_norm=pct(col(frows, "lap_var_norm")),
            noise_sigma=pct(col(frows, "noise_sigma")),
            chroma_spread=pct(col(frows, "chroma")),
            frac_frames_greyscale_like=round(float((col(frows, "chroma") < 2.0).mean()), 4),
            clip_low=pct(col(frows, "clip_low")), clip_high=pct(col(frows, "clip_high")),
        ),
        B2_face_patch_quality=dict(
            n_patches=len(face_rows),
            side_px=pct(col(face_rows, "side")),
            lap_var=pct(col(face_rows, "lap_var")),
            lap_var_norm=pct(col(face_rows, "lap_var_norm")),
            noise_sigma=pct(col(face_rows, "noise_sigma")),
            luma_mean=pct(col(face_rows, "mean")),
            per_track={
                str(ti): dict(
                    n=int(sum(1 for r in face_rows if r["track"] == ti)),
                    side_px=pct([r["side"] for r in face_rows if r["track"] == ti], (5, 50, 95)),
                    lap_var_norm=pct([r["lap_var_norm"] for r in face_rows if r["track"] == ti], (5, 50, 95)),
                    noise_sigma=pct([r["noise_sigma"] for r in face_rows if r["track"] == ti], (5, 50, 95)),
                    luma_mean=pct([r["mean"] for r in face_rows if r["track"] == ti], (5, 50, 95)),
                )
                for ti in sorted({r["track"] for r in face_rows})
            },
        ),
        C_asd_input_112=crops,
    )

    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rep, fh, indent=2, ensure_ascii=False)
        print(f"\n[saved] {a.json}", file=sys.stderr)


if __name__ == "__main__":
    main()
