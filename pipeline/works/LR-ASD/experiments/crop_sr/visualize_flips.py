"""Render the frames where a crop_sr arm flipped the ASD decision.

Two products, answering two different questions:

  crop clips (seg*.mp4)   -- baseline | variant face crops side by side, so you
                             can see what the enhancer did to the pixels.
  context_review.mp4      -- every segment concatenated into one full-scene video
                             with audio, so you can judge who was actually
                             speaking. Deliberately shows the *baseline* inset:
                             if the enhancer hallucinated lip texture, judging
                             ground truth from the enhanced image would be
                             circular.

Flip runs are short -- typically well under two seconds -- so each is padded out
to --min-duration and overlapping ones are merged. The padding is not filler: it
carries real logits from both runs, which is what lets you see whether a flip is
a decision changing or a value already hovering at zero.

Read-only: consumes two pipeline result dirs and one asd_frame_diff output dir,
writes only under --output-dir.
"""

import argparse
import csv
import glob
import os
import pickle
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ASD_FPS = 25.0          # LR-ASD resamples the source to 25 fps
CROP_SIZE = 224         # crop_video output
ASD_INPUT = 112         # evaluate_network reads only this centre region
PANEL = 448             # displayed size of one crop panel
BANNER = 46
FOOTER = 34


def read_tsv(path):
    with open(path, 'r', encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def put(img, text, org, scale=0.6, colour=(235, 235, 235), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def logit_colour(value):
    return (90, 220, 90) if value > 0 else (90, 90, 235)


def apply_gamma(img, gamma):
    if gamma == 1.0:
        return img
    lut = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, lut)


def load_scores(runDir):
    """(occupant, video_frame_index) -> {logit, time, track, asd_frame}.

    `face_frame_index` is the pyframes index, not a position inside the track's
    pycrop clip -- for tracks that start at frame 0 the two coincide, which makes
    the distinction easy to miss. TrackIndex converts it.
    """
    path = os.path.join(runDir, 'person_asd_results', 'person_asd_scores.tsv')
    table = {}
    for row in read_tsv(path):
        logit = float(row['asd_logit'])
        key = (row['occupant_id'], int(row['video_frame_index']))
        # Two face tracks can map to one occupant on the same frame; keep the
        # higher logit, matching how compare_asd_frame_sets resolves duplicates.
        if key in table and table[key]['logit'] >= logit:
            continue
        table[key] = {
            'logit': logit,
            'time': float(row['video_time_s']),
            'track': int(row['face_track_id']),
            'asd_frame': int(row['face_frame_index']),
        }
    return table


class TrackIndex():
    """Maps a pyframes index onto a position inside that track's pycrop clip."""

    def __init__(self, runDir):
        with open(os.path.join(runDir, 'lr_asd', 'pywork', 'tracks.pckl'), 'rb') as handle:
            tracks = pickle.load(handle)
        self.position = []
        self.boxes = []
        for entry in tracks:
            frames = np.asarray(entry['track']['frame'])
            bbox = np.asarray(entry['track']['bbox'], dtype=float)
            self.position.append({int(f): i for i, f in enumerate(frames)})
            self.boxes.append({int(f): bbox[i] for i, f in enumerate(frames)})

    def local(self, trackId, asdFrame):
        if trackId is None or asdFrame is None or trackId >= len(self.position):
            return None
        return self.position[trackId].get(asdFrame)


class ClipReader():
    """Sequential reader for pycrop clips.

    Random seeking into FFV1/mpeg4 AVI is unreliable, so each clip is read once,
    front to back, keeping only the frames some segment asked for.
    """

    def __init__(self, cropDir):
        self.cropDir = cropDir
        self.cache = {}

    def preload(self, wanted):
        for trackId, indices in wanted.items():
            path = os.path.join(self.cropDir, '%05d.avi'%trackId)
            if os.path.isfile(path) == False:
                sys.stderr.write('missing clip: %s\n'%path)
                continue
            need = set(indices)
            store = self.cache.setdefault(trackId, {})
            cap = cv2.VideoCapture(path)
            idx = 0
            while len(store) < len(need):
                ok, frame = cap.read()
                if ok == False:
                    break
                if idx in need:
                    store[idx] = frame
                idx += 1
            cap.release()

    def get(self, trackId, index):
        if trackId is None or index is None:
            return None
        return self.cache.get(trackId, {}).get(index)


def plan_segments(segments, minDuration, padS, limitS):
    """Pad each flip run out to minDuration, then merge the ones that now touch."""
    grown = []
    for seg in segments:
        start = float(seg['start_s'])
        end = float(seg['end_s'])
        centre = (start + end) / 2.0
        half = max(minDuration, end - start) / 2.0
        grown.append({
            'occupant_id': seg['occupant_id'],
            'start_s': max(0.0, min(start - padS, centre - half)),
            'end_s': min(limitS, max(end + padS, centre + half)),
            'directions': {seg['direction']},
            'n_flip_frames': int(seg['n_frames']),
            'peak_abs_delta': abs(float(seg['max_abs_delta'])),
        })

    merged = []
    for seg in sorted(grown, key=lambda s: (s['occupant_id'], s['start_s'])):
        if merged and merged[-1]['occupant_id'] == seg['occupant_id'] \
                and seg['start_s'] <= merged[-1]['end_s']:
            last = merged[-1]
            last['end_s'] = max(last['end_s'], seg['end_s'])
            last['directions'] |= seg['directions']
            last['n_flip_frames'] += seg['n_flip_frames']
            last['peak_abs_delta'] = max(last['peak_abs_delta'], seg['peak_abs_delta'])
        else:
            merged.append(dict(seg))

    for seg in merged:
        seg['direction'] = '+'.join(sorted(seg['directions']))
        seg['duration_s'] = seg['end_s'] - seg['start_s']
    return merged


def build_crop_frame(baseImg, varImg, meta, args, baselineName, variantName):
    width = PANEL * 2
    canvas = np.zeros((BANNER + PANEL + FOOTER, width, 3), dtype=np.uint8)
    canvas[:] = (24, 24, 24)

    for col, (img, name, logit) in enumerate((
            (baseImg, baselineName, meta['baseline_logit']),
            (varImg, variantName, meta['variant_logit']))):
        x0 = col * PANEL
        if img is None:
            panel = np.zeros((PANEL, PANEL, 3), dtype=np.uint8)
            put(panel, 'missing frame', (20, PANEL // 2))
        else:
            # Nearest-neighbour on purpose: a smooth kernel would blur away the
            # very difference this video exists to show.
            panel = cv2.resize(apply_gamma(img, args.gamma), (PANEL, PANEL),
                               interpolation=cv2.INTER_NEAREST)
            # The ASD reads only the centre 112 of the 224 crop; changes outside
            # this box never reach the model.
            scale = PANEL / float(CROP_SIZE)
            a = int((CROP_SIZE - ASD_INPUT) / 2 * scale)
            b = int((CROP_SIZE + ASD_INPUT) / 2 * scale)
            cv2.rectangle(panel, (a, a), (b, b), (0, 210, 210), 1)
        canvas[BANNER:BANNER + PANEL, x0:x0 + PANEL] = panel
        put(canvas, name, (x0 + 12, 30), scale=0.7)
        put(canvas, 'logit %+.2f'%logit, (x0 + 12, BANNER + PANEL + 24),
            scale=0.7, colour=logit_colour(logit), thick=2)

    cv2.line(canvas, (PANEL, BANNER), (PANEL, BANNER + PANEL), (70, 70, 70), 1)
    if meta['is_flip']:
        # Only some frames inside a padded segment are actual flips
        cv2.rectangle(canvas, (1, 1), (width - 2, canvas.shape[0] - 2), (0, 190, 255), 3)
        put(canvas, 'FLIP', (width - 78, 30), scale=0.7, colour=(0, 190, 255), thick=2)
    put(canvas, '%s  t=%.2fs  d=%+.2f'%(meta['occupant_id'], meta['video_time_s'],
                                        meta['delta']),
        (12, BANNER + PANEL + FOOTER - 6), scale=0.5, colour=(190, 190, 190))
    return canvas


def build_context_frame(fullImg, insetImgs, boxes, asdFrame, meta, args, labels):
    side = 300
    height = max(fullImg.shape[0], side * len(insetImgs)) + BANNER
    width = fullImg.shape[1] + side
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = (24, 24, 24)
    canvas[BANNER:BANNER + fullImg.shape[0], 0:fullImg.shape[1]] = fullImg

    for trackId, table in enumerate(boxes):
        if asdFrame not in table:
            continue
        x0, y0, x1, y1 = [int(v) for v in table[asdFrame]]
        hot = trackId == meta['track_id']
        cv2.rectangle(canvas, (x0, y0 + BANNER), (x1, y1 + BANNER),
                      (0, 220, 220) if hot else (90, 90, 90), 2 if hot else 1)

    for row, (img, label) in enumerate(zip(insetImgs, labels)):
        if img is None:
            continue
        y0 = BANNER + row * side
        x0 = fullImg.shape[1]
        canvas[y0:y0 + side, x0:x0 + side] = cv2.resize(
            apply_gamma(img, args.gamma), (side, side), interpolation=cv2.INTER_NEAREST)
        put(canvas, label, (x0 + 8, y0 + 22), scale=0.55)

    put(canvas, meta['occupant_id'], (12, 30), scale=0.75)
    put(canvas, 'baseline %+.2f'%meta['baseline_logit'], (240, 30),
        scale=0.65, colour=logit_colour(meta['baseline_logit']), thick=2)
    put(canvas, 'variant %+.2f'%meta['variant_logit'], (470, 30),
        scale=0.65, colour=logit_colour(meta['variant_logit']), thick=2)
    put(canvas, 't=%.2fs'%meta['video_time_s'], (700, 30), scale=0.65)
    if meta['is_flip']:
        put(canvas, 'FLIP', (850, 30), scale=0.7, colour=(0, 190, 255), thick=2)

    # H.264 needs even dimensions
    if canvas.shape[0] % 2:
        canvas = canvas[:-1]
    if canvas.shape[1] % 2:
        canvas = canvas[:, :-1]
    return canvas


def encode(frames, audioPath, startS, endS, outPath, fps, crf, withAudio):
    if not frames:
        return False
    height, width = frames[0].shape[:2]
    cmd = ['ffmpeg', '-y', '-loglevel', 'error',
           '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d'%(width, height),
           '-r', '%g'%fps, '-i', 'pipe:0']
    if withAudio:
        cmd += ['-ss', '%.3f'%max(startS, 0.0), '-to', '%.3f'%endS, '-i', audioPath,
                '-map', '0:v', '-map', '1:a', '-c:a', 'aac', '-b:a', '96k', '-shortest']
    cmd += ['-c:v', 'libx264', '-preset', 'medium', '-crf', str(crf),
            '-pix_fmt', 'yuv420p', outPath]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for frame in frames:
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    proc.stdin.close()
    return proc.wait() == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--diff-dir', required=True, help='asd_frame_diff output for this arm')
    ap.add_argument('--baseline-run', required=True)
    ap.add_argument('--variant-run', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--baseline-name', default='baseline')
    ap.add_argument('--variant-name', default='variant')
    ap.add_argument('--min-duration', type=float, default=3.0,
                    help='pad every flip run out to at least this many seconds')
    ap.add_argument('--top-n', type=int, default=12, help='segments rendered as crop clips; 0 for all')
    ap.add_argument('--occupant', default='')
    ap.add_argument('--direction', default='', choices=['', 'pos_to_neg', 'neg_to_pos'])
    ap.add_argument('--gamma', type=float, default=1.0, help='display-only lift; 2.2 for the dark tracks')
    ap.add_argument('--pad-s', type=float, default=0.5)
    ap.add_argument('--fps', type=float, default=ASD_FPS)
    ap.add_argument('--crf', type=int, default=20, help='crop clips; detail matters here')
    ap.add_argument('--context-crf', type=int, default=28, help='context video; compressed')
    ap.add_argument('--inset', default='baseline', choices=['baseline', 'variant', 'both'],
                    help='which crop to show in the context video')
    ap.add_argument('--no-context', action='store_true')
    ap.add_argument('--no-audio', action='store_true')
    a = ap.parse_args()

    os.makedirs(a.output_dir, exist_ok=True)
    segments = read_tsv(os.path.join(a.diff_dir, 'shared_frame_flip_segments.tsv'))
    if a.occupant:
        segments = [s for s in segments if s['occupant_id'] == a.occupant]
    if a.direction:
        segments = [s for s in segments if s['direction'] == a.direction]
    if not segments:
        sys.exit('no segments matched the filters')

    baseScores = load_scores(a.baseline_run)
    varScores = load_scores(a.variant_run)
    index = TrackIndex(a.variant_run)
    baseIndex = TrackIndex(a.baseline_run)
    limitS = max(frame for _, frame in varScores) / 30.0

    planned = plan_segments(segments, a.min_duration, a.pad_s, limitS)
    planned.sort(key=lambda s: (s['n_flip_frames'], s['peak_abs_delta']), reverse=True)
    sys.stderr.write('%d flip runs -> %d segments after padding to %.1fs and merging\n'
                     %(len(segments), len(planned), a.min_duration))

    baseReader = ClipReader(os.path.join(a.baseline_run, 'lr_asd', 'pycrop'))
    varReader = ClipReader(os.path.join(a.variant_run, 'lr_asd', 'pycrop'))
    audioPath = os.path.join(a.variant_run, 'lr_asd', 'pyavi', 'audio.wav')
    withAudio = a.no_audio == False and os.path.isfile(audioPath)
    if a.no_audio == False and withAudio == False:
        sys.stderr.write('audio not found at %s, rendering silent\n'%audioPath)

    # Resolve every frame first so each clip is read exactly once
    plans = []
    wantedBase, wantedVar = {}, {}
    for seg in planned:
        metas = []
        keys = [key for key in varScores
                if key[0] == seg['occupant_id']
                and seg['start_s'] <= varScores[key]['time'] <= seg['end_s']]
        for key in sorted(keys, key=lambda k: k[1]):
            variant = varScores[key]
            baseline = baseScores.get(key)
            if baseline is None:
                continue
            varLocal = index.local(variant['track'], variant['asd_frame'])
            baseLocal = baseIndex.local(baseline['track'], baseline['asd_frame'])
            if varLocal is None and baseLocal is None:
                continue
            if baseLocal is not None:
                wantedBase.setdefault(baseline['track'], set()).add(baseLocal)
            if varLocal is not None:
                wantedVar.setdefault(variant['track'], set()).add(varLocal)
            metas.append({
                'occupant_id': key[0], 'video_time_s': variant['time'],
                'baseline_logit': baseline['logit'], 'variant_logit': variant['logit'],
                'delta': variant['logit'] - baseline['logit'],
                'is_flip': (baseline['logit'] > 0) != (variant['logit'] > 0),
                'track_id': variant['track'], 'base_track': baseline['track'],
                'base_local': baseLocal, 'var_local': varLocal,
                'asd_frame': variant['asd_frame'],
            })
        if metas:
            plans.append((seg, metas))

    baseReader.preload(wantedBase)
    varReader.preload(wantedVar)

    limit = len(plans) if a.top_n <= 0 else min(a.top_n, len(plans))
    sheet, lines = [], []

    for order, (seg, metas) in enumerate(plans):
        tag = 'seg%02d_%s_%s_%.1fs'%(order + 1, seg['occupant_id'], seg['direction'],
                                     seg['start_s'])
        clip = '—'
        if order < limit:
            frames = [build_crop_frame(
                baseReader.get(m['base_track'], m['base_local']),
                varReader.get(m['track_id'], m['var_local']),
                m, a, a.baseline_name, a.variant_name) for m in metas]
            outPath = os.path.join(a.output_dir, tag + '.mp4')
            if encode(frames, audioPath, seg['start_s'], seg['end_s'],
                      outPath, a.fps, a.crf, withAudio) and frames:
                clip = '`%s.mp4`'%tag
                mid = frames[len(frames) // 2]
                sheet.append(cv2.resize(mid, (560, int(560 * mid.shape[0] / mid.shape[1]))))
        lines.append('| %d | %s | %s | %.1fs | %.1fs | %d | %.2f | %s |'%(
            order + 1, seg['occupant_id'], seg['direction'], seg['start_s'],
            seg['duration_s'], seg['n_flip_frames'], seg['peak_abs_delta'], clip))
        sys.stderr.write('rendered %d/%d\r'%(order + 1, len(plans)))

    if sheet:
        widthMax = max(s.shape[1] for s in sheet)
        padded = [cv2.copyMakeBorder(s, 4, 4, 4, 4 + widthMax - s.shape[1],
                                     cv2.BORDER_CONSTANT, value=(24, 24, 24)) for s in sheet]
        cols = 3
        while len(padded) % cols:
            padded.append(np.zeros_like(padded[0]))
        rows = [np.hstack(padded[i:i + cols]) for i in range(0, len(padded), cols)]
        cv2.imwrite(os.path.join(a.output_dir, 'contact_sheet.jpg'),
                    np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])

    if a.no_context == False:
        flist = sorted(glob.glob(os.path.join(a.variant_run, 'lr_asd', 'pyframes', '*.jpg')))
        boxes = index.boxes
        tmpDir = tempfile.mkdtemp(prefix='ctx_')
        parts = []
        try:
            for order, (seg, metas) in enumerate(plans):
                frames = []
                for meta in metas:
                    idx = meta['asd_frame']
                    if idx >= len(flist):
                        continue
                    full = cv2.imread(flist[idx])
                    if full is None:
                        continue
                    if a.inset == 'baseline':
                        insets = [baseReader.get(meta['base_track'], meta['base_local'])]
                        labels = [a.baseline_name]
                    elif a.inset == 'variant':
                        insets = [varReader.get(meta['track_id'], meta['var_local'])]
                        labels = [a.variant_name]
                    else:
                        insets = [baseReader.get(meta['base_track'], meta['base_local']),
                                  varReader.get(meta['track_id'], meta['var_local'])]
                        labels = [a.baseline_name, a.variant_name]
                    frames.append(build_context_frame(full, insets, boxes, idx, meta, a, labels))
                if not frames:
                    continue
                part = os.path.join(tmpDir, 'part%03d.mp4'%order)
                if encode(frames, audioPath, seg['start_s'], seg['end_s'],
                          part, a.fps, a.context_crf, withAudio):
                    parts.append(part)
            if parts:
                listPath = os.path.join(tmpDir, 'parts.txt')
                with open(listPath, 'w', encoding='utf-8') as handle:
                    for part in parts:
                        handle.write("file '%s'\n"%part)
                subprocess.call(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat',
                                 '-safe', '0', '-i', listPath, '-c', 'copy',
                                 os.path.join(a.output_dir, 'context_review.mp4')])
        finally:
            shutil.rmtree(tmpDir, ignore_errors=True)

    with open(os.path.join(a.output_dir, 'index.md'), 'w', encoding='utf-8') as handle:
        handle.write('# %s vs %s\n\n'%(a.variant_name, a.baseline_name))
        handle.write('%d flip runs padded to >=%.1fs and merged into %d segments; '
                     'crop clips rendered for the top %d by flip count.\n\n'
                     %(len(segments), a.min_duration, len(plans), limit))
        handle.write('Frames outside a flip run carry real logits from both runs, so a '
                     'segment shows the run-up as well as the flip itself. Flip frames '
                     'are ringed in amber.\n\n')
        handle.write('`context_review.mp4` concatenates every segment as full scene with '
                     'audio; its inset is the **%s** crop.\n\n'%a.inset)
        handle.write('| # | occupant | direction | start | dur | flip frames | peak abs delta | crop clip |\n')
        handle.write('| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |\n')
        handle.write('\n'.join(lines) + '\n')

    sys.stderr.write('\ndone: %s\n'%a.output_dir)


if __name__ == '__main__':
    main()
