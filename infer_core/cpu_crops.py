"""Frame-major crops -> mmap uint8 ASD features. No crop AVI encode/decode.

Track geometry and filtering match Columbia_test.crop_video. Pixel differences
from bypassing codec colour conversion must be checked on deployment data.
"""
from collections import defaultdict
import json
from pathlib import Path
import tempfile
import os

import cv2
import numpy as np
from scipy import signal
from scipy.io import wavfile


def smooth_track(track):
    boxes = np.asarray(track['bbox'])
    return {name: signal.medfilt(values, kernel_size=13) for name, values in {
        's': np.maximum(boxes[:, 3] - boxes[:, 1], boxes[:, 2] - boxes[:, 0]) / 2,
        'y': (boxes[:, 1] + boxes[:, 3]) / 2,
        'x': (boxes[:, 0] + boxes[:, 2]) / 2,
    }.items()}


def crop_roi(image, dets, index, scale=.40):
    """Same integer bounds as full-frame padding, but allocate only the ROI."""
    bs = dets['s'][index]
    pad = int(bs * (1 + 2 * scale))
    my, mx = dets['y'][index] + pad, dets['x'][index] + pad
    # Python slicing clips bounds, including negative-index semantics.
    height, width = image.shape[:2]
    y0, y1, _ = slice(int(my-bs), int(my+bs*(1+2*scale))).indices(height+2*pad)
    x0, x1, _ = slice(int(mx-bs*(1+scale)), int(mx+bs*(1+scale))).indices(width+2*pad)
    if y1 <= y0 or x1 <= x0:
        raise ValueError('Empty face crop')
    out = np.full((y1-y0, x1-x0, 3), 110, dtype=image.dtype)
    sy0, sy1 = max(y0-pad, 0), min(y1-pad, height)
    sx0, sx1 = max(x0-pad, 0), min(x1-pad, width)
    if sy1 > sy0 and sx1 > sx0:
        out[sy0+pad-y0:sy1+pad-y0, sx0+pad-x0:sx1+pad-x0] = image[sy0:sy1, sx0:sx1]
    return out


def write_features(args, tracks):
    root = Path(args.pycropPath)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f'Refusing nonempty crop directory: {root}')
    if args.cropSR != 'none' or args.cropLossless != 1:
        raise ValueError('Feature crops require cropSR=none and cropLossless=1')
    frames = sorted(Path(args.pyframesPath).glob('*.jpg'))
    rate, audio = wavfile.read(args.audioFilePath)
    if rate != 16000 or audio.ndim != 1 or audio.dtype != np.int16:
        raise ValueError('Feature crops require mono PCM16 at 16 kHz')
    tasks = defaultdict(list)
    metadata, records = [], []
    # Build privately; a failed crop pass never publishes a completed manifest.
    with tempfile.TemporaryDirectory(prefix='.features-', dir=root) as tmp:
        tmp = Path(tmp)
        maps = []
        try:
            for idx, track in enumerate(tracks):
                indices = np.asarray(track['frame'], dtype=int)
                if len(indices) == 0 or np.any(np.diff(indices) != 1) or indices[0] < 0 or indices[-1] >= len(frames):
                    raise ValueError('Expected contiguous in-range face track frame indices')
                dets = smooth_track(track)
                records.append({'track': track, 'proc_track': dets})
                name = f'{idx:05d}'
                array = np.lib.format.open_memmap(tmp / f'{name}.video.npy', mode='w+',
                                                  dtype=np.uint8, shape=(len(indices), 112, 112))
                maps.append(array)
                for pos, frame in enumerate(indices):
                    tasks[int(frame)].append((idx, pos))
                # 25 FPS gives exactly 640 samples/frame at 16 kHz.
                start, end = int(indices[0])*640, (int(indices[-1])+1)*640
                samples = audio[start:end]
                if not len(samples):
                    raise ValueError(f'No audio samples for track {idx}')
                np.save(tmp / f'{name}.audio.npy', samples, allow_pickle=False)
                metadata.append({'track_id': idx, 'video': f'{name}.video.npy',
                                 'audio': f'{name}.audio.npy', 'sample_rate': rate})
            for frame in sorted(tasks):
                image = cv2.imread(str(frames[frame]))
                if image is None:
                    raise ValueError(f'Cannot decode {frames[frame]}')
                for idx, pos in tasks[frame]:
                    roi = crop_roi(image, records[idx]['proc_track'], pos, args.cropScale)
                    resized = cv2.resize(roi, (224, 224))
                    maps[idx][pos] = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)[56:168, 56:168]
            for array in maps:
                array.flush()
        finally:
            for array in maps:
                array._mmap.close()
        for file in tmp.iterdir():
            os.replace(file, root / file.name)
        manifest = {'format': 'asd_features_v1', 'fps': 25, 'tracks': metadata,
                    'decoded_frames': len(tasks), 'crop_frames': sum(len(t['frame']) for t in tracks),
                    'codec_bypassed': True}
        staged = tmp / 'features.json'
        staged.write_text(json.dumps(manifest, indent=2) + '\n')
        os.replace(staged, root / 'features.json')
    return records


def read_feature_manifest(root):
    root = Path(root)
    document = json.loads((root / 'features.json').read_text())
    if document.get('format') != 'asd_features_v1' or document.get('fps') != 25:
        raise ValueError('Unsupported ASD feature format')
    for idx, row in enumerate(document['tracks']):
        if row['track_id'] != idx or row['sample_rate'] != 16000:
            raise ValueError('Invalid ASD feature ordering/sample rate')
        for field in ('video', 'audio'):
            if Path(row[field]).name != row[field] or not (root / row[field]).is_file():
                raise ValueError('Invalid or missing feature file')
    return document['tracks']
