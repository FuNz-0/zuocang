"""RealViformer (ECCV'24) adapter -- real-world video SR, no face prior.

https://github.com/Yuehan717/RealViformer

This is the control arm for the hallucination question. KEEP differs from
Real-ESRGAN on two axes at once -- it is temporal *and* it carries a generative
face codebook -- so its gain cannot be attributed. RealViformer is temporal with
no face prior, which holds the first axis fixed and isolates the second: it can
sharpen, but it cannot invent a face where the crop holds none.

Constructor kwargs, checkpoint key and padding rule are taken verbatim from the
upstream inference_realviformer.py rather than guessed.
"""

import os
import sys

import cv2
import numpy as np

from .sr import BaseCropSR, OUT_SIZE

ARCH_KWARGS = {
    'num_feat': 48,
    'num_blocks': [2, 3, 4, 1],
    'spynet_path': None,
    'heads': [1, 2, 4],
    'ffn_expansion_factor': 2.66,
    'merge_head': 2,
    'bias': False,
    'LayerNorm_type': 'BiasFree',
    'ch_compress': True,
    'squeeze_factor': [4, 4, 4],
    'masked': True,
}


class RealViformerSR(BaseCropSR):

    def __init__(self, modelRoot='', modelName='', minUpf=0.0):
        BaseCropSR.__init__(self, minUpf=minUpf)

        if modelName == '':
            modelName = 'weights.pth'

        repo = os.environ.get('REALVIFORMER_REPO', '').strip()
        if repo == '':
            raise ValueError(
                'REALVIFORMER_REPO must point at a clone of '
                'https://github.com/Yuehan717/RealViformer')
        if os.path.isdir(repo) == False:
            raise FileNotFoundError('REALVIFORMER_REPO not found: %s'%repo)
        if repo not in sys.path:
            sys.path.insert(0, repo)

        try:
            import torch
            import torch.nn.functional as F
            from archs.realviformer_arch import RealViformer
        except ImportError as err:
            raise ImportError(
                'The realviformer crop enhancer needs the repo on REALVIFORMER_REPO '
                'and its requirements installed: %s'%err)

        if modelRoot == '':
            raise ValueError('--cropSRModelRoot is required by --cropSR realviformer')
        weight = os.path.join(modelRoot, modelName)
        if os.path.isfile(weight) == False:
            raise FileNotFoundError(
                'RealViformer weight not found: %s (the repo ships no weights; '
                'they live on the Google Drive link in its README)'%weight)

        self.torch = torch
        self.F = F
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.net = RealViformer(**ARCH_KWARGS)
        state = torch.load(weight, map_location='cpu')
        # Upstream loads with strict=False; the checkpoint carries SpyNet weights
        # that the constructor did not allocate when spynet_path is None.
        self.net.load_state_dict(state.get('params', state), strict=False)
        self.net.eval()
        self.net = self.net.to(self.device)

        # Propagation is recurrent, so memory grows with clip length. Upstream
        # chunks at 100 frames on 180x320 REDS clips; our crops are a comparable
        # pixel count but go through a x4 output, so the default is smaller.
        self.chunk = int(os.environ.get('CROP_RVF_CHUNK', '32'))
        self.overlap = int(os.environ.get('CROP_RVF_OVERLAP', '4'))

    def _restoreClip(self, frames):
        """frames: list of equally sized BGR uint8 -> list of BGR uint8 at x4."""
        batch = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames])
        tensor = self.torch.from_numpy(batch).float().div_(255.0)
        tensor = tensor.permute(0, 3, 1, 2).unsqueeze(0).to(self.device)

        # The network needs both spatial dims divisible by 4; upstream reflects
        # the padding onto the top and left, then trims x4 as much back off.
        height, width = tensor.shape[-2:]
        padh = (4 - height % 4) % 4
        padw = (4 - width % 4) % 4
        if padh or padw:
            tensor = self.F.pad(tensor.squeeze(0), pad=(padw, 0, padh, 0),
                                mode='reflect').unsqueeze(0)

        with self.torch.no_grad():
            out = self.net(tensor)
        if padh or padw:
            out = out[..., padh * 4:, padw * 4:]

        out = out.squeeze(0).clamp_(0, 1).permute(0, 2, 3, 1).cpu().numpy()
        return [cv2.cvtColor((frame * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
                for frame in out]

    def process(self, faces):
        # Temporal propagation needs the whole track, and a stacked tensor needs
        # one size for all of it. crop_video's box wobbles frame to frame even
        # after the median filter, so each chunk is unified to its own largest
        # frame -- upscaling the smaller ones rather than discarding detail from
        # the larger ones.
        buffered = list(faces)
        if len(buffered) == 0:
            return

        out = []
        step = max(self.chunk - self.overlap, 1)
        start = 0
        while start < len(buffered):
            stop = min(start + self.chunk, len(buffered))
            window = buffered[start:stop]
            side = max(max(f.shape[0], f.shape[1]) for f in window)
            side = side + (4 - side % 4) % 4
            resized = [cv2.resize(f, (side, side), interpolation=cv2.INTER_LANCZOS4)
                       if (f.shape[0], f.shape[1]) != (side, side) else f
                       for f in window]
            try:
                clip = self._restoreClip(resized)
            except RuntimeError as err:
                sys.stderr.write('RealViformer failed on frames %d-%d (%s), '
                                 'falling back\r\n'%(start, stop, err))
                clip = [None] * len(window)
            keepFrom = 0 if start == 0 else min(self.overlap, len(clip))
            for src, dst in zip(window[keepFrom:], clip[keepFrom:]):
                if dst is None:
                    out.append(self.passthrough(src))
                else:
                    self.nEnhanced += 1
                    out.append(self.toOut(dst, cv2.INTER_AREA))
            if stop >= len(buffered):
                break
            start += step

        for frame in out[:len(buffered)]:
            yield frame
