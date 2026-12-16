"""KEEP (ECCV'24) adapter -- Kalman-inspired feature propagation for video face SR.

https://github.com/jnjaby/KEEP

KEEP is a *sequence* model: it propagates a face prior across frames, which is
what makes it the right pick here (the ASD visual branch reads lip motion over
windows of up to 6 s, so per-frame flicker is not a cosmetic issue).

Alignment: the crops handed over by `crop_video` are already temporally stable --
LR-ASD median-filters the box over 13 frames -- so they are fed to KEEP as-is,
merely rescaled to 512. Re-detecting and re-aligning per frame, as the upstream
demo does for arbitrary video, would inject exactly the jitter KEEP then has to
suppress, and its detector is least reliable on the dark tracks this experiment
targets. Set CROP_KEEP_ALIGN=detect to use the upstream detect-align-paste path
instead.
"""

import json
import os
import sys

import cv2
import numpy as np

from .sr import BaseCropSR, OUT_SIZE

KEEP_SIZE = 512

# Architecture kwargs must match the released checkpoint. These mirror
# inference_keep.py in the upstream repo; if the checkpoint ever changes, the
# state_dict load below fails loudly rather than silently mis-restoring. Override
# with CROP_KEEP_ARCH=/path/to/arch.json.
DEFAULT_ARCH = {
    'img_size': 512,
    'emb_dim': 256,
    'dim_embd': 512,
    'n_head': 8,
    'n_layers': 9,
    'codebook_size': 1024,
    'cft_list': ['16', '32', '64'],
    'kalman_attn_head_dim': 48,
    'num_uncertainty_layers': 3,
    'cfa_list': ['16', '32'],
    'cfa_nhead': 4,
    'cfa_dim': 256,
    'cond': 1,
}


class KeepSR(BaseCropSR):

    def __init__(self, modelRoot='', modelName='', minUpf=0.0):
        BaseCropSR.__init__(self, minUpf=minUpf)

        if modelName == '':
            modelName = 'KEEP-b76feb75.pth'

        repo = os.environ.get('KEEP_REPO', '').strip()
        if repo == '':
            raise ValueError(
                'KEEP_REPO must point at a clone of https://github.com/jnjaby/KEEP')
        if os.path.isdir(repo) == False:
            raise FileNotFoundError('KEEP_REPO not found: %s'%repo)
        if repo not in sys.path:
            sys.path.insert(0, repo)

        try:
            import torch
            from basicsr.utils.registry import ARCH_REGISTRY
            import basicsr.archs  # noqa: F401  -- registers the arch names
        except ImportError:
            raise ImportError(
                'The keep crop enhancer needs the KEEP repo installed: '
                'cd $KEEP_REPO && pip install -r requirements.txt && python setup.py develop')
        try:
            import keep.archs  # noqa: F401  -- upstream registers 'KEEP' here
        except ImportError:
            pass

        if modelRoot == '':
            raise ValueError('--cropSRModelRoot is required by --cropSR keep')
        weight = os.path.join(modelRoot, modelName)
        if os.path.isfile(weight) == False:
            raise FileNotFoundError('KEEP weight not found: %s'%weight)

        arch = dict(DEFAULT_ARCH)
        archOverride = os.environ.get('CROP_KEEP_ARCH', '').strip()
        if archOverride != '':
            with open(archOverride, 'r') as fil:
                arch.update(json.load(fil))

        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        try:
            self.net = ARCH_REGISTRY.get('KEEP')(**arch).to(self.device)
        except KeyError:
            raise RuntimeError(
                "ARCH_REGISTRY has no 'KEEP'; check that KEEP_REPO points at the "
                'repo root and that `python setup.py develop` has been run there')

        ckpt = torch.load(weight, map_location='cpu')
        state = ckpt.get('params_ema', ckpt.get('params', ckpt))
        try:
            self.net.load_state_dict(state, strict=True)
        except RuntimeError as err:
            raise RuntimeError(
                'KEEP checkpoint does not match the architecture kwargs. Copy the '
                'kwargs from inference_keep.py in KEEP_REPO into a JSON and pass it '
                'via CROP_KEEP_ARCH.\n%s'%err)
        self.net.eval()

        # KEEP is recurrent, so memory grows with clip length; upstream chunks the
        # same way. The overlap is discarded on output and exists only to keep the
        # recurrent state warm across a chunk boundary.
        self.chunk = int(os.environ.get('CROP_KEEP_CHUNK', '20'))
        self.overlap = int(os.environ.get('CROP_KEEP_OVERLAP', '4'))
        self.align = os.environ.get('CROP_KEEP_ALIGN', 'aligned').strip()
        self.helper = None
        if self.align == 'detect':
            from facexlib.utils.face_restoration_helper import FaceRestoreHelper
            self.helper = FaceRestoreHelper(1, face_size=KEEP_SIZE, crop_ratio=(1, 1),
                                            det_model='retinaface_resnet50',
                                            save_ext='png', use_parse=True,
                                            device=self.device)
        elif self.align != 'aligned':
            raise ValueError('CROP_KEEP_ALIGN must be aligned or detect: %s'%self.align)

    def _toTensor(self, frames):
        from basicsr.utils import img2tensor
        from torchvision.transforms.functional import normalize

        tensors = []
        for img in frames:
            t = img2tensor(img.astype(np.float32) / 255.0, bgr2rgb=True, float32=True)
            normalize(t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
            tensors.append(t)
        return self.torch.stack(tensors).unsqueeze(0).to(self.device)

    def _fromTensor(self, out):
        from basicsr.utils import tensor2img

        if out.dim() == 5:
            out = out[0]
        return [tensor2img(out[i], rgb2bgr=True, min_max=(-1, 1)) for i in range(out.shape[0])]

    def _restoreClip(self, frames):
        """frames: list of KEEP_SIZE BGR uint8 -> same length, same size."""
        with self.torch.no_grad():
            inp = self._toTensor(frames)
            try:
                out = self.net(inp, need_upscale=False)
            except TypeError:
                out = self.net(inp)
        return self._fromTensor(out)

    def _restoreSequence(self, frames):
        restored = []
        step = max(self.chunk - self.overlap, 1)
        start = 0
        while start < len(frames):
            stop = min(start + self.chunk, len(frames))
            clip = self._restoreClip(frames[start:stop])
            # Keep only the frames this chunk is responsible for; the leading
            # overlap was reprocessed purely to warm the recurrent state.
            keepFrom = 0 if start == 0 else min(self.overlap, len(clip))
            restored.extend(clip[keepFrom:])
            if stop >= len(frames):
                break
            start += step
        return restored[:len(frames)]

    def _alignedForward(self, faces):
        small = [cv2.resize(f, (KEEP_SIZE, KEEP_SIZE), interpolation=cv2.INTER_LANCZOS4)
                 for f in faces]
        out = self._restoreSequence(small)
        result = []
        for src, dst in zip(faces, out):
            self.nEnhanced += 1
            result.append(cv2.resize(dst, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA))
        return result

    def _detectForward(self, faces):
        result = []
        aligned, affines, ok = [], [], []
        for face in faces:
            self.helper.clean_all()
            self.helper.read_image(face)
            n = self.helper.get_face_landmarks_5(only_center_face=True,
                                                 resize=640, eye_dist_threshold=5)
            if n == 0:
                aligned.append(None)
                affines.append(None)
                ok.append(False)
                continue
            self.helper.align_warp_face()
            aligned.append(self.helper.cropped_faces[0])
            affines.append(self.helper.affine_matrices[0])
            ok.append(True)

        idx = [i for i in range(len(faces)) if ok[i]]
        restored = {}
        if len(idx) > 0:
            seq = self._restoreSequence([aligned[i] for i in idx])
            for j, i in enumerate(idx):
                restored[i] = seq[j]

        for i, face in enumerate(faces):
            if i not in restored:
                # Detection failed -- most likely on the crushed dark crops. Fall
                # back rather than drop the frame, and let summary() report how
                # often this happened.
                result.append(self.passthrough(face))
                continue
            self.helper.clean_all()
            self.helper.read_image(face)
            self.helper.affine_matrices = [affines[i]]
            self.helper.get_inverse_affine(None)
            self.helper.add_restored_face(restored[i])
            pasted = self.helper.paste_faces_to_input_image()
            self.nEnhanced += 1
            result.append(cv2.resize(pasted, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA))
        return result

    def process(self, faces):
        # Unlike the per-frame enhancers this must materialise the track: temporal
        # propagation is the whole point. Crops are small (~150 px), so a 4542-frame
        # track costs a few hundred MB.
        buffered = list(faces)
        if len(buffered) == 0:
            return
        if self.align == 'detect':
            out = self._detectForward(buffered)
        else:
            out = self._alignedForward(buffered)
        for frame in out:
            yield frame
