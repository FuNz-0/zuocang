import os
import sys

import cv2
import numpy as np

OUT_SIZE = 224


class BaseCropSR():
    """Geometry-preserving crop enhancer.

    Contract: consume face crops of arbitrary size, yield OUT_SIZE square BGR
    uint8 frames. Subclasses may only change pixels -- never the framing.
    """

    def __init__(self, minUpf=0.0):
        # Upsample factor below which enhancement is skipped. Defaults to 0 (never
        # skip): at 0.073 bit/pixel every track carries compression artefacts, so
        # gating on magnification alone would wrongly exclude the already-large
        # faces. Kept as an option purely to save compute.
        self.minUpf = minUpf
        self.nEnhanced = 0
        self.nSkipped = 0

    def upsampleFactor(self, face):
        side = min(face.shape[0], face.shape[1])
        if side <= 0:
            return 0.0
        return float(OUT_SIZE) / float(side)

    def wanted(self, face):
        return self.upsampleFactor(face) >= self.minUpf

    def toOut(self, img, interp):
        if img.shape[0] == OUT_SIZE and img.shape[1] == OUT_SIZE:
            return img
        return cv2.resize(img, (OUT_SIZE, OUT_SIZE), interpolation=interp)

    def passthrough(self, face):
        # Matches the upstream default (cv2.resize without an interpolation kwarg)
        self.nSkipped += 1
        return self.toOut(face, cv2.INTER_LINEAR)

    def process(self, faces):
        raise NotImplementedError

    def summary(self):
        return '%s enhanced=%d skipped=%d'%(type(self).__name__, self.nEnhanced, self.nSkipped)


class LanczosSR(BaseCropSR):
    """Zero-cost arm: swap the resize kernel, load no model.

    If this recovers most of the gain, the deep models are not worth their cost.
    """

    def process(self, faces):
        for face in faces:
            if self.wanted(face) == False:
                yield self.passthrough(face)
                continue
            self.nEnhanced += 1
            yield self.toOut(face, cv2.INTER_LANCZOS4)


class RealESRGANSR(BaseCropSR):
    """Engineering-default blind SR anchor (realesr-general-x4v3, ~1 MB).

    Runs at x4 and comes back down to 224 by area averaging rather than asking
    the model for a fractional scale: downsampling is information-preserving,
    fractional model scales are not.
    """

    def __init__(self, modelRoot='', modelName='', minUpf=0.0):
        BaseCropSR.__init__(self, minUpf=minUpf)

        if modelName == '':
            modelName = 'realesr-general-x4v3.pth'

        try:
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from basicsr.archs.srvgg_arch import SRVGGNetCompact
            from realesrgan import RealESRGANer
        except ImportError:
            raise ImportError(
                'The realesrgan crop enhancer needs: pip install realesrgan basicsr')

        if modelRoot == '':
            raise ValueError('--cropSRModelRoot is required by --cropSR realesrgan')
        weight = os.path.join(modelRoot, modelName)
        if os.path.isfile(weight) == False:
            raise FileNotFoundError('Real-ESRGAN weight not found: %s'%weight)

        # The release ships two unrelated architectures under one project name.
        # RealESRNet is the PSNR-trained twin of RealESRGAN_x4plus -- same RRDBNet,
        # no adversarial loss -- which makes the pair an ablation of GAN texture.
        if 'x4plus' in modelName or 'RealESRNet' in modelName:
            arch = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                           num_block=23, num_grow_ch=32, scale=4)
        else:
            arch = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64,
                                   num_conv=32, upscale=4, act_type='prelu')
        # half=False by default: TITAN RTX (sm 7.5) has fp16 tensor cores but the
        # crops are tiny, so fp32 costs little and avoids any precision question
        # over the very low-contrast dark tracks.
        self.upsampler = RealESRGANer(scale=4, model_path=weight, model=arch,
                                      tile=0, tile_pad=10, pre_pad=0,
                                      half=os.environ.get('CROP_SR_HALF', '0') == '1')

    def process(self, faces):
        for face in faces:
            if self.wanted(face) == False:
                yield self.passthrough(face)
                continue
            try:
                out, _ = self.upsampler.enhance(face, outscale=4)
            except RuntimeError as err:
                # OOM or a degenerate crop: fall back rather than lose the track
                sys.stderr.write('Real-ESRGAN failed on a crop (%s), falling back\r\n'%err)
                yield self.passthrough(face)
                continue
            self.nEnhanced += 1
            yield self.toOut(out, cv2.INTER_AREA)
