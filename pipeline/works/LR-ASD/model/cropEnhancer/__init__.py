"""Crop-stage enhancers for the ASD visual branch.

`crop_video` fixes the framing (`bs`, `cropScale`); an enhancer may only change
pixels. Anything that re-crops or shifts the box would confound the comparison
against the baseline -- README_0814.md shows that crop-box changes alone move
occupant_2's speaking time by 2.6 s out of 10.5 s.

Every enhancer is imported lazily, so a missing dependency only breaks the arm
that needs it.
"""

_CACHE = {}


def build_crop_enhancer(args):
    """Return an enhancer, or None for the baseline path.

    None is not merely 'no-op': crop_video keeps its original `cv2.resize` call
    in that branch, so the default run stays byte-identical to upstream.
    """

    name = getattr(args, 'cropSR', 'none')
    if name == '' or name == 'none':
        return None

    key = (name, getattr(args, 'cropSRModelRoot', ''), getattr(args, 'cropSRModelName', ''),
           getattr(args, 'cropSRMinUpf', 0.0))
    if key in _CACHE:
        return _CACHE[key]

    # crop_video is called once per track, so the model is built once and reused
    # across all of them rather than reloaded 8 times.
    if name == 'lanczos':
        from .sr import LanczosSR
        enhancer = LanczosSR(minUpf=args.cropSRMinUpf)
    elif name == 'realesrgan':
        from .sr import RealESRGANSR
        enhancer = RealESRGANSR(modelRoot=args.cropSRModelRoot,
                                modelName=args.cropSRModelName,
                                minUpf=args.cropSRMinUpf)
    elif name == 'keep':
        from .keep import KeepSR
        enhancer = KeepSR(modelRoot=args.cropSRModelRoot,
                          modelName=args.cropSRModelName,
                          minUpf=args.cropSRMinUpf)
    elif name == 'realviformer':
        from .realviformer import RealViformerSR
        enhancer = RealViformerSR(modelRoot=args.cropSRModelRoot,
                                  modelName=args.cropSRModelName,
                                  minUpf=args.cropSRMinUpf)
    else:
        raise ValueError('Unknown crop enhancer: %s'%name)

    _CACHE[key] = enhancer
    return enhancer
