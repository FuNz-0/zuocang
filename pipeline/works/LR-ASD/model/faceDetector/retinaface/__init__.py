import os

import cv2
import numpy as np
import torch

from ..s3fd.box_utils import nms_


class RetinaFace():

    def __init__(self, device='cuda', modelRoot='', modelName=''):

        if modelName == '':
            modelName = 'retinaface_resnet50'

        # facexlib is a PyTorch implementation, so RetinaFace shares the CUDA stack
        # LR-ASD already uses. insightface is deliberately not used here: its newer
        # ModelRouter routes any onnx with >=5 outputs to the SCRFD class, which
        # misparses RetinaFace outputs.
        try:
            from facexlib.detection import init_detection_model
        except ImportError:
            raise ImportError(
                'The retinaface detector needs facexlib: pip install facexlib')

        if modelRoot == '':
            raise ValueError('--faceDetModelRoot is required by --faceDetector retinaface')
        if os.path.isdir(modelRoot) == False:
            raise FileNotFoundError('Model root not found: %s'%modelRoot)

        self.device = device
        self.modelRoot = modelRoot
        self.modelName = modelName
        self.net = init_detection_model(modelName, half=False, device=device, model_rootpath=modelRoot)

    def detect_faces(self, image, conf_th=0.8, scales=[1]):

        bboxes = np.empty(shape=(0, 5))

        for s in scales:
            scaled_img = cv2.resize(image, dsize=(0, 0), fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
            scaled_img = np.ascontiguousarray(scaled_img[:, :, ::-1])  # facexlib expects BGR

            # facexlib's detect_faces does not wrap its forward pass in no_grad,
            # so its outputs would still require grad and .numpy() would raise
            with torch.no_grad():
                dets = self.net.detect_faces(scaled_img, conf_th)

            # returns (N, 15): x1, y1, x2, y2, score, then 5 landmarks
            for det in dets:
                pt = np.asarray(det[:4], dtype=float) / s
                bbox = (pt[0], pt[1], pt[2], pt[3], float(det[4]))
                bboxes = np.vstack((bboxes, bbox))

        keep = nms_(bboxes, 0.1)
        bboxes = bboxes[keep]

        return bboxes
