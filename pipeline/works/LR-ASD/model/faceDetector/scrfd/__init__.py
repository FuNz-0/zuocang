import os

import cv2
import numpy as np

from ..s3fd.box_utils import nms_


class SCRFD():

    def __init__(self, device='cuda', modelRoot='', modelName='', detSize=(640, 640)):

        if modelName == '':
            modelName = 'buffalo_l'
        try:
            from insightface.app import FaceAnalysis
        except ImportError:
            raise ImportError(
                'The scrfd detector needs insightface and an onnxruntime build: '
                'pip install insightface onnxruntime-gpu')

        if modelRoot == '':
            raise ValueError('--faceDetModelRoot is required by --faceDetector scrfd')
        pack = os.path.join(modelRoot, 'models', modelName)
        if os.path.isdir(pack) == False:
            raise FileNotFoundError('insightface model pack not found: %s'%pack)

        self.device = device
        self.modelRoot = modelRoot
        self.modelName = modelName
        self.detSize = (int(detSize[0]), int(detSize[1]))
        ctxId = 0 if device == 'cuda' else -1
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if ctxId >= 0 else ['CPUExecutionProvider']

        self.app = FaceAnalysis(name=modelName, root=modelRoot, allowed_modules=['detection'], providers=providers)
        self.app.prepare(ctx_id=ctxId, det_size=self.detSize)

    def detect_faces(self, image, conf_th=0.8, scales=[1]):

        bboxes = np.empty(shape=(0, 5))

        for s in scales:
            scaled_img = cv2.resize(image, dsize=(0, 0), fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
            scaled_img = np.ascontiguousarray(scaled_img[:, :, ::-1])  # insightface expects BGR

            for face in self.app.get(scaled_img):
                score = float(face.det_score)
                if score < conf_th:
                    continue
                pt = np.asarray(face.bbox, dtype=float) / s
                bbox = (pt[0], pt[1], pt[2], pt[3], score)
                bboxes = np.vstack((bboxes, bbox))

        keep = nms_(bboxes, 0.1)
        bboxes = bboxes[keep]

        return bboxes
