import os

import cv2
import numpy as np

from ..s3fd.box_utils import nms_


class YuNet():

    def __init__(self, device='cuda', modelRoot='', modelName=''):

        if modelName == '':
            modelName = 'face_detection_yunet_2023mar.onnx'
        if hasattr(cv2, 'FaceDetectorYN') == False:
            raise RuntimeError('YuNet needs OpenCV >= 4.5.4, found %s'%cv2.__version__)
        if modelRoot == '':
            raise ValueError('--faceDetModelRoot is required by --faceDetector yunet')
        weight = os.path.join(modelRoot, modelName)
        if os.path.isfile(weight) == False:
            raise FileNotFoundError('YuNet weight not found: %s'%weight)

        self.device = device
        self.weight = weight
        # Runs on the OpenCV DNN backend, which is CPU in the standard opencv-python
        # wheels regardless of `device`; YuNet is small enough that this is fine.
        # The built-in score threshold is kept permissive so that conf_th stays a
        # per-call argument like it is for the other detectors.
        self.net = cv2.FaceDetectorYN.create(weight, "", (320, 320), 0.05, 0.3, 5000)

    def detect_faces(self, image, conf_th=0.8, scales=[1]):

        bboxes = np.empty(shape=(0, 5))

        for s in scales:
            scaled_img = cv2.resize(image, dsize=(0, 0), fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
            scaled_img = np.ascontiguousarray(scaled_img[:, :, ::-1])  # OpenCV DNN expects BGR
            height, width = scaled_img.shape[:2]
            self.net.setInputSize((width, height))

            _, faces = self.net.detect(scaled_img)
            if faces is None:
                continue

            # each row is x, y, w, h, then 5 landmarks, then the score
            for face in faces:
                score = float(face[14])
                if score < conf_th:
                    continue
                x, y, box_w, box_h = [float(v) / s for v in face[:4]]
                bbox = (x, y, x + box_w, y + box_h, score)
                bboxes = np.vstack((bboxes, bbox))

        keep = nms_(bboxes, 0.1)
        bboxes = bboxes[keep]

        return bboxes
