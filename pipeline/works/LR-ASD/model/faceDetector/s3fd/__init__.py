import time, os, sys, subprocess
import numpy as np
import cv2
import torch
from torchvision import transforms
from .nets import S3FDNet
from .box_utils import nms_

# 1124 self-contained runtime: weights are prepared under <project>/models.
_DEFAULT_WEIGHT = os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', '..', '..', 'models', 'LR-ASD', 'sfd_face.pth')
PATH_WEIGHT = os.environ.get('S3FD_WEIGHT', os.path.abspath(_DEFAULT_WEIGHT))
if os.path.isfile(PATH_WEIGHT) == False:
    raise FileNotFoundError('S3FD weight not found. Run prepare.sh first or set S3FD_WEIGHT: %s' % PATH_WEIGHT)
img_mean = np.array([104., 117., 123.])[:, np.newaxis, np.newaxis].astype('float32')


class S3FD():

    def __init__(self, device='cuda'):

        tstamp = time.time()
        self.device = device

        # print('[S3FD] loading with', self.device)
        self.net = S3FDNet(device=self.device).to(self.device)
        PATH = os.path.join(os.getcwd(), PATH_WEIGHT)
        state_dict = torch.load(PATH, map_location=self.device)
        self.net.load_state_dict(state_dict)
        self.net.eval()
        # print('[S3FD] finished loading (%.4f sec)' % (time.time() - tstamp))
    
    def detect_faces(self, image, conf_th=0.8, scales=[1]):

        w, h = image.shape[1], image.shape[0]

        bboxes = np.empty(shape=(0, 5))

        with torch.no_grad():
            for s in scales:
                scaled_img = cv2.resize(image, dsize=(0, 0), fx=s, fy=s, interpolation=cv2.INTER_LINEAR)

                scaled_img = np.swapaxes(scaled_img, 1, 2)
                scaled_img = np.swapaxes(scaled_img, 1, 0)
                scaled_img = scaled_img[[2, 1, 0], :, :]
                scaled_img = scaled_img.astype('float32')
                scaled_img -= img_mean
                scaled_img = scaled_img[[2, 1, 0], :, :]
                x = torch.from_numpy(scaled_img).unsqueeze(0).to(self.device)
                y = self.net(x)

                detections = y.data
                scale = torch.Tensor([w, h, w, h])

                for i in range(detections.size(1)):
                    j = 0
                    while detections[0, i, j, 0] > conf_th:
                        score = detections[0, i, j, 0]
                        pt = (detections[0, i, j, 1:] * scale).cpu().numpy()
                        bbox = (pt[0], pt[1], pt[2], pt[3], score)
                        bboxes = np.vstack((bboxes, bbox))
                        j += 1

            keep = nms_(bboxes, 0.1)
            bboxes = bboxes[keep]

        return bboxes

    def detect_faces_batch(self, images, conf_th=0.8, scales=[1]):
        """Batched variant for same-size RGB frames.

        Falls back to per-image logic for multiple scales with postprocess per image.
        Returns list[np.ndarray], each shaped (N, 5).
        """
        if not images:
            return []
        if len(images) == 1:
            return [self.detect_faces(images[0], conf_th=conf_th, scales=scales)]
        if any(img.shape[:2] != images[0].shape[:2] for img in images):
            return [self.detect_faces(img, conf_th=conf_th, scales=scales) for img in images]

        w, h = images[0].shape[1], images[0].shape[0]
        out = [np.empty(shape=(0, 5)) for _ in images]
        with torch.no_grad():
            for s in scales:
                batch = []
                for image in images:
                    scaled_img = cv2.resize(image, dsize=(0, 0), fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
                    scaled_img = np.swapaxes(scaled_img, 1, 2)
                    scaled_img = np.swapaxes(scaled_img, 1, 0)
                    scaled_img = scaled_img[[2, 1, 0], :, :]
                    scaled_img = scaled_img.astype('float32')
                    scaled_img -= img_mean
                    scaled_img = scaled_img[[2, 1, 0], :, :]
                    batch.append(scaled_img)
                x = torch.from_numpy(np.stack(batch, axis=0)).to(self.device)
                y = self.net(x)
                detections = y.data
                scale = torch.Tensor([w, h, w, h])
                for bidx in range(detections.size(0)):
                    bboxes = out[bidx]
                    for i in range(detections.size(1)):
                        j = 0
                        while detections[bidx, i, j, 0] > conf_th:
                            score = detections[bidx, i, j, 0]
                            pt = (detections[bidx, i, j, 1:] * scale).cpu().numpy()
                            bbox = (pt[0], pt[1], pt[2], pt[3], score)
                            bboxes = np.vstack((bboxes, bbox))
                            j += 1
                    out[bidx] = bboxes
        final = []
        for bboxes in out:
            keep = nms_(bboxes, 0.1)
            final.append(bboxes[keep])
        return final

