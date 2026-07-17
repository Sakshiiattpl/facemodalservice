"""
detector.py
-----------
Responsibility: Face Detection ONLY.

Input:  a BGR image (numpy array, as read by OpenCV / camera_manager.py)
Output: a list of Face objects, each with:
            bbox        (x1, y1, x2, y2)
            confidence  float
            landmarks   5 (x, y) points: left eye, right eye, nose,
                        left mouth corner, right mouth corner

Uses: SCRFD (ONNX), run via onnxruntime.

Never does: alignment, liveness, embedding, matching, business logic.
Those live in align.py, liveness.py, recognition.py, matcher.py.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import onnxruntime as ort

logger = logging.getLogger("face-service.detector")


@dataclass
class Face:
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2 in original image coords
    confidence: float
    landmarks: np.ndarray  # shape (5, 2): [left_eye, right_eye, nose, mouth_left, mouth_right]


def _distance_to_bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Decode SCRFD's (left, top, right, bottom) distance predictions into x1,y1,x2,y2."""
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance_to_kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Decode SCRFD's per-landmark distance predictions into absolute (x, y) coords."""
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, i % 2] + distance[:, i]
        py = points[:, i % 2 + 1] + distance[:, i + 1]
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)


def _nms(dets: np.ndarray, thresh: float) -> List[int]:
    """Standard greedy NMS. dets columns: x1, y1, x2, y2, score."""
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter)

        remaining = np.where(iou <= thresh)[0]
        order = order[remaining + 1]
    return keep


class SCRFDDetector:
    """Wraps a SCRFD ONNX model (10G-KPS export: 3 FPN strides, 2 anchors/loc, 5 kps)."""

    FEAT_STRIDES = (8, 16, 32)
    NUM_ANCHORS = 2

    def __init__(
        self,
        model_path: str,
        det_thresh: float = 0.5,
        nms_thresh: float = 0.4,
        input_size: Tuple[int, int] = (640, 640),
    ):
        self.det_thresh = det_thresh
        self.nms_thresh = nms_thresh
        self.input_size = input_size  # (width, height)

        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self._center_cache: dict = {}

        logger.info(
            "SCRFDDetector loaded from %s (det_thresh=%.2f, nms_thresh=%.2f, input_size=%s)",
            model_path, det_thresh, nms_thresh, input_size,
        )

    # ------------------------------------------------------------------
    def detect(self, img: np.ndarray) -> List[Face]:
        """Run detection on a BGR image and return faces in original image coordinates."""
        det_img, det_scale = self._preprocess(img)

        blob = cv2.dnn.blobFromImage(
            det_img, 1.0 / 128, (det_img.shape[1], det_img.shape[0]),
            (127.5, 127.5, 127.5), swapRB=True,
        )
        outputs = self.session.run(self.output_names, {self.input_name: blob})

        scores_list, bboxes_list, kpss_list = self._decode(outputs, det_img.shape)

        if not scores_list or all(s.size == 0 for s in scores_list):
            return []

        scores = np.vstack(scores_list)
        bboxes = np.vstack(bboxes_list) / det_scale
        kpss = np.vstack(kpss_list) / det_scale

        order = scores.ravel().argsort()[::-1]
        pre_det = np.hstack((bboxes, scores)).astype(np.float32)[order]
        kpss = kpss[order]

        keep = _nms(pre_det, self.nms_thresh)
        pre_det = pre_det[keep]
        kpss = kpss[keep]

        faces = []
        for i in range(pre_det.shape[0]):
            x1, y1, x2, y2, conf = pre_det[i]
            landmarks = kpss[i].reshape(5, 2)
            faces.append(Face(bbox=(float(x1), float(y1), float(x2), float(y2)),
                               confidence=float(conf), landmarks=landmarks))
        return faces

    # ------------------------------------------------------------------
    def _preprocess(self, img: np.ndarray) -> Tuple[np.ndarray, float]:
        """Resize (keeping aspect ratio) into a zero-padded canvas of self.input_size."""
        in_w, in_h = self.input_size
        im_ratio = img.shape[0] / img.shape[1]
        model_ratio = in_h / in_w
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = int(new_h / im_ratio)
        else:
            new_w = in_w
            new_h = int(new_w * im_ratio)
        det_scale = new_h / img.shape[0]

        resized = cv2.resize(img, (new_w, new_h))
        det_img = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized
        return det_img, det_scale

    def _decode(self, outputs: List[np.ndarray], img_shape) -> Tuple[list, list, list]:
        scores_list, bboxes_list, kpss_list = [], [], []
        fmc = len(self.FEAT_STRIDES)  # feature map count = 3
        input_h, input_w = img_shape[0], img_shape[1]

        for idx, stride in enumerate(self.FEAT_STRIDES):
            scores = outputs[idx]
            bbox_preds = outputs[idx + fmc] * stride
            kps_preds = outputs[idx + fmc * 2] * stride

            height, width = input_h // stride, input_w // stride
            key = (height, width, stride)
            if key in self._center_cache:
                anchor_centers = self._center_cache[key]
            else:
                anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
                anchor_centers = (anchor_centers * stride).reshape((-1, 2))
                if self.NUM_ANCHORS > 1:
                    anchor_centers = np.stack([anchor_centers] * self.NUM_ANCHORS, axis=1).reshape((-1, 2))
                if len(self._center_cache) < 100:
                    self._center_cache[key] = anchor_centers

            pos_inds = np.where(scores.ravel() >= self.det_thresh)[0]
            bboxes = _distance_to_bbox(anchor_centers, bbox_preds)
            kpss = _distance_to_kps(anchor_centers, kps_preds)

            scores_list.append(scores[pos_inds])
            bboxes_list.append(bboxes[pos_inds])
            kpss_list.append(kpss[pos_inds])

        return scores_list, bboxes_list, kpss_list