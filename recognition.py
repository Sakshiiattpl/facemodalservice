"""
recognition.py
---------------
Responsibility: Feature Extraction ONLY.

Input:  112x112 aligned BGR face (from align.py)
Output: 512-dim L2-normalized embedding (numpy float32)

Uses: ArcFace (ONNX).

Never does: detection, alignment, liveness, matching.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
import onnxruntime as ort

logger = logging.getLogger("face-service.recognition")


class ArcFaceRecognizer:
    def __init__(self, model_path: str):
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        logger.info("ArcFaceRecognizer loaded from %s", model_path)

    def get_embedding(self, aligned_face_bgr: np.ndarray) -> np.ndarray:
        """aligned_face_bgr: (112,112,3) BGR. Returns (512,) float32, L2-normalized."""
        img = cv2.cvtColor(aligned_face_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        img = (img - 127.5) / 127.5
        blob = img.transpose(2, 0, 1)[np.newaxis, ...]  # NCHW

        embedding = self.session.run(None, {self.input_name: blob})[0][0]
        norm = np.linalg.norm(embedding)
        return embedding / norm if norm > 0 else embedding