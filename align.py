"""
align.py
--------
Responsibility: Face Alignment ONLY.

Uses: eyes, nose, mouth (5 landmarks from detector.py).
Output: 112x112 aligned face.

Never does: detection, liveness, embedding, matching.
"""

from __future__ import annotations

import cv2
import numpy as np

# Standard ArcFace reference landmarks for 112x112 output.
REFERENCE_LANDMARKS_112 = np.array(
    [
        [38.2946, 51.6963],   # left eye
        [73.5318, 51.5014],   # right eye
        [56.0252, 71.7366],   # nose
        [41.5493, 92.3655],   # mouth left
        [70.7299, 92.2041],   # mouth right
    ],
    dtype=np.float32,
)


def align_face(img: np.ndarray, landmarks: np.ndarray, image_size: int = 112) -> np.ndarray:
    """
    img: original BGR image
    landmarks: (5, 2) array from detector.py, in original image coords
    returns: (image_size, image_size, 3) aligned BGR face crop
    """
    dst = REFERENCE_LANDMARKS_112.copy()
    if image_size != 112:
        dst *= image_size / 112.0

    src = landmarks.astype(np.float32)

    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if M is None:
        raise ValueError("Could not estimate alignment transform from landmarks")

    aligned = cv2.warpAffine(img, M, (image_size, image_size), borderValue=0.0)
    return aligned