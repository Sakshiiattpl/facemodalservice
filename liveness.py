

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort

logger = logging.getLogger("face-service.liveness")


@dataclass
class LivenessResult:
    is_live: bool
    confidence: float  # higher = more certain
    real_score: float  # 0..1, probability-like "real" score
    raw: dict          # variant-specific raw output, for debugging/tuning


def _clamp_crop(img: np.ndarray, bbox: tuple, scale: float) -> np.ndarray:
    """minivision-style crop: expand bbox by `scale` around its center, clamp to
    image bounds (no padding). Matches src/generate_patches.py CropImage."""
    src_h, src_w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    box_w, box_h = x2 - x1, y2 - y1

    scale = min((src_h - 1) / box_h, min((src_w - 1) / box_w, scale))
    new_w, new_h = box_w * scale, box_h * scale
    cx, cy = x1 + box_w / 2, y1 + box_h / 2

    lx, ly = cx - new_w / 2, cy - new_h / 2
    rx, ry = cx + new_w / 2, cy + new_h / 2

    if lx < 0:
        rx -= lx
        lx = 0
    if ly < 0:
        ry -= ly
        ly = 0
    if rx > src_w - 1:
        lx -= rx - src_w + 1
        rx = src_w - 1
    if ry > src_h - 1:
        ly -= ry - src_h + 1
        ry = src_h - 1

    lx, ly, rx, ry = int(lx), int(ly), int(rx), int(ry)
    return img[ly:ry + 1, lx:rx + 1]


def _reflect_crop(img: np.ndarray, bbox: tuple, expansion_factor: float) -> np.ndarray:
    """facenox-style crop: square crop expanded by `expansion_factor`, reflection-padded
    if it runs off-frame."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    max_dim = max(bw, bh)
    cx, cy = x1 + bw / 2, y1 + bh / 2

    crop_size = int(max_dim * expansion_factor)
    x = int(cx - crop_size / 2)
    y = int(cy - crop_size / 2)

    crop_x1, crop_y1 = max(0, x), max(0, y)
    crop_x2, crop_y2 = min(w, x + crop_size), min(h, y + crop_size)

    top_pad, left_pad = max(0, -y), max(0, -x)
    bottom_pad, right_pad = max(0, (y + crop_size) - h), max(0, (x + crop_size) - w)

    if crop_x2 > crop_x1 and crop_y2 > crop_y1:
        cropped = img[crop_y1:crop_y2, crop_x1:crop_x2, :]
    else:
        cropped = np.zeros((0, 0, 3), dtype=img.dtype)

    return cv2.copyMakeBorder(cropped, top_pad, bottom_pad, left_pad, right_pad, cv2.BORDER_REFLECT_101)


def _letterbox(img: np.ndarray, size: int) -> np.ndarray:
    old = img.shape[:2]
    ratio = size / max(old)
    scaled = tuple(int(x * ratio) for x in old)
    interp = cv2.INTER_LANCZOS4 if ratio > 1.0 else cv2.INTER_AREA
    resized = cv2.resize(img, (scaled[1], scaled[0]), interpolation=interp)
    dh, dw = size - scaled[0], size - scaled[1]
    top, bottom = dh // 2, dh - dh // 2
    left, right = dw // 2, dw - dw // 2
    return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_REFLECT_101)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


class LivenessDetector:
    def __init__(
        self,
        model_path: str,
        threshold: float = 0.85,
        model_img_size: Optional[int] = None,
        variant: Optional[str] = None,  # "minivision_80" | "facenox_128" | None (auto)
        crop_scale: Optional[float] = None,
    ):
        self.threshold = threshold

        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        out_shape = self.session.get_outputs()[0].shape  # e.g. ['batch', 2] or ['batch', 3]
        num_classes = out_shape[1] if isinstance(out_shape[1], int) else None

        if model_img_size is not None:
            self.model_img_size = model_img_size
        else:
            shape = self.session.get_inputs()[0].shape
            h = shape[2]
            self.model_img_size = int(h) if isinstance(h, int) else 128

        if variant is not None:
            self.variant = variant
        elif self.model_img_size == 80:
            self.variant = "minivision_80"
        else:
            self.variant = "facenox_128"

        if self.variant == "minivision_80":
            self.crop_scale = crop_scale if crop_scale is not None else 2.7
        else:
            self.crop_scale = crop_scale if crop_scale is not None else 1.5

        logger.info(
            "LivenessDetector loaded from %s (variant=%s, input_size=%dx%d, "
            "output_classes=%s, crop_scale=%.2f, threshold=%.2f)",
            model_path, self.variant, self.model_img_size, self.model_img_size,
            num_classes, self.crop_scale, threshold,
        )
    
    def check(self, img_bgr: np.ndarray, bbox: tuple) -> LivenessResult:
        if self.variant == "minivision_80":
            return self._check_minivision(img_bgr, bbox)
        return self._check_facenox(img_bgr, bbox)

    # ------------------------------------------------------------------
    def _check_minivision(self, img_bgr: np.ndarray, bbox: tuple) -> LivenessResult:
        crop = _clamp_crop(img_bgr, bbox, self.crop_scale)

        if crop.size == 0:
            return LivenessResult(
                is_live=False,
                confidence=0.0,
                real_score=0.0,
                raw={"error": "empty_crop"},
            )

        resized = cv2.resize(crop, (self.model_img_size, self.model_img_size))

        blob = resized.astype(np.float32)
        blob = blob.transpose(2, 0, 1)
        blob = np.expand_dims(blob, axis=0)

        outputs = self.session.run(None, {self.input_name: blob})
        logits = outputs[0][0]

        probs = _softmax(logits)

        label = int(np.argmax(probs))

        real_score = float(probs[2])



        return LivenessResult(
            is_live=(label == 2),
            confidence=real_score,
            real_score=real_score,
            raw={
                "label": label,
                "probs": probs.tolist(),
                "logits": logits.tolist(),
            },
        )

    def _check_facenox(self, img_bgr: np.ndarray, bbox: tuple) -> LivenessResult:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        crop = _reflect_crop(img_rgb, bbox, self.crop_scale)
        padded = _letterbox(crop, self.model_img_size)

        blob = (
            padded.transpose(2, 0, 1).astype(np.float32) / 255.0
        )[np.newaxis, ...]

        logits = self.session.run(None, {self.input_name: blob})[0][0]

        real_logit = float(logits[0])
        spoof_logit = float(logits[1])

        logit_diff = real_logit - spoof_logit
        real_score = float(1 / (1 + np.exp(-logit_diff)))

        p = max(1e-6, min(1 - 1e-6, self.threshold))
        logit_threshold = float(np.log(p / (1 - p)))

        return LivenessResult(
            is_live=logit_diff >= logit_threshold,
            confidence=abs(logit_diff),
            real_score=real_score,
            raw={
                "real_logit": real_logit,
                "spoof_logit": spoof_logit,
            },
        )
