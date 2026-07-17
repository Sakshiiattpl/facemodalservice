from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from detector import SCRFDDetector, Face
from align import align_face
from liveness import LivenessDetector
from recognition import ArcFaceRecognizer
from matcher import FaceMatcher

logger = logging.getLogger("face-service.pipeline")


@dataclass
class RecognitionResult:
    status: str
    bbox: tuple
    confidence: float

    employee_id: Optional[str] = None
    employee_name: Optional[str] = None
    is_blacklisted: bool = False

    embedding: Optional[np.ndarray] = None


class RecognitionPipeline:
    def __init__(
        self,
        detector: SCRFDDetector,
        liveness_detector: LivenessDetector,
        recognizer: ArcFaceRecognizer,
        matcher: FaceMatcher,
        event_cooldown_sec: int = 120,
    ):
        self.detector = detector
        self.liveness_detector = liveness_detector
        self.recognizer = recognizer
        self.matcher = matcher
        self.event_cooldown_sec = event_cooldown_sec
        self._last_seen: dict[str, float] = {}

    def process_frame(
        self,
        frame: np.ndarray,
        faces: List[Face]
    ) -> List[RecognitionResult]:

        results = []

        for face in faces:
            result = self._process_face(frame, face)

            if result is None:
                result = RecognitionResult(
                    status="unknown",
                    bbox=face.bbox,
                    confidence=0.0,
                )

            # FIX: ab har face ka result hamesha list mein append hoga,
            # chahe registered ho, unknown ho, fake ho, ya blacklisted ho.
            results.append(result)

        return results

    def _process_face(
        self,
        frame: np.ndarray,
        face: Face,
    ) -> Optional[RecognitionResult]:
        liveness = self.liveness_detector.check(frame, face.bbox)

        if not liveness.is_live:
            return RecognitionResult(
                status="fake",
                bbox=face.bbox,
                confidence=liveness.confidence,
            )

        aligned = align_face(frame, face.landmarks)

        embedding = self.recognizer.get_embedding(aligned)

        match = self.matcher.match(embedding)

        if match.employee_id is None:
            return RecognitionResult(
                status="unknown",
                bbox=face.bbox,
                confidence=match.confidence,
                embedding=embedding,
            )

        if match.is_blacklisted:
            return RecognitionResult(
                status="blacklisted",
                bbox=face.bbox,
                confidence=match.confidence,
                employee_id=match.employee_id,
                employee_name=match.employee_name,
                is_blacklisted=match.is_blacklisted,
            )

        if self._in_cooldown(match.employee_id):
            return RecognitionResult(
                status="cooldown_ignored",
                bbox=face.bbox,
                confidence=match.confidence,
                employee_id=match.employee_id,
                employee_name=match.employee_name,
                is_blacklisted=match.is_blacklisted,
            )

        self._mark_seen(match.employee_id)

        return RecognitionResult(
            status="registered",
            bbox=face.bbox,
            confidence=match.confidence,
            employee_id=match.employee_id,
            employee_name=match.employee_name,
            is_blacklisted=match.is_blacklisted,
            embedding=embedding,
        )

    def _in_cooldown(self, employee_id: str) -> bool:
        last_ts = self._last_seen.get(employee_id)

        return (
            last_ts is not None
            and (time.time() - last_ts) < self.event_cooldown_sec
        )

    def _mark_seen(self, employee_id: str) -> None:
        self._last_seen[employee_id] = time.time()