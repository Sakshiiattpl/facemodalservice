"""
event_sender.py
----------------
Responsibility: Communication with HRMS ONLY.

After recognition: Employee ID -> Confidence -> Timestamp -> Camera ID
-> Snapshot -> POST Request -> Node Backend.

Nothing else.
"""

from __future__ import annotations

import base64
import logging
from datetime import datetime, timezone
from typing import Optional

import cv2
import numpy as np
import requests

logger = logging.getLogger("face-service.event_sender")


class EventSender:
    def __init__(self, hrms_event_url: str, api_key: str, timeout_sec: int = 5):
        self.hrms_event_url = hrms_event_url
        self.api_key = api_key
        self.timeout_sec = timeout_sec

    def send_event(
        self,
        employee_id: str,
        confidence: float,
        camera_id: str,
        snapshot: Optional[np.ndarray] = None,
    ) -> bool:
        payload = {
            "employee_id": employee_id,
            "confidence": round(float(confidence), 4),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "camera_id": camera_id,
        }
        if snapshot is not None:
            ok, buf = cv2.imencode(".jpg", snapshot)
            if ok:
                payload["snapshot"] = base64.b64encode(buf.tobytes()).decode("utf-8")

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

        try:
            resp = requests.post(
                self.hrms_event_url, json=payload, headers=headers, timeout=self.timeout_sec
            )
            resp.raise_for_status()
            logger.info("Event sent for %s (status=%s)", employee_id, resp.status_code)
            return True
        except requests.RequestException as e:
            logger.error("Failed to send event for %s: %s", employee_id, e)
            return False