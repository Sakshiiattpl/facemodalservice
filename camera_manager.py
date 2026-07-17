"""
camera_manager.py
------------------
Responsibility: Camera Controller ONLY.

Handles: USB camera, RTSP camera, camera reconnect, a shared frame
buffer, and exposing the latest frame to callers.

Never does: AI (detection/liveness/embedding), matching, HTTP calls,
business logic. Those live in detector.py / pipeline.py / matcher.py /
event_sender.py.

Design notes:
- Runs frame capture in a background thread so a slow/blocked camera
  read never blocks the FastAPI event loop.
- Keeps only the single latest frame in memory (not a queue) — this
  is a live-attendance system, not a video archiver, so stale frames
  should be dropped rather than backed up.
- On read failure or camera disconnect, retries opening the source
  after `reconnect_delay_sec`, forever, logging each attempt.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger("face-service.camera_manager")


class CameraManager:
    def __init__(
        self,
        source: str,
        reconnect_delay_sec: int = 3,
        target_fps: int = 15,
        camera_id: str = "CAM-01",
    ):
        # OpenCV wants an int for local device indices (e.g. "0") and
        # a str URL for RTSP/HTTP streams — normalize here once.
        self._source = int(source) if str(source).isdigit() else source
        self._reconnect_delay_sec = reconnect_delay_sec
        self._min_frame_interval = 1.0 / target_fps if target_fps > 0 else 0
        self.camera_id = camera_id

        self._cap: Optional[cv2.VideoCapture] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_ts: float = 0.0
        self._lock = threading.Lock()

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._connected = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Start the background capture thread. Idempotent."""
        if self._running:
            logger.warning("CameraManager[%s] already running", self.camera_id)
            return
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info("CameraManager[%s] started (source=%s)", self.camera_id, self._source)

    def stop(self) -> None:
        """Stop the background thread and release the camera."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._release()
        logger.info("CameraManager[%s] stopped", self.camera_id)

    # ------------------------------------------------------------------
    # Public API — consumed by pipeline.py (later step) and app.py /preview
    # ------------------------------------------------------------------
    def get_latest_frame(self) -> Optional[np.ndarray]:
        """Return a copy of the most recent frame, or None if none yet."""
        with self._lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def get_latest_frame_age_sec(self) -> Optional[float]:
        with self._lock:
            if self._latest_frame_ts == 0.0:
                return None
            return time.time() - self._latest_frame_ts

    def is_connected(self) -> bool:
        return self._connected

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _open(self) -> bool:
        self._release()
        cap = cv2.VideoCapture(self._source)
        if not cap.isOpened():
            cap.release()
            return False
        self._cap = cap
        self._connected = True
        logger.info("CameraManager[%s] connected", self.camera_id)
        return True

    def _release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._connected = False

    def _capture_loop(self) -> None:
        while self._running:
            if self._cap is None or not self._connected:
                if not self._open():
                    logger.warning(
                        "CameraManager[%s] failed to open source=%s, retrying in %ss",
                        self.camera_id, self._source, self._reconnect_delay_sec,
                    )
                    time.sleep(self._reconnect_delay_sec)
                    continue

            loop_start = time.time()
            ok, frame = self._cap.read()

            if not ok or frame is None:
                logger.warning("CameraManager[%s] read failed, reconnecting", self.camera_id)
                self._release()
                time.sleep(self._reconnect_delay_sec)
                continue

            with self._lock:
                self._latest_frame = frame
                self._latest_frame_ts = time.time()

            # Throttle to target FPS so we don't spin the CPU faster than needed.
            elapsed = time.time() - loop_start
            sleep_for = self._min_frame_interval - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)