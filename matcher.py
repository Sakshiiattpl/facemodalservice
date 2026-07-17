"""
matcher.py
----------
Responsibility: Identity Matching ONLY.

Supports:
- Face Matching
- Duplicate Detection
- Runtime Enrollment
- Runtime Blacklist

Returns one of:
    registered
    unknown
    blacklisted
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Dict, Optional, Set

import numpy as np

from s3_store import EmbeddingStore

logger = logging.getLogger("face-service.matcher")


# ---------------------------------------------------------

@dataclass
class MatchResult:
    employee_id: Optional[str]
    employee_name: Optional[str]
    confidence: float
    status: str  # registered | unknown | blacklisted
    is_blacklisted: bool = False


# ---------------------------------------------------------

class FaceMatcher:
    def __init__(
        self,
        store: EmbeddingStore,
        match_threshold: float = 0.45,
        duplicate_threshold: float = 0.60,
    ):
        self.store = store

        self.match_threshold = match_threshold
        self.duplicate_threshold = duplicate_threshold

        self._gallery: Dict[str, dict] = {}
        self._blacklist: Set[str] = set()

        self._lock = threading.RLock()

        self.reload()

    # ---------------------------------------------------------

    def reload(self):
        gallery = self.store.load_all()

        with self._lock:
            self._gallery = gallery

        logger.info("Gallery reloaded: %d employees", len(gallery))

    def gallery_size(self):
        with self._lock:
            return len(self._gallery)

    # ---------------------------------------------------------

    def _best_match(self, embedding):

        with self._lock:
            gallery_items = list(self._gallery.items())

        best_data = None
        best_sim = -1.0

        for _, data in gallery_items:

            similarity = float(np.dot(embedding, data["embedding"]))

            if similarity > best_sim:
                best_data = data
                best_sim = similarity

        return best_data, best_sim

    # ---------------------------------------------------------

    def match(self, embedding) -> MatchResult:

        data, best_sim = self._best_match(embedding)
        logger.debug(
           "Match=%s similarity=%.3f",
            data["employee_id"] if data else None,
             best_sim
        )

        # Unknown
        if data is None or best_sim < self.match_threshold:

            return MatchResult(
                employee_id=None,
                employee_name=None,
                confidence=max(best_sim, 0.0),
                status="unknown",
            )

        # Blacklisted
        if data.get("is_blacklisted", False):

            return MatchResult(
            employee_id=data["employee_id"],
            employee_name=data["employee_name"],
            confidence=best_sim,
            status="blacklisted",
            is_blacklisted=True,
        )

        # Registered

        return MatchResult(
        employee_id=data["employee_id"],
        employee_name=data["employee_name"],
        confidence=best_sim,
        status="registered",
        is_blacklisted=False,
    )

    # ---------------------------------------------------------

    def find_duplicate(self, embedding) -> MatchResult:

        data, best_sim = self._best_match(embedding)

        if data is not None and best_sim >= self.duplicate_threshold:

            return MatchResult(
            employee_id=data["employee_id"],
            employee_name=data["employee_name"],
            confidence=best_sim,
            status="registered",
            is_blacklisted=data.get("is_blacklisted", False),
        )
        print("Duplicate Similarity:", best_sim)

        return MatchResult(
        employee_id=None,
        employee_name=None,
        confidence=max(best_sim, 0.0),
        status="unknown",
        
    )
    

    # ---------------------------------------------------------

    def add_employee(
        self,
        employee_id: str,
        employee_name: str,
        embedding,
    ):

        self.store.save(
           employee_id,
           employee_name,
           embedding,
           False,
        )

        self.reload()

        logger.info("Employee %s enrolled successfully", employee_id)

    # ---------------------------------------------------------

    def remove_employee(self, employee_id):

        existed = self.store.delete(employee_id, archive=True)

        with self._lock:
            existed = self._gallery.pop(employee_id, None) is not None or existed
            

        if existed:
            logger.info("Employee %s removed", employee_id)

        return existed

    # ---------------------------------------------------------
    # BLACKLIST
    # ---------------------------------------------------------

    def blacklist_employee(self, employee_id):

        with self._lock:

            if employee_id not in self._gallery:
                return False

            self._gallery[employee_id]["is_blacklisted"] = True

            self.store.save(
                employee_id,
                self._gallery[employee_id]["employee_name"],
                self._gallery[employee_id]["embedding"],
                True,
            )

        logger.info("Employee %s added to blacklist", employee_id)

        return True

    def whitelist_employee(self, employee_id):

        with self._lock:

            if employee_id not in self._gallery:
                return False

            self._gallery[employee_id]["is_blacklisted"] = False

            self.store.save(
               employee_id,
               self._gallery[employee_id]["employee_name"],
               self._gallery[employee_id]["embedding"],
               False,
            )

        logger.info("Employee %s removed from blacklist", employee_id)

        return True

    def is_blacklisted(self, employee_id: str):

        with self._lock:
            return employee_id in self._blacklist

    def list_blacklisted(self):

        with self._lock:
            return list(self._blacklist)