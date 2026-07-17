"""
s3_store.py
-----------
Responsibility: Embedding Storage ONLY.

Supports: Local Storage, S3-compatible storage (e.g. iDrive e2 — any
provider that speaks the S3 API works via endpoint_url).

Functions: Load, Save, Delete, Archive, Reload.

Never does: detection, alignment, liveness, embedding math, matching
decisions. matcher.py owns the in-memory gallery and match logic;
this file only persists/retrieves raw embedding bytes.
"""

from __future__ import annotations

import io
import logging
import os

from datetime import datetime
from typing import Optional


import numpy as np

logger = logging.getLogger("face-service.s3_store")


class EmbeddingStore:
    def __init__(
        self,
        backend: str = "local",
        embeddings_dir: str = "./embeddings",
        archive_dir: str = "./archive",
        s3_bucket_name: str = "",
        s3_endpoint_url: str = "",
        s3_access_key_id: str = "",
        s3_secret_access_key: str = "",
        s3_region: str = "us-east-1",
    ):
        self.backend = backend
        self.embeddings_dir = embeddings_dir
        self.archive_dir = archive_dir
        self.s3_bucket_name = s3_bucket_name
        self._s3_client = None

        os.makedirs(self.embeddings_dir, exist_ok=True)
        os.makedirs(self.archive_dir, exist_ok=True)

        if self.backend == "s3":
            import boto3  # local import: keep local-only deployments free of the dependency

            self._s3_client = boto3.client(
                "s3",
                endpoint_url=s3_endpoint_url or None,  # blank -> real AWS S3
                aws_access_key_id=s3_access_key_id,
                aws_secret_access_key=s3_secret_access_key,
                region_name=s3_region,
            )
            logger.info(
                "EmbeddingStore backend=s3 bucket=%s endpoint=%s",
                s3_bucket_name, s3_endpoint_url or "(default AWS)",
            )
        else:
            logger.info("EmbeddingStore backend=local dir=%s", self.embeddings_dir)

    # ------------------------------------------------------------------
    def save(
        self,
        employee_id: str,
        employee_name: str,
        embedding: np.ndarray,
        is_blacklisted: bool = False,
    ) -> None:
        
        embedding = embedding.astype(np.float32)
        embedding /= np.linalg.norm(embedding)

        data = {
            "employee_id": employee_id,
            "employee_name": employee_name,
            "is_blacklisted": is_blacklisted,
            "embedding": embedding,
    }

        if self.backend == "s3":
           buf = io.BytesIO()
           np.save(buf, data, allow_pickle=True)
           buf.seek(0)

           self._s3_client.put_object(
               Bucket=self.s3_bucket_name,
               Key=f"embeddings/{employee_id}.npy",
               Body=buf.getvalue(),
            )
        else:
            np.save(
               os.path.join(self.embeddings_dir, f"{employee_id}.npy"),
               data,
               allow_pickle=True,
            )   

        logger.info("Saved %s", employee_id)

    def load(self, employee_id: str):

        try:

            if self.backend == "s3":
                obj = self._s3_client.get_object(
                   Bucket=self.s3_bucket_name,
                   Key=f"embeddings/{employee_id}.npy",
                )

                return np.load(
                    io.BytesIO(obj["Body"].read()),
                    allow_pickle=True,
                ).item()

            path = os.path.join(
                self.embeddings_dir,
                f"{employee_id}.npy",
            )

            if not os.path.exists(path):
                return None

            return np.load(
                path,
                allow_pickle=True,
            ).item()

        except Exception:
            logger.exception("Failed to load embedding for %s", employee_id)
            return None

    def delete(self, employee_id: str, archive: bool = True) -> bool:
        """Delete an employee's embedding. If archive=True, keep a copy in archive_dir first."""
        if archive:
            data = self.load(employee_id)

            if data is not None:
                self.archive(employee_id, data)

        if self.backend == "s3":
            self._s3_client.delete_object(
                Bucket=self.s3_bucket_name, Key=f"embeddings/{employee_id}.npy"
            )
            return True
        else:
            path = os.path.join(self.embeddings_dir, f"{employee_id}.npy")
            if os.path.exists(path):
                os.remove(path)
                return True
            return False

    def archive(self, employee_id: str, data: dict):

        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")

        name = f"{employee_id}_{ts}.npy"

        if self.backend == "s3":

            buf = io.BytesIO()

            np.save(buf, data, allow_pickle=True)

            buf.seek(0)

            self._s3_client.put_object(
                Bucket=self.s3_bucket_name,
                Key=f"archive/{name}",
                Body=buf.getvalue(),
            )

        else:

            np.save(
                os.path.join(self.archive_dir, name),
                data,
                allow_pickle=True,
            )


    def load_all(self):

        result = {}

        if self.backend == "s3":

            paginator = self._s3_client.get_paginator("list_objects_v2")

            for page in paginator.paginate(
                Bucket=self.s3_bucket_name,
                Prefix="embeddings/",
            ):

                for obj in page.get("Contents", []):

                    key = obj["Key"]

                    if not key.endswith(".npy"):
                       continue

                    body = self._s3_client.get_object(
                        Bucket=self.s3_bucket_name,
                        Key=key,
                    )["Body"].read()

                    data = np.load(
                        io.BytesIO(body),
                        allow_pickle=True,
                    ).item()

                    result[data["employee_id"]] = data

        else:

            for file in os.listdir(self.embeddings_dir):

                if not file.endswith(".npy"):
                   continue

                data = np.load(
                    os.path.join(self.embeddings_dir, file),
                    allow_pickle=True,
                ).item()

                result[data["employee_id"]] = data

        return result