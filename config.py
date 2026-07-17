"""
config.py
---------
Responsibility: Central Configuration ONLY.

Every other module imports `settings` from here instead of reading
os.environ directly. This is the single source of truth for:
thresholds, camera settings, ports, URLs, FPS, API keys, S3, model
paths, and logging.

Never does: AI, camera I/O, HTTP calls, business logic.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", protected_namespaces=("settings_",)
    )

    # ---- Server ----
    app_host: str = "0.0.0.0"
    app_port: int = 8001
    log_level: str = "INFO"

    # ---- Camera ----
    camera_source: str = "0"
    camera_reconnect_delay_sec: int = 3
    camera_target_fps: int = 15
    camera_id: str = "CAM-01"

    # ---- Model paths ----
    model_dir: str = "./models"
    scrfd_model_path: str = "./models/scrfd.onnx"
    arcface_model_path: str = "./models/arcface.onnx"
    minifasnet_model_path: str = "./models/minifasnet.onnx"

    # ---- Thresholds ----
    detection_confidence_threshold: float = 0.6
    liveness_threshold: float = 0.0
    match_similarity_threshold: float = 0.60
    duplicate_enroll_threshold: float = 0.60

    # ---- Attendance / dedup ----
    event_cooldown_sec: int = 120

    # ---- Storage ----
    storage_backend: str = "local"  # local | s3  (s3 = any S3-compatible provider, e.g. iDrive e2)
    embeddings_dir: str = "./embeddings"
    archive_dir: str = "./archive"
    s3_endpoint_url: str = ""  # e.g. https://xxx.idrivee2-xx.com  (blank = real AWS S3)
    s3_access_key_id: str = ""
    s3_secret_access_key: str = ""
    s3_region: str = "us-east-1"
    s3_bucket_name: str = ""

    # ---- Node.js HRMS integration ----
    hrms_event_url: str = "http://localhost:4000/api/attendance/event"
    hrms_api_key: str = "change-me"
    hrms_request_timeout_sec: int = 5


# Singleton — import this everywhere: `from config import settings`
settings = Settings()