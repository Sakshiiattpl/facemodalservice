import asyncio
import json
import logging
import queue
import sys
import threading
import time
from contextlib import asynccontextmanager
from typing import Optional

# On Windows, asyncio's default ProactorEventLoop conflicts with blocking
# input() calls made from a background thread (like terminal_menu below) —
# it causes input() to raise EOFError immediately, even before the user gets
# a chance to type anything, even without --reload. Switching to the
# SelectorEventLoop policy fixes this. Must be set before uvicorn creates
# the event loop.
if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import cv2
import numpy as np
from fastapi import FastAPI, Body
from fastapi.responses import JSONResponse, Response, StreamingResponse

from config import settings
from camera_manager import CameraManager
from detector import SCRFDDetector
from align import align_face
from liveness import LivenessDetector
from recognition import ArcFaceRecognizer
from matcher import FaceMatcher
from s3_store import EmbeddingStore
from pipeline import RecognitionPipeline
from event_sender import EventSender

logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("face-service")

# ---------------------------------------------------------------------
# Global runtime state (set up in lifespan, used by route handlers)
# ---------------------------------------------------------------------
camera_manager: Optional[CameraManager] = None
matcher: Optional[FaceMatcher] = None
recognizer: Optional[ArcFaceRecognizer] = None
detector: Optional[SCRFDDetector] = None
liveness_detector: Optional[LivenessDetector] = None
pipeline: Optional[RecognitionPipeline] = None
event_sender: Optional[EventSender] = None

_worker_thread: Optional[threading.Thread] = None
_worker_running = False
_subscribers: list[queue.Queue] = []
_subscribers_lock = threading.Lock()

terminal_thread: Optional[threading.Thread] = None

# Pending "unknown face" state, shared between the recognition worker and
# the terminal menu thread.
latest_unknown_embedding = None
latest_unknown_frame = None
latest_unknown_ts: Optional[float] = None
latest_unknown_lock = threading.Lock()

# Tracks which employee_ids we've already printed a "recognized" banner for
# during the current cooldown window, so the terminal doesn't spam on every
# frame while someone stands in front of the camera.
_printed_recognized: set[str] = set()

# Same idea for blacklisted employees and "fake" (spoof) detections — print
# once, then stay quiet for a short window instead of spamming every frame.
_printed_blacklisted: set[str] = set()
_fake_last_printed: float = 0.0
_PRINT_SUPPRESS_SEC = 10.0  # min seconds between repeat prints for the same kind of event


def _broadcast(event: dict) -> None:
    with _subscribers_lock:
        for q in _subscribers:
            try:
                q.put_nowait(event)
            except queue.Full:
                pass


def _recognition_worker_loop():
    """Continuously recognize faces from the live camera feed and fire HRMS events."""
    global _worker_running
    global latest_unknown_embedding, latest_unknown_frame, latest_unknown_ts
    global _fake_last_printed

    poll_interval = 1.0 / max(settings.camera_target_fps, 1)
    prev_time = time.time()

    while _worker_running:
        frame = camera_manager.get_latest_frame() if camera_manager else None

        if frame is None:
            time.sleep(settings.camera_reconnect_delay_sec)
            continue

        display = frame.copy()

        try:
            # Detect faces
            faces = detector.detect(frame)

            # Run full AI pipeline
            results = pipeline.process_frame(frame, faces)

            # Draw boxes
            for i, face in enumerate(faces):
                x1, y1, x2, y2 = map(int, face.bbox)

                color = (0, 255, 255)
                label = "UNKNOWN"

                if i < len(results):
                    r = results[i]

                    if r.status == "registered" or r.status == "cooldown_ignored":
                        color = (0, 255, 0)
                        label = f"{r.employee_name} ({r.employee_id})"

                        # Print a clean "who is this" banner only the FIRST
                        # time we see them (status == "registered"), not on
                        # every cooldown-suppressed frame — avoids console spam.
                        if r.status == "registered" and r.employee_id not in _printed_recognized:
                            _printed_recognized.add(r.employee_id)
                            print(
                                f"\n>>> RECOGNIZED: {r.employee_name} "
                                f"(ID: {r.employee_id})  conf={r.confidence:.3f}  "
                                f"at {time.strftime('%H:%M:%S')}\n"
                            )

                            # Fire the actual attendance event to HRMS. Done
                            # in a background thread — event_sender.send_event()
                            # does a blocking HTTP POST, and running it inline
                            # here would stall the camera/recognition loop
                            # (and drop frames) while waiting on the network.
                            if event_sender is not None:
                                threading.Thread(
                                    target=event_sender.send_event,
                                    kwargs=dict(
                                        employee_id=r.employee_id,
                                        confidence=r.confidence,
                                        camera_id=settings.camera_id,
                                        snapshot=frame.copy(),
                                    ),
                                    daemon=True,
                                ).start()

                        if r.status == "registered":
                            threading.Timer(
                                settings.event_cooldown_sec,
                                _printed_recognized.discard,
                                args=(r.employee_id,),
                            ).start()

                    elif r.status == "blacklisted":
                        color = (0, 0, 255)
                        label = f"BLACKLIST : {r.employee_name}"

                        if r.employee_id not in _printed_blacklisted:
                            _printed_blacklisted.add(r.employee_id)
                            print(
                                f"\n!!! BLACKLISTED PERSON DETECTED: {r.employee_name} "
                                f"(ID: {r.employee_id})  at {time.strftime('%H:%M:%S')}\n"
                            )
                            threading.Timer(
                                _PRINT_SUPPRESS_SEC,
                                _printed_blacklisted.discard,
                                args=(r.employee_id,),
                            ).start()

                    elif r.status == "unknown":
                        color = (0, 255, 255)
                        label = "UNKNOWN"

                        if r.embedding is not None:
                            with latest_unknown_lock:
                                # only print + notify terminal_menu when this
                                # is a genuinely NEW unknown face, not every
                                # frame while one is already pending decision
                                is_new_unknown = latest_unknown_embedding is None
                                latest_unknown_embedding = r.embedding.copy()
                                latest_unknown_frame = frame.copy()
                                latest_unknown_ts = time.time()

                            if is_new_unknown:
                                print(f"\n??? New unknown face at {time.strftime('%H:%M:%S')} — see menu below\n")

                    elif r.status == "fake":
                        color = (0, 0, 255)
                        label = "FAKE"

                        now = time.time()
                        if now - _fake_last_printed > _PRINT_SUPPRESS_SEC:
                            _fake_last_printed = now
                            print(f"\n!!! SPOOF/FAKE FACE DETECTED at {time.strftime('%H:%M:%S')}\n")

                    event = {
                        "status": r.status,
                        "employee_id": r.employee_id,
                        "employee_name": r.employee_name,
                        "confidence": round(r.confidence, 4),
                        "bbox": r.bbox,
                        "ts": time.time(),
                    }

                    _broadcast(event)

                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                cv2.rectangle(display, (x1, y1 - 28), (x2, y1), color, -1)
                cv2.putText(
                    display, label, (x1 + 5, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2,
                )

            # FPS
            current = time.time()
            fps = 1.0 / max(current - prev_time, 0.0001)
            prev_time = current

            cv2.putText(display, f"FPS : {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(display, f"Camera : {settings.camera_id}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(display, f"Gallery : {matcher.gallery_size()}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            cv2.imshow("ATTPL Face Recognition", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                _worker_running = False
                break

        except Exception as e:
            logger.exception("pipeline.process_frame failed: %s", e)

        time.sleep(poll_interval)

    cv2.destroyAllWindows()


def terminal_menu():
    """Console-based decision loop for unknown faces: Register / Ignore / Blacklist.

    Wrapped so that if stdin isn't available (e.g. under `uvicorn --reload`'s
    subprocess on Windows), input() raising EOFError doesn't kill the thread —
    it just backs off and retries, and a warning is logged once.
    """
    global latest_unknown_embedding, latest_unknown_frame, latest_unknown_ts

    warned_no_stdin = False

    while True:
        with latest_unknown_lock:
            emb = latest_unknown_embedding

        if emb is None:
            time.sleep(1)
            continue

        print("\n===================================")
        print(" UNKNOWN FACE DETECTED")
        print("===================================")
        print("1. Register")
        print("2. Ignore")
        print("3. Blacklist Existing User")
        print("===================================")

        try:
            choice = input("Choice : ").strip()
        except EOFError:
            if not warned_no_stdin:
                logger.warning(
                    "terminal_menu: stdin not available (EOFError) — "
                    "run without --reload for terminal input to work. "
                    "Falling back to polling."
                )
                warned_no_stdin = True
            time.sleep(2)
            continue

        if choice == "1":
            employee_id = input("Employee ID : ").strip()
            employee_name = input("Employee Name : ").strip()

            duplicate = matcher.find_duplicate(emb)
            if duplicate.employee_id is not None and duplicate.employee_id != employee_id:
                print(
                    f"✗ Already enrolled as '{duplicate.employee_id}' "
                    f"(confidence={duplicate.confidence:.3f}). Registration skipped."
                )
            else:
                matcher.add_employee(
                    employee_id=employee_id,
                    employee_name=employee_name,
                    embedding=emb,
                )
                print("✓ Registered Successfully")

            with latest_unknown_lock:
                latest_unknown_embedding = None
                latest_unknown_frame = None
                latest_unknown_ts = None

        elif choice == "2":
            with latest_unknown_lock:
                latest_unknown_embedding = None
                latest_unknown_frame = None
                latest_unknown_ts = None

        elif choice == "3":
            employee_id = input("Employee ID : ").strip()

            if matcher.blacklist_employee(employee_id):
                print("✓ Blacklisted")
            else:
                print("Employee not found")

            # NOTE: this blacklists an *existing* employee_id typed in,
            # unrelated to the pending unknown face — clear pending too so
            # the menu doesn't immediately re-prompt for the same face.
            with latest_unknown_lock:
                latest_unknown_embedding = None
                latest_unknown_frame = None
                latest_unknown_ts = None

        time.sleep(1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global camera_manager, matcher, recognizer, detector, liveness_detector
    global pipeline, event_sender, _worker_thread, _worker_running
    global terminal_thread

    terminal_thread = threading.Thread(target=terminal_menu, daemon=True)
    terminal_thread.start()

    camera_manager = CameraManager(
        source=settings.camera_source,
        reconnect_delay_sec=settings.camera_reconnect_delay_sec,
        target_fps=settings.camera_target_fps,
        camera_id=settings.camera_id,
    )
    camera_manager.start()

    detector = SCRFDDetector(settings.scrfd_model_path, det_thresh=settings.detection_confidence_threshold)
    liveness_detector = LivenessDetector(settings.minifasnet_model_path, threshold=settings.liveness_threshold)
    recognizer = ArcFaceRecognizer(settings.arcface_model_path)

    store = EmbeddingStore(
        backend=settings.storage_backend,
        embeddings_dir=settings.embeddings_dir,
        archive_dir=settings.archive_dir,
        s3_bucket_name=settings.s3_bucket_name,
        s3_endpoint_url=settings.s3_endpoint_url,
        s3_access_key_id=settings.s3_access_key_id,
        s3_secret_access_key=settings.s3_secret_access_key,
        s3_region=settings.s3_region,
    )
    matcher = FaceMatcher(
        store,
        match_threshold=settings.match_similarity_threshold,
        duplicate_threshold=settings.duplicate_enroll_threshold,
    )

    pipeline = RecognitionPipeline(
        detector, liveness_detector, recognizer, matcher,
        event_cooldown_sec=settings.event_cooldown_sec,
    )
    event_sender = EventSender(
        settings.hrms_event_url, settings.hrms_api_key, timeout_sec=settings.hrms_request_timeout_sec
    )

    _worker_running = True
    _worker_thread = threading.Thread(target=_recognition_worker_loop, daemon=True)
    _worker_thread.start()

    logger.info("face-service fully online: camera + AI pipeline + recognition worker started")
    yield

    _worker_running = False
    if _worker_thread is not None:
        _worker_thread.join(timeout=5)
    camera_manager.stop()
    logger.info("face-service shutting down")


app = FastAPI(
    title="ATTPL Face Recognition AI Service",
    description="Python AI-only microservice. Business logic lives in the Node.js HRMS.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    frame_age = camera_manager.get_latest_frame_age_sec() if camera_manager else None
    return {
        "status": "ok",
        "service": "face-service",
        "camera_id": settings.camera_id,
        "camera_connected": camera_manager.is_connected() if camera_manager else False,
        "latest_frame_age_sec": frame_age,
        "gallery_size": matcher.gallery_size() if matcher else 0,
        "recognition_worker_running": _worker_running,
    }


@app.get("/preview")
def preview_stream():
    frame = camera_manager.get_latest_frame() if camera_manager else None
    if frame is None:
        return JSONResponse(status_code=503, content={"detail": "No frame available yet — camera not connected"})
    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        return JSONResponse(status_code=500, content={"detail": "Failed to encode frame"})
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.get("/recognize/stream")
async def recognize_stream():
    """Server-Sent Events tap into the live recognition worker (for monitoring UIs).
    Listen for {"status": "unknown", "action_required": true} events — when you
    see one, call GET /terminal/pending (and /terminal/pending/preview for a
    snapshot) then POST /terminal/register or /terminal/blacklist.
    """
    q: queue.Queue = queue.Queue(maxsize=50)
    with _subscribers_lock:
        _subscribers.append(q)

    async def event_generator():
        try:
            while True:
                try:
                    event = await asyncio.get_event_loop().run_in_executor(None, q.get, True, 15)
                    yield f"data: {json.dumps(event)}\n\n"
                except queue.Empty:
                    yield ": keep-alive\n\n"
        finally:
            with _subscribers_lock:
                if q in _subscribers:
                    _subscribers.remove(q)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/enroll")
def enroll_employee(
    employee_id: str = Body(...),
    employee_name: str = Body(...),
    num_frames: int = Body(10),
):
    """Capture frames from the live camera, verify liveness, embed, dedup-check, and save."""

    if camera_manager is None or not camera_manager.is_connected():
        return JSONResponse(status_code=503, content={"detail": "Camera not connected"})

    embeddings = []
    attempts = 0
    max_attempts = num_frames * 3

    while len(embeddings) < num_frames and attempts < max_attempts:
        attempts += 1

        frame = camera_manager.get_latest_frame()
        if frame is None:
            time.sleep(0.2)
            continue

        faces = detector.detect(frame)
        print("Faces Found:", len(faces))

        if len(faces) != 1:
            time.sleep(0.15)
            continue

        face = faces[0]

        live = liveness_detector.check(frame, face.bbox)
        print("Live:", live.is_live, "Confidence:", live.confidence, "Raw:", live.raw)

        if not live.is_live:
            time.sleep(0.15)
            continue

        aligned = align_face(frame, face.landmarks)
        embedding = recognizer.get_embedding(aligned)
        embeddings.append(embedding)

        time.sleep(0.15)

    if len(embeddings) < max(3, num_frames // 2):
        return JSONResponse(
            status_code=422,
            content={
                "detail": (
                    f"Could not capture enough live, single-face frames "
                    f"({len(embeddings)}/{num_frames})"
                )
            },
        )

    mean_embedding = np.mean(embeddings, axis=0)
    mean_embedding /= np.linalg.norm(mean_embedding)

    duplicate = matcher.find_duplicate(mean_embedding)
    if duplicate.employee_id is not None and duplicate.employee_id != employee_id:
        return JSONResponse(
            status_code=409,
            content={
                "detail": "Face already enrolled under a different employee ID",
                "existing_employee_id": duplicate.employee_id,
                "confidence": duplicate.confidence,
            },
        )

    matcher.add_employee(
        employee_id=employee_id,
        employee_name=employee_name,
        embedding=mean_embedding,
    )

    return {
        "status": "enrolled",
        "employee_id": employee_id,
        "frames_used": len(embeddings),
        "gallery_size": matcher.gallery_size(),
    }


@app.delete("/employee/{employee_id}")
def delete_employee(employee_id: str):
    removed = matcher.remove_employee(employee_id)
    if not removed:
        return JSONResponse(status_code=404, content={"detail": f"Employee {employee_id} not found"})
    return {"status": "removed", "employee_id": employee_id, "gallery_size": matcher.gallery_size()}


@app.post("/gallery/reload")
def reload_gallery():
    matcher.reload()
    return {"status": "reloaded", "gallery_size": matcher.gallery_size()}


# ---------------------------------------------------------------------
# Unknown-face API flow (replaces the old blocking console terminal_menu)
# ---------------------------------------------------------------------

@app.get("/terminal/pending")
def terminal_pending():
    """Check whether there is currently an unknown face waiting for a
    register/blacklist/ignore decision. Poll this (or watch /recognize/stream
    for an 'unknown' event) from the HRMS UI instead of a console prompt."""
    with latest_unknown_lock:
        pending = latest_unknown_embedding is not None
        ts = latest_unknown_ts

    return {
        "pending": pending,
        "detected_at": ts,
        "age_sec": (time.time() - ts) if ts else None,
    }


@app.get("/terminal/pending/preview")
def terminal_pending_preview():
    """Return a JPEG snapshot of the currently pending unknown face frame,
    so the HRMS UI can show it to whoever is approving register/blacklist."""
    with latest_unknown_lock:
        frame = latest_unknown_frame.copy() if latest_unknown_frame is not None else None

    if frame is None:
        return JSONResponse(status_code=404, content={"detail": "No unknown face pending"})

    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        return JSONResponse(status_code=500, content={"detail": "Failed to encode frame"})
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.post("/terminal/register")
def terminal_register(data: dict = Body(...)):
    """Register the currently pending unknown face under an employee_id/name."""
    global latest_unknown_embedding, latest_unknown_frame, latest_unknown_ts

    employee_id = data["employee_id"]
    employee_name = data.get("employee_name", employee_id)

    with latest_unknown_lock:
        if latest_unknown_embedding is None:
            return JSONResponse(status_code=404, content={"detail": "No unknown face available"})
        emb = latest_unknown_embedding.copy()

    # Duplicate check — same as /enroll — so the same face can't be
    # registered twice under two different employee_ids.
    duplicate = matcher.find_duplicate(emb)
    if duplicate.employee_id is not None and duplicate.employee_id != employee_id:
        return JSONResponse(
            status_code=409,
            content={
                "detail": "Face already enrolled under a different employee ID",
                "existing_employee_id": duplicate.employee_id,
                "confidence": duplicate.confidence,
            },
        )

    matcher.add_employee(
        employee_id=employee_id,
        employee_name=employee_name,
        embedding=emb,
    )

    with latest_unknown_lock:
        latest_unknown_embedding = None
        latest_unknown_frame = None
        latest_unknown_ts = None

    return {"status": "registered", "employee_id": employee_id, "employee_name": employee_name}


@app.post("/terminal/ignore")
def terminal_ignore():
    """Discard the currently pending unknown face without registering it."""
    global latest_unknown_embedding, latest_unknown_frame, latest_unknown_ts

    with latest_unknown_lock:
        had_pending = latest_unknown_embedding is not None
        latest_unknown_embedding = None
        latest_unknown_frame = None
        latest_unknown_ts = None

    if not had_pending:
        return JSONResponse(status_code=404, content={"detail": "No unknown face pending"})

    return {"status": "ignored"}


@app.post("/terminal/blacklist")
def terminal_blacklist(data: dict = Body(...)):
    """Blacklist an existing employee_id (not the pending unknown face)."""
    employee_id = data["employee_id"]

    ok = matcher.blacklist(employee_id)
    if not ok:
        return JSONResponse(status_code=404, content={"detail": "Employee not found"})

    return {"status": "blacklisted", "employee_id": employee_id}


@app.post("/terminal/unblacklist")
def terminal_unblacklist(data: dict = Body(...)):
    employee_id = data["employee_id"]

    ok = matcher.whitelist_employee(employee_id)
    if not ok:
        return JSONResponse(status_code=404, content={"detail": "Employee not found"})

    return {"status": "active", "employee_id": employee_id}


if __name__ == "__main__":
    import uvicorn

    # reload=True spawns the real server in a subprocess whose stdin isn't
    # reliably attached (especially on Windows) — that's what caused the
    # EOFError crash in terminal_menu(). Keep reload=False while you need
    # the terminal register/blacklist prompts to work.
    uvicorn.run("app:app", host=settings.app_host, port=settings.app_port, reload=False)