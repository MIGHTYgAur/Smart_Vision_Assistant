import sys
import time
from base64 import b64decode
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from detector import ObjectDetector  # noqa: E402


app = FastAPI(title="Vision Assistant API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_detector() -> ObjectDetector:
    return ObjectDetector()


def _serialize_detection(det: Any) -> dict[str, Any]:
    x1, y1, x2, y2 = det.bbox
    return {
        "label": det.label,
        "direction": det.direction,
        "distance_ft": float(det.distance_ft),
        "distance_category": det.distance_category,
        "is_danger": bool(det.is_danger),
        "confidence": float(det.conf),
        "confidence_tier": det.conf_tier,
        "bbox": {
            "x1": int(x1),
            "y1": int(y1),
            "x2": int(x2),
            "y2": int(y2),
        },
        "is_in_path": bool(det.is_in_path),
        "threat_score": float(det.threat_score),
        "motion_scenario": det.motion_scenario,
        "rel_velocity_fps": float(det.rel_velocity_fps),
    }


def _normalize_frame_from_base64(image_b64: str | None) -> np.ndarray | None:
    if not image_b64:
        return None

    payload = image_b64
    if "," in image_b64:
        payload = image_b64.split(",", 1)[1]

    try:
        raw = b64decode(payload)
    except Exception:
        return None

    np_buf = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(np_buf, cv2.IMREAD_COLOR)


def _scenario_message(label: str, direction: str, dist_ft: float, motion_scenario: str, conf_tier: str) -> tuple[str, float]:
    label_phrase = label if conf_tier == "high" else f"possible {label}"
    dist_str = f"{dist_ft:.0f} feet"

    if motion_scenario == "approaching":
        text = f"{label_phrase} approaching, {direction}, {dist_str}!"
        cooldown = 1.5
    elif motion_scenario == "you_approaching":
        text = f"{label_phrase} ahead, {direction}, {dist_str}. You are approaching."
        cooldown = 2.5
    elif motion_scenario == "both":
        text = f"{label_phrase} closing fast, {direction}, {dist_str}!"
        cooldown = 1.5
    else:
        text = f"{label_phrase}, {direction}, {dist_str}."
        cooldown = 3.0

    return text, cooldown


def _danger_message(label: str, direction: str, dist_ft: float, motion_scenario: str) -> tuple[str, float]:
    if motion_scenario == "both":
        text = f"Alert! {label} closing very fast! {direction}, {dist_ft:.0f} feet!"
    elif motion_scenario == "you_approaching":
        text = f"Warning! You are approaching {label}. {direction}, {dist_ft:.0f} feet!"
    else:
        text = f"Alert! {label}, {direction}, {dist_ft:.0f} feet!"
    return text, 1.5


def _navigation_message(free_space: dict[str, bool]) -> tuple[str | None, float]:
    left = bool(free_space.get("left", True))
    center = bool(free_space.get("center", True))
    right = bool(free_space.get("right", True))

    if center and left and right:
        return None, 3.0
    if not center and left and right:
        return "Clear path: left and right.", 3.0
    if not center and left and not right:
        return "Clear path: left only.", 3.0
    if not center and not left and right:
        return "Clear path: right only.", 3.0
    if not left and not center and not right:
        return "No clear path. Stop.", 3.0
    if center and not left and not right:
        return "Path clear ahead.", 3.0
    if center and left and not right:
        return "Path clear ahead and left.", 3.0
    if center and not left and right:
        return "Path clear ahead and right.", 3.0
    return None, 3.0


def _cooldown_ok(cooldowns: dict[str, float], key: str, now: float, cooldown_seconds: float) -> bool:
    last = cooldowns.get(key, 0.0)
    if (now - last) < cooldown_seconds:
        return False
    cooldowns[key] = now
    return True


def _build_alerts(
    detections: list[Any],
    free_space: dict[str, bool],
    cooldowns: dict[str, float],
    voice_enabled: bool,
) -> list[dict[str, Any]]:
    if not voice_enabled:
        return []

    alerts: list[dict[str, Any]] = []
    now = time.monotonic()

    # Priority 1: danger alerts
    for det in detections:
        if not det.is_danger:
            continue
        text, cooldown = _danger_message(det.label, det.direction, float(det.distance_ft), det.motion_scenario)
        key = f"DANGER|{det.label}"
        if _cooldown_ok(cooldowns, key, now, cooldown):
            alerts.append(
                {
                    "type": "alert_tts",
                    "severity": "high",
                    "key": key,
                    "text": text,
                    "distance_ft": float(det.distance_ft),
                    "label": det.label,
                    "direction": det.direction,
                }
            )

    # Priority 2: scenario alerts for non-danger and non-low confidence
    for det in detections:
        if det.is_danger or det.conf_tier == "low":
            continue
        text, cooldown = _scenario_message(
            det.label,
            det.direction,
            float(det.distance_ft),
            det.motion_scenario,
            det.conf_tier,
        )
        key = f"SCENARIO|{det.label}|{det.direction}"
        if _cooldown_ok(cooldowns, key, now, cooldown):
            alerts.append(
                {
                    "type": "alert_tts",
                    "severity": "medium",
                    "key": key,
                    "text": text,
                    "distance_ft": float(det.distance_ft),
                    "label": det.label,
                    "direction": det.direction,
                }
            )

    # Priority 3: navigation cue
    nav_text, nav_cooldown = _navigation_message(free_space)
    if nav_text:
        nav_key = f"NAV|{nav_text[:20]}"
        if _cooldown_ok(cooldowns, nav_key, now, nav_cooldown):
            alerts.append(
                {
                    "type": "alert_tts",
                    "severity": "low",
                    "key": nav_key,
                    "text": nav_text,
                    "distance_ft": None,
                    "label": "navigation",
                    "direction": "ahead",
                }
            )

    return alerts


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/infer")
async def infer(
    file: UploadFile = File(...),
    sensitivity: float = Form(1.0),
    danger_only: bool = Form(False),
) -> dict[str, Any]:
    payload = await file.read()
    np_buf = np.frombuffer(payload, dtype=np.uint8)
    frame = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)

    if frame is None:
        return {"ok": False, "error": "Invalid image payload"}

    detector = get_detector()
    _, detections, free_space = detector.process(frame, sensitivity=sensitivity)

    if danger_only:
        detections = [d for d in detections if d.is_danger]

    return {
        "ok": True,
        "frame_width": int(frame.shape[1]),
        "frame_height": int(frame.shape[0]),
        "free_space": {
            "left": bool(free_space.get("left", True)),
            "center": bool(free_space.get("center", True)),
            "right": bool(free_space.get("right", True)),
        },
        "detections": [_serialize_detection(d) for d in detections],
    }


@app.websocket("/ws/infer")
async def ws_infer(websocket: WebSocket) -> None:
    await websocket.accept()
    detector = get_detector()
    cooldowns: dict[str, float] = {}

    try:
        while True:
            message = await websocket.receive_json()
            msg_type = message.get("type")

            if msg_type == "ping":
                await websocket.send_json({"type": "pong", "ts": time.time()})
                continue

            if msg_type != "frame":
                await websocket.send_json({"type": "error", "error": "Unsupported message type"})
                continue

            frame = _normalize_frame_from_base64(message.get("image"))
            if frame is None:
                await websocket.send_json({"type": "error", "error": "Invalid frame payload"})
                continue

            sensitivity = float(message.get("sensitivity", 1.0))
            danger_only = bool(message.get("danger_only", False))
            voice_enabled = bool(message.get("voice_enabled", True))

            t0 = time.perf_counter()
            _, detections, free_space = detector.process(frame, sensitivity=sensitivity)

            # Keep stable priority order for both UI and TTS decisions.
            detections = sorted(detections, key=lambda d: float(d.threat_score), reverse=True)
            if danger_only:
                detections = [d for d in detections if d.is_danger]

            alerts = _build_alerts(detections, free_space, cooldowns, voice_enabled)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            await websocket.send_json(
                {
                    "type": "inference_result",
                    "ok": True,
                    "frame_width": int(frame.shape[1]),
                    "frame_height": int(frame.shape[0]),
                    "processing_ms": round(elapsed_ms, 2),
                    "free_space": {
                        "left": bool(free_space.get("left", True)),
                        "center": bool(free_space.get("center", True)),
                        "right": bool(free_space.get("right", True)),
                    },
                    "detections": [_serialize_detection(d) for d in detections],
                    "alerts": alerts,
                }
            )
    except WebSocketDisconnect:
        return
