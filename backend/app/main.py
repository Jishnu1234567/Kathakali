import base64
import time
import uuid

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .knowledge_base import get_rasa
from .ml.classifier_service import classifier_service
from .ml.face_expression import classify_face
from .ml.landmarks import PoseDetector
from .routers import history, knowledge, stories
from .schemas import PerformanceRecord
from .storage import store
from .story_engine import story_engine

app = FastAPI(title=settings.app_name)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(knowledge.router)
app.include_router(history.router)
app.include_router(stories.router)


@app.get("/api/health")
def health():
    return {"status": "ok", "app": settings.app_name}


def _decode_frame(data_url: str) -> np.ndarray:
    header, _, b64data = data_url.partition(",")
    binary = base64.b64decode(b64data)
    arr = np.frombuffer(binary, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return frame


# Minimum gap between two stored history records for the *same* mudra, so a
# performer holding one gesture for a few seconds doesn't flood the log.
DEDUP_WINDOW_SECONDS = 2.0


@app.websocket("/ws/session/{session_id}")
async def live_session(websocket: WebSocket, session_id: str = "default"):
    await websocket.accept()
    detector = PoseDetector(
        min_detection_confidence=settings.hand_detection_confidence,
        min_tracking_confidence=settings.hand_tracking_confidence,
    )
    last_logged: dict[str, float] = {}

    try:
        while True:
            payload = await websocket.receive_json()

            if payload.get("action") == "reset_story":
                story_engine.reset(session_id)
                await websocket.send_json({"story_reset": True})
                continue

            frame_data_url = payload.get("frame")
            if not frame_data_url:
                continue

            frame = _decode_frame(frame_data_url)
            if frame is None:
                await websocket.send_json({"error": "could not decode frame"})
                continue

            landmarks = detector.process(frame)
            result = classifier_service.classify(landmarks)
            raw_hand, _ = classifier_service.pick_primary_hand(landmarks)

            rasa_id, rasa_name, rasa_confidence = None, None, 0.0
            if landmarks.face is not None:
                rasa_id, rasa_confidence = classify_face(landmarks.face)
                rasa = get_rasa(rasa_id)
                rasa_name = rasa.name if rasa else rasa_id

            story_update = story_engine.process(
                session_id=session_id,
                mudra_id=result.mudra_id,
                raw_hand=raw_hand,
                rasa_id=rasa_id,
            )

            response = {
                "id": str(uuid.uuid4()),
                "mudra_id": result.mudra_id,
                "mudra_name": result.mudra_name,
                "confidence": result.confidence,
                "method": result.method,
                "interpretation": result.interpretation,
                "hand": result.hand,
                "hand_detected": landmarks.has_any_hand,
                "face_detected": landmarks.face_present,
                "rasa_id": rasa_id,
                "rasa_name": rasa_name,
                "rasa_confidence": round(rasa_confidence, 3) if rasa_id else 0.0,
                "story": story_update,
                "timestamp": result.timestamp.isoformat(),
            }
            await websocket.send_json(response)

            if result.mudra_id:
                now = time.time()
                last_time = last_logged.get(result.mudra_id, 0)
                if now - last_time > DEDUP_WINDOW_SECONDS:
                    last_logged[result.mudra_id] = now
                    store.add_record(
                        PerformanceRecord(
                            session_id=session_id,
                            mudra_id=result.mudra_id,
                            mudra_name=result.mudra_name,
                            confidence=result.confidence,
                            method=result.method,
                            interpretation=result.interpretation,
                        )
                    )
    except WebSocketDisconnect:
        pass
    finally:
        detector.close()
