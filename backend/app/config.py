from pathlib import Path

from pydantic_settings import BaseSettings

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
MODELS_DIR = APP_DIR / "models"


class Settings(BaseSettings):
    app_name: str = "KalaVision AI"
    mongodb_uri: str | None = None
    mongodb_db: str = "kalavision"
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
    recognition_confidence_threshold: float = 0.55
    hand_detection_confidence: float = 0.6
    hand_tracking_confidence: float = 0.6

    model_config = {"env_file": ".env", "env_prefix": "KALAVISION_"}


settings = Settings()
