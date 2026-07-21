from datetime import datetime

from pydantic import BaseModel, Field


class MudraInfo(BaseModel):
    id: str
    name: str
    sanskrit: str | None = None
    category: str
    supported_by_rule_engine: bool = False
    description: str
    correction_tip: str | None = None
    meanings: list[str] = Field(default_factory=list)
    story_usage: str | None = None


class RasaInfo(BaseModel):
    id: str
    name: str
    sanskrit: str | None = None
    supported_by_rule_engine: bool = False
    description: str
    correction_tip: str | None = None


class RecognitionResult(BaseModel):
    mudra_id: str | None
    mudra_name: str | None
    confidence: float
    method: str  # "rule_based" | "trained_model" | "none"
    interpretation: str | None
    hand: str | None = None  # "Left" | "Right"
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class PerformanceRecord(BaseModel):
    session_id: str
    mudra_id: str | None
    mudra_name: str | None
    confidence: float
    method: str
    interpretation: str | None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class SessionSummary(BaseModel):
    session_id: str
    started_at: datetime
    ended_at: datetime | None = None
    total_recognitions: int = 0
    top_mudras: list[str] = Field(default_factory=list)
