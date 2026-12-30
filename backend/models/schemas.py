"""
KT Chatbot - Pydantic Schemas (Request & Response models)
"""

from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime


# ── Upload / Recording ────────────────────────────────────────────────────────

class RecordingBase(BaseModel):
    filename: str
    original_name: str

class RecordingResponse(RecordingBase):
    id: int
    status: str
    duration_seconds: Optional[int] = None
    chunk_count: Optional[int] = None
    error_message: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True


class UploadResponse(BaseModel):
    message: str
    recording_id: int
    filename: str


# ── Chat ──────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id: str
    question: str


class SourceInfo(BaseModel):
    recording_name: str
    timestamp: Optional[str] = None
    chunk_id: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceInfo] = []
    session_id: str


class ChatMessageOut(BaseModel):
    role: str
    content: str
    source_recording: Optional[str] = None
    source_timestamp: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True


class ChatHistoryResponse(BaseModel):
    session_id: str
    messages: List[ChatMessageOut]


# ── Status ────────────────────────────────────────────────────────────────────

class SystemStatsResponse(BaseModel):
    total_recordings: int
    processed_recordings: int
    failed_recordings: int
    total_chunks: int
