"""
KT Chatbot - Status Router
GET /api/status/stats  → system-wide statistics
GET /api/status/health → health check
"""

import logging

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.database.db import get_db, Recording, ProcessingStatus
from backend.models.schemas import SystemStatsResponse
from backend.services.chroma_service import ChromaService

logger = logging.getLogger(__name__)
router = APIRouter()

_chroma = ChromaService()


@router.get("/stats", response_model=SystemStatsResponse)
def get_stats(db: Session = Depends(get_db)):
    """Return high-level system statistics for the home page dashboard."""
    total      = db.query(Recording).count()
    processed  = db.query(Recording).filter_by(status=ProcessingStatus.COMPLETED).count()
    failed     = db.query(Recording).filter_by(status=ProcessingStatus.FAILED).count()

    try:
        total_chunks = _chroma.total_chunks()
    except Exception:
        total_chunks = 0

    return SystemStatsResponse(
        total_recordings     = total,
        processed_recordings = processed,
        failed_recordings    = failed,
        total_chunks         = total_chunks,
    )


@router.get("/health")
def health_check():
    """Simple health check endpoint."""
    return {"status": "ok", "service": "KT Chatbot"}
