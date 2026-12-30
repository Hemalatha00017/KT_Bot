"""
KT Chatbot - Upload Router
POST /api/upload/video       → upload one or more videos, kick off pipeline
GET  /api/upload/recordings  → list all recordings
GET  /api/upload/recordings/{id} → single recording detail
DELETE /api/upload/recordings/{id} → delete a recording
"""

import uuid
import logging
import asyncio
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, BackgroundTasks
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from backend.config import settings
from backend.database.db import get_db, Recording, ProcessingStatus
from backend.models.schemas import UploadResponse, RecordingResponse
from backend.services.chroma_service import ChromaService
from backend.services.processing_pipeline import ProcessingPipeline

logger = logging.getLogger(__name__)
router = APIRouter()

# One thread pool shared across all uploads so we don't spawn unlimited threads
_executor = ThreadPoolExecutor(max_workers=2)


def _run_pipeline(recording_id: int) -> None:
    """Run pipeline in a thread (creates its own DB session)."""
    from backend.database.db import SessionLocal
    db = SessionLocal()
    try:
        pipeline = ProcessingPipeline()
        pipeline.run(recording_id, db)
    finally:
        db.close()


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/video", response_model=list[UploadResponse])
async def upload_videos(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
):
    """
    Upload one or more video files.
    Each file is saved to disk then processed asynchronously.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    responses = []

    for file in files:
        ext = Path(file.filename).suffix.lower()
        if ext not in settings.ALLOWED_VIDEO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Allowed: {settings.ALLOWED_VIDEO_EXTENSIONS}",
            )

        # Generate a unique filename to avoid collisions
        unique_name = f"{uuid.uuid4().hex}{ext}"
        dest_path   = settings.UPLOAD_VIDEOS_DIR / unique_name

        # Stream file to disk
        with open(dest_path, "wb") as out:
            while chunk := await file.read(1024 * 1024):  # 1 MB chunks
                out.write(chunk)

        # Create DB record
        recording = Recording(
            filename      = unique_name,
            original_name = file.filename,
            file_path     = str(dest_path),
            status        = ProcessingStatus.UPLOADED,
        )
        db.add(recording)
        db.commit()
        db.refresh(recording)

        # Kick off background processing
        loop = asyncio.get_event_loop()
        loop.run_in_executor(_executor, _run_pipeline, recording.id)

        logger.info(f"Uploaded '{file.filename}' → recording id={recording.id}")
        responses.append(UploadResponse(
            message      = "Upload successful. Processing started.",
            recording_id = recording.id,
            filename     = file.filename,
        ))

    return responses


@router.get("/recordings", response_model=list[RecordingResponse])
def list_recordings(db: Session = Depends(get_db)):
    """Return all recordings ordered by newest first."""
    recordings = db.query(Recording).order_by(Recording.created_at.desc()).all()
    return recordings


@router.get("/recordings/{recording_id}", response_model=RecordingResponse)
def get_recording(recording_id: int, db: Session = Depends(get_db)):
    """Return a single recording by ID."""
    recording = db.get(Recording, recording_id)
    if not recording:
        raise HTTPException(status_code=404, detail="Recording not found.")
    return recording


@router.delete("/recordings/{recording_id}")
def delete_recording(recording_id: int, db: Session = Depends(get_db)):
    """
    Delete a recording: removes DB row, associated files, and ChromaDB chunks.
    """
    recording = db.get(Recording, recording_id)
    if not recording:
        raise HTTPException(status_code=404, detail="Recording not found.")

    # Remove ChromaDB entries
    try:
        chroma = ChromaService()
        chroma.delete_recording(recording.original_name)
    except Exception as e:
        logger.warning(f"Could not delete ChromaDB chunks: {e}")

    # Remove files
    for path_attr in ["file_path", "audio_path", "transcript_txt_path", "transcript_json_path"]:
        fpath = getattr(recording, path_attr, None)
        if fpath:
            p = Path(fpath)
            if p.exists():
                p.unlink()

    db.delete(recording)
    db.commit()
    logger.info(f"Deleted recording id={recording_id} ({recording.original_name})")
    return JSONResponse({"message": "Recording deleted successfully."})
