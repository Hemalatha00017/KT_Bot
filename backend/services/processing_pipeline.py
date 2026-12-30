"""
KT Chatbot - Processing Pipeline Orchestrator
Runs the full pipeline for a single recording:
  Upload → Audio Extraction → Transcription → Cleaning → Chunking → Embedding → Store
"""

import logging
from pathlib import Path

from sqlalchemy.orm import Session

from backend.config import settings
from backend.database.db import Recording, ProcessingStatus
from backend.services.audio_extractor import AudioExtractor
from backend.services.transcriber import Transcriber
from backend.services.transcript_cleaner import TranscriptCleaner
from backend.services.chunker import Chunker
from backend.services.chroma_service import ChromaService
from backend.services.rag_instance import rag_service

logger = logging.getLogger(__name__)


class ProcessingPipeline:
    """
    Runs each stage in order, updating DB status after each one.
    Any failure sets status=FAILED and records the error message.
    Stages are idempotent — safe to re-run if interrupted.
    """

    def __init__(self):
        self.audio_extractor = AudioExtractor()
        self.transcriber     = Transcriber()
        self.cleaner         = TranscriptCleaner()
        self.chunker         = Chunker()
        self.chroma          = ChromaService()

    def run(self, recording_id: int, db: Session) -> None:
        """
        Execute the full pipeline for one recording.
        Must be called in a background thread (not the request thread).
        """
        recording: Recording = db.get(Recording, recording_id)
        if not recording:
            logger.error(f"Recording {recording_id} not found in DB.")
            return

        logger.info(
            f"Pipeline starting for '{recording.original_name}' (id={recording_id})"
        )

        try:
            # ── Stage 1: Validate extension ───────────────────────────────────
            if not AudioExtractor.validate_extension(recording.original_name):
                raise ValueError(
                    f"Unsupported file format: '{recording.original_name}'. "
                    f"Allowed: {sorted(settings.ALLOWED_VIDEO_EXTENSIONS)}"
                )

            # ── Stage 2: Probe + extract audio ────────────────────────────────
            self._set_status(db, recording, ProcessingStatus.EXTRACTING_AUDIO)
            audio_path, meta = self.audio_extractor.extract(Path(recording.file_path))
            recording.audio_path       = str(audio_path)
            recording.duration_seconds = int(meta.duration_seconds)
            db.commit()

            # ── Stage 3: Transcribe ───────────────────────────────────────────
            self._set_status(db, recording, ProcessingStatus.TRANSCRIBING)
            txt_path, json_path = self.transcriber.transcribe(audio_path)
            recording.transcript_txt_path  = str(txt_path)
            recording.transcript_json_path = str(json_path)
            db.commit()

            # ── Stage 4: Clean transcript ─────────────────────────────────────
            # (no status change — fast operation, part of transcription stage)
            self.cleaner.clean_file(txt_path)

            # ── Stage 5: Chunk + embed + store in ChromaDB ────────────────────
            self._set_status(db, recording, ProcessingStatus.GENERATING_EMBEDDINGS)
            chunks = self.chunker.chunk_transcript(
                txt_path       = txt_path,
                json_path      = json_path,
                recording_name = recording.original_name,
            )

            if not chunks:
                raise ValueError(
                    "Transcript produced zero chunks. "
                    "The recording may be silent or too short."
                )

            self.chroma.add_chunks(chunks)
            rag_service.rebuild_bm25_index()
            recording.chunk_count = len(chunks)
            db.commit()

            # ── Done ──────────────────────────────────────────────────────────
            self._set_status(db, recording, ProcessingStatus.COMPLETED)
            logger.info(
                f"Pipeline complete for '{recording.original_name}': "
                f"{len(chunks)} chunks stored, "
                f"duration={recording.duration_seconds}s."
            )

        except Exception as exc:
            logger.exception(
                f"Pipeline FAILED for '{recording.original_name}' "
                f"(id={recording_id}): {exc}"
            )
            recording.status        = ProcessingStatus.FAILED
            recording.error_message = str(exc)[:1000]
            db.commit()

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _set_status(
        db: Session,
        recording: Recording,
        status: ProcessingStatus,
    ) -> None:
        recording.status = status
        db.commit()
        logger.info(f"  [{recording.original_name}] → {status}")
