"""
KT Chatbot - Transcriber Service
Uses Faster-Whisper.
"""

import json
import logging
from pathlib import Path

from faster_whisper import WhisperModel

from backend.config import settings

logger = logging.getLogger(__name__)


class Transcriber:

    _model = None

    @classmethod
    def _get_model(cls):

        if cls._model is None:

            logger.info(
                f"Loading Faster-Whisper model: {settings.WHISPER_MODEL_SIZE}"
            )

            cls._model = WhisperModel(
                settings.WHISPER_MODEL_SIZE,
                device=settings.WHISPER_DEVICE,
                compute_type=settings.WHISPER_COMPUTE_TYPE,
            )

            logger.info("Faster-Whisper loaded.")

        return cls._model

    def transcribe(self, audio_path: Path):

        audio_path = Path(audio_path)

        stem = audio_path.stem

        txt_path = settings.UPLOAD_TRANSCRIPTS_DIR / f"{stem}.txt"
        json_path = settings.UPLOAD_TRANSCRIPTS_DIR / f"{stem}.json"

        if txt_path.exists() and json_path.exists():
            logger.info("Transcript already exists.")
            return txt_path, json_path

        model = self._get_model()

        logger.info(f"Transcribing {audio_path.name}")

        segments, info = model.transcribe(
            str(audio_path),
            beam_size=5,
            vad_filter=True,
        )

        full_text = []

        json_segments = []

        for seg in segments:

            text = seg.text.strip()

            full_text.append(text)

            json_segments.append(
                {
                    "start": round(seg.start, 2),
                    "end": round(seg.end, 2),
                    "text": text,
                }
            )

        txt_path.write_text(
            " ".join(full_text),
            encoding="utf-8",
        )

        json_data = {
            "filename": audio_path.name,
            "language": info.language,
            "segments": json_segments,
        }

        json_path.write_text(
            json.dumps(
                json_data,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        logger.info(
            f"Finished transcription ({len(json_segments)} segments)."
        )

        return txt_path, json_path
