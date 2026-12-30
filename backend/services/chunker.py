"""
KT Chatbot - Chunker Service
Splits transcripts into overlapping word-based chunks with metadata.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from backend.config import settings

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    chunk_id: str
    recording_name: str
    text: str
    word_count: int
    chunk_index: int = 0
    timestamp: Optional[str] = None
    start_word_index: int = 0


def _seconds_to_hms(seconds: float) -> str:
    """Convert float seconds to HH:MM:SS string."""
    total = int(seconds)
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


class Chunker:
    """
    Splits transcript text into overlapping chunks (~500 words, 50-word overlap).
    Optionally maps chunks back to timestamps using the JSON transcript.
    """

    def __init__(
        self,
        chunk_size: int = settings.CHUNK_SIZE_WORDS,
        overlap: int = settings.CHUNK_OVERLAP_WORDS,
    ):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_transcript(
        self,
        txt_path: Path,
        json_path: Optional[Path],
        recording_name: str,
    ) -> List[Chunk]:
        """
        Chunk a cleaned transcript file.

        Args:
            txt_path:        Path to cleaned .txt transcript.
            json_path:       Path to .json transcript (for timestamps); may be None.
            recording_name:  Display name (original video filename).

        Returns:
            List of Chunk objects.
        """
        txt_path = Path(txt_path)
        text = txt_path.read_text(encoding="utf-8")
        words = text.split()

        # Build a word-index → timestamp lookup from JSON segments
        timestamp_map: dict[int, str] = {}
        if json_path and Path(json_path).exists():
            transcript_json = json.loads(Path(json_path).read_text(encoding="utf-8"))
            word_cursor = 0
            for seg in transcript_json.get("segments", []):
                seg_words = seg["text"].split()
                timestamp_map[word_cursor] = _seconds_to_hms(seg["start"])
                word_cursor += len(seg_words)

        chunks: List[Chunk] = []
        start = 0
        chunk_index = 0

        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            chunk_words = words[start:end]
            chunk_text  = " ".join(chunk_words)

            # Find closest timestamp at or before this chunk's start word
            ts = None
            for wi in sorted(timestamp_map.keys(), reverse=True):
                if wi <= start:
                    ts = timestamp_map[wi]
                    break

            chunk = Chunk(
                chunk_id=f"{Path(recording_name).stem}_chunk_{chunk_index:03d}",
                recording_name=recording_name,
                text=chunk_text,
                word_count=len(chunk_words),
                chunk_index=chunk_index,
                timestamp=ts,
                start_word_index=start,
            )
            
            chunks.append(chunk)
            chunk_index += 1

            # Move forward by (chunk_size - overlap)
            step = self.chunk_size - self.overlap
            start += step
            if end == len(words):
                break

        logger.info(
            f"Chunked '{recording_name}': "
            f"{len(words)} words → {len(chunks)} chunks "
            f"(size={self.chunk_size}, overlap={self.overlap})"
        )
        return chunks
