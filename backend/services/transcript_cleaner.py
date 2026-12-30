"""
KT Chatbot - Transcript Cleaner Service
Removes filler words and normalises whitespace while preserving technical content.
"""

import re
import logging
from pathlib import Path

from backend.config import settings

logger = logging.getLogger(__name__)

# Build one compiled regex from the configured filler word list
# Matches whole words only, case-insensitive
_FILLER_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in settings.FILLER_WORDS) + r")\b[,]?",
    flags=re.IGNORECASE,
)


class TranscriptCleaner:
    """Cleans raw transcripts by removing filler words and fixing whitespace."""

    def clean_text(self, text: str) -> str:
        """
        Remove filler words and normalise whitespace.

        Args:
            text: Raw transcript text.

        Returns:
            Cleaned transcript text.
        """
        # Remove filler words
        cleaned = _FILLER_PATTERN.sub("", text)

        # Collapse multiple spaces
        cleaned = re.sub(r"  +", " ", cleaned)

        # Remove spaces before punctuation
        cleaned = re.sub(r" ([.,!?;:])", r"\1", cleaned)

        # Strip leading/trailing whitespace from each line
        cleaned = "\n".join(line.strip() for line in cleaned.splitlines())

        # Collapse multiple blank lines
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

        return cleaned.strip()

    def clean_file(self, txt_path: Path) -> Path:
        """
        Clean a transcript .txt file in-place (overwrites original).

        Args:
            txt_path: Path to transcript .txt file.

        Returns:
            Same path after cleaning.
        """
        txt_path = Path(txt_path)
        if not txt_path.exists():
            raise FileNotFoundError(f"Transcript not found: {txt_path}")

        original = txt_path.read_text(encoding="utf-8")
        cleaned  = self.clean_text(original)

        original_words = len(original.split())
        cleaned_words  = len(cleaned.split())
        removed        = original_words - cleaned_words

        txt_path.write_text(cleaned, encoding="utf-8")
        logger.info(
            f"Cleaned '{txt_path.name}': "
            f"{original_words} → {cleaned_words} words "
            f"({removed} filler words removed)"
        )
        return txt_path
