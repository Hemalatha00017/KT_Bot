"""
KT Chatbot - FFmpeg Locator
Finds ffmpeg/ffprobe in the project's optional `ffmpeg/` folder, then on PATH.
"""

import shutil
from pathlib import Path

from backend.config import settings

BUNDLED_DIR = settings.BASE_DIR / "ffmpeg"


def find_binary(name: str) -> str:
    """Return the path of `name` ("ffmpeg" or "ffprobe"), or raise FileNotFoundError."""
    bundled: Path = BUNDLED_DIR / f"{name}.exe"
    if bundled.exists():
        return str(bundled)

    on_path = shutil.which(name)
    if on_path:
        return on_path

    raise FileNotFoundError(
        f"{name} not found. Install FFmpeg and add it to PATH, "
        f"or place {name}.exe in {BUNDLED_DIR}."
    )
