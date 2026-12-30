"""
KT Chatbot - Audio Extractor Service
Extracts a 16kHz mono WAV audio track from a video file using FFmpeg.
Also probes video metadata (duration, codec, resolution).
"""

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from backend.config import settings
from backend.services.ffmpeg_locator import find_binary

logger = logging.getLogger(__name__)


@dataclass
class VideoMetadata:
    filename: str
    duration_seconds: float
    has_audio: bool
    video_codec: Optional[str] = None
    audio_codec: Optional[str] = None
    resolution: Optional[str] = None
    file_size_mb: float = 0.0


class AudioExtractor:
    """
    Extracts mono 16kHz WAV audio for Whisper.
    """

    def probe(self, video_path: Path) -> VideoMetadata:

        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError(
                f"Video file not found:\n{video_path}"
            )

        cmd = [
            find_binary("ffprobe"),
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(video_path),
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"ffprobe failed:\n{result.stderr}"
            )

        info = json.loads(result.stdout)

        streams = info.get("streams", [])
        fmt = info.get("format", {})

        duration = float(fmt.get("duration", 0))
        size_mb = float(fmt.get("size", 0)) / (1024 * 1024)

        video_stream = next(
            (s for s in streams if s["codec_type"] == "video"),
            None,
        )

        audio_stream = next(
            (s for s in streams if s["codec_type"] == "audio"),
            None,
        )

        resolution = None

        if video_stream:
            width = video_stream.get("width")
            height = video_stream.get("height")

            if width and height:
                resolution = f"{width}x{height}"

        meta = VideoMetadata(
            filename=video_path.name,
            duration_seconds=duration,
            has_audio=audio_stream is not None,
            video_codec=video_stream.get("codec_name") if video_stream else None,
            audio_codec=audio_stream.get("codec_name") if audio_stream else None,
            resolution=resolution,
            file_size_mb=round(size_mb, 2),
        )

        logger.info(
            f"Video: {meta.filename} | "
            f"{meta.duration_seconds:.1f}s | "
            f"{meta.resolution} | "
            f"Video={meta.video_codec} | "
            f"Audio={meta.audio_codec}"
        )

        return meta

    def extract(self, video_path: Path):

        video_path = Path(video_path)

        meta = self.probe(video_path)

        if not meta.has_audio:
            raise ValueError(
                f"{video_path.name} contains no audio."
            )

        audio_filename = video_path.stem + ".wav"

        audio_path = settings.UPLOAD_AUDIO_DIR / audio_filename

        if audio_path.exists():
            logger.info(
                f"Audio already exists: {audio_path.name}"
            )
            return audio_path, meta

        logger.info(
            f"Extracting audio from {video_path.name}..."
        )

        cmd = [
            find_binary("ffmpeg"),
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-af",
            "aresample=async=1",
            "-y",
            str(audio_path),
        ]

        try:

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=7200,
            )

            if result.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg failed:\n{result.stderr}"
                )

        except subprocess.TimeoutExpired:

            if audio_path.exists():
                audio_path.unlink()

            raise RuntimeError(
                "Audio extraction timed out."
            )

        logger.info(
            f"Audio extracted successfully -> {audio_path}"
        )

        return audio_path, meta

    @staticmethod
    def validate_extension(filename: str) -> bool:
        ext = Path(filename).suffix.lower()
        return ext in settings.ALLOWED_VIDEO_EXTENSIONS
