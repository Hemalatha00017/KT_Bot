#!/usr/bin/env python3
"""
KT Chatbot — Video Processing Check
Usage: venv/bin/python scripts/check_video_processing.py <path_to_video.mp4>

If no path given, creates a synthetic test video and runs against it.
"""

import sys
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


from backend.services.ffmpeg_locator import find_binary


def create_test_video(output_path: Path, duration: int = 10) -> Path:
    """Generate a synthetic test video with a sine-wave audio track."""
    cmd = [
        find_binary("ffmpeg"), "-y",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}",
        "-f", "lavfi", "-i", f"color=black:size=320x240:duration={duration}:rate=25",
        "-c:a", "aac", "-b:a", "128k",
        "-c:v", "libx264", "-preset", "ultrafast",
        "-shortest",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"Could not create test video:\n{result.stderr.decode()}")
    return output_path


def verify_wav(wav_path: Path) -> dict:
    """ffprobe a WAV file and return stream info."""
    r = subprocess.run(
        [find_binary("ffprobe"), "-v", "quiet", "-print_format", "json", "-show_streams", str(wav_path)],
        capture_output=True, text=True,
    )
    info = json.loads(r.stdout)
    return next(s for s in info["streams"] if s["codec_type"] == "audio")


def run_tests(video_path: Path):
    print(f"\n{'='*55}")
    print(f"  KT Chatbot — Video Processing Tests")
    print(f"  Input: {video_path.name}")
    print(f"{'='*55}\n")

    from backend.services.audio_extractor import AudioExtractor
    extractor = AudioExtractor()

    passed = 0
    failed = 0

    def ok(msg):
        nonlocal passed
        passed += 1
        print(f"  ✅  {msg}")

    def fail(msg):
        nonlocal failed
        failed += 1
        print(f"  ❌  {msg}")

    # Test 1: Probe
    print("── Stage 1: Metadata probe ──────────────────────────────")
    try:
        meta = extractor.probe(video_path)
        ok(f"Probe succeeded: {meta.duration_seconds:.1f}s, {meta.resolution}")
        ok(f"Audio track present: codec={meta.audio_codec}") if meta.has_audio else fail("No audio track")
    except Exception as e:
        fail(f"Probe failed: {e}")

    # Test 2: Extraction
    print("\n── Stage 2: Audio extraction ────────────────────────────")
    try:
        # Copy to uploads dir first
        from backend.config import settings
        dest = settings.UPLOAD_VIDEOS_DIR / video_path.name
        shutil.copy(video_path, dest)

        wav_path, _ = extractor.extract(dest)
        ok(f"Extraction complete: {wav_path.name}")

        stream = verify_wav(wav_path)
        assert stream["sample_rate"] == "16000", f"Bad sample rate: {stream['sample_rate']}"
        assert stream["channels"]    == 1,       f"Not mono: channels={stream['channels']}"
        assert stream["codec_name"]  == "pcm_s16le"
        ok("WAV: 16000Hz, mono, PCM 16-bit — Whisper-ready ✓")

        size_mb = wav_path.stat().st_size / (1024 * 1024)
        ok(f"WAV size: {size_mb:.2f} MB")

    except AssertionError as e:
        fail(f"WAV format wrong: {e}")
    except Exception as e:
        fail(f"Extraction failed: {e}")

    # Test 3: Idempotency
    print("\n── Stage 3: Idempotency ─────────────────────────────────")
    try:
        mtime_before = wav_path.stat().st_mtime
        extractor.extract(dest)
        mtime_after = wav_path.stat().st_mtime
        assert mtime_before == mtime_after
        ok("Re-running extraction skips existing WAV (idempotent)")
    except Exception as e:
        fail(f"Idempotency check failed: {e}")

    # Test 4: Extension validation
    print("\n── Stage 4: Extension validation ────────────────────────")
    cases = [
        ("video.mp4", True), ("video.mkv", True),
        ("video.avi", True), ("video.mov", True),
        ("video.MP4", True), ("video.txt", False),
        ("video.pdf", False), ("video.wmv", False),
    ]
    all_ext_ok = True
    for name, expected in cases:
        got = AudioExtractor.validate_extension(name)
        if got != expected:
            fail(f"{name}: expected {expected}, got {got}")
            all_ext_ok = False
    if all_ext_ok:
        ok("All extension validation cases correct")

    # Summary
    print(f"\n{'─'*55}")
    print(f"  Results: {passed} passed, {failed} failed")
    if failed == 0:
        print("  All video processing tests passed ✅")
    else:
        print("  Some tests failed ❌ — check output above")
    print(f"{'─'*55}\n")

    # Cleanup
    dest.unlink(missing_ok=True)
    wav_path.unlink(missing_ok=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        video = Path(sys.argv[1])
        if not video.exists():
            print(f"Error: file not found: {video}")
            sys.exit(1)
        run_tests(video)
    else:
        print("No video provided — generating synthetic test video…")
        with tempfile.TemporaryDirectory() as tmp:
            test_vid = Path(tmp) / "test_synthetic.mp4"
            create_test_video(test_vid)
            print(f"Created: {test_vid}")
            run_tests(test_vid)
