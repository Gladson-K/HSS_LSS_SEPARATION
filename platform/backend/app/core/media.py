"""Media helpers: extract a mono WAV audio track from a video via ffmpeg.

ffmpeg is installed in the backend image. When it is not available (e.g. a bare
local checkout) a clear ValueError is raised so the API can respond 400/503.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from app.config import get_settings


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def extract_audio_bytes(raw: bytes, suffix: str, timeout: int = 120) -> bytes:
    if not ffmpeg_available():
        raise ValueError(
            "Video support requires ffmpeg. Install it or run the backend Docker image."
        )
    sr = get_settings().sample_rate
    suffix = suffix if suffix.startswith(".") else f".{suffix}"
    with tempfile.TemporaryDirectory(prefix="cardiopulmo_") as tmp:
        src = Path(tmp) / f"input{suffix}"
        dst = Path(tmp) / "audio.wav"
        src.write_bytes(raw)
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(src), "-vn", "-ac", "1", "-ar", str(sr),
            "-f", "wav", str(dst),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=timeout)
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr.decode("utf-8", "ignore").strip()[:300]
            raise ValueError(f"Could not extract audio from video: {detail}") from exc
        except subprocess.TimeoutExpired as exc:
            raise ValueError("Audio extraction timed out") from exc
        if not dst.exists() or dst.stat().st_size == 0:
            raise ValueError("No audio track found in the uploaded media")
        return dst.read_bytes()
