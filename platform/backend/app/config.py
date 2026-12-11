"""Application configuration.

All values can be overridden with environment variables so the same image can be
deployed across dev / staging / production.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel


def _default_data_sets_dir() -> str:
    """Locate the sibling ``Heart_Lung_Sound_Separation_SIG/Data Sets`` folder."""
    # platform/backend/app/config.py -> parents[3] == Projects
    projects = Path(__file__).resolve().parents[3]
    for name in ("Data Sets", "Data Files", "Data"):
        candidate = projects / "Heart_Lung_Sound_Separation_SIG" / name
        if candidate.is_dir():
            return str(candidate)
    return str(projects / "Heart_Lung_Sound_Separation_SIG" / "Data Sets")


class Settings(BaseModel):
    app_name: str = "CardioPulmo AI"
    api_prefix: str = "/api"
    version: str = "0.1.0"

    # Upload limits
    max_upload_mb: int = 50
    allowed_audio_suffixes: tuple[str, ...] = (
        ".wav",
        ".mp3",
        ".flac",
        ".ogg",
        ".m4a",
    )
    allowed_video_suffixes: tuple[str, ...] = (
        ".mp4",
        ".mov",
        ".mkv",
        ".webm",
        ".avi",
        ".m4v",
    )

    # Signal processing
    sample_rate: int = 8000
    hss_band: tuple[float, float] = (20.0, 200.0)
    lss_cutoff: float = 150.0
    max_analysis_seconds: float = float(os.getenv("MAX_ANALYSIS_SECONDS", "30"))

    # Dataset directory (original Heart_Lung_Sound_Separation_SIG/Data Sets).
    # Read-only; never copied into the image or committed.
    data_sets_dir: str = os.getenv("DATA_SETS_DIR", _default_data_sets_dir())
    allowed_dataset_audio_suffixes: tuple[str, ...] = (".wav",)

    # AI agent (free-tier, pluggable). Order = priority.
    # ollama -> local & unlimited; groq/gemini/openrouter -> free tier keys.
    agent_provider_order: tuple[str, ...] = ("ollama", "groq", "gemini", "openrouter", "offline")
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")
    openrouter_model: str = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free")

    # Model weight cache
    model_cache_dir: str = os.getenv("MODEL_CACHE_DIR", "/tmp/cardiopulmo_models")

    class Config:
        frozen = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
