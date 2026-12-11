"""Shared pytest fixtures.

Tests use real auscultation recordings from the sibling
``Heart_Lung_Sound_Separation_SIG/Data Sets`` directory (searched under
``Projects``). A synthetic signal is kept as a fallback.
"""
from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile


def _find_data_root() -> Path | None:
    env = os.getenv("DATASETS_DIR")
    candidates = [Path(env)] if env else []
    # tests/ -> backend -> platform -> HeartLungSound_NAS_Separation -> Projects
    projects = Path(__file__).resolve().parents[4]
    for name in ("Data Sets", "Data Files", "Data"):
        candidates.append(projects / "Heart_Lung_Sound_Separation_SIG" / name)
    for sub in ("Data Sets", "Data Files"):
        candidates.extend(p / sub for p in projects.glob("*/"))
    for c in candidates:
        if c and c.is_dir():
            return c
    return None


DATA_ROOT = _find_data_root()
if DATA_ROOT is not None:
    os.environ.setdefault("DATA_SETS_DIR", str(DATA_ROOT))

# Ensure the app config resolves the dataset even before tests import it.
os.environ.setdefault("MAX_ANALYSIS_SECONDS", "30")


def _first_wav() -> Path | None:
    if DATA_ROOT is None:
        return None
    for p in sorted(DATA_ROOT.rglob("*.wav")):
        return p
    return None


REAL_WAV = _first_wav()


def synth_audio(sr: int = 8000, seconds: float = 3.0, heart_hz: float = 1.2,
                carrier_hz: float = 70.0, noise: float = 0.05) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    pulses = (np.sin(2 * np.pi * heart_hz * t) > 0.5).astype(float)
    heart = 0.6 * np.sin(2 * np.pi * carrier_hz * t) * pulses
    breath = 0.2 * np.sin(2 * np.pi * (carrier_hz + 300) * t) * np.sin(2 * np.pi * 0.25 * t)
    x = heart + breath + noise * np.random.RandomState(0).randn(len(t))
    x = x / (np.max(np.abs(x)) + 1e-9)
    return (x * 30000).astype(np.int16)


def _wav_bytes(data: np.ndarray, sr: int = 8000) -> bytes:
    buf = io.BytesIO()
    wavfile.write(buf, sr, data)
    return buf.getvalue()


@pytest.fixture
def wav_bytes() -> bytes:
    """Synthetic 3 s recording (fallback)."""
    return _wav_bytes(synth_audio(sr=8000))


@pytest.fixture
def real_wav_path() -> Path:
    if REAL_WAV is None:
        pytest.skip("No dataset .wav found under Projects")
    return REAL_WAV


@pytest.fixture
def real_wav_bytes(real_wav_path: Path) -> bytes:
    return real_wav_path.read_bytes()
