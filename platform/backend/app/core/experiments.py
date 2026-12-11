"""Editable instruction-sequence experiments.

A sequence is an ordered list of DSP / feature steps run on an uploaded audio or
video recording. Each step is timed and its effect (peak, RMS, band energy) is
recorded, then the full analysis (separation + diagnostic graphs) is returned.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.fftpack import dct

from app.config import get_settings
from app.core import audio_pipeline as ap
from app.core.analysis import run_analysis
from app.core.schemas import ExperimentResponse, ExperimentStep

STEP_CATALOG: dict[str, str] = {
    "dc_remove": "Remove DC offset and linear drift.",
    "preliminary_bandpass": "Zero-phase 20-2000 Hz band-pass before the actual algorithm.",
    "normalize": "Peak-normalise and hard-clip to bound amplitude.",
    "hss_band": "Kaiser band-pass 20-200 Hz (heart band).",
    "lss_band": "Kaiser high-pass >=150 Hz (lung band).",
    "wavelet": "Daubechies db4 mid-band selection.",
    "rls": "Stable RLS adaptive line enhancement.",
    "mfcc": "MFCC-style cepstral summary (non-destructive).",
}

PRESETS: dict[str, list[str]] = {
    "full": ["dc_remove", "preliminary_bandpass", "normalize", "hss_band", "lss_band", "wavelet", "rls"],
    "fast": ["dc_remove", "preliminary_bandpass"],
    "heart": ["dc_remove", "preliminary_bandpass", "hss_band", "wavelet", "rls"],
    "lung": ["dc_remove", "preliminary_bandpass", "lss_band", "wavelet", "rls"],
    "features": ["dc_remove", "preliminary_bandpass", "normalize", "mfcc"],
}

_TRANSFORMS = {
    "dc_remove": lambda x, sr: ap.remove_dc(x),
    "preliminary_bandpass": lambda x, sr: ap.preliminary_bandpass(x, sr),
    "normalize": lambda x, sr: ap.limit_amplitude(x),
    "hss_band": lambda x, sr: ap.kaiser_bpf(x, sr, 20.0, 200.0),
    "lss_band": lambda x, sr: ap.kaiser_hpf(x, sr, 150.0),
    "wavelet": lambda x, sr: ap.daubechies_band(x, "db4", level=4, keep="mid"),
    "rls": lambda x, sr: ap.rls_filter(x, sr=sr, target_sr=2000),
}

_NON_TRANSFORM = {"mfcc"}


def _metrics(x: np.ndarray, sr: int) -> dict[str, float]:
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    return {
        "peak": peak,
        "rms": rms,
        "hss_energy": ap.band_energy(x, sr, 20.0, 200.0),
        "lss_energy": ap.band_energy(x, sr, 150.0, min(2000.0, sr / 2)),
    }


def _mfcc_metrics(x: np.ndarray, sr: int) -> dict[str, float]:
    win, hop = 512, 160
    if len(x) < win:
        return {}
    frames = np.stack([x[i:i + win] * np.hanning(win)
                       for i in range(0, len(x) - win, hop)])[:256]
    spec = np.abs(np.fft.rfft(frames, axis=1))
    ceps = dct(np.log(spec + 1e-9), type=2, axis=1, norm="ortho")[:, :13]
    return {
        "mfcc_c0": float(ceps[:, 0].mean()),
        "mfcc_c1": float(ceps[:, 1].mean()) if ceps.shape[1] > 1 else 0.0,
        "mfcc_std": float(np.std(ceps)),
    }


def run_sequence(raw: bytes | str, filename: str, steps: list[str] | None,
                 preset: str | None = None) -> ExperimentResponse:
    settings = get_settings()
    if preset and not steps:
        steps = PRESETS.get(preset)
        if steps is None:
            raise ValueError(f"Unknown preset '{preset}'")
    steps = steps or PRESETS["full"]

    unknown = [s for s in steps if s not in _TRANSFORMS and s not in _NON_TRANSFORM]
    if unknown:
        raise ValueError(f"Unknown experiment step(s): {', '.join(unknown)}")

    audio = ap.load_audio(raw, target_sr=settings.sample_rate,
                          max_seconds=settings.max_analysis_seconds)
    sr = audio.sample_rate
    work = audio.samples.copy()

    log: list[ExperimentStep] = []
    started = time.time()
    for name in steps:
        t0 = time.time()
        extra: dict[str, float] = {}
        if name in _TRANSFORMS:
            work = _TRANSFORMS[name](work, sr)
        else:
            extra = _mfcc_metrics(work, sr)
        work = np.nan_to_num(np.asarray(work, dtype=np.float64))
        m = _metrics(work, sr)
        log.append(ExperimentStep(
            name=name,
            seconds=round(time.time() - t0, 4),
            peak=round(m["peak"], 6),
            rms=round(m["rms"], 6),
            hss_energy=round(m["hss_energy"], 6),
            lss_energy=round(m["lss_energy"], 6),
            finite=bool(np.isfinite(work).all()),
            extra={k: round(v, 6) for k, v in extra.items()},
        ))

    analysis = run_analysis(raw, filename=filename)
    return ExperimentResponse(
        preset=preset,
        steps=log,
        total_seconds=round(time.time() - started, 3),
        analysis=analysis,
    )
