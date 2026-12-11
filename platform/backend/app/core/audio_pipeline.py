"""Signal-processing core for heart / lung sound analysis.

This module is deliberately dependency-light (numpy + scipy + PyWavelets) so it
runs on a plain CPU and inside the test suite. Expensive deep-learning models are
layered on top in :mod:`app.ml.foundation_models` and are optional.

Robustness notes
----------------
The adaptive (RLS) stage is the numerically delicate part of the research
algorithm. It is run on a decimated copy of the signal, with a guarded
covariance update and a periodic re-initialisation, so long recordings can never
overflow to NaN or take minutes. A preliminary DC-blocking band-pass kills drift
and out-of-band noise *before* the actual Kaiser -> Daubechies -> RLS chain.
"""
from __future__ import annotations

import io
import math
import os
from dataclasses import dataclass

import numpy as np
import scipy.signal as sig

try:  # PyWavelets is optional at import time
    import pywt
except Exception:  # pragma: no cover
    pywt = None

DEFAULT_MAX_SECONDS = 30.0


@dataclass
class LoadedAudio:
    samples: np.ndarray
    sample_rate: int

    @property
    def duration_s(self) -> float:
        return len(self.samples) / float(self.sample_rate)


def _to_mono(data: np.ndarray) -> np.ndarray:
    data = np.asarray(data)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data.astype(np.float64)


def remove_dc(x: np.ndarray) -> np.ndarray:
    """Remove DC offset and slow linear drift."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    if len(x) == 0:
        return x
    x = x - float(np.mean(x))
    if len(x) > 2:
        x = sig.detrend(x, type="linear")
    return x


def limit_amplitude(x: np.ndarray, target_peak: float = 0.95,
                    hard_clip: float = 1.0) -> np.ndarray:
    """Normalise to ``target_peak`` then hard-clip, guaranteeing finite output."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 1e-12:
        x = x / peak * target_peak
    return np.clip(x, -hard_clip, hard_clip)


def preliminary_bandpass(x: np.ndarray, sr: int, low: float = 20.0,
                         high: float = 2000.0, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass applied *before* the actual algorithm.

    Removes DC/rumble and high-frequency hash while preserving the physiological
    heart (20-200 Hz) and lung (>=150 Hz) bands.
    """
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    if len(x) < 32 or sr <= 0:
        return x
    nyq = 0.5 * sr
    high = min(high, 0.95 * nyq)
    low = max(low, 1.0)
    if low >= high:
        return remove_dc(x)
    sos = sig.butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    try:
        return sig.sosfiltfilt(sos, x)
    except ValueError:  # signal too short for the padlen
        return sig.sosfilt(sos, x)


def preprocess(x: np.ndarray, sr: int, low: float = 20.0,
               high: float = 2000.0) -> np.ndarray:
    """DC removal + preliminary band-pass + amplitude limiting."""
    x = remove_dc(x)
    x = preliminary_bandpass(x, sr, low=low, high=high)
    return limit_amplitude(x)


def load_audio(raw: bytes | str, target_sr: int = 8000,
               max_seconds: float | None = None) -> LoadedAudio:
    """Load audio from a file path or raw bytes and resample to ``target_sr``.

    Applies DC removal, resampling, a duration cap (default
    ``MAX_ANALYSIS_SECONDS`` / 30 s), peak normalisation and hard clipping so the
    downstream pipeline always receives a bounded, finite signal.
    """
    if max_seconds is None:
        max_seconds = float(os.getenv("MAX_ANALYSIS_SECONDS", DEFAULT_MAX_SECONDS))

    if isinstance(raw, (bytes, bytearray)):
        buf = io.BytesIO(bytes(raw))
        try:
            from scipy.io import wavfile

            sr, data = wavfile.read(buf)
        except Exception:
            # Fall back to soundfile for compressed formats if present
            try:
                import soundfile as sf  # type: ignore

                buf.seek(0)
                data, sr = sf.read(buf)
            except Exception as exc:  # pragma: no cover
                raise ValueError("Unsupported or corrupt audio file") from exc
    else:
        from scipy.io import wavfile

        sr, data = wavfile.read(raw)

    x = _to_mono(data)
    if np.issubdtype(np.asarray(data).dtype, np.integer):
        max_val = float(np.iinfo(np.asarray(data).dtype).max)
        x = x / max_val

    if sr != target_sr:
        g = math.gcd(int(sr), int(target_sr))
        x = sig.resample_poly(x, target_sr // g, sr // g)
        sr = target_sr

    # Duration cap keeps the adaptive stage bounded regardless of file length.
    max_n = int(max_seconds * sr) if max_seconds and max_seconds > 0 else len(x)
    if max_n and len(x) > max_n:
        x = x[:max_n]

    x = remove_dc(x)
    x = limit_amplitude(x)
    return LoadedAudio(samples=x, sample_rate=int(sr))


def kaiser_bpf(x: np.ndarray, sr: int, low: float, high: float, numtaps: int = 101,
               beta: float = 8.6) -> np.ndarray:
    nyq = 0.5 * sr
    high = min(high, 0.95 * nyq)
    taps = sig.firwin(numtaps, [low / nyq, high / nyq], pass_zero=False,
                      window=("kaiser", beta))
    return sig.lfilter(taps, 1.0, x)


def kaiser_hpf(x: np.ndarray, sr: int, cutoff: float, numtaps: int = 101,
               beta: float = 8.6) -> np.ndarray:
    nyq = 0.5 * sr
    cutoff = min(cutoff, 0.95 * nyq)
    taps = sig.firwin(numtaps, cutoff / nyq, pass_zero=False,
                      window=("kaiser", beta))
    return sig.lfilter(taps, 1.0, x)


def kaiser_lpf(x: np.ndarray, sr: int, cutoff: float, numtaps: int = 101,
               beta: float = 8.6) -> np.ndarray:
    nyq = 0.5 * sr
    cutoff = min(cutoff, 0.95 * nyq)
    taps = sig.firwin(numtaps, cutoff / nyq, pass_zero=True, window=("kaiser", beta))
    return sig.lfilter(taps, 1.0, x)


def daubechies_band(x: np.ndarray, wavelet: str = "db4", level: int = 4,
                    keep: str = "mid") -> np.ndarray:
    """Wavelet-domain band selection using Daubechies decomposition.

    ``keep`` is one of ``low`` (approximation), ``mid`` (details), ``high``.
    """
    if pywt is None:
        return x
    coeffs = pywt.wavedec(x, wavelet, mode="symmetric", level=level)
    out = [np.zeros_like(c) for c in coeffs]
    if keep == "low":
        out[0] = coeffs[0]
    elif keep == "high":
        if len(coeffs) > 1:
            out[1] = coeffs[1]
    else:  # mid
        for i in range(1, max(2, len(coeffs) - 1)):
            out[i] = coeffs[i]
    rec = pywt.waverec(out, wavelet, mode="symmetric")
    return rec[: len(x)] if len(rec) >= len(x) else np.pad(rec, (0, len(x) - len(rec)))


def _resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to or len(x) == 0:
        return x
    g = math.gcd(int(sr_from), int(sr_to))
    return sig.resample_poly(x, sr_to // g, sr_from // g)


def _rls_core(x: np.ndarray, order: int, forgetting: float) -> np.ndarray:
    """Guarded RLS line enhancer. Covariance is re-initialised periodically so
    it can never grow without bound (the cause of the previous overflow/NaN)."""
    n = len(x)
    y = np.zeros(n)
    if n <= order:
        return x.copy()

    w = np.zeros(order)
    P = np.eye(order) / 0.01
    eye = np.eye(order) / 0.01
    reset_every = 2048

    for i in range(order, n):
        xv = x[i - order : i][::-1]
        Px = P @ xv
        denom = forgetting + float(xv @ Px)
        if not np.isfinite(denom) or denom <= 1e-9:
            P = eye.copy()
            w[:] = 0.0
            y[i] = x[i]
            continue
        k = Px / denom
        if not np.isfinite(k).all():
            P = eye.copy()
            w[:] = 0.0
            y[i] = x[i]
            continue
        err = x[i] - float(w @ xv)
        w = w + k * err
        P = (P - np.outer(k, Px)) / forgetting

        if not np.isfinite(P).all():
            P = eye.copy()
            w[:] = 0.0
        elif i % reset_every == 0:
            P = 0.5 * (P + P.T)
            trace = float(np.trace(P))
            if not np.isfinite(trace) or trace > 1e8:
                P = eye.copy()
        y[i] = float(w @ xv)

    y[:order] = x[:order]
    return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)


def rls_filter(x: np.ndarray, sr: int = 8000, order: int = 8,
               forgetting: float = 0.999, target_sr: int = 2000) -> np.ndarray:
    """RLS adaptive line enhancer run on a decimated signal for speed/robustness.

    The result is resampled back to ``sr`` so downstream stages are unchanged.
    """
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    if len(x) == 0:
        return x
    use_decimation = sr > target_sr and len(x) > 1024
    work = _resample(x, sr, target_sr) if use_decimation else x
    work = np.clip(work, -4.0, 4.0)
    out = _rls_core(work, order, float(np.clip(forgetting, 0.9, 0.9999)))
    if use_decimation:
        out = _resample(out, target_sr, sr)
    if len(out) != len(x):
        out = out[: len(x)] if len(out) > len(x) else np.pad(out, (0, len(x) - len(out)))
    return np.clip(np.nan_to_num(out), -10.0, 10.0)


def band_energy(x: np.ndarray, sr: int, low: float, high: float) -> float:
    if len(x) < 8:
        return 0.0
    f, pxx = sig.welch(x, fs=sr, nperseg=min(1024, len(x)))
    mask = (f >= low) & (f <= high)
    if not mask.any():
        return 0.0
    integrate = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(integrate(pxx[mask], f[mask]))


def snr_db(signal: np.ndarray, noise: np.ndarray) -> float:
    p_sig = float(np.mean(signal ** 2)) or 1e-12
    p_noise = float(np.mean(noise ** 2)) or 1e-12
    return 10.0 * math.log10(p_sig / p_noise)


def estimate_rate_bpm(envelope: np.ndarray, sr: int, min_bpm: float = 30,
                      max_bpm: float = 240) -> float | None:
    """Estimate a periodic rate from an amplitude envelope via autocorrelation."""
    env = np.abs(sig.hilbert(envelope)) if len(envelope) > 16 else np.abs(envelope)
    env = env - np.mean(env)
    if not np.any(env):
        return None
    ac = np.correlate(env, env, mode="full")[len(env) - 1 :]
    min_lag = int(sr * 60.0 / max_bpm)
    max_lag = int(sr * 60.0 / min_bpm)
    if max_lag >= len(ac) or max_lag <= min_lag:
        return None
    window = ac[min_lag:max_lag]
    if not np.any(window):
        return None
    lag = min_lag + int(np.argmax(window))
    if lag <= 0:
        return None
    bpm = 60.0 * sr / lag
    return float(min(max(bpm, min_bpm), max_bpm))


def separate(x: np.ndarray, sr: int, hss_band: tuple[float, float] = (20.0, 200.0),
             lss_cutoff: float = 150.0,
             max_seconds: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Separate heart (HSS) and lung (LSS) components following the research
    algorithm: preliminary band-pass -> Kaiser BPF/HPF -> Daubechies -> RLS."""
    x = np.asarray(x, dtype=np.float64)
    if max_seconds is None:
        max_seconds = float(os.getenv("MAX_ANALYSIS_SECONDS", DEFAULT_MAX_SECONDS))
    if max_seconds and max_seconds > 0 and len(x) > int(max_seconds * sr):
        x = x[: int(max_seconds * sr)]
    x = preprocess(x, sr)

    # Heart: band-pass into 20-200 Hz, wavelet mid-band, RLS enhancement
    hss = kaiser_bpf(x, sr, hss_band[0], hss_band[1])
    hss = daubechies_band(hss, "db4", level=4, keep="mid")
    hss = rls_filter(hss, sr=sr, target_sr=1000)

    # Lung: high-pass above cutoff, band-limit, wavelet high-band, gentle RLS
    lss = kaiser_hpf(x, sr, lss_cutoff)
    lss = kaiser_lpf(lss, sr, min(sr / 2 - 1, 4200))
    lss = daubechies_band(lss, "db6", level=5, keep="high")
    lss = rls_filter(lss, sr=sr, target_sr=4000)

    return np.nan_to_num(hss).astype(np.float64), np.nan_to_num(lss).astype(np.float64)
