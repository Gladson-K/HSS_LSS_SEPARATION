import time

import numpy as np

from app.core import audio_pipeline as ap
from tests.conftest import synth_audio


def test_load_audio_resamples_and_normalises():
    import io
    from scipy.io import wavfile

    data = synth_audio(sr=16000, seconds=2.0)
    buf = io.BytesIO()
    wavfile.write(buf, 16000, data)
    audio = ap.load_audio(buf.getvalue(), target_sr=8000)
    assert audio.sample_rate == 8000
    assert abs(len(audio.samples) - 16000) < 100
    assert np.max(np.abs(audio.samples)) <= 1.0 + 1e-6


def test_load_audio_caps_long_recording():
    import io
    from scipy.io import wavfile

    data = synth_audio(sr=8000, seconds=120)
    buf = io.BytesIO()
    wavfile.write(buf, 8000, data)
    audio = ap.load_audio(buf.getvalue(), target_sr=8000, max_seconds=5)
    assert audio.duration_s <= 5.01


def test_remove_dc_centres_signal():
    x = np.sin(2 * np.pi * 60 * np.arange(8000) / 8000) + 3.0
    y = ap.remove_dc(x)
    assert abs(float(np.mean(y))) < 1e-6


def test_separate_real_dataset_sample(real_wav_path):
    audio = ap.load_audio(str(real_wav_path), target_sr=8000, max_seconds=30)
    t = time.time()
    hss, lss = ap.separate(audio.samples, audio.sample_rate)
    elapsed = time.time() - t
    assert hss.shape == audio.samples.shape
    assert lss.shape == audio.samples.shape
    assert np.isfinite(hss).all() and np.isfinite(lss).all()
    assert elapsed < 20.0


def test_rls_is_stable_on_long_signal():
    sr = 8000
    t = np.arange(sr * 120) / sr
    x = np.sin(2 * np.pi * 60 * t) + 0.1 * np.random.RandomState(3).randn(len(t))
    started = time.time()
    y = ap.rls_filter(x, sr=sr)
    assert time.time() - started < 20.0
    assert y.shape == x.shape
    assert np.isfinite(y).all()
    assert np.max(np.abs(y)) <= 10.0


def test_band_filters_reduce_out_of_band_energy():
    sr = 8000
    t = np.arange(sr * 2) / sr
    low = np.sin(2 * np.pi * 50 * t)
    high = np.sin(2 * np.pi * 1000 * t)
    mixed = low + high
    bp = ap.kaiser_bpf(mixed, sr, 20, 200)
    assert ap.band_energy(bp, sr, 20, 200) > ap.band_energy(bp, sr, 500, 2000)


def test_preliminary_bandpass_removes_dc():
    sr = 8000
    x = np.ones(sr) * 5.0 + np.sin(2 * np.pi * 80 * np.arange(sr) / sr)
    y = ap.preliminary_bandpass(x, sr, 200, 500)
    assert abs(float(np.mean(y))) < 0.01


def test_snr_db_positive_for_clean_signal():
    sr = 8000
    sig = np.sin(2 * np.pi * 60 * np.arange(sr) / sr)
    noise = 0.01 * np.random.RandomState(1).randn(sr)
    assert ap.snr_db(sig, noise) > 20
