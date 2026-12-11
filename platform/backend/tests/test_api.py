import shutil
import subprocess
from pathlib import Path
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["app"]


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "offline" in body["providers_available"]


def test_models_listing():
    r = client.get("/api/models")
    assert r.status_code == 200
    assert len(r.json()) >= 10


def test_models_permissive_filter():
    r = client.get("/api/models", params={"permissive_only": True})
    assert r.status_code == 200
    assert all(m["commercial_ok"] for m in r.json())


def test_model_detail_has_links():
    r = client.get("/api/models/ast-audioset")
    assert r.status_code == 200
    body = r.json()
    assert body["repo_url"].startswith("http")
    assert body["weights_url"].startswith("http")
    assert body["fetch_hint"]


def test_analyze_real_dataset(wav_bytes, real_wav_bytes):
    files = {"file": ("sample.wav", real_wav_bytes, "audio/wav")}
    r = client.post("/api/analyze", files=files)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["analysis_id"]
    assert len(body["graphs"]) >= 5
    assert body["disclaimer"]

    aid = body["analysis_id"]
    assert client.get(f"/api/analysis/{aid}").status_code == 200
    assert client.get(f"/api/diagnostics/{aid}/graphs").status_code == 200
    assert client.get(f"/api/diagnostics/{aid}/graphs/0").status_code == 200


def test_analyze_rejects_bad_extension():
    files = {"file": ("notes.txt", b"hello", "text/plain")}
    r = client.post("/api/analyze", files=files)
    assert r.status_code == 415


def test_analysis_not_found():
    assert client.get("/api/analysis/does-not-exist").status_code == 404


def test_datasets_listing():
    r = client.get("/api/datasets")
    assert r.status_code == 200
    groups = r.json()
    if not groups:
        pytest.skip("No dataset mounted")
    assert all({"name", "count"} <= set(g) for g in groups)
    group = groups[0]["name"]
    files = client.get(f"/api/datasets/{quote(group)}")
    assert files.status_code == 200
    assert files.json()["files"]


def test_analyze_dataset_file():
    groups = client.get("/api/datasets").json()
    if not groups:
        pytest.skip("No dataset mounted")
    group = groups[0]["name"]
    files = client.get(f"/api/datasets/{quote(group)}").json()["files"]
    r = client.post("/api/analyze/dataset", json={"group": group, "filename": files[0]["name"]})
    assert r.status_code == 200, r.text
    assert r.json()["graphs"]


def test_dataset_path_traversal_rejected():
    r = client.post("/api/analyze/dataset", json={"group": "..", "filename": "etc.wav"})
    assert r.status_code == 400


def test_experiment_presets():
    r = client.get("/api/experiments/presets")
    assert r.status_code == 200
    body = r.json()
    assert "full" in body["presets"]
    assert body["catalog"]


def test_run_experiment_on_real_audio(real_wav_bytes):
    files = {"file": ("sample.wav", real_wav_bytes, "audio/wav")}
    data = {"sequence": '["dc_remove","preliminary_bandpass","normalize"]', "preset": ""}
    r = client.post("/api/experiments", files=files, data=data)
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["steps"]) == 3
    assert all(step["finite"] for step in body["steps"])
    assert body["analysis"]["graphs"]


def test_experiment_rejects_unknown_step(real_wav_bytes):
    files = {"file": ("sample.wav", real_wav_bytes, "audio/wav")}
    data = {"sequence": '["not_a_step"]'}
    r = client.post("/api/experiments", files=files, data=data)
    assert r.status_code == 400


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_video_analysis(tmp_path: Path):
    video = tmp_path / "clip.mp4"
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1",
        "-f", "lavfi", "-i", "sine=frequency=80:duration=1",
        "-shortest", "-c:v", "libx264", "-c:a", "aac", str(video),
    ]
    if subprocess.run(cmd).returncode != 0:
        pytest.skip("ffmpeg could not create a test video")
    files = {"file": ("clip.mp4", video.read_bytes(), "video/mp4")}
    r = client.post("/api/analyze", files=files)
    assert r.status_code == 200, r.text
    assert r.json()["graphs"]


def test_agent_endpoint_with_analysis(wav_bytes):
    files = {"file": ("sample.wav", wav_bytes, "audio/wav")}
    aid = client.post("/api/analyze", files=files).json()["analysis_id"]
    r = client.post("/api/agent", json={"question": "Lifestyle tips?", "analysis_id": aid})
    assert r.status_code == 200
    assert r.json()["answer"]


def test_agent_providers():
    r = client.get("/api/agent/providers")
    assert r.status_code == 200
    assert "offline" in r.json()["providers"]
