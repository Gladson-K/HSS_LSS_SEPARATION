# CardioPulmo AI — Heart / Lung Sound Separation

Research-grade heart–lung sound separation and diagnostics platform:
NAS / JEV / GNN / Transformer models, a Kaiser + Daubechies + RLS DSP pipeline,
a FastAPI backend, a React GUI, deployable with Docker.

> **Not a medical device.** Educational / screening-support research only.
> Always defer to a qualified clinician.

## Repository layout

```
advanced_models/        JEV, GNN, Transformer model code
baselines/              raw-audio + feature-pipeline baselines
preprocessing/          Kaiser, Daubechies, RLS, wavelet features
nas_search/             DARTS-style NAS implementation
training/               real dataset loader + genuine trainer + foundation fine-tune
stm32_code/             embedded C port
experiments/            results and plots
platform/
  backend/              FastAPI app (app/), tests/, Dockerfile
  frontend/             React + Vite + Tailwind GUI, nginx, Dockerfile
  docker-compose.yml    backend + frontend stack
scripts/fetch_models.py manual, hash-verified model downloader
models/hashes.json      optional pinned SHA-256 hashes for downloads
```

## Quick start

### Docker (recommended)

```bash
cd platform
cp .env.example .env          # optional: add free-tier agent keys
docker compose up --build
```

- GUI: <http://localhost:8080>
- API docs: <http://localhost:8000/docs>

The original dataset is mounted read-only at `/data`; override `DATA_SETS_DIR`
in `platform/.env` if it lives elsewhere.

### Local dev

```bash
# backend
cd platform/backend
python -m pip install -r requirements.txt
DATA_SETS_DIR="/path/to/Heart_Lung_Sound_Separation_SIG/Data Sets" \
  uvicorn app.main:app --reload --port 8000

# frontend
cd platform/frontend
npm install
npm run dev
```

## Features

- **Analyzer** — upload audio **or video**; video audio is extracted with
  ffmpeg, then heart/lung components are separated and rendered as six
  interactive diagnostic graphs (left/right navigation, inference, lifestyle
  suggestions, grounded agent chat).
- **Dataset Browser** — browse the mounted `Data Sets` folders
  (`AS_New`, `MVP_New`, `N_New`, `Audio Files`, …) and analyze any recording.
  Access is read-only and path-traversal safe.
- **Experiments** — build and run an editable *instruction sequence* of DSP
  steps (`dc_remove`, `preliminary_bandpass`, `normalize`, `hss_band`,
  `lss_band`, `wavelet`, `rls`, `mfcc`) on your own audio/video, with per-step
  timings, energy metrics and the full diagnostic output.
- **Model Catalog** — clickable repository / weights / paper links for
  permissive-license models, plus a copyable hash-verified fetch command.
- **Agent** — `ollama → groq → gemini → openrouter → offline`; works with no
  keys via a deterministic offline fallback.

## DSP robustness (why long files are safe)

The research algorithm is `preliminary band-pass → Kaiser BPF/HPF →
Daubechies → RLS`. To keep it bounded on real recordings:

- DC offset + linear drift removed; amplitude peak-normalised and hard-clipped.
- A zero-phase 20–2000 Hz Butterworth band-pass runs **before** the actual
  algorithm.
- Recordings are capped at `MAX_ANALYSIS_SECONDS` (default 30 s).
- RLS runs on a decimated signal with a guarded denominator, periodic
  covariance re-initialisation and a finite-value bypass, so it can never
  overflow to NaN or take minutes.

## Dataset

The loader uses the sibling `Heart_Lung_Sound_Separation_SIG/Data Sets`
directory (or `DATA_SETS_DIR`). It is **never** copied into the image or
committed. De-identify recordings before sharing; do not upload patient data to
hosted models.

## Model weights (manual, hash-pinned)

Per the workspace no-egress-by-default policy, the backend never downloads
weights automatically.

```bash
python scripts/fetch_models.py --list
python scripts/fetch_models.py --model ast-audioset --revision <commit>
python scripts/fetch_models.py --all --out models/cache
```

Downloads go to `models/cache` (git-ignored). Add SHA-256 pins in
`models/hashes.json` to make the fetcher enforce integrity before release.
Foundation-model fine-tuning: `pip install -r requirements-ml.txt` then see
`training/README.md`.

## Tests

Backend tests run against **real recordings** from the `Data Sets` directory
(synthetic fallback if absent):

```bash
cd platform/backend
python -m pytest -q
```

Covers DSP stability on long signals, real-sample separation, dataset path
safety, instruction sequences, video extraction (skipped without ffmpeg), the
model catalog, and the agent.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATA_SETS_DIR` | sibling `Data Sets` | read-only dataset root |
| `MAX_ANALYSIS_SECONDS` | `30` | per-recording analysis cap |
| `MAX_UPLOAD_MB` | `50` | upload size limit |
| `MODEL_CACHE_DIR` | `/tmp/cardiopulmo_models` | model cache |
| `OLLAMA_URL`, `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY` | — | agent providers |

## Safety boundary

Research-grade screening support only. Not a medical device, not a diagnosis,
not a substitute for a clinician. Model weights retain their upstream licences;
the catalog flags commercial-use status but does not replace licence review.
