#!/usr/bin/env python3
"""Manually fetch open-source model weights from Hugging Face.

This is a *user-invoked* tool: the backend never downloads models on its own
(no background egress). Downloads are confined to ``--out`` (default
``models/cache``), weights are never committed, and optional SHA-256 pinning is
enforced when hashes are present in ``models/hashes.json``.

Examples
--------
    python scripts/fetch_models.py --list
    python scripts/fetch_models.py --model ast-audioset
    python scripts/fetch_models.py --all --out models/cache --revision <commit>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HASH_FILE = ROOT / "models" / "hashes.json"

# Only Hugging Face-hosted artefacts can be fetched automatically. Other models
# (PANNs/Zenodo, YAMNet/Kaggle, TF Hub) print their upstream link instead.
MANIFEST: dict[str, dict] = {
    "ast-audioset": {
        "repo": "MIT/ast-finetuned-audioset-10-10-0.4593",
        "allow": ["*.json", "*.bin", "*.safetensors", "*.txt"],
        "license": "BSD-3-Clause",
    },
    "wav2vec2-base": {
        "repo": "facebook/wav2vec2-base",
        "allow": ["*.json", "*.bin", "*.safetensors", "*.txt"],
        "license": "Apache-2.0",
    },
    "hubert-base": {
        "repo": "facebook/hubert-base-ls960",
        "allow": ["*.json", "*.bin", "*.safetensors", "*.txt"],
        "license": "MIT",
    },
    "clap-htsat": {
        "repo": "laion/clap-htsat-fused",
        "allow": ["*.json", "*.bin", "*.safetensors", "*.txt"],
        "license": "Apache-2.0",
    },
    "bio-clinicalbert": {
        "repo": "emilyalsentzer/Bio_ClinicalBERT",
        "allow": ["*.json", "*.bin", "*.safetensors", "*.txt", "vocab.txt"],
        "license": "MIT",
    },
    "biogpt": {
        "repo": "microsoft/BioGPT",
        "allow": ["*.json", "*.bin", "*.safetensors", "*.txt"],
        "license": "MIT",
    },
}

UPSTREAM_ONLY = {
    "panns-cnn14": "https://zenodo.org/record/3987831",
    "yamnet": "https://www.kaggle.com/models/google/yamnet",
    "audiotimm": "https://pypi.org/project/audiotimm/",
}


def _have_hf() -> bool:
    import importlib.util

    return importlib.util.find_spec("huggingface_hub") is not None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_hashes() -> dict:
    if HASH_FILE.exists():
        return json.loads(HASH_FILE.read_text())
    return {}


def fetch(model_id: str, out: Path, revision: str) -> int:
    if model_id in UPSTREAM_ONLY:
        print(f"{model_id}: download from {UPSTREAM_ONLY[model_id]} (manual).")
        return 0
    spec = MANIFEST.get(model_id)
    if spec is None:
        print(f"Unknown model '{model_id}'. Use --list.", file=sys.stderr)
        return 2
    if not _have_hf():
        print("huggingface_hub is not installed. Run:\n  pip install -r requirements-ml.txt",
              file=sys.stderr)
        return 2

    from huggingface_hub import snapshot_download

    out.mkdir(parents=True, exist_ok=True)
    dest = out / model_id
    print(f"Fetching {model_id} <- {spec['repo']} ({spec['license']}) @ {revision}")
    snapshot_download(
        repo_id=spec["repo"],
        revision=revision,
        local_dir=str(dest),
        allow_patterns=spec.get("allow"),
    )

    hashes = _load_hashes().get(model_id, {})
    if hashes:
        bad = []
        for name, expected in hashes.items():
            target = dest / name
            if not target.exists():
                bad.append(f"{name} (missing)")
            elif _sha256(target) != expected:
                bad.append(f"{name} (hash mismatch)")
        if bad:
            print("Hash verification FAILED:\n  " + "\n  ".join(bad), file=sys.stderr)
            return 3
        print(f"Verified {len(hashes)} file(s) against models/hashes.json")
    else:
        print("WARNING: no pinned hashes in models/hashes.json; add them before release.")
    print(f"Saved to {dest}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch open-source model weights (manual).")
    ap.add_argument("--list", action="store_true", help="list fetchable models")
    ap.add_argument("--model", help="model id to fetch")
    ap.add_argument("--all", action="store_true", help="fetch all HF-hosted models")
    ap.add_argument("--out", default=str(ROOT / "models" / "cache"))
    ap.add_argument("--revision", default="main", help="branch, tag, or commit hash")
    args = ap.parse_args()

    if args.list:
        print("Fetchable (Hugging Face):")
        for mid, spec in MANIFEST.items():
            print(f"  {mid:18s} {spec['repo']:55s} {spec['license']}")
        print("Upstream only (manual):")
        for mid, url in UPSTREAM_ONLY.items():
            print(f"  {mid:18s} {url}")
        return 0

    out = Path(args.out)
    if args.all:
        rc = 0
        for mid in MANIFEST:
            rc |= fetch(mid, out, args.revision)
        return rc
    if not args.model:
        print("Specify --model <id>, --all, or --list.", file=sys.stderr)
        return 2
    return fetch(args.model, out, args.revision)


if __name__ == "__main__":
    raise SystemExit(main())
