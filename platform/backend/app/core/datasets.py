"""Read-only access to the original auscultation dataset.

The dataset lives in a sibling project (``Heart_Lung_Sound_Separation_SIG``) and
is mounted read-only. Files are never copied into the image, logged, or sent to
a model. All path resolution is confined to the configured root.
"""
from __future__ import annotations

from pathlib import Path

from app.config import get_settings


def _root() -> Path:
    return Path(get_settings().data_sets_dir).resolve()


def _audio_suffixes() -> tuple[str, ...]:
    return tuple(s.lower() for s in get_settings().allowed_dataset_audio_suffixes)


def list_groups() -> list[dict]:
    root = _root()
    if not root.is_dir():
        return []
    groups: list[dict] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        count = sum(
            1 for p in entry.iterdir()
            if p.is_file() and p.suffix.lower() in _audio_suffixes()
        )
        if count:
            groups.append({"name": entry.name, "count": count})
    return groups


def _safe_component(value: str) -> str:
    if not value or value in (".", "..") or "/" in value or "\\" in value:
        raise ValueError("Invalid dataset path component")
    return value


def resolve_file(group: str, filename: str) -> Path:
    root = _root()
    group = _safe_component(group)
    filename = _safe_component(filename)
    if Path(filename).suffix.lower() not in _audio_suffixes():
        raise ValueError("Unsupported dataset file type")
    path = (root / group / filename).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Resolved path escapes the dataset directory")
    if not path.is_file():
        raise FileNotFoundError("Dataset file not found")
    return path


def list_files(group: str, limit: int = 2000) -> list[dict]:
    root = _root()
    group = _safe_component(group)
    folder = (root / group).resolve()
    if not folder.is_dir() or not folder.is_relative_to(root):
        raise FileNotFoundError("Dataset group not found")
    files = [
        {"name": p.name, "size_bytes": p.stat().st_size}
        for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix.lower() in _audio_suffixes()
    ]
    return files[:limit]
