"""HTTP API routes."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.config import get_settings
from app.core import ai_agent, analysis, datasets, experiments, media, model_registry
from app.core.schemas import (
    AgentRequest,
    AgentResponse,
    AnalysisResponse,
    DatasetAnalyzeRequest,
    DatasetFile,
    DatasetGroup,
    DiagnosticGraph,
    ExperimentResponse,
    HealthResponse,
    ModelInfo,
)

router = APIRouter()

_MAX = 50 * 1024 * 1024


def _resolve_kind(name: str) -> tuple[str, bool]:
    """Return (suffix, is_video) or raise 415."""
    settings = get_settings()
    suffix = Path(name or "").suffix.lower()
    if suffix in settings.allowed_video_suffixes:
        return suffix, True
    if suffix in settings.allowed_audio_suffixes:
        return suffix, False
    raise HTTPException(status_code=415, detail="Unsupported audio/video format")


async def _read_upload(file: UploadFile) -> tuple[bytes, str]:
    name = file.filename or "recording.wav"
    _, is_video = _resolve_kind(name)
    raw = await file.read()
    if len(raw) > get_settings().max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large")
    return raw, name


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    from app.ml import foundation_models

    return HealthResponse(
        status="ok",
        version=get_settings().version,
        providers_available=ai_agent.available_providers(),
        models_available=foundation_models.available_backends(),
    )


# ---------------------------------------------------------------- models
@router.get("/models", response_model=list[ModelInfo])
def list_models(permissive_only: bool = False) -> list[ModelInfo]:
    return model_registry.permissive_models() if permissive_only else model_registry.list_models()


@router.get("/models/{model_id}", response_model=ModelInfo)
def model_detail(model_id: str) -> ModelInfo:
    model = model_registry.get_model(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found")
    return model


# ---------------------------------------------------------------- analysis
@router.post("/analyze", response_model=AnalysisResponse)
async def analyze(file: UploadFile = File(...)) -> AnalysisResponse:
    suffix, is_video = _resolve_kind(file.filename or "recording.wav")
    raw, name = await _read_upload(file)
    if is_video:
        try:
            raw = await asyncio.to_thread(media.extract_audio_bytes, raw, suffix)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        name = f"{Path(name).stem}.wav"
    try:
        return await asyncio.to_thread(analysis.run_analysis, raw, filename=name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/analysis/{analysis_id}", response_model=AnalysisResponse)
def get_analysis(analysis_id: str) -> AnalysisResponse:
    resp = analysis.get_analysis(analysis_id)
    if resp is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return resp


@router.get("/diagnostics/{analysis_id}/graphs", response_model=list[DiagnosticGraph])
def get_graphs(analysis_id: str) -> list[DiagnosticGraph]:
    resp = analysis.get_analysis(analysis_id)
    if resp is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return resp.graphs


@router.get("/diagnostics/{analysis_id}/graphs/{index}", response_model=DiagnosticGraph)
def get_graph(analysis_id: str, index: int) -> DiagnosticGraph:
    resp = analysis.get_analysis(analysis_id)
    if resp is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    if index < 0 or index >= len(resp.graphs):
        raise HTTPException(status_code=404, detail="Graph index out of range")
    return resp.graphs[index]


# ---------------------------------------------------------------- datasets
@router.get("/datasets", response_model=list[DatasetGroup])
def get_datasets() -> list[DatasetGroup]:
    return [DatasetGroup(**g) for g in datasets.list_groups()]


@router.get("/datasets/{group}")
def get_dataset(group: str) -> dict:
    try:
        files = datasets.list_files(group)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"group": group, "files": [DatasetFile(**f) for f in files]}


@router.post("/analyze/dataset", response_model=AnalysisResponse)
def analyze_dataset(req: DatasetAnalyzeRequest) -> AnalysisResponse:
    try:
        path = datasets.resolve_file(req.group, req.filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        return analysis.run_analysis(str(path), filename=req.filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------- experiments
@router.get("/experiments/presets")
def experiment_presets() -> dict:
    return {"catalog": experiments.STEP_CATALOG, "presets": experiments.PRESETS}


@router.post("/experiments", response_model=ExperimentResponse)
async def run_experiment(
    file: UploadFile = File(...),
    sequence: str = Form("[]"),
    preset: str | None = Form(None),
) -> ExperimentResponse:
    suffix, is_video = _resolve_kind(file.filename or "recording.wav")
    raw, name = await _read_upload(file)
    if is_video:
        try:
            raw = await asyncio.to_thread(media.extract_audio_bytes, raw, suffix)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        name = f"{Path(name).stem}.wav"
    try:
        steps = json.loads(sequence or "[]")
        if not isinstance(steps, list) or not all(isinstance(s, str) for s in steps):
            raise ValueError("sequence must be a JSON array of step names")
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid sequence: {exc}") from exc
    try:
        return await asyncio.to_thread(
            experiments.run_sequence, raw, name, steps or None, preset
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------- agent
@router.get("/agent/providers")
def agent_providers() -> dict[str, list[str]]:
    return {"providers": ai_agent.available_providers()}


@router.post("/agent", response_model=AgentResponse)
def agent(req: AgentRequest) -> AgentResponse:
    context = req.context or {}
    if req.analysis_id:
        resp = analysis.get_analysis(req.analysis_id)
        if resp is None:
            raise HTTPException(status_code=404, detail="Analysis not found")
        context = {
            "separation": resp.separation.model_dump(),
            "graphs": [g.model_dump() for g in resp.graphs],
            "summary": resp.summary,
            "lifestyle": resp.lifestyle,
        }
    return ai_agent.ask(req.question, context)
