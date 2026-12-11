import type {
  AgentResponse,
  AnalysisResponse,
  DatasetFile,
  DatasetGroup,
  ExperimentResponse,
  HealthResponse,
  ModelInfo,
} from "./types";

const BASE = import.meta.env.VITE_API_BASE || "/api";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, init);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      /* ignore */
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => req<HealthResponse>("/health"),

  models: () => req<ModelInfo[]>("/models"),
  model: (id: string) => req<ModelInfo>(`/models/${encodeURIComponent(id)}`),

  analyze: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return req<AnalysisResponse>("/analyze", { method: "POST", body: form });
  },

  datasets: () => req<DatasetGroup[]>("/datasets"),
  datasetFiles: (group: string) =>
    req<{ group: string; files: DatasetFile[] }>(`/datasets/${encodeURIComponent(group)}`),
  analyzeDataset: (group: string, filename: string) =>
    req<AnalysisResponse>("/analyze/dataset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ group, filename }),
    }),

  experimentPresets: () =>
    req<{ catalog: Record<string, string>; presets: Record<string, string[]> }>(
      "/experiments/presets",
    ),
  runExperiment: (file: File, steps: string[], preset?: string) => {
    const form = new FormData();
    form.append("file", file);
    form.append("sequence", JSON.stringify(steps));
    if (preset) form.append("preset", preset);
    return req<ExperimentResponse>("/experiments", { method: "POST", body: form });
  },

  agent: (question: string, analysisId?: string) =>
    req<AgentResponse>("/agent", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, analysis_id: analysisId }),
    }),
};
