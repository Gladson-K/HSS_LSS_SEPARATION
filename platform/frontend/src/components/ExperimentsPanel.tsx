import { useEffect, useRef, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  FlaskConical,
  Loader2,
  Play,
  UploadCloud,
  X,
} from "lucide-react";
import { api } from "@/lib/api";
import type { AnalysisResponse, ExperimentResponse } from "@/lib/types";
import { AnalysisView } from "./AnalysisView";
import { Card, CardContent, CardHeader, CardTitle } from "./ui/Card";
import { Button } from "./ui/Button";
import { Badge } from "./ui/Badge";

export function ExperimentsPanel() {
  const [catalog, setCatalog] = useState<Record<string, string>>({});
  const [presets, setPresets] = useState<Record<string, string[]>>({});
  const [preset, setPreset] = useState("full");
  const [steps, setSteps] = useState<string[]>([]);
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ExperimentResponse | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    api
      .experimentPresets()
      .then((p) => {
        setCatalog(p.catalog);
        setPresets(p.presets);
        setSteps(p.presets.full ?? Object.keys(p.catalog));
      })
      .catch((e) => setError(e instanceof Error ? e.message : "Could not load presets"));
  }, []);

  function applyPreset(name: string) {
    setPreset(name);
    setSteps(presets[name] ? [...presets[name]] : []);
  }

  function toggle(name: string) {
    setSteps((prev) =>
      prev.includes(name) ? prev.filter((s) => s !== name) : [...prev, name],
    );
  }

  function move(index: number, dir: -1 | 1) {
    setSteps((prev) => {
      const next = [...prev];
      const target = index + dir;
      if (target < 0 || target >= next.length) return prev;
      [next[index], next[target]] = [next[target], next[index]];
      return next;
    });
  }

  async function run() {
    if (!file) {
      setError("Choose an audio or video file first.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const r = await api.runExperiment(file, steps, preset);
      setResult(r);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Experiment failed");
    } finally {
      setBusy(false);
    }
  }

  if (result) {
    return (
      <div className="space-y-5">
        <StepLog result={result} />
        <AnalysisView
          result={result.analysis as AnalysisResponse}
          onReset={() => setResult(null)}
          resetLabel="Run another experiment"
        />
      </div>
    );
  }

  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <div className="grid h-9 w-9 place-items-center rounded-xl bg-brand-500/15 text-brand-300">
            <FlaskConical className="h-4 w-4" />
          </div>
          <div>
            <CardTitle>Instruction-Sequence Experiments</CardTitle>
            <p className="text-xs text-slate-400">
              Run your own audio or video through an editable DSP pipeline
            </p>
          </div>
        </div>
        <Badge>Audio + Video</Badge>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="flex flex-wrap items-center gap-2">
          <input
            ref={inputRef}
            type="file"
            accept=".wav,.mp3,.flac,.ogg,.m4a,.mp4,.mov,.mkv,.webm,.avi,.m4v,audio/*,video/*"
            className="hidden"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />
          <Button variant="secondary" onClick={() => inputRef.current?.click()}>
            <UploadCloud className="h-4 w-4" />
            {file ? "Change file" : "Choose audio / video"}
          </Button>
          <span className="max-w-[16rem] truncate text-xs text-slate-400">
            {file ? file.name : "No file selected"}
          </span>
          <select
            value={preset}
            onChange={(e) => applyPreset(e.target.value)}
            className="h-9 rounded-lg border border-white/10 bg-slate-950/60 px-2 text-sm text-slate-200"
          >
            {Object.keys(presets).map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>
        </div>

        <div>
          <p className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-slate-400">
            Available steps (click to add)
          </p>
          <div className="flex flex-wrap gap-1.5">
            {Object.entries(catalog).map(([name, desc]) => (
              <button
                key={name}
                title={desc}
                onClick={() => toggle(name)}
                className={`rounded-full border px-2.5 py-1 text-[11px] transition ${
                  steps.includes(name)
                    ? "border-brand-400/50 bg-brand-500/20 text-brand-200"
                    : "border-white/10 bg-white/[0.03] text-slate-300 hover:bg-white/[0.07]"
                }`}
              >
                {name}
              </button>
            ))}
          </div>
        </div>

        <div>
          <p className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-slate-400">
            Sequence ({steps.length} steps)
          </p>
          <div className="space-y-1">
            {steps.map((name, i) => (
              <div
                key={`${name}-${i}`}
                className="flex items-center justify-between gap-2 rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-1.5"
              >
                <div className="min-w-0">
                  <span className="text-xs text-slate-200">
                    {i + 1}. <span className="font-medium">{name}</span>
                  </span>
                  <span className="ml-2 truncate text-[11px] text-slate-500">
                    {catalog[name]}
                  </span>
                </div>
                <div className="flex shrink-0 items-center gap-1">
                  <button
                    aria-label="Move up"
                    onClick={() => move(i, -1)}
                    className="rounded p-1 text-slate-400 hover:bg-white/10"
                  >
                    <ArrowUp className="h-3.5 w-3.5" />
                  </button>
                  <button
                    aria-label="Move down"
                    onClick={() => move(i, 1)}
                    className="rounded p-1 text-slate-400 hover:bg-white/10"
                  >
                    <ArrowDown className="h-3.5 w-3.5" />
                  </button>
                  <button
                    aria-label="Remove"
                    onClick={() => toggle(name)}
                    className="rounded p-1 text-slate-400 hover:bg-rose-500/20 hover:text-rose-300"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            ))}
            {!steps.length && (
              <p className="text-xs text-slate-500">Add steps from the catalog above.</p>
            )}
          </div>
        </div>

        {error && (
          <p className="rounded-lg bg-rose-500/10 px-3 py-2 text-xs text-rose-300">{error}</p>
        )}

        <Button onClick={run} disabled={busy || !file || !steps.length}>
          {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
          {busy ? "Running…" : "Run experiment"}
        </Button>
      </CardContent>
    </Card>
  );
}

function StepLog({ result }: { result: ExperimentResponse }) {
  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between gap-2">
        <CardTitle>Step log</CardTitle>
        <span className="text-xs text-slate-400">
          {result.steps.length} steps · {result.total_seconds.toFixed(2)}s total
        </span>
      </CardHeader>
      <CardContent>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="text-slate-400">
              <tr className="border-b border-white/10">
                <th className="py-1.5 pr-3">Step</th>
                <th className="py-1.5 pr-3">Time (s)</th>
                <th className="py-1.5 pr-3">Peak</th>
                <th className="py-1.5 pr-3">RMS</th>
                <th className="py-1.5 pr-3">HSS energy</th>
                <th className="py-1.5 pr-3">LSS energy</th>
                <th className="py-1.5">Finite</th>
              </tr>
            </thead>
            <tbody>
              {result.steps.map((s, i) => (
                <tr key={`${s.name}-${i}`} className="border-b border-white/5 last:border-0">
                  <td className="py-1.5 pr-3 font-medium text-slate-200">{s.name}</td>
                  <td className="py-1.5 pr-3 text-slate-300">{s.seconds.toFixed(3)}</td>
                  <td className="py-1.5 pr-3 text-slate-300">{s.peak.toFixed(4)}</td>
                  <td className="py-1.5 pr-3 text-slate-300">{s.rms.toFixed(4)}</td>
                  <td className="py-1.5 pr-3 text-slate-300">{s.hss_energy.toExponential(2)}</td>
                  <td className="py-1.5 pr-3 text-slate-300">{s.lss_energy.toExponential(2)}</td>
                  <td className="py-1.5">
                    <span className={s.finite ? "text-emerald-300" : "text-rose-300"}>
                      {s.finite ? "yes" : "no"}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </CardContent>
    </Card>
  );
}
