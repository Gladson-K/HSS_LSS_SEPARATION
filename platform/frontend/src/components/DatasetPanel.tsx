import { useEffect, useMemo, useState } from "react";
import { Database, Loader2, Play, Search } from "lucide-react";
import { api } from "@/lib/api";
import type { AnalysisResponse, DatasetFile, DatasetGroup } from "@/lib/types";
import { AnalysisView } from "./AnalysisView";
import { Card, CardContent, CardHeader, CardTitle } from "./ui/Card";
import { Button } from "./ui/Button";
import { Badge } from "./ui/Badge";

function formatSize(bytes: number) {
  if (bytes > 1_048_576) return `${(bytes / 1_048_576).toFixed(1)} MB`;
  if (bytes > 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${bytes} B`;
}

export function DatasetPanel() {
  const [groups, setGroups] = useState<DatasetGroup[]>([]);
  const [group, setGroup] = useState<string>("");
  const [files, setFiles] = useState<DatasetFile[]>([]);
  const [search, setSearch] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisResponse | null>(null);

  useEffect(() => {
    api
      .datasets()
      .then((g) => {
        setGroups(g);
        if (g.length) setGroup(g[0].name);
      })
      .catch((e) => setError(e instanceof Error ? e.message : "Could not list datasets"));
  }, []);

  useEffect(() => {
    if (!group) return;
    api
      .datasetFiles(group)
      .then((r) => setFiles(r.files))
      .catch((e) => setError(e instanceof Error ? e.message : "Could not list files"));
  }, [group]);

  const filtered = useMemo(
    () => files.filter((f) => f.name.toLowerCase().includes(search.toLowerCase())),
    [files, search],
  );

  async function analyze(filename: string) {
    setBusy(filename);
    setError(null);
    try {
      const r = await api.analyzeDataset(group, filename);
      setResult(r);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Analysis failed");
    } finally {
      setBusy(null);
    }
  }

  if (result) {
    return (
      <AnalysisView
        result={result}
        onReset={() => setResult(null)}
        resetLabel="Back to dataset"
      />
    );
  }

  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <div className="grid h-9 w-9 place-items-center rounded-xl bg-emerald-500/15 text-emerald-300">
            <Database className="h-4 w-4" />
          </div>
          <div>
            <CardTitle>Dataset Browser</CardTitle>
            <p className="text-xs text-slate-400">
              Read-only auscultation recordings from the mounted Data Sets folder
            </p>
          </div>
        </div>
        <Badge>Read-only</Badge>
      </CardHeader>
      <CardContent className="space-y-3">
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={group}
            onChange={(e) => setGroup(e.target.value)}
            className="h-9 rounded-lg border border-white/10 bg-slate-950/60 px-2 text-sm text-slate-200"
          >
            {groups.map((g) => (
              <option key={g.name} value={g.name}>
                {g.name} ({g.count})
              </option>
            ))}
          </select>
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter files…"
              className="h-9 w-56 rounded-lg border border-white/10 bg-slate-950/60 pl-8 pr-2 text-sm text-slate-200"
            />
          </div>
          <span className="text-xs text-slate-500">{filtered.length} file(s)</span>
        </div>

        {!groups.length && (
          <p className="rounded-lg border border-amber-500/20 bg-amber-500/10 p-3 text-xs text-amber-200">
            No dataset found. Mount the Data Sets folder and set DATA_SETS_DIR.
          </p>
        )}
        {error && (
          <p className="rounded-lg bg-rose-500/10 px-3 py-2 text-xs text-rose-300">{error}</p>
        )}

        <div className="max-h-[28rem] overflow-y-auto rounded-xl border border-white/5">
          {filtered.map((f) => (
            <div
              key={f.name}
              className="flex items-center justify-between gap-2 border-b border-white/5 px-3 py-2 last:border-0 hover:bg-white/[0.03]"
            >
              <div className="min-w-0">
                <p className="truncate text-sm text-slate-200">{f.name}</p>
                <p className="text-[11px] text-slate-500">{formatSize(f.size_bytes)}</p>
              </div>
              <Button
                size="sm"
                variant="secondary"
                disabled={busy !== null}
                onClick={() => analyze(f.name)}
              >
                {busy === f.name ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Play className="h-4 w-4" />
                )}
                Analyze
              </Button>
            </div>
          ))}
          {!filtered.length && groups.length > 0 && (
            <p className="p-6 text-center text-sm text-slate-400">No files match.</p>
          )}
        </div>
      </CardContent>
    </Card>
  );
}
