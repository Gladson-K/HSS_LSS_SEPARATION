import { Activity } from "lucide-react";
import type { AnalysisResponse } from "@/lib/types";
import { GraphNavigator } from "./GraphNavigator";
import { SummaryPanel } from "./SummaryPanel";
import { AgentChat } from "./AgentChat";

export function AnalysisView({
  result,
  onReset,
  resetLabel = "Analyze another recording",
}: {
  result: AnalysisResponse;
  onReset?: () => void;
  resetLabel?: string;
}) {
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-sm text-slate-300">
          <Activity className="h-4 w-4 text-brand-300" />
          <span className="font-medium">{result.filename}</span>
          <span className="text-slate-500">
            · {result.separation.duration_s.toFixed(1)}s @{" "}
            {result.separation.sample_rate} Hz
          </span>
        </div>
        {onReset && (
          <button
            onClick={onReset}
            className="text-xs text-brand-300 underline-offset-4 hover:underline"
          >
            {resetLabel}
          </button>
        )}
      </div>

      <SummaryPanel result={result} />

      <div className="grid gap-5 xl:grid-cols-3">
        <div className="xl:col-span-2">
          <GraphNavigator graphs={result.graphs} />
        </div>
        <AgentChat analysisId={result.analysis_id} />
      </div>
    </div>
  );
}
