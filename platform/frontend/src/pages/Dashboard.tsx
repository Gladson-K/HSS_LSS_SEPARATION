import { useState } from "react";
import { UploadPanel } from "@/components/UploadPanel";
import { AnalysisView } from "@/components/AnalysisView";
import type { AnalysisResponse } from "@/lib/types";

export function Dashboard() {
  const [result, setResult] = useState<AnalysisResponse | null>(null);

  if (result) {
    return <AnalysisView result={result} onReset={() => setResult(null)} />;
  }
  return <UploadPanel onResult={setResult} />;
}
