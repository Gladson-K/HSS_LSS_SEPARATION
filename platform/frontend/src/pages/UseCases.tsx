import {
  Activity,
  BookOpen,
  Boxes,
  HeartPulse,
  ShieldCheck,
  Wind,
} from "lucide-react";
import { Badge } from "@/components/ui/Badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/Card";

const USE_CASES = [
  {
    icon: <HeartPulse className="h-4 w-4 text-rose-300" />,
    title: "Auscultation review support",
    body: "Upload a heart/lung recording, separate HSS and LSS, inspect signal quality, and review diagnostic graphs before any downstream use. Research-only — it does not diagnose.",
    tag: "Analyzer",
  },
  {
    icon: <Boxes className="h-4 w-4 text-brand-300" />,
    title: "Open model selection",
    body: "Compare permissive audio and medical foundation models, review licence and commercial-use status, and open each upstream GitHub repository from the model card.",
    tag: "Models",
  },
  {
    icon: <BookOpen className="h-4 w-4 text-emerald-300" />,
    title: "Explainable research",
    body: "Use the graph navigator and grounded agent chat to inspect how a finding was produced. The agent falls back to offline rules when no provider is configured.",
    tag: "Research",
  },
] as const;

export function UseCases() {
  return (
    <div className="space-y-5">
      <Card>
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <div className="grid h-9 w-9 place-items-center rounded-xl bg-rose-500/15 text-rose-300">
              <Activity className="h-4 w-4" />
            </div>
            <div>
              <CardTitle>Med-AI platform use cases</CardTitle>
              <p className="text-xs text-slate-400">
                CardioPulmo AI · heart/lung separation, model catalog, and research review
              </p>
            </div>
          </div>
          <div className="flex flex-wrap gap-1.5">
            <Badge>Health research</Badge>
            <Badge>Not a medical device</Badge>
            <Badge>Advisory only</Badge>
          </div>
        </CardHeader>
        <CardContent>
          <div className="grid gap-3 md:grid-cols-3">
            {USE_CASES.map((item) => (
              <article
                key={item.title}
                className="rounded-xl border border-white/10 bg-white/[0.03] p-4"
              >
                <div className="mb-2 flex items-center justify-between gap-2">
                  <div className="grid h-8 w-8 place-items-center rounded-lg bg-white/[0.06]">
                    {item.icon}
                  </div>
                  <Badge>{item.tag}</Badge>
                </div>
                <h3 className="text-sm font-semibold text-slate-100">{item.title}</h3>
                <p className="mt-1.5 text-xs leading-relaxed text-slate-400">{item.body}</p>
              </article>
            ))}
          </div>
        </CardContent>
      </Card>

      <div className="grid gap-5 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader className="flex items-center gap-2">
            <Wind className="h-4 w-4 text-sky-300" />
            <CardTitle>What the analyzer does</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3 text-sm leading-relaxed text-slate-300">
            <p>
              The analyzer separates heart and lung components, estimates signal quality and
              rates, then renders inspectable graphs. It is intended for research, teaching,
              and model evaluation on synthetic or properly authorised data.
            </p>
            <ul className="grid gap-2 sm:grid-cols-2">
              {[
                "Upload a WAV/FLAC/OGG recording.",
                "Separate heart and lung sound components.",
                "Inspect SNR, rate estimates, and diagnostic graphs.",
                "Ask the grounded agent to explain a finding.",
              ].map((step) => (
                <li
                  key={step}
                  className="flex gap-2 rounded-lg border border-white/5 bg-white/[0.02] p-2.5 text-xs text-slate-300"
                >
                  <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-brand-400" />
                  {step}
                </li>
              ))}
            </ul>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-amber-300" />
            <CardTitle>Safety boundary</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3 text-xs leading-relaxed text-slate-300">
            <p className="rounded-lg border border-amber-500/20 bg-amber-500/10 p-3 text-amber-200">
              Research-grade screening support only. Not a medical device, not a diagnosis,
              and not a substitute for a clinician.
            </p>
            <p>
              Do not upload identifiable patient data to a hosted model. Use synthetic or
              de-identified recordings, and keep all provider keys out of the repository.
            </p>
            <p className="text-slate-400">
              Model weights keep their upstream licence terms. The catalog marks
              commercial-use status but does not replace licence review.
            </p>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
