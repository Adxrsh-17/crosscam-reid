import { useState } from "react";
import { Play } from "lucide-react";
import { Badge, Button, Card } from "../../components/common/ui";
import { ImageDropzone } from "../../components/image-upload/ImageDropzone";
import { SCENARIOS, type ScenarioDef } from "../../config/scenarios";
import { identifyImage, type IdentifyResponse } from "../../services/api/client";

type ReviewStatus = "needs-review" | "pass" | "fail";

interface ScenarioRun {
  response: IdentifyResponse;
  latencyMs: number;
  status: ReviewStatus;
}

export function ScenarioTestingPage() {
  const [selected, setSelected] = useState<ScenarioDef>(SCENARIOS[0]);
  const [files, setFiles] = useState<File[]>([]);
  const [running, setRunning] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [runs, setRuns] = useState<Record<string, ScenarioRun>>({});

  async function executeScenario() {
    setErr(null);
    if (!files[0]) {
      setErr("Upload a test image to run this scenario against the live backend.");
      return;
    }
    setRunning(true);
    try {
      const { data, latencyMs } = await identifyImage(files[0]);
      setRuns((prev) => ({
        ...prev,
        [selected.id]: { response: data, latencyMs, status: "needs-review" },
      }));
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Failed to run scenario.");
    } finally {
      setRunning(false);
    }
  }

  function setStatus(status: ReviewStatus) {
    setRuns((prev) => {
      const cur = prev[selected.id];
      if (!cur) return prev;
      return { ...prev, [selected.id]: { ...cur, status } };
    });
  }

  const currentRun = runs[selected.id];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold tracking-tight text-zinc-50">Scenario Testing (A–J)</h1>
        <p className="mt-0.5 text-xs text-zinc-400">
          Execute real images against edge-case scenarios. Results always start as <strong>Needs Review</strong> until an evaluator confirms ground truth.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[310px_1fr]">
        <div className="space-y-1.5">
          {SCENARIOS.map((s) => {
            const r = runs[s.id];
            const active = s.id === selected.id;
            return (
              <button
                key={s.id}
                onClick={() => {
                  setSelected(s);
                  setErr(null);
                }}
                className={`flex w-full items-center justify-between rounded-xl border px-3 py-2.5 text-left text-xs transition ${
                  active
                    ? "border-amber-500/50 bg-amber-950/25 text-zinc-50"
                    : "border-zinc-800 bg-zinc-900/60 text-zinc-300 hover:border-zinc-700"
                }`}
              >
                <span className="truncate">
                  <strong className="mr-1.5 font-mono text-amber-400">{s.code}.</strong>
                  {s.title}
                </span>
                {r && (
                  <Badge
                    variant={r.status === "pass" ? "success" : r.status === "fail" ? "danger" : "warning"}
                    className="ml-2 shrink-0 text-[10px]"
                  >
                    {r.status}
                  </Badge>
                )}
              </button>
            );
          })}
        </div>

        <Card className="space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-2 border-b border-zinc-800 pb-3">
            <div>
              <h2 className="text-base font-semibold text-zinc-50">
                Scenario {selected.code}: {selected.title}
              </h2>
              <p className="mt-1 text-xs text-zinc-400">{selected.description}</p>
            </div>
            <Badge variant="neutral" className="uppercase">{selected.category}</Badge>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-3 text-xs">
              <p className="font-semibold text-zinc-200">Expected Behaviour</p>
              <p className="mt-1 text-zinc-400">{selected.expectedBehaviour}</p>
            </div>
            <div className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-3 text-xs">
              <p className="font-semibold text-zinc-200">How to Test</p>
              <p className="mt-1 text-zinc-400">{selected.manualHint}</p>
            </div>
          </div>

          <ImageDropzone files={files} onChange={setFiles} label={`Drop test image for Scenario ${selected.code}`} />

          <div className="flex items-center gap-3">
            <Button onClick={executeScenario} disabled={running}>
              <Play className="h-3.5 w-3.5" />
              {running ? "Executing..." : "Run Scenario"}
            </Button>
            {err && <span className="text-xs text-rose-300">{err}</span>}
          </div>

          {currentRun && (
            <div className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-950/80 p-4 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Badge variant={currentRun.response.decision === "known" ? "success" : "warning"}>
                    {currentRun.response.decision.toUpperCase()}
                  </Badge>
                  <span className="font-mono text-zinc-300">
                    {currentRun.response.match
                      ? `${currentRun.response.match.name} (d=${currentRun.response.distance?.toFixed(4)})`
                      : currentRun.response.distance === null
                        ? "empty gallery"
                        : `closest d=${currentRun.response.distance.toFixed(4)}`}
                  </span>
                </div>
                <span className="font-mono text-zinc-400">{currentRun.latencyMs.toFixed(0)} ms RTT</span>
              </div>

              <div className="flex flex-wrap items-center gap-2 border-t border-zinc-800 pt-3">
                <span className="text-zinc-400">Manual ground-truth verdict:</span>
                {(["needs-review", "pass", "fail"] as const).map((st) => (
                  <Button
                    key={st}
                    variant={currentRun.status === st ? "primary" : "secondary"}
                    onClick={() => setStatus(st)}
                    className="px-2.5 py-1 text-[11px] capitalize"
                  >
                    {st}
                  </Button>
                ))}
              </div>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
