import { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, HelpCircle, Loader2, ScanSearch } from "lucide-react";
import { Badge, Button, Card } from "../../components/common/ui";
import { ImageDropzone } from "../../components/image-upload/ImageDropzone";
import { ApiError, identifyImage, type IdentifyResponse } from "../../services/api/client";

export function IdentificationPage({ resetKey = 0 }: { resetKey?: number }) {
  const [files, setFiles] = useState<File[]>([]);
  const [cameraCtx, setCameraCtx] = useState("unspecified");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<IdentifyResponse | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [queryPreview, setQueryPreview] = useState<string | null>(null);

  useEffect(() => {
    if (resetKey === 0) return;
    setFiles([]);
    setCameraCtx("unspecified");
    setError(null);
    setResult(null);
    setLatencyMs(null);
    setQueryPreview((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return null;
    });
  }, [resetKey]);

  async function runIdentify() {
    setError(null);
    if (!files[0]) {
      setError("Drop or browse a query image first.");
      return;
    }
    setLoading(true);
    try {
      const previewUrl = URL.createObjectURL(files[0]);
      const { data, latencyMs: ms } = await identifyImage(files[0]);
      setResult(data);
      setLatencyMs(ms);
      setQueryPreview((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return previewUrl;
      });
    } catch (err) {
      setResult(null);
      setLatencyMs(null);
      setError(err instanceof ApiError || err instanceof Error ? err.message : "Request failed.");
    } finally {
      setLoading(false);
    }
  }

  const top1 = result?.top_matches[0]?.distance ?? null;
  const top2 = result?.top_matches[1]?.distance ?? null;
  const margin = top1 !== null && top2 !== null ? top2 - top1 : null;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold tracking-tight text-zinc-50">Live Identification</h1>
        <p className="mt-0.5 text-xs text-zinc-400">
          Calls live <code className="font-mono text-zinc-300">POST /identify</code>. Cosine distance is NOT a calibrated probability — lower means closer.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[1fr_300px]">
        <Card className="space-y-4">
          <ImageDropzone
            files={files}
            onChange={(next) => {
              setFiles(next);
              setError(null);
            }}
            label="Drag & drop a query crop here, or click to select"
          />
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 text-xs">
              <label htmlFor="cam-ctx" className="text-zinc-400">Capture context (note only):</label>
              <select
                id="cam-ctx"
                value={cameraCtx}
                onChange={(e) => setCameraCtx(e.target.value)}
                className="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-200"
              >
                <option value="unspecified">Unspecified</option>
                <option value="cam-front">Front view</option>
                <option value="cam-rear">Rear / side view</option>
                <option value="low-light">Dim / low light</option>
              </select>
            </div>
            <Button onClick={runIdentify} disabled={loading}>
              {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <ScanSearch className="h-3.5 w-3.5" />}
              {loading ? "Running Inference..." : "Run Identification"}
            </Button>
          </div>
          {error && (
            <div className="flex items-center gap-2 rounded-lg border border-rose-700/70 bg-rose-950/50 px-3 py-2.5 text-xs text-rose-200">
              <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
              {error}
            </div>
          )}
        </Card>

        <Card className="space-y-2.5 text-xs">
          <h2 className="font-semibold text-zinc-100">Decision Rule</h2>
          <p className="text-zinc-400">
            Distance metric: <strong className="text-zinc-200">cosine (1 - dot)</strong>. Target score is the <strong className="text-zinc-200">minimum</strong> across that target&apos;s enrolled images.
          </p>
          <div className="space-y-1.5 rounded-lg border border-zinc-800 bg-zinc-950 p-3 font-mono text-[11px]">
            <p className="text-emerald-300">if d_best &lt;= limit → KNOWN</p>
            <p className="text-amber-300">if d_best &gt;  limit → NEW</p>
          </div>
          <p className="text-[11px] text-zinc-500">
            Gallery selection is unavailable because the backend currently exposes a single default SQLite gallery.
          </p>
        </Card>
      </div>

      {result && (
        <Card className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 pb-3">
            <div className="flex items-center gap-3">
              {result.decision === "known" ? (
                <Badge variant="success" className="px-3 py-1 text-xs font-bold uppercase">
                  <CheckCircle2 className="h-3.5 w-3.5" /> KNOWN
                </Badge>
              ) : (
                <Badge variant="danger" className="px-3 py-1 text-xs font-bold uppercase">
                  <HelpCircle className="h-3.5 w-3.5" /> NEW
                </Badge>
              )}
              <span className="text-sm font-medium text-zinc-100">
                {result.decision === "known" && result.match
                  ? `Accepted as "${result.match.name}"`
                  : result.distance === null
                    ? "Gallery is empty — no enrolled targets to compare"
                    : "Rejected as unknown identity"}
              </span>
            </div>
            <div className="flex flex-wrap gap-2 font-mono text-[11px]">
              <Badge variant="neutral">thr {result.threshold.toFixed(4)}</Badge>
              {margin !== null && (
                <Badge variant={margin < 0.05 ? "warning" : "neutral"}>
                  margin (d2-d1): {margin.toFixed(4)}
                </Badge>
              )}
              {latencyMs !== null && <Badge variant="info">{latencyMs.toFixed(0)} ms RTT</Badge>}
            </div>
          </div>

          <p className="rounded-lg border border-zinc-800 bg-zinc-950/70 px-3 py-2 text-xs text-zinc-300">
            <strong>Why: </strong>
            {result.distance === null
              ? "No targets are currently enrolled in the backend gallery."
              : result.decision === "known"
                ? `Closest enrolled target distance (${result.distance.toFixed(4)}) is at or below the calibrated acceptance threshold (${result.threshold.toFixed(4)}).${margin !== null && margin < 0.05 ? " Caution: top-1 and top-2 are close (<0.05 margin)." : ""}`
                : `Closest enrolled target distance (${result.distance.toFixed(4)}) exceeds the acceptance threshold (${result.threshold.toFixed(4)}), so the query is rejected to limit false accepts.`}
          </p>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-[190px_1fr]">
            <div className="rounded-xl border border-amber-500/50 bg-zinc-950 p-2.5 text-center">
              {queryPreview ? (
                <img src={queryPreview} alt="Query" className="h-44 w-full rounded object-contain" />
              ) : (
                <div className="flex h-44 items-center justify-center text-xs text-zinc-500">Query</div>
              )}
              <p className="mt-2 text-xs font-semibold text-amber-300">Query Image</p>
              <p className="font-mono text-[10px] text-zinc-500">{cameraCtx}</p>
            </div>

            {result.top_matches.length === 0 ? (
              <div className="flex items-center justify-center rounded-xl border border-dashed border-zinc-700 p-8 text-xs text-zinc-500">
                No enrolled targets returned.
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-5">
                {result.top_matches.map((m, idx) => {
                  const accepted = idx === 0 && result.decision === "known";
                  const ratio = Math.min(100, Math.max(0, (m.distance / (result.threshold * 2)) * 100));
                  return (
                    <div
                      key={`${m.id}-${m.image_url}`}
                      className={`rounded-xl border p-2.5 ${
                        accepted ? "border-emerald-500/80 bg-emerald-950/25" : "border-zinc-800 bg-zinc-950"
                      }`}
                    >
                      <div className="relative rounded bg-zinc-900">
                        <img src={m.image_url} alt={m.name} className="h-40 w-full object-contain" />
                        <span className="absolute left-1.5 top-1.5 rounded bg-zinc-950/90 px-1.5 py-0.5 font-mono text-[10px] text-zinc-200">
                          #{idx + 1}
                        </span>
                      </div>
                      <p className="mt-2 truncate text-xs font-semibold text-zinc-100" title={m.name}>
                        {m.name}
                      </p>
                      <p className="font-mono text-[11px] text-zinc-400">dist: {m.distance.toFixed(4)}</p>
                      <div className="relative mt-1.5 h-1.5 rounded-full bg-zinc-800">
                        <div
                          className={`h-full rounded-full ${m.distance <= result.threshold ? "bg-emerald-400" : "bg-amber-400"}`}
                          style={{ width: `${ratio}%` }}
                        />
                        <div className="absolute left-1/2 top-0 h-full w-0.5 bg-amber-300" />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </Card>
      )}
    </div>
  );
}
