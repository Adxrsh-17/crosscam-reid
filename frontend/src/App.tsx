import { useCallback, useEffect, useState } from "react";
import type { ChangeEvent, FormEvent } from "react";
import { ApiError, enrolTarget, fetchHealth, identifyImage } from "./api";
import { MatchCard } from "./components/MatchCard";
import type { HealthResponse, IdentifyResponse } from "./types";

interface StatusMessage {
  kind: "ok" | "error";
  text: string;
}

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  // Enrol state
  const [targetName, setTargetName] = useState("");
  const [enrolFiles, setEnrolFiles] = useState<File[]>([]);
  const [enrolInputKey, setEnrolInputKey] = useState(0);
  const [enrolPreviews, setEnrolPreviews] = useState<string[]>([]);
  const [enrolling, setEnrolling] = useState(false);
  const [enrolMsg, setEnrolMsg] = useState<StatusMessage | null>(null);

  // Identify state
  const [queryFile, setQueryFile] = useState<File | null>(null);
  const [queryPreview, setQueryPreview] = useState<string | null>(null);
  const [identifying, setIdentifying] = useState(false);
  const [identifyErr, setIdentifyErr] = useState<string | null>(null);
  const [result, setResult] = useState<IdentifyResponse | null>(null);
  const [submittedQueryPreview, setSubmittedQueryPreview] = useState<string | null>(null);

  const loadHealth = useCallback(async () => {
    try {
      const data = await fetchHealth();
      setHealth(data);
      setHealthError(null);
    } catch (err) {
      setHealth(null);
      setHealthError(err instanceof Error ? err.message : "Service unavailable.");
    }
  }, []);

  useEffect(() => {
    void loadHealth();
  }, [loadHealth]);

  useEffect(() => {
    const urls = enrolFiles.map((f) => URL.createObjectURL(f));
    setEnrolPreviews(urls);
    return () => {
      urls.forEach((u) => URL.revokeObjectURL(u));
    };
  }, [enrolFiles]);

  useEffect(() => {
    if (!queryFile) {
      setQueryPreview(null);
      return;
    }
    const url = URL.createObjectURL(queryFile);
    setQueryPreview(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [queryFile]);

  function onEnrolFilesChange(e: ChangeEvent<HTMLInputElement>) {
    const picked = e.target.files ? Array.from(e.target.files) : [];
    setEnrolFiles(picked);
  }

  function removeEnrolFile(idx: number) {
    setEnrolFiles((prev) => prev.filter((_, i) => i !== idx));
  }

  async function handleEnrol(e: FormEvent) {
    e.preventDefault();
    setEnrolMsg(null);
    setEnrolling(true);
    try {
      const res = await enrolTarget(targetName, enrolFiles);
      setEnrolMsg({
        kind: "ok",
        text: `Enrolled "${res.name}" (ID ${res.id}) with ${res.count} image(s).`,
      });
      setTargetName("");
      setEnrolFiles([]);
      setEnrolInputKey((k) => k + 1);
      await loadHealth();
    } catch (err) {
      const message =
        err instanceof ApiError || err instanceof Error
          ? err.message
          : "Network error while enrolling.";
      setEnrolMsg({ kind: "error", text: message });
    } finally {
      setEnrolling(false);
    }
  }

  async function handleIdentify(e: FormEvent) {
    e.preventDefault();
    setIdentifyErr(null);
    if (!queryFile) {
      setIdentifyErr("Please choose a query image before clicking Identify.");
      return;
    }

    setIdentifying(true);
    try {
      const res = await identifyImage(queryFile);
      setResult(res);
      setSubmittedQueryPreview(queryPreview);
    } catch (err) {
      setResult(null);
      setSubmittedQueryPreview(null);
      const message =
        err instanceof ApiError || err instanceof Error
          ? err.message
          : "Network error while identifying.";
      setIdentifyErr(message);
    } finally {
      setIdentifying(false);
    }
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <div className="mx-auto max-w-6xl px-4 py-6 sm:px-6">
        {/* Header / Health Bar */}
        <header className="flex flex-col gap-3 border-b border-slate-800 pb-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h1 className="text-xl font-bold tracking-tight text-slate-50 sm:text-2xl">
              CrossCam Re-ID Console
            </h1>
            <p className="text-xs text-slate-400">
              Open-set person re-identification with CPU ONNX inference
            </p>
          </div>

          <div
            data-testid="health-badge"
            className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-700/80 bg-slate-900 px-3 py-2 text-xs"
          >
            {health ? (
              <>
                <span className="inline-flex items-center gap-1.5 font-medium text-emerald-400">
                  <span className="h-2 w-2 rounded-full bg-emerald-400" />
                  ONLINE
                </span>
                <span className="text-slate-600">|</span>
                <span className="font-mono text-slate-300">{health.model_version}</span>
                <span className="text-slate-600">|</span>
                <span className="font-mono text-sky-300">
                  limit: {health.distance_limit.toFixed(4)}
                </span>
                <span className="text-slate-600">|</span>
                <span className="font-mono text-slate-200">
                  targets: {health.number_of_targets}
                </span>
              </>
            ) : (
              <span className="text-rose-400">
                {healthError ?? "Connecting to model service..."}
              </span>
            )}
          </div>
        </header>

        {/* Crop guidance */}
        <div className="mt-4 rounded-xl border border-sky-800/70 bg-sky-950/40 px-4 py-2.5 text-sm text-sky-100">
          <strong className="font-semibold text-sky-300">Input tip:</strong> Crop each
          image tightly around <strong>one full body</strong> (person). This model was
          trained on pedestrian crops (256&times;128); cluttered scenes or non-person
          objects may produce unreliable distances.
        </div>

        {/* Forms Grid */}
        <main className="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-2">
          {/* Enrol Card */}
          <section className="rounded-2xl border border-slate-800 bg-slate-900/80 p-5 shadow-lg">
            <h2 className="text-base font-semibold text-slate-50">1. Enrol Target</h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Give a unique name and upload 1 to 5 images (max 8 MB each).
            </p>

            <form onSubmit={handleEnrol} className="mt-4 space-y-4">
              <div>
                <label
                  htmlFor="target-name"
                  className="mb-1 block text-xs font-medium text-slate-300"
                >
                  Target name
                </label>
                <input
                  id="target-name"
                  type="text"
                  value={targetName}
                  onChange={(e) => setTargetName(e.target.value)}
                  placeholder="e.g. Person A"
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder-slate-500 focus:border-sky-400 focus:outline-none"
                />
              </div>

              <div>
                <label
                  htmlFor="enrol-images"
                  className="mb-1 block text-xs font-medium text-slate-300"
                >
                  Images (1 to 5)
                </label>
                <input
                  key={enrolInputKey}
                  id="enrol-images"
                  type="file"
                  accept="image/*"
                  multiple
                  onChange={onEnrolFilesChange}
                  className="w-full cursor-pointer rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-300 file:mr-3 file:rounded-md file:border-0 file:bg-slate-800 file:px-3 file:py-1 file:text-xs file:font-medium file:text-slate-100 hover:file:bg-slate-700"
                />
              </div>

              {enrolPreviews.length > 0 && (
                <div className="flex flex-wrap gap-2">
                  {enrolPreviews.map((url, idx) => (
                    <div
                      key={url}
                      className="relative overflow-hidden rounded-lg border border-slate-700 bg-slate-950"
                    >
                      <img src={url} alt={`Preview ${idx + 1}`} className="h-16 w-12 object-cover" />
                      <button
                        type="button"
                        onClick={() => removeEnrolFile(idx)}
                        aria-label={`Remove image ${idx + 1}`}
                        className="absolute right-0.5 top-0.5 rounded bg-slate-950/80 px-1 text-[10px] text-slate-200 hover:bg-rose-600"
                      >
                        &times;
                      </button>
                    </div>
                  ))}
                </div>
              )}

              <button
                type="submit"
                disabled={enrolling}
                className="w-full rounded-lg bg-sky-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-wait disabled:opacity-60"
              >
                {enrolling ? "Enrolling..." : "Enrol Target"}
              </button>
            </form>

            {enrolMsg && (
              <div
                role="status"
                data-testid="enrol-message"
                className={`mt-4 rounded-lg border px-3 py-2.5 text-sm ${
                  enrolMsg.kind === "ok"
                    ? "border-emerald-600/70 bg-emerald-950/60 text-emerald-200"
                    : "border-rose-600/70 bg-rose-950/60 text-rose-200"
                }`}
              >
                {enrolMsg.text}
              </div>
            )}
          </section>

          {/* Identify Card */}
          <section className="rounded-2xl border border-slate-800 bg-slate-900/80 p-5 shadow-lg">
            <h2 className="text-base font-semibold text-slate-50">2. Identify Image</h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Submit a query crop to compare against all enrolled targets.
            </p>

            <form onSubmit={handleIdentify} className="mt-4 space-y-4">
              <div>
                <label
                  htmlFor="query-image"
                  className="mb-1 block text-xs font-medium text-slate-300"
                >
                  Query image (max 8 MB)
                </label>
                <input
                  id="query-image"
                  type="file"
                  accept="image/*"
                  onChange={(e) => setQueryFile(e.target.files?.[0] ?? null)}
                  className="w-full cursor-pointer rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-300 file:mr-3 file:rounded-md file:border-0 file:bg-slate-800 file:px-3 file:py-1 file:text-xs file:font-medium file:text-slate-100 hover:file:bg-slate-700"
                />
              </div>

              {queryPreview && (
                <div className="flex items-center gap-3 rounded-lg border border-slate-800 bg-slate-950/70 p-2">
                  <img
                    src={queryPreview}
                    alt="Selected query"
                    onError={() => setQueryPreview(null)}
                    className="h-20 w-16 rounded object-contain"
                  />
                  <div className="min-w-0 text-xs text-slate-400">
                    <p className="truncate font-medium text-slate-200">{queryFile?.name}</p>
                    <p>{queryFile ? `${(queryFile.size / 1024).toFixed(1)} KB` : ""}</p>
                  </div>
                </div>
              )}

              <button
                type="submit"
                disabled={identifying}
                className="w-full rounded-lg bg-sky-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-wait disabled:opacity-60"
              >
                {identifying ? "Identifying..." : "Identify"}
              </button>
            </form>

            {identifyErr && (
              <div
                role="alert"
                data-testid="identify-error"
                className="mt-4 rounded-lg border border-rose-600/70 bg-rose-950/60 px-3 py-2.5 text-sm text-rose-200"
              >
                {identifyErr}
              </div>
            )}
          </section>
        </main>

        {/* Results Panel */}
        {result && (
          <section
            data-testid="results-panel"
            className="mt-6 rounded-2xl border border-slate-800 bg-slate-900/90 p-5 shadow-lg"
          >
            <div className="flex flex-wrap items-center gap-3 border-b border-slate-800 pb-3">
              <span
                data-testid="decision-badge"
                className={`rounded-full px-3.5 py-1 text-xs font-bold uppercase tracking-wider ${
                  result.decision === "known"
                    ? "border border-emerald-500 bg-emerald-950 text-emerald-300"
                    : "border border-amber-500 bg-amber-950 text-amber-300"
                }`}
              >
                {result.decision}
              </span>

              <p className="text-sm text-slate-200">
                {result.decision === "known" && result.match ? (
                  <>
                    Match: <strong className="text-emerald-300">{result.match.name}</strong>{" "}
                    <span className="font-mono text-xs text-slate-400">
                      (distance {result.distance?.toFixed(4)} &lt;= threshold{" "}
                      {result.threshold.toFixed(4)})
                    </span>
                  </>
                ) : result.distance === null ? (
                  <>
                    Gallery is empty{" "}
                    <span className="font-mono text-xs text-slate-400">
                      (threshold {result.threshold.toFixed(4)})
                    </span>
                    . Enrol a target first.
                  </>
                ) : (
                  <>
                    No match within threshold{" "}
                    <span className="font-mono text-xs text-slate-400">
                      (closest {result.distance.toFixed(4)} &gt; {result.threshold.toFixed(4)})
                    </span>
                  </>
                )}
              </p>
            </div>

            <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-[190px_1fr]">
              {/* Query image tile */}
              <article className="flex flex-col rounded-xl border border-sky-500/70 bg-slate-950/90 p-2.5">
                <div className="overflow-hidden rounded-lg bg-slate-950">
                  {submittedQueryPreview ? (
                    <img
                      src={submittedQueryPreview}
                      alt="Submitted query"
                      className="h-44 w-full object-contain"
                    />
                  ) : (
                    <div className="flex h-44 items-center justify-center text-xs text-slate-500">
                      Query preview
                    </div>
                  )}
                </div>
                <h3 className="mt-2 text-sm font-semibold text-sky-300">Query Image</h3>
                <p className="mt-0.5 font-mono text-xs text-slate-400">submitted</p>
              </article>

              {/* Top 5 closest matches */}
              {result.top_matches.length === 0 ? (
                <div className="flex items-center justify-center rounded-xl border border-dashed border-slate-700 bg-slate-950/50 p-8 text-sm text-slate-400">
                  No enrolled targets to compare against.
                </div>
              ) : (
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-5">
                  {result.top_matches.map((match, idx) => (
                    <MatchCard
                      key={`${match.id}-${match.image_url}`}
                      rank={idx + 1}
                      match={match}
                      threshold={result.threshold}
                      isAcceptedTop={idx === 0 && result.decision === "known"}
                    />
                  ))}
                </div>
              )}
            </div>
          </section>
        )}
      </div>
    </div>
  );
}

export default App;
