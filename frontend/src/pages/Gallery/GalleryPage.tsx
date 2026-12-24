import { useCallback, useEffect, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { AlertCircle, CheckCircle2, Edit3, Loader2, RefreshCw, Search, Trash2, UserPlus, X } from "lucide-react";
import { Badge, Button, Card } from "../../components/common/ui";
import { ImageDropzone } from "../../components/image-upload/ImageDropzone";
import {
  addTargetImages,
  ApiError,
  deleteTarget,
  deleteTargetImage,
  enrolTarget,
  listTargets,
  renameTarget,
  replaceTargetImages,
  type ImageUploadStatus,
  type TargetRecord,
} from "../../services/api/client";
import { MULTISHOT_VALIDATION } from "../../services/evaluation/evalData";

export function GalleryPage({
  onEnrolled,
}: {
  sessionRecords?: unknown;
  onEnrolled: (item: { id: number; name: string; count: number }) => void;
}) {
  const [targets, setTargets] = useState<TargetRecord[]>([]);
  const [search, setSearch] = useState("");
  const [loadingList, setLoadingList] = useState(true);
  const [selectedId, setSelectedId] = useState<number | null>(null);

  // Registration form state
  const [name, setName] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [submitting, setSubmitting] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [statuses, setStatuses] = useState<ImageUploadStatus[]>([]);

  // Existing-identity conflict dialog state
  const [conflictTarget, setConflictTarget] = useState<TargetRecord | null>(null);
  const [conflictPreviews, setConflictPreviews] = useState<string[]>([]);
  const [renameDraft, setRenameDraft] = useState("");

  const loadTargets = useCallback(async () => {
    setLoadingList(true);
    try {
      const res = await listTargets();
      setTargets(res.targets);
    } catch {
      // keep existing state
    } finally {
      setLoadingList(false);
    }
  }, []);

  useEffect(() => {
    void loadTargets();
  }, [loadTargets]);

  useEffect(() => {
    if (!conflictTarget) {
      setConflictPreviews([]);
      return;
    }
    const urls = files.map((f) => URL.createObjectURL(f));
    setConflictPreviews(urls);
    return () => {
      urls.forEach((u) => URL.revokeObjectURL(u));
    };
  }, [conflictTarget, files]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return targets;
    return targets.filter((t) => t.name.toLowerCase().includes(q) || String(t.id).includes(q));
  }, [targets, search]);

  const selected = targets.find((t) => t.id === selectedId) ?? null;

  async function handleEnrol() {
    setMsg(null);
    setStatuses([]);
    setSubmitting(true);
    try {
      const res = await enrolTarget(name, files);
      setMsg({ ok: true, text: `Registered "${res.name}" (ID ${res.id}) with ${res.count} image(s).` });
      onEnrolled(res);
      setName("");
      setFiles([]);
      await loadTargets();
    } catch (err) {
      if (err instanceof ApiError && err.status === 409 && err.existingTargets?.[0]) {
        setConflictTarget(err.existingTargets[0]);
      } else {
        setMsg({ ok: false, text: err instanceof Error ? err.message : "Enrolment failed." });
      }
    } finally {
      setSubmitting(false);
    }
  }

  async function handleAddToExisting() {
    if (!conflictTarget) return;
    setSubmitting(true);
    setMsg(null);
    try {
      const res = await addTargetImages(conflictTarget.id, files);
      setStatuses(res.statuses);
      setMsg({
        ok: true,
        text: `Added ${res.added} image(s) to "${res.target.name}" (now ${res.target.count} total).`,
      });
      onEnrolled({ id: res.target.id, name: res.target.name, count: res.target.count });
      setConflictTarget(null);
      setName("");
      setFiles([]);
      await loadTargets();
    } catch (err) {
      setMsg({ ok: false, text: err instanceof Error ? err.message : "Failed to add images." });
    } finally {
      setSubmitting(false);
    }
  }

  async function handleReplaceExisting() {
    if (!conflictTarget) return;
    setSubmitting(true);
    setMsg(null);
    try {
      const res = await replaceTargetImages(conflictTarget.id, files);
      setStatuses(res.statuses);
      setMsg({
        ok: true,
        text: `Replaced "${res.target.name}" (ID ${res.target.id}) with ${res.replaced_with} new image(s); removed ${res.removed_old} old.`,
      });
      onEnrolled({ id: res.target.id, name: res.target.name, count: res.target.count });
      setConflictTarget(null);
      setName("");
      setFiles([]);
      await loadTargets();
    } catch (err) {
      setMsg({ ok: false, text: err instanceof Error ? err.message : "Failed to replace images." });
    } finally {
      setSubmitting(false);
    }
  }

  async function handleRename(t: TargetRecord) {
    const clean = renameDraft.trim();
    if (!clean) return;
    try {
      const updated = await renameTarget(t.id, clean);
      setMsg({ ok: true, text: `Renamed ID ${t.id} to "${updated.name}".` });
      setRenameDraft("");
      await loadTargets();
    } catch (err) {
      setMsg({ ok: false, text: err instanceof Error ? err.message : "Rename failed." });
    }
  }

  async function handleDeleteImage(targetId: number, imageId: number) {
    try {
      await deleteTargetImage(targetId, imageId);
      setMsg({ ok: true, text: `Deleted image #${imageId} and removed its embedding.` });
      await loadTargets();
    } catch (err) {
      setMsg({ ok: false, text: err instanceof Error ? err.message : "Delete image failed." });
    }
  }

  async function handleDeleteTarget(t: TargetRecord) {
    try {
      await deleteTarget(t.id);
      if (selectedId === t.id) setSelectedId(null);
      setMsg({ ok: true, text: `Deleted identity "${t.name}" (ID ${t.id}).` });
      onEnrolled({ id: t.id, name: t.name, count: 0 });
      await loadTargets();
    } catch (err) {
      setMsg({ ok: false, text: err instanceof Error ? err.message : "Delete identity failed." });
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-2">
        <div>
          <h1 className="text-xl font-bold tracking-tight text-zinc-50">Identity & Gallery Management</h1>
          <p className="mt-0.5 text-xs text-zinc-400">
            Stable internal IDs, transactional Add/Replace/Cancel on existing names, exact SHA-256 & near-duplicate detection, and audit history.
          </p>
        </div>
        <Button variant="secondary" onClick={() => void loadTargets()}>
          <RefreshCw className="h-3.5 w-3.5" /> Refresh
        </Button>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card className="space-y-4">
          <h2 className="text-sm font-semibold text-zinc-100">Register or Update Identity</h2>
          <div>
            <label htmlFor="gal-name" className="mb-1 block text-xs text-zinc-400">Identity name</label>
            <input
              id="gal-name"
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="e.g. Person A"
              className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 placeholder-zinc-500 focus:border-amber-400 focus:outline-none"
            />
          </div>
          <ImageDropzone
            files={files}
            onChange={setFiles}
            multiple
            maxFiles={5}
            label="Drop 1 to 5 images (re-using an existing name opens Add / Replace / Cancel)"
          />
          <Button onClick={handleEnrol} disabled={submitting} className="w-full">
            {submitting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <UserPlus className="h-3.5 w-3.5" />}
            {submitting ? "Processing..." : "Register Identity"}
          </Button>

          {msg && (
            <div
              className={`flex items-center gap-2 rounded-lg border px-3 py-2 text-xs ${
                msg.ok
                  ? "border-emerald-700/70 bg-emerald-950/50 text-emerald-200"
                  : "border-rose-700/70 bg-rose-950/50 text-rose-200"
              }`}
            >
              {msg.ok ? <CheckCircle2 className="h-4 w-4 shrink-0" /> : <AlertCircle className="h-4 w-4 shrink-0" />}
              {msg.text}
            </div>
          )}

          {statuses.length > 0 && (
            <div className="space-y-1 rounded-lg border border-zinc-800 bg-zinc-950/70 p-2.5 text-[11px]">
              <p className="font-semibold text-zinc-300">Per-Image Processing Status</p>
              {statuses.map((s, idx) => (
                <div key={`${s.filename}-${idx}`} className="flex flex-wrap items-center justify-between gap-2 py-0.5">
                  <span className="truncate font-mono text-zinc-300">{s.filename}</span>
                  <div className="flex items-center gap-1.5">
                    <Badge
                      variant={
                        s.status === "registered" ? "success" : s.status === "duplicate" ? "warning" : "danger"
                      }
                    >
                      {s.status}
                    </Badge>
                    {s.warning && <span className="text-[10px] text-amber-300">{s.warning}</span>}
                  </div>
                </div>
              ))}
            </div>
          )}
        </Card>

        <Card className="space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-zinc-100">Registered Identities</h2>
            <Badge variant="neutral">{targets.length} total</Badge>
          </div>
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-zinc-500" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search by name or ID..."
              className="w-full rounded-lg border border-zinc-800 bg-zinc-950 py-1.5 pl-8 pr-3 text-xs text-zinc-200 placeholder-zinc-500 focus:border-amber-500 focus:outline-none"
            />
          </div>
          {loadingList ? (
            <p className="py-6 text-center text-xs text-zinc-500">Loading identities...</p>
          ) : filtered.length === 0 ? (
            <div className="rounded-lg border border-dashed border-zinc-800 p-6 text-center text-xs text-zinc-500">
              No registered identities match.
            </div>
          ) : (
            <div className="max-h-72 space-y-1.5 overflow-y-auto pr-1">
              {filtered.map((t) => (
                <button
                  key={t.id}
                  onClick={() => {
                    setSelectedId(t.id);
                    setRenameDraft(t.name);
                  }}
                  className={`flex w-full items-center justify-between rounded-lg border px-3 py-2 text-left text-xs transition ${
                    selectedId === t.id
                      ? "border-amber-500/50 bg-amber-950/25 text-zinc-50"
                      : "border-zinc-800 bg-zinc-950/60 text-zinc-300 hover:border-zinc-700"
                  }`}
                >
                  <div className="min-w-0">
                    <p className="truncate font-semibold">{t.name}</p>
                    <p className="font-mono text-[10px] text-zinc-500">
                      ID {t.id} · updated {new Date(t.updated_at).toLocaleTimeString()}
                    </p>
                  </div>
                  <Badge variant="info">{t.count} emb</Badge>
                </button>
              ))}
            </div>
          )}
        </Card>
      </div>

      {/* Selected Identity Detail */}
      {selected && (
        <Card className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 pb-3">
            <div>
              <h2 className="text-base font-semibold text-zinc-50">
                {selected.name} <span className="font-mono text-xs text-zinc-500">(ID {selected.id})</span>
              </h2>
              <p className="text-[11px] text-zinc-400">
                {selected.count} stored embedding(s) · Last updated {new Date(selected.updated_at).toLocaleString()}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                value={renameDraft}
                onChange={(e) => setRenameDraft(e.target.value)}
                className="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-xs text-zinc-100"
              />
              <Button variant="secondary" onClick={() => void handleRename(selected)} className="px-2.5 py-1">
                <Edit3 className="h-3 w-3" /> Rename
              </Button>
              <Button variant="secondary" onClick={() => void handleDeleteTarget(selected)} className="px-2.5 py-1 text-rose-300 hover:bg-rose-950/60">
                <Trash2 className="h-3 w-3" /> Delete Identity
              </Button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 md:grid-cols-6">
            {selected.images.map((im) => (
              <div key={im.id} className="rounded-lg border border-zinc-800 bg-zinc-950 p-1.5 text-center">
                <img src={im.image_url} alt={im.filename} className="h-28 w-full rounded object-contain bg-zinc-900" />
                <p className="mt-1 truncate font-mono text-[10px] text-zinc-500">{im.filename}</p>
                <button
                  onClick={() => void handleDeleteImage(selected.id, im.id)}
                  className="mt-1 w-full rounded bg-zinc-900 py-0.5 text-[10px] text-rose-300 hover:bg-rose-950"
                >
                  Remove
                </button>
              </div>
            ))}
          </div>

          {selected.history.length > 0 && (
            <div className="rounded-lg border border-zinc-800 bg-zinc-950/60 p-3 text-[11px]">
              <p className="mb-1.5 font-semibold text-zinc-300">Audit History</p>
              <div className="space-y-1 text-zinc-400">
                {selected.history.slice(0, 5).map((h, i) => (
                  <p key={i}>
                    <span className="font-mono text-amber-400">{h.action}</span> · {h.detail}{" "}
                    <span className="text-zinc-600">({new Date(h.created_at).toLocaleTimeString()})</span>
                  </p>
                ))}
              </div>
            </div>
          )}
        </Card>
      )}

      {/* Existing Identity Conflict Dialog */}
      {conflictTarget && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
          <div className="w-full max-w-2xl space-y-4 rounded-2xl border border-zinc-700 bg-zinc-900 p-5 shadow-2xl">
            <div className="flex items-start justify-between">
              <div>
                <h2 className="text-lg font-bold text-zinc-50">Identity already exists!</h2>
                <p className="mt-0.5 text-xs text-zinc-300">
                  <strong>{conflictTarget.name}</strong> (ID {conflictTarget.id}) is already registered with{" "}
                  <strong>{conflictTarget.count}</strong> photograph(s). You uploaded <strong>{files.length}</strong> new photograph(s).
                </p>
              </div>
              <button onClick={() => setConflictTarget(null)} className="rounded p-1 text-zinc-400 hover:text-zinc-100">
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="rounded-lg border border-zinc-800 bg-zinc-950 p-3">
                <p className="mb-2 text-xs font-semibold text-zinc-300">Existing ({conflictTarget.count})</p>
                <div className="flex flex-wrap gap-1.5">
                  {conflictTarget.images.map((im) => (
                    <img key={im.id} src={im.image_url} alt={im.filename} className="h-16 w-12 rounded object-cover" />
                  ))}
                </div>
              </div>
              <div className="rounded-lg border border-zinc-800 bg-zinc-950 p-3">
                <p className="mb-2 text-xs font-semibold text-amber-300">New Uploads ({files.length})</p>
                <div className="flex flex-wrap gap-1.5">
                  {conflictPreviews.map((url, idx) => (
                    <img key={url} src={url} alt={`new-${idx}`} className="h-16 w-12 rounded object-cover" />
                  ))}
                </div>
              </div>
            </div>

            <div className="flex flex-wrap justify-end gap-2 border-t border-zinc-800 pt-3">
              <Button variant="ghost" onClick={() => setConflictTarget(null)}>Cancel</Button>
              <Button variant="secondary" onClick={() => void handleReplaceExisting()} disabled={submitting} className="text-amber-300">
                Replace Existing
              </Button>
              <Button onClick={() => void handleAddToExisting()} disabled={submitting}>
                Add New Photos
              </Button>
            </div>
          </div>
        </div>
      )}

      {/* Multi-shot Experiment Chart */}
      <Card>
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-zinc-100">Multi-Shot Enrolment Experiment (Gallery Config — No Retraining)</h2>
            <p className="text-[11px] text-zinc-400">
              Validation (20 partitions, 100 enrolled, 50 strangers, 5% FAR). Enrolling 5 views vs 1 cuts known rejections by 9.66 pp.
            </p>
          </div>
          <Badge variant="info">VAL · Stage 1 E3</Badge>
        </div>
        <div className="h-60">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={MULTISHOT_VALIDATION}>
              <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
              <XAxis dataKey="shots" tick={{ fill: "#a1a1aa", fontSize: 11 }} />
              <YAxis tick={{ fill: "#a1a1aa", fontSize: 11 }} unit="%" />
              <Tooltip contentStyle={{ background: "#09090b", border: "1px solid #27272a", fontSize: 12 }} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Bar dataKey="knownRejected" name="Known Rejected (%)" fill="#f59e0b" radius={[4, 4, 0, 0]} />
              <Bar dataKey="wrongName" name="Wrong Name (%)" fill="#ef4444" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>
    </div>
  );
}
