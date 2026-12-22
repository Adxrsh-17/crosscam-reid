import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { AlertCircle, CheckCircle2, Loader2, UserPlus } from "lucide-react";
import { Badge, Button, Card, UnavailableBanner } from "../../components/common/ui";
import { ImageDropzone } from "../../components/image-upload/ImageDropzone";
import { ApiError, enrolTarget } from "../../services/api/client";
import { MULTISHOT_VALIDATION } from "../../services/evaluation/evalData";
import type { SessionTargetRecord } from "../../hooks/useSessionGallery";

export function GalleryPage({
  sessionRecords,
  onEnrolled,
}: {
  sessionRecords: SessionTargetRecord[];
  onEnrolled: (item: { id: number; name: string; count: number }) => void;
}) {
  const [name, setName] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [loading, setLoading] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);

  async function handleEnrol() {
    setMsg(null);
    setLoading(true);
    try {
      const res = await enrolTarget(name, files);
      setMsg({ ok: true, text: `Enrolled "${res.name}" (ID ${res.id}) with ${res.count} image(s).` });
      onEnrolled(res);
      setName("");
      setFiles([]);
    } catch (err) {
      setMsg({
        ok: false,
        text: err instanceof ApiError || err instanceof Error ? err.message : "Enrolment failed.",
      });
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold tracking-tight text-zinc-50">Gallery Management</h1>
        <p className="mt-0.5 text-xs text-zinc-400">
          Enrol new identities via <code className="font-mono text-zinc-300">POST /targets</code> and inspect multi-shot enrolment impact.
        </p>
      </div>

      <UnavailableBanner
        title="Backend Endpoints Not Yet Implemented"
        detail="GET /targets (list all persisted targets), DELETE /targets/{id}, and multi-gallery switching are not part of the frozen backend API. Below shows targets enrolled during this browser session."
      />

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card className="space-y-4">
          <h2 className="text-sm font-semibold text-zinc-100">Enrol New Target</h2>
          <div>
            <label htmlFor="gal-name" className="mb-1 block text-xs text-zinc-400">Target name</label>
            <input
              id="gal-name"
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="e.g. Person A"
              className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 placeholder-zinc-500 focus:border-sky-400 focus:outline-none"
            />
          </div>
          <ImageDropzone
            files={files}
            onChange={setFiles}
            multiple
            maxFiles={5}
            label="Drop 1 to 5 images of the same person"
          />
          <Button onClick={handleEnrol} disabled={loading} className="w-full">
            {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <UserPlus className="h-3.5 w-3.5" />}
            {loading ? "Enrolling..." : "Enrol Target"}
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
        </Card>

        <Card className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-zinc-100">Enrolled This Session</h2>
            <Badge variant="neutral">{sessionRecords.length} logged</Badge>
          </div>
          {sessionRecords.length === 0 ? (
            <div className="rounded-lg border border-dashed border-zinc-800 p-8 text-center text-xs text-zinc-500">
              No targets enrolled in this browser session yet.
            </div>
          ) : (
            <div className="divide-y divide-zinc-800 rounded-lg border border-zinc-800 bg-zinc-950/60">
              {sessionRecords.map((r) => (
                <div key={r.id} className="flex items-center justify-between px-3 py-2.5 text-xs">
                  <div>
                    <p className="font-medium text-zinc-100">{r.name}</p>
                    <p className="font-mono text-[10px] text-zinc-500">ID {r.id} · {r.enrolledAt}</p>
                  </div>
                  <Badge variant="info">{r.count} img(s)</Badge>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>

      {/* Multi-shot Experiment */}
      <Card>
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-zinc-100">Multi-Shot Enrolment Experiment (Gallery Config — No Retraining)</h2>
            <p className="text-[11px] text-zinc-400">
              Measured on validation (20 partitions, 100 enrolled, 50 strangers, 5% FAR). Enrolling 5 views vs 1 cuts known rejections by 9.66 pp.
            </p>
          </div>
          <Badge variant="info">VAL · Stage 1 E3</Badge>
        </div>
        <div className="h-64">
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
