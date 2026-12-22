import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Badge, Card, MetricCard } from "../../components/common/ui";
import { METRIC_TOOLTIPS, SYSTEM_BENCHMARKS } from "../../config/metrics";
import {
  FINAL_TEST,
  GALLERY_SCALING_TEST,
  MODEL_CONFIG,
  RANK_MAP_COMPARISON,
  TPIR_FPIR_VAL,
} from "../../services/evaluation/evalData";
import type { HealthResponse } from "../../services/api/client";

export function OverviewPage({ health }: { health: HealthResponse | null }) {
  const testTrained = FINAL_TEST.models.trained_onnx;
  const n600 = testTrained.open_set_by_targets["600"].summary;
  const testR1 = (testTrained.closed_set_test.rank1 * 100).toFixed(2);
  const testMap = (testTrained.closed_set_test.mAP * 100).toFixed(2);
  const testKR = (n600.known_rejected.mean * 100).toFixed(2);
  const testSA = (n600.strangers_accepted.mean * 100).toFixed(2);
  const testTPIR = ((1 - n600.known_rejected.mean) * 100).toFixed(2);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold tracking-tight text-zinc-50">System Overview</h1>
          <p className="mt-0.5 text-xs text-zinc-400">
            Real evaluation artifacts from frozen OSNet x1.0 (`{MODEL_CONFIG.model_version}`). Zero fabricated numbers.
          </p>
        </div>
        <div className="flex gap-2">
          <Badge variant="info">Validation: 150 IDs</Badge>
          <Badge variant="warning">Official Test: 750 IDs (frozen)</Badge>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <MetricCard
          label="Rank-1 Accuracy"
          value={`${testR1}%`}
          sub="Official test (vs 14.73% baseline)"
          tooltip={METRIC_TOOLTIPS.rank1}
          badge={<Badge variant="warning">TEST</Badge>}
        />
        <MetricCard
          label="mAP"
          value={`${testMap}%`}
          sub="Official test (vs 4.46% baseline)"
          tooltip={METRIC_TOOLTIPS.map}
          badge={<Badge variant="warning">TEST</Badge>}
        />
        <MetricCard
          label="Set TPIR (N=600)"
          value={`${testTPIR}%`}
          sub="100% - known rejected"
          tooltip={METRIC_TOOLTIPS.tpir}
          badge={<Badge variant="warning">TEST</Badge>}
        />
        <MetricCard
          label="Strangers Accepted (FPIR)"
          value={`${testSA}%`}
          sub="At frozen thr 0.4340 (N=600)"
          tooltip={METRIC_TOOLTIPS.fpir}
          badge={<Badge variant="warning">TEST</Badge>}
        />
        <MetricCard
          label="Known Rejected (FRR)"
          value={`${testKR}%`}
          sub="Val: 40.57% · Test N=600: 39.15%"
          tooltip={METRIC_TOOLTIPS.knownRejected}
        />
        <MetricCard
          label="Wrong Name (N=600)"
          value={`${(n600.wrong_name.mean * 100).toFixed(2)}%`}
          sub="Accepted as wrong enrolled ID"
          tooltip={METRIC_TOOLTIPS.wrongName}
        />
        <MetricCard
          label="Avg CPU Embed Latency"
          value={`${SYSTEM_BENCHMARKS.dockerCpuEmbedMs} ms`}
          sub={`~${SYSTEM_BENCHMARKS.dockerCpuIps.toFixed(1)} img/s in Docker CPU`}
          tooltip={METRIC_TOOLTIPS.latency}
          badge={<Badge variant="success">LIVE</Badge>}
        />
        <MetricCard
          label="Live Gallery Targets"
          value={health ? String(health.number_of_targets) : "Unavailable"}
          sub={health ? `Limit: ${health.distance_limit.toFixed(4)}` : "Connect backend"}
          badge={<Badge variant={health ? "success" : "danger"}>{health ? "ONLINE" : "OFFLINE"}</Badge>}
        />
      </div>

      {/* Config Summary Strip */}
      <Card className="grid grid-cols-2 gap-4 text-xs sm:grid-cols-4">
        <div>
          <p className="text-zinc-500">Test Gallery Size</p>
          <p className="mt-0.5 font-mono text-zinc-100">{FINAL_TEST.gallery_images_incl_0000.toLocaleString()} imgs (incl. {FINAL_TEST.distractors_0000.toLocaleString()} distractors)</p>
        </div>
        <div>
          <p className="text-zinc-500">Official Test Queries</p>
          <p className="mt-0.5 font-mono text-zinc-100">{FINAL_TEST.query_images.toLocaleString()} images</p>
        </div>
        <div>
          <p className="text-zinc-500">ONNX Model / Size</p>
          <p className="mt-0.5 font-mono text-zinc-100">{SYSTEM_BENCHMARKS.onnxSizeMB} MB · cos=1.000000</p>
        </div>
        <div>
          <p className="text-zinc-500">Distance Metric</p>
          <p className="mt-0.5 font-mono text-zinc-100">Cosine (1 - dot), min over views</p>
        </div>
      </Card>

      {/* Charts Grid */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card>
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-zinc-100">Rank-1 & mAP Comparison</h2>
            <Badge variant="neutral">Baseline vs Trained</Badge>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={RANK_MAP_COMPARISON}>
                <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                <XAxis dataKey={(d) => `${d.split} (${d.model})`} tick={{ fill: "#a1a1aa", fontSize: 10 }} />
                <YAxis domain={[0, 100]} tick={{ fill: "#a1a1aa", fontSize: 11 }} unit="%" />
                <Tooltip contentStyle={{ background: "#09090b", border: "1px solid #27272a", fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="rank1" name="Rank-1 (%)" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="mAP" name="mAP (%)" fill="#22c55e" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-zinc-100">TPIR vs FPIR Trade-Off (Validation)</h2>
            <Badge variant="info">VAL ONLY</Badge>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={TPIR_FPIR_VAL}>
                <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                <XAxis dataKey="operatingPoint" tick={{ fill: "#a1a1aa", fontSize: 11 }} />
                <YAxis domain={[0, 100]} tick={{ fill: "#a1a1aa", fontSize: 11 }} unit="%" />
                <Tooltip contentStyle={{ background: "#09090b", border: "1px solid #27272a", fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="setTpirTrained" name="Set TPIR Trained (%)" stroke="#38bdf8" strokeWidth={2.5} dot={{ r: 4 }} />
                <Line type="monotone" dataKey="indTpirTrained" name="Individual TPIR (%)" stroke="#22c55e" strokeWidth={2} strokeDasharray="4 4" dot={{ r: 4 }} />
                <Line type="monotone" dataKey="setTpirBase" name="Set TPIR Baseline (%)" stroke="#71717a" strokeWidth={2} dot={{ r: 3 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="lg:col-span-2">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-zinc-100">Stranger Acceptance vs Gallery Size (Official Test)</h2>
            <Badge variant="warning">TEST · 5 seeds · fixed thr=0.4340</Badge>
          </div>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={GALLERY_SCALING_TEST}>
                <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                <XAxis dataKey="targets" tick={{ fill: "#a1a1aa", fontSize: 11 }} />
                <YAxis tick={{ fill: "#a1a1aa", fontSize: 11 }} unit="%" />
                <Tooltip contentStyle={{ background: "#09090b", border: "1px solid #27272a", fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="trainedFAR" name="Trained Strangers Accepted (%)" stroke="#f59e0b" strokeWidth={2.5} dot={{ r: 5 }} />
                <Line type="monotone" dataKey="baselineFAR" name="Baseline Strangers Accepted (%)" stroke="#71717a" strokeWidth={2} strokeDasharray="4 4" dot={{ r: 4 }} />
                <Line type="monotone" dataKey="trainedWrongName" name="Trained Wrong Name (%)" stroke="#ef4444" strokeWidth={2} dot={{ r: 4 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <p className="mt-2 text-[11px] text-zinc-400">
            Note: Confidence-score histogram & per-query prediction distribution require a backend evaluation dump endpoint and are intentionally not fabricated here.
          </p>
        </Card>
      </div>
    </div>
  );
}
