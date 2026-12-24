import { useState } from "react";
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
import {
  FINAL_TEST,
  GALLERY_SCALING_TEST,
  STAGE1_COMPARISON,
  TPIR_FPIR_VAL,
  VAL_CALIBRATION,
} from "../../services/evaluation/evalData";

export function EvaluationPage() {
  const [splitTab, setSplitTab] = useState<"validation" | "test">("validation");

  const valT = VAL_CALIBRATION.trained;
  const val5 = valT.open_set_val_20_partitions["5%"];
  const testT = FINAL_TEST.models.trained_onnx;
  const test600 = testT.open_set_by_targets["600"].summary;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold tracking-tight text-zinc-50">Evaluation Metrics</h1>
          <p className="mt-0.5 text-xs text-zinc-400">
            Validation and Official Test metrics are strictly separated — never mixed.
          </p>
        </div>
        <div className="flex rounded-lg border border-zinc-800 bg-zinc-900 p-1 text-xs">
          <button
            onClick={() => setSplitTab("validation")}
            className={`rounded-md px-3 py-1.5 font-medium transition ${
              splitTab === "validation" ? "bg-amber-500 text-zinc-950" : "text-zinc-400 hover:text-zinc-100"
            }`}
          >
            Validation (150 IDs)
          </button>
          <button
            onClick={() => setSplitTab("test")}
            className={`rounded-md px-3 py-1.5 font-medium transition ${
              splitTab === "test" ? "bg-amber-500 text-zinc-950" : "text-zinc-400 hover:text-zinc-100"
            }`}
          >
            Official Test (750 IDs)
          </button>
        </div>
      </div>

      {splitTab === "validation" ? (
        <div className="space-y-5">
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <MetricCard label="VAL Rank-1" value={`${(valT.closed_set_val.rank1 * 100).toFixed(2)}%`} badge={<Badge variant="info">VAL</Badge>} />
            <MetricCard label="VAL mAP" value={`${(valT.closed_set_val.mAP * 100).toFixed(2)}%`} badge={<Badge variant="info">VAL</Badge>} />
            <MetricCard label="Known Rejected @5%" value={`${(val5.known_rejected * 100).toFixed(2)}%`} sub={`thr = ${val5.threshold.toFixed(4)}`} />
            <MetricCard label="Wrong Name @5%" value={`${(val5.wrong_name * 100).toFixed(2)}%`} sub="20 partitions, N=100" />
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <Card>
              <h2 className="mb-3 text-sm font-semibold text-zinc-100">TPIR vs FPIR (Validation)</h2>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={TPIR_FPIR_VAL}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                    <XAxis dataKey="operatingPoint" tick={{ fill: "#a1a1aa", fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fill: "#a1a1aa", fontSize: 11 }} unit="%" />
                    <Tooltip contentStyle={{ background: "#09090b", border: "1px solid #27272a", fontSize: 12 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line dataKey="setTpirTrained" name="Set TPIR (%)" stroke="#38bdf8" strokeWidth={2.5} />
                    <Line dataKey="indTpirTrained" name="Individual TPIR (%)" stroke="#22c55e" strokeWidth={2} />
                    <Line dataKey="knownRejectedTrained" name="Known Rejected (%)" stroke="#f59e0b" strokeWidth={2} strokeDasharray="4 4" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card>
              <h2 className="mb-3 text-sm font-semibold text-zinc-100">Stage 1 Improvement Study (Validation Only)</h2>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={STAGE1_COMPARISON}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                    <XAxis dataKey="name" tick={{ fill: "#a1a1aa", fontSize: 9 }} />
                    <YAxis tick={{ fill: "#a1a1aa", fontSize: 11 }} unit="%" />
                    <Tooltip contentStyle={{ background: "#09090b", border: "1px solid #27272a", fontSize: 12 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="knownRejected" name="Known Rejected (%)" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="wrongName" name="Wrong Name (%)" fill="#ef4444" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </div>
        </div>
      ) : (
        <div className="space-y-5">
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <MetricCard label="TEST Rank-1" value={`${(testT.closed_set_test.rank1 * 100).toFixed(2)}%`} badge={<Badge variant="warning">TEST</Badge>} />
            <MetricCard label="TEST mAP" value={`${(testT.closed_set_test.mAP * 100).toFixed(2)}%`} badge={<Badge variant="warning">TEST</Badge>} />
            <MetricCard
              label="Strangers Acc (N=600)"
              value={`${(test600.strangers_accepted.mean * 100).toFixed(2)}%`}
              sub={`± ${(test600.strangers_accepted.std * 100).toFixed(2)}% (5 seeds)`}
            />
            <MetricCard
              label="Known Rejected (N=600)"
              value={`${(test600.known_rejected.mean * 100).toFixed(2)}%`}
              sub={`± ${(test600.known_rejected.std * 100).toFixed(2)}% (thr=0.4340)`}
            />
          </div>

          <Card>
            <h2 className="mb-3 text-sm font-semibold text-zinc-100">Open-Set Scaling: 25 vs 100 vs 600 Targets (Official Test)</h2>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={GALLERY_SCALING_TEST}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                  <XAxis dataKey="targets" tick={{ fill: "#a1a1aa", fontSize: 11 }} />
                  <YAxis tick={{ fill: "#a1a1aa", fontSize: 11 }} unit="%" />
                  <Tooltip contentStyle={{ background: "#09090b", border: "1px solid #27272a", fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="trainedFAR" name="Strangers Accepted (%)" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="trainedFRR" name="Known Rejected (%)" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="trainedWrongName" name="Wrong Name (%)" fill="#ef4444" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </div>
      )}
    </div>
  );
}
