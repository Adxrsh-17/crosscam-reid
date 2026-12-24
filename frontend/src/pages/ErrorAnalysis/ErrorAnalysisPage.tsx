import { useMemo, useState } from "react";
import { Badge, Card } from "../../components/common/ui";
import { OFFICIAL_ERROR_CASES, type ErrorCase } from "../../services/evaluation/evalData";

export function ErrorAnalysisPage() {
  const [filterType, setFilterType] = useState<"all" | ErrorCase["type"]>("all");
  const [sortBy, setSortBy] = useState<"index" | "predDist">("index");

  const rows = useMemo(() => {
    const filtered =
      filterType === "all"
        ? OFFICIAL_ERROR_CASES
        : OFFICIAL_ERROR_CASES.filter((e) => e.type === filterType);
    return [...filtered].sort((a, b) =>
      sortBy === "predDist" ? a.predDist - b.predDist : a.index - b.index,
    );
  }, [filterType, sortBy]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold tracking-tight text-zinc-50">Error Analysis</h1>
          <p className="mt-0.5 text-xs text-zinc-400">
            5 representative failures from Official Test (partition seed 101, N=600, frozen thr=0.4340).
            Market-1501 images stay strictly local under <code className="font-mono text-zinc-300">_private/failures/</code> (never committed).
          </p>
        </div>
        <div className="flex flex-wrap gap-2 text-xs">
          <select
            value={filterType}
            onChange={(e) => setFilterType(e.target.value as "all" | ErrorCase["type"])}
            className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-zinc-200"
          >
            <option value="all">All error types (5)</option>
            <option value="accepted_stranger">False Acceptance (Stranger)</option>
            <option value="rejected_known">False Rejection (Known)</option>
            <option value="wrong_name">Wrong Identity</option>
          </select>
          <select
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value as "index" | "predDist")}
            className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-zinc-200"
          >
            <option value="index">Sort: Case #</option>
            <option value="predDist">Sort: Closest Predicted Dist</option>
          </select>
        </div>
      </div>

      <div className="space-y-3">
        {rows.map((item) => (
          <Card key={item.index} className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="font-mono text-xs text-zinc-500">#{item.index}</span>
                <Badge
                  variant={
                    item.type === "accepted_stranger"
                      ? "warning"
                      : item.type === "rejected_known"
                        ? "info"
                        : "danger"
                  }
                >
                  {item.type.replace("_", " ")}
                </Badge>
                <span className="text-xs text-zinc-300">
                  {item.queryCam} → {item.predCam}
                </span>
              </div>
              <Badge variant="neutral" className="font-mono">
                gallery N={item.gallerySize} · thr={item.threshold.toFixed(4)}
              </Badge>
            </div>

            <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
              <div className="rounded-lg border border-zinc-800 bg-zinc-950 p-2.5">
                <p className="text-zinc-500">Query File</p>
                <p className="mt-0.5 truncate font-mono text-zinc-200">{item.query}</p>
              </div>
              <div className="rounded-lg border border-zinc-800 bg-zinc-950 p-2.5">
                <p className="text-zinc-500">Top-1 Predicted ({item.predCam})</p>
                <p className="mt-0.5 truncate font-mono text-zinc-200">{item.pred}</p>
                <p className="mt-0.5 font-mono text-[11px] text-amber-300">d = {item.predDist.toFixed(4)}</p>
              </div>
              <div className="rounded-lg border border-zinc-800 bg-zinc-950 p-2.5">
                <p className="text-zinc-500">Best True Gallery Match</p>
                <p className="mt-0.5 truncate font-mono text-zinc-200">
                  {item.trueFile ?? "None (stranger identity)"}
                </p>
                {item.trueDist !== null && (
                  <p className="mt-0.5 font-mono text-[11px] text-amber-300">
                    d = {item.trueDist.toFixed(4)} ({item.trueCam})
                  </p>
                )}
              </div>
            </div>

            <p className="text-xs text-zinc-400">{item.note}</p>
          </Card>
        ))}
      </div>
    </div>
  );
}
