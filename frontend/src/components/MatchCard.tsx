import type { MatchItem } from "../types";

interface MatchCardProps {
  rank: number;
  match: MatchItem;
  threshold: number;
  isAcceptedTop: boolean;
}

export function MatchCard({
  rank,
  match,
  threshold,
  isAcceptedTop,
}: MatchCardProps) {
  // Visual bar relative to 2x threshold (0 = exact match, >= threshold = beyond limit).
  const clampedRatio = Math.min(100, Math.max(0, (match.distance / (threshold * 2)) * 100));
  const thresholdMarker = 50; // threshold sits at 50% of [0, 2*threshold]
  const withinLimit = match.distance <= threshold;

  return (
    <article
      className={`flex flex-col rounded-xl border p-2.5 transition ${
        isAcceptedTop
          ? "border-emerald-500/80 bg-emerald-950/30 shadow-md shadow-emerald-950/40"
          : "border-slate-700/80 bg-slate-900/90"
      }`}
    >
      <div className="relative overflow-hidden rounded-lg bg-slate-950">
        <img
          src={match.image_url}
          alt={match.name}
          className="h-44 w-full object-contain"
        />
        <span
          className={`absolute left-2 top-2 rounded-full px-2 py-0.5 text-xs font-semibold ${
            isAcceptedTop
              ? "bg-emerald-500 text-slate-950"
              : "bg-slate-800/90 text-slate-200"
          }`}
        >
          #{rank}
        </span>
      </div>

      {/* Rendered strictly as React text node (never raw HTML). */}
      <h3 className="mt-2 truncate text-sm font-semibold text-slate-100" title={match.name}>
        {match.name}
      </h3>
      <p className="mt-0.5 font-mono text-xs text-slate-400">
        dist: {match.distance.toFixed(4)}
      </p>

      <div className="relative mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          className={`h-full rounded-full ${
            withinLimit ? "bg-emerald-400" : "bg-amber-400"
          }`}
          style={{ width: `${clampedRatio}%` }}
        />
        <div
          className="absolute top-0 h-full w-0.5 bg-amber-300"
          style={{ left: `${thresholdMarker}%` }}
          title={`Threshold: ${threshold.toFixed(4)}`}
        />
      </div>
    </article>
  );
}
