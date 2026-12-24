import type { ButtonHTMLAttributes, ReactNode } from "react";
import { Info } from "lucide-react";
import { cn } from "../../utils/cn";

export function Card({
  className,
  children,
}: {
  className?: string;
  children: ReactNode;
}) {
  return (
    <div
      className={cn(
        "rounded-xl border border-zinc-800 bg-zinc-900/75 p-4 shadow-sm backdrop-blur-sm",
        className,
      )}
    >
      {children}
    </div>
  );
}

export function Badge({
  variant = "neutral",
  className,
  children,
}: {
  variant?: "neutral" | "success" | "warning" | "danger" | "info";
  className?: string;
  children: ReactNode;
}) {
  const styles = {
    neutral: "border-zinc-700 bg-zinc-800/80 text-zinc-200",
    success: "border-emerald-700/70 bg-emerald-950/70 text-emerald-300",
    warning: "border-amber-700/70 bg-amber-950/70 text-amber-300",
    danger: "border-rose-700/70 bg-rose-950/70 text-rose-300",
    info: "border-amber-500/40 bg-amber-950/50 text-amber-300",
  };
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-medium",
        styles[variant],
        className,
      )}
    >
      {children}
    </span>
  );
}

export function Button({
  variant = "primary",
  className,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "secondary" | "ghost";
}) {
  const styles = {
    primary: "bg-amber-500 text-zinc-950 hover:bg-amber-400 font-semibold",
    secondary: "border border-zinc-700 bg-zinc-800 text-zinc-100 hover:bg-zinc-700",
    ghost: "text-zinc-300 hover:bg-zinc-800/80 hover:text-zinc-50",
  };
  return (
    <button
      {...props}
      className={cn(
        "inline-flex items-center justify-center gap-2 rounded-lg px-3.5 py-2 text-xs transition disabled:cursor-not-allowed disabled:opacity-50",
        styles[variant],
        className,
      )}
    />
  );
}

export function MetricCard({
  label,
  value,
  sub,
  tooltip,
  badge,
}: {
  label: string;
  value: string;
  sub?: string;
  tooltip?: string;
  badge?: ReactNode;
}) {
  return (
    <Card className="flex flex-col justify-between p-4">
      <div className="flex items-start justify-between gap-2">
        <span className="text-xs font-medium text-zinc-400">{label}</span>
        <div className="flex items-center gap-1.5">
          {badge}
          {tooltip && (
            <span title={tooltip} className="cursor-help text-zinc-500 hover:text-zinc-300">
              <Info className="h-3.5 w-3.5" />
            </span>
          )}
        </div>
      </div>
      <div className="mt-2 font-mono text-2xl font-semibold tracking-tight text-zinc-50">
        {value}
      </div>
      {sub && <p className="mt-1 text-[11px] text-zinc-400">{sub}</p>}
    </Card>
  );
}

export function UnavailableBanner({
  title,
  detail,
}: {
  title: string;
  detail: string;
}) {
  return (
    <div className="rounded-lg border border-amber-800/60 bg-amber-950/30 px-3.5 py-2.5 text-xs text-amber-200">
      <span className="font-semibold text-amber-300">{title}: </span>
      {detail}
    </div>
  );
}
