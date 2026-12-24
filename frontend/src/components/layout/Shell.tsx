import { useEffect, useRef, useState, type ReactNode } from "react";
import { NavLink } from "react-router-dom";
import {
  AlertTriangle,
  BarChart3,
  Camera,
  Check,
  Cpu,
  FlaskConical,
  Images,
  LayoutDashboard,
  Menu,
  RefreshCw,
  ScanSearch,
  Trash2,
  X,
} from "lucide-react";
import type { HealthResponse } from "../../services/api/client";
import { cn } from "../../utils/cn";
import { Badge, Button } from "../common/ui";

const NAV_ITEMS = [
  { to: "/", label: "Overview", icon: LayoutDashboard },
  { to: "/identify", label: "Live Identification", icon: ScanSearch },
  { to: "/gallery", label: "Gallery Management", icon: Images },
  { to: "/scenarios", label: "Scenario Testing", icon: FlaskConical },
  { to: "/evaluation", label: "Evaluation Metrics", icon: BarChart3 },
  { to: "/errors", label: "Error Analysis", icon: AlertTriangle },
  { to: "/performance", label: "System Performance", icon: Cpu },
];

export function Shell({
  health,
  healthError,
  sessionCount = 0,
  onRefreshHealth,
  onResetSession,
  children,
}: {
  health: HealthResponse | null;
  healthError: string | null;
  sessionCount?: number;
  onRefreshHealth: () => void;
  onResetSession: () => void;
  children: ReactNode;
}) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [sessionCleared, setSessionCleared] = useState(false);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  function handleClearClick() {
    onResetSession();
    setSessionCleared(true);
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
    }
    timerRef.current = window.setTimeout(() => {
      setSessionCleared(false);
      timerRef.current = null;
    }, 2500);
  }

  return (
    <div className="flex min-h-screen bg-[#0c0c0e] text-zinc-100">
      {/* Persistent Sidebar (desktop) */}
      <aside className="hidden w-64 shrink-0 flex-col border-r border-zinc-800/80 bg-[#101013] lg:flex">
        <div className="flex h-16 items-center gap-3 border-b border-zinc-800/80 px-4">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-amber-500/35 bg-amber-500/10 text-amber-400">
            <Camera className="h-4.5 w-4.5" />
          </div>
          <div className="min-w-0">
            <p className="truncate font-mono text-sm font-bold tracking-tight text-zinc-50">
              crosscam-reid
            </p>
            <p className="truncate text-[10px] uppercase tracking-wider text-zinc-500">
              Open-Set Re-ID Console
            </p>
          </div>
        </div>
        <nav className="flex-1 space-y-1 p-3">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              className={({ isActive }) =>
                cn(
                  "flex items-center gap-2.5 rounded-lg border px-3 py-2 text-xs font-medium transition",
                  isActive
                    ? "border-amber-500/35 bg-amber-500/12 text-amber-300"
                    : "border-transparent text-zinc-400 hover:bg-zinc-900/90 hover:text-zinc-100",
                )
              }
            >
              <Icon className="h-4 w-4 shrink-0" />
              {label}
            </NavLink>
          ))}
        </nav>
        <div className="border-t border-zinc-800/80 p-3.5 text-[11px] text-zinc-500">
          <div className="flex items-center justify-between">
            <span className="font-medium text-zinc-400">RSKD Labs</span>
            <span className="rounded border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-amber-400/90">
              CV-3
            </span>
          </div>
          <p className="mt-1 font-mono text-[10px] text-zinc-600">frozen-model · CPU ONNX</p>
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-black/75" onClick={() => setMobileOpen(false)} />
          <aside className="relative z-10 flex w-64 flex-col border-r border-zinc-800 bg-[#101013] p-3">
            <div className="mb-3 flex items-center justify-between border-b border-zinc-800/80 px-1 pb-3">
              <div className="flex items-center gap-2">
                <div className="flex h-7 w-7 items-center justify-center rounded-lg border border-amber-500/35 bg-amber-500/10 text-amber-400">
                  <Camera className="h-4 w-4" />
                </div>
                <span className="font-mono text-sm font-bold text-zinc-50">crosscam-reid</span>
              </div>
              <button onClick={() => setMobileOpen(false)} className="rounded p-1 text-zinc-400 hover:text-zinc-100">
                <X className="h-4 w-4" />
              </button>
            </div>
            <nav className="space-y-1">
              {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
                <NavLink
                  key={to}
                  to={to}
                  end={to === "/"}
                  onClick={() => setMobileOpen(false)}
                  className={({ isActive }) =>
                    cn(
                      "flex items-center gap-2.5 rounded-lg border px-3 py-2 text-xs font-medium",
                      isActive
                        ? "border-amber-500/35 bg-amber-500/12 text-amber-300"
                        : "border-transparent text-zinc-400 hover:bg-zinc-900 hover:text-zinc-100",
                    )
                  }
                >
                  <Icon className="h-4 w-4" />
                  {label}
                </NavLink>
              ))}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Column */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between gap-3 border-b border-zinc-800/80 bg-[#0c0c0e]/90 px-4 backdrop-blur-md">
          <div className="flex min-w-0 items-center gap-2.5">
            <button
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-zinc-800 p-1.5 text-zinc-400 lg:hidden"
              aria-label="Open menu"
            >
              <Menu className="h-4 w-4" />
            </button>
            <span className="truncate font-mono text-xs font-semibold text-zinc-100 lg:hidden">
              crosscam-reid
            </span>
            <span className="hidden truncate text-xs font-medium text-zinc-400 lg:inline">
              Open-Set Cross-Camera Re-Identification
            </span>
          </div>

          <div className="flex shrink-0 items-center gap-2">
            {health ? (
              <>
                <Badge variant="success">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                  Online
                </Badge>
                <Badge variant="neutral" className="hidden font-mono sm:inline-flex">
                  {health.model_version}
                </Badge>
                <Badge variant="info" className="hidden font-mono md:inline-flex">
                  τ {health.distance_limit.toFixed(4)}
                </Badge>
                <Badge variant="neutral" className="hidden font-mono sm:inline-flex">
                  {health.number_of_targets} targets
                </Badge>
              </>
            ) : (
              <Badge variant="danger">{healthError ?? "Offline"}</Badge>
            )}
            <Button variant="ghost" onClick={onRefreshHealth} className="px-2 py-1.5" title="Refresh backend status">
              <RefreshCw className="h-3.5 w-3.5" />
            </Button>
            <Button
              variant="secondary"
              onClick={handleClearClick}
              className={cn(
                "px-2.5 py-1.5 text-[11px]",
                sessionCleared && "border-emerald-600/70 bg-emerald-950/60 text-emerald-300",
              )}
              title="Clears the local session log and active identification preview (does not delete database targets)."
            >
              {sessionCleared ? (
                <>
                  <Check className="h-3.5 w-3.5" />
                  <span className="hidden sm:inline">Session cleared</span>
                  <span className="sm:hidden">Cleared</span>
                </>
              ) : (
                <>
                  <Trash2 className="h-3 w-3" />
                  <span className="hidden sm:inline">
                    Clear Session Log{sessionCount > 0 ? ` (${sessionCount})` : ""}
                  </span>
                  <span className="sm:hidden">Clear</span>
                </>
              )}
            </Button>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 p-4 sm:p-6">{children}</main>
      </div>
    </div>
  );
}
