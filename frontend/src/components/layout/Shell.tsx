import { useState, type ReactNode } from "react";
import { NavLink } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Cpu,
  FlaskConical,
  Images,
  LayoutDashboard,
  Menu,
  RefreshCw,
  ScanSearch,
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
  onRefreshHealth,
  onResetSession,
  children,
}: {
  health: HealthResponse | null;
  healthError: string | null;
  onRefreshHealth: () => void;
  onResetSession: () => void;
  children: ReactNode;
}) {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <div className="flex min-h-screen bg-zinc-950 text-zinc-100">
      {/* Persistent Sidebar (desktop) */}
      <aside className="hidden w-60 shrink-0 flex-col border-r border-zinc-800/90 bg-zinc-950 lg:flex">
        <div className="flex h-14 items-center gap-2.5 border-b border-zinc-800/90 px-4">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-sky-500/15 text-sky-400">
            <Activity className="h-4 w-4" />
          </div>
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold text-zinc-50">CrossCam Re-ID</p>
            <p className="truncate text-[10px] text-zinc-500">Evaluation Platform</p>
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
                  "flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium transition",
                  isActive
                    ? "bg-sky-500/15 text-sky-300 border border-sky-500/30"
                    : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-100 border border-transparent",
                )
              }
            >
              <Icon className="h-4 w-4 shrink-0" />
              {label}
            </NavLink>
          ))}
        </nav>
        <div className="border-t border-zinc-800/90 p-3 text-[11px] text-zinc-500">
          <p>RSKD Labs · Task CV-3</p>
          <p className="mt-0.5 font-mono text-[10px] text-zinc-600">frozen-model + exp study</p>
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-black/70" onClick={() => setMobileOpen(false)} />
          <aside className="relative z-10 flex w-64 flex-col border-r border-zinc-800 bg-zinc-950 p-3">
            <div className="mb-3 flex items-center justify-between px-1">
              <span className="text-sm font-semibold text-zinc-50">CrossCam Re-ID</span>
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
                      "flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium",
                      isActive ? "bg-sky-500/15 text-sky-300" : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-100",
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
        <header className="sticky top-0 z-30 flex h-14 items-center justify-between gap-3 border-b border-zinc-800/90 bg-zinc-950/90 px-4 backdrop-blur-md">
          <div className="flex items-center gap-2.5">
            <button
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-zinc-800 p-1.5 text-zinc-400 lg:hidden"
              aria-label="Open menu"
            >
              <Menu className="h-4 w-4" />
            </button>
            <span className="hidden text-xs font-medium text-zinc-400 sm:inline">
              Open-Set Person Re-Identification Evaluator
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {health ? (
              <>
                <Badge variant="success">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                  Backend Online
                </Badge>
                <Badge variant="neutral" className="hidden font-mono sm:inline-flex">
                  {health.model_version}
                </Badge>
                <Badge variant="info" className="hidden font-mono md:inline-flex">
                  limit {health.distance_limit.toFixed(4)}
                </Badge>
                <Badge variant="neutral" className="font-mono">
                  {health.number_of_targets} targets
                </Badge>
              </>
            ) : (
              <Badge variant="danger">{healthError ?? "Offline"}</Badge>
            )}
            <Button variant="ghost" onClick={onRefreshHealth} className="px-2 py-1.5" title="Refresh status">
              <RefreshCw className="h-3.5 w-3.5" />
            </Button>
            <Button variant="secondary" onClick={onResetSession} className="hidden px-2.5 py-1.5 text-[11px] sm:inline-flex">
              Clear Session Log
            </Button>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 p-4 sm:p-6">{children}</main>
      </div>
    </div>
  );
}
