import { render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

// ResizeObserver mock for Recharts in jsdom
class MockResizeObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
}
globalThis.ResizeObserver = MockResizeObserver as unknown as typeof ResizeObserver;

describe("CrossCam Re-ID Evaluation Dashboard", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            status: "ok",
            model_version: "osnet_x1_0_s42_ep60",
            distance_limit: 0.434,
            number_of_targets: 3,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      ),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders sidebar navigation with all 7 pages and overview KPIs", async () => {
    render(<App />);
    expect(await screen.findByText(/Backend Online/i)).toBeInTheDocument();
    expect(screen.getByText("System Overview")).toBeInTheDocument();
    expect(screen.getByText("Live Identification")).toBeInTheDocument();
    expect(screen.getByText("Gallery Management")).toBeInTheDocument();
    expect(screen.getByText("Scenario Testing")).toBeInTheDocument();
    expect(screen.getByText("Evaluation Metrics")).toBeInTheDocument();
    expect(screen.getByText("Error Analysis")).toBeInTheDocument();
    expect(screen.getByText("System Performance")).toBeInTheDocument();
    expect(screen.getByText("89.43%")).toBeInTheDocument();
    expect(screen.getByText("75.75%")).toBeInTheDocument();
  });
});
