import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

// ResizeObserver mock for Recharts in jsdom
class MockResizeObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
}
globalThis.ResizeObserver = MockResizeObserver as unknown as typeof ResizeObserver;

describe("crosscam-reid Evaluation Dashboard", () => {
  beforeEach(() => {
    localStorage.clear();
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

  it("renders sidebar navigation, crosscam-reid banner, and overview KPIs", async () => {
    render(<App />);
    expect(await screen.findByText("Online")).toBeInTheDocument();
    expect(screen.getAllByText("crosscam-reid").length).toBeGreaterThanOrEqual(2);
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

  it("clears the local session log and shows confirmation feedback", async () => {
    localStorage.setItem(
      "crosscam_session_targets",
      JSON.stringify([{ id: 1, name: "Laptop", count: 2, enrolledAt: "10:00:00" }]),
    );
    render(<App />);
    const clearBtn = await screen.findByRole("button", { name: /Clear Session Log \(1\)/i });
    fireEvent.click(clearBtn);
    expect(localStorage.getItem("crosscam_session_targets")).toBeNull();
    expect(await screen.findByText(/Session cleared/i)).toBeInTheDocument();
  });
});
