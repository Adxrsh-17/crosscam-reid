import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

function mockJsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("CrossCam Re-ID App", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "/health") {
          return mockJsonResponse({
            status: "ok",
            model_version: "osnet_x1_0_s42_ep60",
            distance_limit: 0.434,
            number_of_targets: 2,
          });
        }
        return mockJsonResponse({ error: "Not mocked" }, 404);
      }),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders health status from /health", async () => {
    render(<App />);
    const badge = await screen.findByTestId("health-badge");
    expect(badge).toHaveTextContent("osnet_x1_0_s42_ep60");
    expect(badge).toHaveTextContent("0.4340");
    expect(badge).toHaveTextContent("targets: 2");
  });

  it("shows empty gallery state when /identify returns no matches", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/health") {
        return mockJsonResponse({
          status: "ok",
          model_version: "osnet_x1_0_s42_ep60",
          distance_limit: 0.434,
          number_of_targets: 0,
        });
      }
      if (url === "/identify") {
        return mockJsonResponse({
          decision: "new",
          match: null,
          distance: null,
          threshold: 0.434,
          top_matches: [],
        });
      }
      return mockJsonResponse({ error: "unexpected" }, 500);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    const fileInput = screen.getByLabelText(/Query image/i);
    const file = new File(["img"], "q.png", { type: "image/png" });
    fireEvent.change(fileInput, { target: { files: [file] } });
    fireEvent.click(screen.getByRole("button", { name: /^Identify$/i }));

    expect(await screen.findByTestId("decision-badge")).toHaveTextContent("new");
    expect(screen.getByText(/Gallery is empty/i)).toBeInTheDocument();
  });

  it("renders KNOWN decision and escapes target names safely (no raw HTML)", async () => {
    const xssName = '<img src=x onerror="alert(1)">';
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/health") {
        return mockJsonResponse({
          status: "ok",
          model_version: "osnet_x1_0_s42_ep60",
          distance_limit: 0.434,
          number_of_targets: 1,
        });
      }
      if (url === "/identify") {
        return mockJsonResponse({
          decision: "known",
          match: {
            id: 1,
            name: xssName,
            distance: 0.1234,
            image_url: "/images/1/01.jpg",
          },
          distance: 0.1234,
          threshold: 0.434,
          top_matches: [
            {
              id: 1,
              name: xssName,
              distance: 0.1234,
              image_url: "/images/1/01.jpg",
            },
          ],
        });
      }
      return mockJsonResponse({ error: "unexpected" }, 500);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    const fileInput = screen.getByLabelText(/Query image/i);
    fireEvent.change(fileInput, {
      target: { files: [new File(["img"], "q.png", { type: "image/png" })] },
    });
    fireEvent.click(screen.getByRole("button", { name: /^Identify$/i }));

    expect(await screen.findByTestId("decision-badge")).toHaveTextContent("known");
    // Exact literal text rendered, never parsed as an <img> element with onerror
    const matches = screen.getAllByText(xssName);
    expect(matches.length).toBeGreaterThan(0);
    expect(document.querySelector('img[onerror]')).toBeNull();
  });

  it("shows readable error message when /identify rejects bad file", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/health") {
        return mockJsonResponse({
          status: "ok",
          model_version: "osnet_x1_0_s42_ep60",
          distance_limit: 0.434,
          number_of_targets: 1,
        });
      }
      if (url === "/identify") {
        return mockJsonResponse(
          { error: "File 'fake.jpg' is not a valid readable image." },
          400,
        );
      }
      return mockJsonResponse({ error: "unexpected" }, 500);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    const fileInput = screen.getByLabelText(/Query image/i);
    fireEvent.change(fileInput, {
      target: { files: [new File(["bad"], "fake.jpg", { type: "image/jpeg" })] },
    });
    fireEvent.click(screen.getByRole("button", { name: /^Identify$/i }));

    await waitFor(() => {
      expect(screen.getByTestId("identify-error")).toHaveTextContent(
        "File 'fake.jpg' is not a valid readable image.",
      );
    });
  });
});
