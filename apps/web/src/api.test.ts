import { afterEach, vi, it, describe, expect } from "vitest";

import { getHealth } from "./api";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("getHealth", () => {
  it("accepts a valid response", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          status: "ok",
          service: "nodeforge-api",
        }),
        { status: 200 },
      ),
    );

    vi.stubGlobal("fetch", fetchMock);

    const controller = new AbortController();

    await expect(getHealth(controller.signal)).resolves.toEqual({
      status: "ok",
      service: "nodeforge-api",
    });

    expect(fetchMock).toHaveBeenCalledWith("/api/v1/health", {
      signal: controller.signal,
    });
  });

  it("rejects an HTTP error", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response(null, { status: 503 })),
    );

    await expect(getHealth()).rejects.toThrow("HTTP 503");
  });

  it("rejects an invalid response contract", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ status: "unexpected" }), {
          status: 200,
        }),
      ),
    );

    await expect(getHealth()).rejects.toThrow("Invalid health response");
  });

  it("rejects malformed JSON", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response("not-json", { status: 200 })),
    );
    await expect(getHealth()).rejects.toThrow();
  });

  it("propagates a network failure", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockRejectedValue(new TypeError("Failed to fetch")),
    );
    await expect(getHealth()).rejects.toThrow("Failed to fetch");
  });
});
