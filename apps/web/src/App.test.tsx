import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "./api";
import App from "./App";
import { template } from "./types";
import type { Dataset, Run, SavedPipeline } from "./types";

vi.mock("./Editor", () => ({
  Editor: () => <div>Visual pipeline canvas</div>,
  Inspector: () => <div>Stage configuration</div>,
  NodeLibrary: () => <div>Stage library</div>,
}));
const dataset: Dataset = {
  id: "iris",
  name: "iris.csv",
  rows: 150,
  size_bytes: 3000,
  sha256: "abc",
  created_at: new Date().toISOString(),
  columns: [{ name: "target", type: "categorical", missing: 0, unique: 3 }],
  preview: [],
};
const saved: SavedPipeline = {
  id: "saved",
  name: "Iris classification",
  description: "",
  graph: template(dataset),
  created_at: "2026-01-01",
  updated_at: "2026-01-01",
};
const run: Run = {
  id: "run",
  pipeline_id: "saved",
  pipeline_name: saved.name,
  dataset: { id: "iris", name: "iris.csv", sha256: "abc" },
  status: "succeeded",
  created_at: "2026-01-01",
  started_at: null,
  finished_at: null,
  cancel_requested: false,
  error: null,
  metrics: {},
  node_states: {},
  artifacts: [],
  versions: {},
  snapshot: saved.graph,
  logs: [],
  result: null,
};
beforeEach(() => {
  vi.restoreAllMocks();
  vi.spyOn(api, "pipelines").mockResolvedValue([]);
  vi.spyOn(api, "datasets").mockResolvedValue([]);
  vi.spyOn(api, "runs").mockResolvedValue([]);
});
describe("Local workspace", () => {
  it("loads the editor and sample onboarding", async () => {
    render(<App />);
    expect(await screen.findByText("Try the Iris example")).toBeInTheDocument();
    expect(
      screen.getByRole("textbox", { name: "Pipeline name" }),
    ).toBeInTheDocument();
  });
  it("shows connection errors and allows retry", async () => {
    vi.mocked(api.pipelines).mockRejectedValueOnce(
      new Error("API unavailable"),
    );
    render(<App />);
    expect(
      await screen.findByText("Connect to your local API"),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByText("Retry connection"));
    expect(await screen.findByText("Try the Iris example")).toBeInTheDocument();
  });
  it("saves the current definition before starting a run", async () => {
    vi.spyOn(api, "sample").mockResolvedValue(dataset);
    vi.spyOn(api, "validate").mockResolvedValue({
      valid: true,
      errors: [],
      order: [],
    });
    const save = vi.spyOn(api, "save").mockResolvedValue(saved);
    const start = vi.spyOn(api, "start").mockResolvedValue(run);
    render(<App />);
    fireEvent.click(await screen.findByText("Try the Iris example"));
    await waitFor(() =>
      expect(screen.getByLabelText("Pipeline name")).toHaveValue(
        "Iris classification",
      ),
    );
    fireEvent.click(screen.getByText("Run pipeline"));
    await waitFor(() => expect(start).toHaveBeenCalledWith("saved"));
    expect(save).toHaveBeenCalledWith(
      expect.objectContaining({ graph: template(dataset) }),
      undefined,
    );
    expect(save.mock.invocationCallOrder[0]).toBeLessThan(
      start.mock.invocationCallOrder[0]!,
    );
    expect(
      await screen.findByRole("region", { name: "Run details" }),
    ).toBeInTheDocument();
  });
  it("blocks invalid graphs and displays actionable errors", async () => {
    vi.spyOn(api, "validate").mockResolvedValue({
      valid: false,
      errors: ["Choose an available dataset."],
      order: [],
    });
    const start = vi.spyOn(api, "start");
    render(<App />);
    await screen.findByText("Try the Iris example");
    fireEvent.click(screen.getByText("Run pipeline"));
    expect(
      await screen.findByText("Choose an available dataset."),
    ).toBeInTheDocument();
    expect(start).not.toHaveBeenCalled();
  });
  it("opens persisted pipelines and dataset library", async () => {
    vi.mocked(api.pipelines).mockResolvedValue([saved]);
    vi.mocked(api.datasets).mockResolvedValue([dataset]);
    render(<App />);
    await waitFor(() =>
      expect(screen.getByLabelText("Pipeline name")).toHaveValue(saved.name),
    );
    fireEvent.click(screen.getByRole("button", { name: "Datasets" }));
    expect(await screen.findByText("Dataset library")).toBeInTheDocument();
    expect(screen.getByText("Column types & data quality")).toBeInTheDocument();
  });
});
