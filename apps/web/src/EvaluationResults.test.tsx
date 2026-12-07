import "./i18n";
import { render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { EvaluationResults, ComparisonContext } from "./EvaluationResults";
import type { Run } from "./types";
vi.mock("./plotlyLoader", () => ({
  loadPlotly: async () => ({
    default: { react: vi.fn().mockResolvedValue(undefined), purge: vi.fn() },
  }),
}));
vi.mock("./api", () => ({
  api: {
    checkpoints: vi.fn().mockResolvedValue([]),
    run: vi.fn().mockRejectedValue(new Error("offline")),
  },
}));
const run = {
  id: "a",
  pipeline_name: "Regression",
  dataset: { name: "data", sha256: "old" },
  versions: { python: "3.12" },
  result: {
    task: "regression",
    algorithm: "ridge",
    target: "target",
    evaluation_scope: "testing",
    evaluation_units: "target",
    predictions: [],
    evaluation: {
      kind: "regression",
      samples: 200,
      bias: 1,
      plot_rows: [
        { sample_id: "source:2", actual: 1, predicted: 3, residual: 2 },
      ],
      quantiles: [{ quantile: 0.9, absolute_error: 2 }],
      worst_rows: [
        { sample_id: "source:2", absolute_error: 2, "input.region": "north" },
      ],
    },
  },
} as unknown as Run;
it("shows full-set summaries separately from bounded regression plots", () => {
  render(<EvaluationResults run={run} />);
  expect(
    screen.getByText("Metrics use all 200 connected evaluation samples."),
  ).toBeInTheDocument();
  expect(screen.getByText("source:2")).toBeInTheDocument();
  expect(screen.getByText("north")).toBeInTheDocument();
  expect(screen.getAllByText("Download chart as SVG")).toHaveLength(3);
});
it("warns about incompatible dataset revisions and units without hiding runs", () => {
  render(
    <ComparisonContext
      runs={[
        run,
        {
          ...run,
          id: "b",
          dataset: { ...run.dataset, sha256: "new" },
          result: { ...run.result!, evaluation_units: "normalized_target" },
        },
      ]}
    />,
  );
  expect(
    screen.getByText("Selected runs use different dataset revisions."),
  ).toBeInTheDocument();
  expect(
    screen.getByText(
      "Selected runs use different or unknown evaluation units.",
    ),
  ).toBeInTheDocument();
  expect(screen.getAllByText("Regression")).toHaveLength(2);
});
