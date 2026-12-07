import { expect, it } from "vitest";
import { repeatedSeedSummaries, configurationKey } from "./repeatedSeeds";
import { template, type Run } from "./types";
const run = (seed: number, score: number, sha = "same"): Run => {
  const graph = template();
  graph.nodes.find((node) => node.kind === "split")!.params.seed = seed;
  return {
    id: String(seed),
    dataset: { sha256: sha },
    snapshot: graph,
    versions: { python: "3.12" },
    metrics: { accuracy: score },
    result: {
      task: "classification",
      target: "target",
      evaluation_scope: "testing",
      evaluation_units: "target",
    },
  } as unknown as Run;
};
it("summarizes repeated seeds but separates different data revisions", () => {
  const rows = repeatedSeedSummaries([
    run(1, 0.8),
    run(2, 1),
    run(3, 0.5, "other"),
  ]);
  expect(rows).toHaveLength(1);
  expect(rows[0]!.mean).toBe(0.9);
  expect(rows[0]!.runs).toBe(2);
  expect(rows[0]!.stddev).toBeCloseTo(Math.sqrt(0.02));
  expect(repeatedSeedSummaries([run(1, 0.8), run(1, 1)])).toEqual([]);
});

it("ignores canvas layout and edge IDs but detects changed dataflow", () => {
  const graph = template(),
    moved = structuredClone(graph);
  moved.nodes.reverse();
  moved.edges.reverse();
  moved.nodes[0]!.position.x += 500;
  moved.edges[0]!.id = "replacement-id";
  expect(configurationKey(graph)).toBe(configurationKey(moved));
  moved.edges[0]!.sourceHandle = "different-port";
  expect(configurationKey(graph)).not.toBe(configurationKey(moved));
});
