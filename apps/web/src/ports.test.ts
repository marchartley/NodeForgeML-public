import { describe, expect, it } from "vitest";
import { canConnect, getPorts } from "./ports";
import { template, trainingOnly } from "./types";

describe("typed connections", () => {
  it("accepts matching ports and rejects types, occupied inputs and cycles", () => {
    const graph = template();
    graph.edges = [];
    expect(canConnect(graph, "dataset", "data", "extract", "data")).toBe(true);
    expect(canConnect(graph, "dataset", "data", "model", "training")).toBe(
      false,
    );
    graph.edges.push({
      id: "a",
      source: "dataset",
      sourceHandle: "data",
      target: "extract",
      targetHandle: "data",
    });
    expect(canConnect(graph, "dataset", "data", "extract", "data")).toBe(false);
    graph.edges.push({
      id: "b",
      source: "preprocess",
      sourceHandle: "transform",
      target: "test-normalization",
      targetHandle: "transform",
    });
    expect(
      canConnect(
        graph,
        "test-normalization",
        "transform",
        "preprocess",
        "transform",
      ),
    ).toBe(false);
  });
  it("allows multiple model nodes and a minimal graph without optional stages", () => {
    const graph = trainingOnly(template());
    expect(graph.nodes.map((n) => n.kind)).toEqual([
      "dataset",
      "extract",
      "model",
    ]);
    expect(graph.edges).toHaveLength(2);
    expect(
      getPorts(graph.nodes.find((n) => n.kind === "model")!).inputs.find(
        (p) => p.name === "testing",
      )?.required,
    ).toBe(false);
  });
});

it("replaces one occupied input atomically and preserves unrelated links", async () => {
  const { connectGraph } = await import("./ports");
  const graph = template();
  const replaced = connectGraph(graph, {
    source: "split",
    sourceHandle: "testing",
    target: "model",
    targetHandle: "training",
  })!;
  expect(
    replaced.edges.filter(
      (e) => e.target === "model" && e.targetHandle === "training",
    ),
  ).toHaveLength(1);
  expect(
    replaced.edges.find(
      (e) => e.target === "model" && e.targetHandle === "training",
    )?.source,
  ).toBe("split");
  expect(
    replaced.edges.filter(
      (e) => e.target === "model" && e.targetHandle === "testing",
    ),
  ).toHaveLength(1);
  expect(replaced.edges).toHaveLength(graph.edges.length);
  expect(
    graph.edges.find(
      (e) => e.target === "model" && e.targetHandle === "training",
    )?.source,
  ).toBe("preprocess");
  expect(
    connectGraph(graph, {
      source: "dataset",
      sourceHandle: "data",
      target: "model",
      targetHandle: "training",
    }),
  ).toBeNull();
  expect(
    connectGraph(graph, {
      source: "test-normalization",
      sourceHandle: "transform",
      target: "preprocess",
      targetHandle: "transform",
    }),
  ).toBeNull();
});
it("reconnects an existing edge without retaining its previous endpoints", async () => {
  const { connectGraph } = await import("./ports");
  const graph = template();
  const edge = graph.edges.find(
    (e) => e.target === "model" && e.targetHandle === "training",
  )!;
  const result = connectGraph(
    graph,
    {
      source: "split",
      sourceHandle: "testing",
      target: "model",
      targetHandle: "training",
    },
    edge.id,
  )!;
  expect(result.edges.filter((e) => e.id === edge.id)).toHaveLength(1);
  expect(result.edges.find((e) => e.id === edge.id)?.source).toBe("split");
});
it("keeps execution identity across layout changes while detecting real edits", async () => {
  const { executionFingerprint } = await import("./types");
  const graph = template();
  const moved = structuredClone(graph);
  moved.nodes[0]!.position = { x: 555, y: 999 };
  expect(executionFingerprint(moved)).toBe(executionFingerprint(graph));
  moved.nodes.find((n) => n.kind === "model")!.params.epochs = 99;
  expect(executionFingerprint(moved)).not.toBe(executionFingerprint(graph));
});
