import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { Inspector, NodeLibrary } from "./Editor";
import { graphFingerprint, template } from "./types";

describe("Pipeline controls", () => {
  it("switches tasks and resets incompatible algorithms", () => {
    const graph = template();
    const update = vi.fn();
    render(
      <Inspector
        graph={graph}
        selected="model"
        datasets={[]}
        onChange={update}
      />,
    );
    fireEvent.change(screen.getByLabelText("Learning task"), {
      target: { value: "regression" },
    });
    expect(
      update.mock.calls[0]?.[0].nodes.find(
        (n: { id: string }) => n.id === "model",
      ).params,
    ).toMatchObject({
      task: "regression",
      algorithm: "random_forest",
    });
  });
  it("removes a node and every incident connection", () => {
    const update = vi.fn();
    render(
      <Inspector
        graph={template()}
        selected="preprocess"
        datasets={[]}
        onChange={update}
      />,
    );
    fireEvent.click(screen.getByText("Remove stage"));
    const graph = update.mock.calls[0]?.[0];
    expect(graph.version).toBe(2);
    expect(graph.nodes).toHaveLength(6);
    expect(graph.edges).toHaveLength(5);
  });
  it("reconnects stages in valid order", () => {
    const graph = template();
    graph.edges = [];
    const update = vi.fn();
    render(<NodeLibrary graph={graph} onChange={update} />);
    fireEvent.click(screen.getByText("Connect stages"));
    expect(update.mock.calls[0]?.[0].edges).toHaveLength(8);
  });
});

describe("Pix2pix controls", () => {
  it("selects pix2pix when choosing image translation", () => {
    const update = vi.fn();
    render(
      <Inspector
        graph={template()}
        selected="model"
        datasets={[]}
        onChange={update}
      />,
    );
    fireEvent.change(screen.getByLabelText("Learning task"), {
      target: { value: "image_translation" },
    });
    expect(
      update.mock.calls[0]?.[0].nodes.find(
        (n: { id: string }) => n.id === "model",
      ).params,
    ).toMatchObject({
      task: "image_translation",
      algorithm: "pix2pix",
    });
  });
  it("keeps input and output channel choices independent", () => {
    const update = vi.fn();
    render(
      <Inspector
        graph={template(undefined, "image_translation")}
        selected="preprocess"
        datasets={[]}
        onChange={update}
      />,
    );
    fireEvent.change(screen.getByLabelText("Input image channels"), {
      target: { value: "1" },
    });
    expect(
      update.mock.calls[0]?.[0].nodes.find(
        (n: { id: string }) => n.id === "preprocess",
      ).params,
    ).toMatchObject({
      input_channels: 1,
      output_channels: 3,
    });
  });
});

it("matches persisted graphs with omitted defaults and different object key order", () => {
  const graph = template();
  const legacy = {
    ...graph,
    nodes: graph.nodes.map((node) => ({ ...node, params: {} })),
  };
  expect(graphFingerprint(legacy)).toBe(graphFingerprint(graph));
  legacy.nodes[0]!.params = { input_half: "right" };
  expect(graphFingerprint(legacy)).not.toBe(graphFingerprint(graph));
});

it("exposes unlabeled task controls and their compatible algorithms", () => {
  const graph = template();
  const model = graph.nodes.find((node) => node.kind === "model")!;
  model.params = { ...model.params, task: "clustering", algorithm: "kmeans" };
  const update = vi.fn();
  render(
    <Inspector
      graph={graph}
      selected="model"
      datasets={[]}
      onChange={update}
    />,
  );
  expect(screen.getByRole("option", { name: "Kmeans" })).toBeInTheDocument();
  expect(
    screen.queryByRole("option", { name: "Linear regression" }),
  ).toBeNull();
  fireEvent.change(screen.getByLabelText("Number of clusters"), {
    target: { value: "4" },
  });
  expect(
    update.mock.calls[0]?.[0].nodes.find(
      (node: { id: string }) => node.id === "model",
    ).params.n_clusters,
  ).toBe(4);
  expect(screen.getByText(/No target is required/)).toBeInTheDocument();
});

it("keeps chronological splitting explicit for forecasting", () => {
  const graph = template(undefined, "forecasting");
  const update = vi.fn();
  render(
    <Inspector
      graph={graph}
      selected="split"
      datasets={[]}
      onChange={update}
    />,
  );
  expect(screen.getByLabelText("Split strategy")).toHaveValue("chronological");
  fireEvent.change(screen.getByLabelText("Split strategy"), {
    target: { value: "random" },
  });
  expect(
    update.mock.calls[0]?.[0].nodes.find(
      (node: { kind: string }) => node.kind === "split",
    ).params.strategy,
  ).toBe("random");
});

it("matches API snapshots with an explicit default split strategy", () => {
  const local = template();
  const saved = structuredClone(local);
  saved.nodes.find((node) => node.kind === "split")!.params.strategy = "random";
  expect(graphFingerprint(local)).toBe(graphFingerprint(saved));
});
