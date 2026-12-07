import { parseScript } from "./scriptContract";
import definitions from "./ports.json";
import type { Graph, GraphNode, Kind } from "./types";
export interface Port {
  name: string;
  type: string;
  required: boolean;
}
export interface Definition {
  inputs: Port[];
  outputs: Port[];
}
export const portDefinitions = definitions as Record<
  Exclude<Kind, "script">,
  Definition
>;
export const portColors: Record<string, string> = {
  dataset: "#82b6d4",
  paired_data: "#a99be9",
  features: "#83c9a4",
  targets: "#daa17f",
  normalization: "#d4bd6e",
  model: "#d89cc8",
  predictions: "#8dc6ca",
  metrics: "#c5cc82",
};
export function getPorts(node: Pick<GraphNode, "kind" | "params">): Definition {
  if (node.kind === "script") {
    try {
      return parseScript(node.params.source || "");
    } catch {
      return { inputs: [], outputs: [] };
    }
  }
  return portDefinitions[node.kind];
}
export function canConnect(
  graph: Graph,
  source: string,
  sourceHandle: string | null,
  target: string,
  targetHandle: string | null,
  options: {
    replaceExisting?: boolean;
    reconnectingEdgeId?: string;
  } = {},
): boolean {
  const edges = connectionEdges(graph, source, target, targetHandle, options);
  if (source === target) return false;
  const a = graph.nodes.find((n) => n.id === source),
    b = graph.nodes.find((n) => n.id === target);
  if (!a || !b) return false;
  if (graph.version !== 2) {
    const order = ["dataset", "split", "preprocess", "model", "evaluate"];
    return (
      order.indexOf(a.kind) >= 0 &&
      order.indexOf(b.kind) === order.indexOf(a.kind) + 1 &&
      !edges.some((edge) => edge.target === target || edge.source === source)
    );
  }
  const output = getPorts(a).outputs.find((p) => p.name === sourceHandle),
    input = getPorts(b).inputs.find((p) => p.name === targetHandle);
  if (!output || !input || output.type !== input.type) return false;
  if (
    b.kind === "denormalize" &&
    targetHandle === "transform" &&
    !["preprocess", "script"].includes(a.kind)
  )
    return false;
  if (edges.some((e) => e.target === target && e.targetHandle === targetHandle))
    return false;
  const seen = new Set<string>();
  const pending = [target];
  while (pending.length) {
    const id = pending.pop()!;
    if (id === source) return false;
    if (seen.has(id)) continue;
    seen.add(id);
    pending.push(...edges.filter((e) => e.source === id).map((e) => e.target));
  }
  return true;
}
function connectionEdges(
  graph: Graph,
  source: string,
  target: string,
  targetHandle: string | null,
  options: {
    replaceExisting?: boolean;
    reconnectingEdgeId?: string;
  },
) {
  return graph.edges.filter(
    (edge) =>
      edge.id !== options.reconnectingEdgeId &&
      !(
        options.replaceExisting &&
        ((edge.target === target &&
          (graph.version !== 2 || edge.targetHandle === targetHandle)) ||
          (graph.version !== 2 && edge.source === source))
      ),
  );
}
export function connectGraph(
  graph: Graph,
  connection: {
    source: string;
    target: string;
    sourceHandle: string | null;
    targetHandle: string | null;
  },
  reconnectingEdgeId?: string,
): Graph | null {
  const { source, target, sourceHandle, targetHandle } = connection;
  const options = { replaceExisting: true, reconnectingEdgeId };
  if (!canConnect(graph, source, sourceHandle, target, targetHandle, options))
    return null;
  const edges = connectionEdges(graph, source, target, targetHandle, options);
  return {
    ...graph,
    edges: [
      ...edges,
      { id: reconnectingEdgeId || crypto.randomUUID(), ...connection },
    ],
  };
}
export function sourceFor(graph: Graph, id: string): GraphNode | undefined {
  const seen = new Set<string>(),
    pending = [id];
  while (pending.length) {
    const current = pending.shift()!;
    if (seen.has(current)) continue;
    seen.add(current);
    const node = graph.nodes.find((n) => n.id === current);
    if (node?.kind === "dataset") return node;
    pending.push(
      ...graph.edges.filter((e) => e.target === current).map((e) => e.source),
    );
  }
  return undefined;
}
