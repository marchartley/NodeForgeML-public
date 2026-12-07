import type { Evaluation } from "./EvaluationResults";
import modelCatalog from "./modelCatalog.json" with { type: "json" };
import { t, i18n } from "./i18n";
import { defaultScript } from "./scriptContract";
export type Kind =
  | "dataset"
  | "extract"
  | "split"
  | "preprocess"
  | "denormalize"
  | "model"
  | "evaluate"
  | "script";
export type Task =
  | "classification"
  | "regression"
  | "clustering"
  | "anomaly_detection"
  | "dimensionality_reduction"
  | "retrieval"
  | "text_classification"
  | "image_segmentation"
  | "image_restoration"
  | "forecasting"
  | "image_translation";
export function isImageTask(task?: string): boolean {
  return [
    "image_translation",
    "image_segmentation",
    "image_restoration",
  ].includes(task || "");
}
export type Params = {
  checkpoint_interval?: number;
  resume_checkpoint_id?: string;
  source?: string;
  timeout_seconds?: number;
  dataset_id?: string;
  pairing_layout?: "folders" | "side_by_side";
  input_half?: "left" | "right";
  input_dir?: string;
  output_dir?: string;
  target?: string;
  features?: string[];
  test_size?: number;
  seed?: number;
  strategy?: "random" | "chronological";
  stratify?: boolean;
  impute?: string;
  scale?: boolean;
  method?: "standard" | "minmax";
  normalize_targets?: boolean;
  pixel_normalized?: boolean;
  task?: Task;
  algorithm?: string;
  history?: number;
  horizon?: number;
  n_clusters?: number;
  n_components?: number;
  n_neighbors?: number;
  alpha?: number;
  quantile?: number;
  contamination?: number;
  eps?: number;
  min_samples?: number;
  n_estimators?: number;
  max_depth?: number;
  c?: number;
  image_size?: 64 | 128 | 256;
  input_channels?: 1 | 3;
  output_channels?: 1 | 3;
  output_interpolation?: "bicubic" | "nearest";
  horizontal_flip?: boolean;
  epochs?: number;
  batch_size?: number;
  learning_rate?: number;
  l1_weight?: number;
  base_filters?: 8 | 16 | 32 | 64;
  device?: "cpu" | "cuda" | "auto";
};
export interface GraphNode {
  id: string;
  kind: Kind;
  position: {
    x: number;
    y: number;
  };
  params: Params;
}
export interface Graph {
  version?: 1 | 2;
  nodes: GraphNode[];
  edges: {
    id: string;
    source: string;
    target: string;
    sourceHandle?: string | null;
    targetHandle?: string | null;
  }[];
}
export interface SavedPipeline {
  revision?: number;
  revision_sha256?: string;
  id: string;
  name: string;
  description: string;
  graph: Graph;
  created_at: string;
  updated_at: string;
}
export interface ImageFile {
  index: number;
  path: string;
  width: number;
  height: number;
  mode: string;
  sha256?: string;
}
export interface ImageUploadOptions {
  pairing_layout?: "side_by_side" | "folders";
  input_half?: "left" | "right";
  paths?: string[];
  name?: string;
}
export interface ImagePathInput {
  name: string;
  pairing_layout: "side_by_side" | "folders";
  input_half: "left" | "right";
  path: string;
  input_path: string;
  output_path: string;
}
export interface Dataset {
  source_mode?: "upload" | "path";
  source_paths?: Record<string, string>;
  fingerprint_method?: "content_sha256" | "file_metadata";
  image_config?: Pick<
    Params,
    "pairing_layout" | "input_half" | "input_dir" | "output_dir"
  >;
  type?: "images";
  images?: ImageFile[];
  folders?: string[];
  id: string;
  name: string;
  rows: number;
  size_bytes: number;
  sha256: string;
  created_at: string;
  columns: {
    name: string;
    type: "numeric" | "categorical";
    missing: number;
    unique: number;
  }[];
  preview: Record<string, string | number | null>[];
}
export interface Validation {
  valid: boolean;
  errors: string[];
  order: string[];
}
export interface CatalogItem {
  kind: Kind;
  title: string;
  description: string;
  input: string | null;
  output: string | null;
  defaults: Params;
}
export interface Run {
  id: string;
  pipeline_id: string;
  pipeline_name: string;
  dataset: {
    id: string;
    name: string;
    sha256: string;
    name_at_run?: string;
  };
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  cancel_requested: boolean;
  error: string | null;
  metrics: Record<string, number | null>;
  node_states: Record<string, string>;
  artifacts: string[];
  versions: Record<string, string>;
  training?: {
    epoch: number;
    epochs: number;
    batch: number;
    batches: number;
    device: string;
    history: LossPoint[];
  };
  snapshot?: Graph;
  logs?: {
    time: string;
    message: string;
  }[];
  result?: {
    evaluation?: Evaluation;
    evaluation_units?: string;
    task: Task;
    evaluation_scope?: "training" | "testing" | "not_evaluated";
    output_node?: string;
    algorithm: string;
    target: string;
    features: string[];
    train_rows: number;
    test_rows: number;
    seed: number;
    duration_seconds: number;
    warnings: string[];
    labels?: string[];
    confusion_matrix?: number[][];
    classification_report?: Record<string, unknown>;
    predictions: Record<string, string | number | null>[];
    image_previews?: {
      name: string;
      artifact: string;
    }[];
    channel_metrics?: Record<string, string | number | null>[];
    loss_history?: LossPoint[];
    image_size?: number;
    device?: string;
    feature_importance?: {
      feature: string;
      importance: number;
    }[];
  } | null;
}
export interface LossPoint {
  epoch: number;
  generator: number;
  discriminator: number;
  l1: number;
  adversarial: number;
}
export const kinds: Kind[] = [
  "script",
  "dataset",
  "extract",
  "split",
  "preprocess",
  "denormalize",
  "model",
  "evaluate",
];
export const titles: Record<Kind, string> = {
  get dataset() {
    return t("types.data_source");
  },
  get extract() {
    return t("types.target_extractor");
  },
  get denormalize() {
    return t("types.de_normalization");
  },
  get script() {
    return t("types.python_script");
  },
  get split() {
    return t("types.train_test_split");
  },
  get preprocess() {
    return t("types.normalization");
  },
  get model() {
    return t("types.train_model");
  },
  get evaluate() {
    return t("types.evaluate");
  },
};
export const defaults: Record<Kind, Params> = {
  script: { source: defaultScript, timeout_seconds: 60 },
  dataset: {
    dataset_id: "",
    target: "",
    features: [],
    input_dir: "",
    output_dir: "",
    pairing_layout: "folders",
    input_half: "left",
  },
  extract: {
    dataset_id: "",
    target: "",
    features: [],
    input_dir: "",
    output_dir: "",
    pairing_layout: "folders",
    input_half: "left",
  },
  denormalize: {},
  split: { test_size: 0.2, seed: 42, stratify: true, strategy: "random" },
  preprocess: {
    impute: "median",
    scale: true,
    method: "standard",
    normalize_targets: false,
    pixel_normalized: true,
    image_size: 128,
    input_channels: 3,
    output_channels: 3,
    output_interpolation: "bicubic",
    horizontal_flip: true,
  },
  model: {
    checkpoint_interval: 1,
    resume_checkpoint_id: "",
    image_size: 128,
    input_channels: 3,
    output_channels: 3,
    task: "classification",
    algorithm: "random_forest",
    history: 8,
    horizon: 1,
    n_clusters: 3,
    n_components: 2,
    n_neighbors: 5,
    alpha: 1,
    quantile: 0.5,
    contamination: 0.1,
    eps: 0.5,
    min_samples: 5,
    n_estimators: 100,
    max_depth: 8,
    c: 1,
    epochs: 20,
    batch_size: 1,
    learning_rate: 0.0002,
    l1_weight: 100,
    base_filters: 16,
    device: "cpu",
  },
  evaluate: {},
};
export function stagePosition(kind: Kind) {
  const index = kinds.indexOf(kind);
  return { x: 60 + (index % 3) * 330, y: 60 + Math.floor(index / 3) * 330 };
}
export function template(
  dataset?: Dataset,
  task: Task = "classification",
): Graph {
  const specifications: [string, Kind, number, number][] = [
    ["dataset", "dataset", 30, 80],
    ["extract", "extract", 350, 80],
    ["split", "split", 670, 80],
    ["preprocess", "preprocess", 990, 0],
    ["test-normalization", "preprocess", 990, 350],
    ["model", "model", 1320, 100],
    ["evaluate", "evaluate", 1660, 100],
  ];
  const nodes = specifications.map(([id, kind, x, y]) => ({
    id,
    kind,
    position: { x, y },
    params: { ...defaults[kind] },
  }));
  if (dataset) {
    nodes[0]!.params.dataset_id = dataset.id;
    nodes[1]!.params = {
      ...defaults.extract,
      dataset_id: dataset.id,
      target: dataset.columns.some((c) => c.name === "target") ? "target" : "",
      ...(dataset.type === "images"
        ? {
            pairing_layout: "side_by_side" as const,
            input_dir: ".",
            ...dataset.image_config,
          }
        : {}),
    };
  }
  nodes[5]!.params.task =
    dataset?.type === "images" && !isImageTask(task)
      ? "image_translation"
      : task;
  if (nodes[5]!.params.task === "image_segmentation") {
    nodes
      .filter((node) => node.kind === "preprocess" || node.kind === "model")
      .forEach((node) => {
        node.params.output_channels = 1;
        if (node.kind === "preprocess")
          node.params.output_interpolation = "nearest";
      });
  }
  nodes[2]!.params.stratify = nodes[5]!.params.task === "classification";
  if (nodes[5]!.params.task === "forecasting")
    nodes[2]!.params.strategy = "chronological";
  nodes[5]!.params.algorithm =
    modelCatalog[nodes[5]!.params.task || "classification"][0];
  return connectStages({ version: 2, nodes, edges: [] });
}
export function connectStages(graph: Graph): Graph {
  const find = (kind: Kind) => graph.nodes.find((n) => n.kind === kind);
  const source = find("dataset"),
    extract = find("extract"),
    split = find("split"),
    normal = find("preprocess"),
    model = find("model"),
    evaluate = find("evaluate");
  const other = graph.nodes.find(
    (n) => n.kind === "preprocess" && n.id !== normal?.id,
  );
  const edges: Graph["edges"] = [];
  const link = (
    a: GraphNode | undefined,
    out: string,
    b: GraphNode | undefined,
    input: string,
  ) => {
    if (a && b)
      edges.push({
        id: `${a.id}-${out}-${b.id}-${input}`,
        source: a.id,
        sourceHandle: out,
        target: b.id,
        targetHandle: input,
      });
  };
  link(source, "data", extract, "data");
  if (split) link(extract, "pairs", split, "data");
  const trainSource = split || extract,
    trainPort = split ? "training" : "pairs";
  if (normal) {
    link(trainSource, trainPort, normal, "data");
    link(normal, "data", model, "training");
  } else link(trainSource, trainPort, model, "training");
  if (split) {
    if (other && normal) {
      link(split, "testing", other, "data");
      link(normal, "transform", other, "transform");
      link(other, "data", model, "testing");
    } else link(split, "testing", model, "testing");
  }
  if (split) link(model, "predictions", evaluate, "predictions");
  return { ...graph, version: 2, edges };
}
export function trainingOnly(graph: Graph): Graph {
  const nodes = graph.nodes.filter((n) =>
    ["dataset", "extract", "model"].includes(n.kind),
  );
  return connectStages({ ...graph, version: 2, nodes, edges: [] });
}
export function upgradeGraph(graph: Graph): Graph {
  const next = template();
  for (const node of next.nodes) {
    const previous = graph.nodes.find(
      (n) => n.kind === (node.kind === "extract" ? "dataset" : node.kind),
    );
    if (previous) node.params = { ...node.params, ...previous.params };
  }
  return next;
}
export const active = (run: Run) =>
  run.status === "queued" || run.status === "running";
export const pretty = (value: string) =>
  i18n.exists("terms." + value)
    ? t("terms." + value)
    : value.replaceAll("_", " ");
export const date = (value: string) =>
  new Date(value).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
// Compare saved graphs semantically across server defaults and JSON key ordering.
export function graphFingerprint(graph: Graph): string {
  return JSON.stringify(
    {
      ...graph,
      nodes: graph.nodes.map((node) => ({
        ...node,
        params: { ...defaults[node.kind], ...node.params },
      })),
    },
    (_key, value: unknown) =>
      value !== null && typeof value === "object" && !Array.isArray(value)
        ? Object.fromEntries(
            Object.entries(value).sort(([a], [b]) => a.localeCompare(b)),
          )
        : value,
  );
}
// Canvas layout is editable during a run; it does not alter the executable definition.
export function executionFingerprint(graph: Graph): string {
  return graphFingerprint({
    version: graph.version ?? 1,
    nodes: graph.nodes
      .map((node) => ({ ...node, position: { x: 0, y: 0 } }))
      .sort((a, b) => a.id.localeCompare(b.id)),
    edges: graph.edges
      .map((edge) => ({
        ...edge,
        id: "",
        sourceHandle: edge.sourceHandle ?? null,
        targetHandle: edge.targetHandle ?? null,
      }))
      .sort((a, b) =>
        JSON.stringify([
          a.source,
          a.sourceHandle,
          a.target,
          a.targetHandle,
        ]).localeCompare(
          JSON.stringify([b.source, b.sourceHandle, b.target, b.targetHandle]),
        ),
      ),
  });
}
