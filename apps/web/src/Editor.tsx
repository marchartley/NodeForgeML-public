import modelCatalog from "./modelCatalog.json" with { type: "json" };
import { t } from "./i18n";
import { useTranslation } from "react-i18next";
import { PortSlot } from "./PortSlot";
import { CheckpointControls } from "./CheckpointControls";
import { ScriptControls } from "./ScriptControls";
import { parseScript } from "./scriptContract";
import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ReactFlow,
  Background,
  Controls,
  MiniMap,
  applyNodeChanges,
  applyEdgeChanges,
  Panel,
  type Edge,
  type Node,
  type NodeProps,
  type Connection,
} from "@xyflow/react";
import {
  Database,
  Shuffle,
  SlidersHorizontal,
  BrainCircuit,
  ChartNoAxesCombined,
  Check,
  LoaderCircle,
  Trash2,
  Link2,
  Plus,
  ArrowRightLeft,
  Undo2,
  Code2,
} from "lucide-react";
import type { Dataset, Graph, Kind, Params, Run, Task } from "./types";
import {
  isImageTask,
  connectStages,
  defaults,
  kinds,
  pretty,
  stagePosition,
  titles,
  trainingOnly,
  upgradeGraph,
} from "./types";
import "@xyflow/react/dist/style.css";
import {
  canConnect,
  connectGraph,
  getPorts,
  sourceFor,
  type Definition,
} from "./ports";
import { EditableDatasetName } from "./EditableDatasetName";
import { ImageDatasetControls, ImagePreprocessControls } from "./ImageControls";
type StageNode = Node<
  {
    kind: Kind;
    params: Params;
    datasetName?: string;
    dataset?: Dataset;
    renameDataset?: (id: string, name: string) => Promise<Dataset>;
    state?: string;
    imageTask?: boolean;
    ports: Definition;
    compatible?: boolean;
    legacy: boolean;
  },
  "stage"
>;
const icons = {
  script: Code2,
  dataset: Database,
  extract: ArrowRightLeft,
  denormalize: Undo2,
  split: Shuffle,
  preprocess: SlidersHorizontal,
  model: BrainCircuit,
  evaluate: ChartNoAxesCombined,
};
function Stage({ data, selected }: NodeProps<StageNode>) {
  useTranslation();
  const Icon = icons[data.kind];
  const images = data.imageTask;
  let detail: string;
  if (data.kind === "dataset")
    detail = data.datasetName || t("editor.select_a_dataset");
  else if (data.kind === "split")
    detail = t("editor.split_ratio_summary", {
      value1: Math.round((1 - (data.params.test_size ?? 0.2)) * 100),
      value2: Math.round((data.params.test_size ?? 0.2) * 100),
    });
  else if (data.kind === "preprocess")
    detail = images
      ? t("editor.image_normalization_summary")
      : t("editor.tabular_normalization_summary", {
          value1: data.params.scale ? t("editor.scale") : "",
        });
  else if (data.kind === "model")
    detail = pretty(data.params.algorithm || "random_forest");
  else if (data.kind === "script") {
    try {
      detail = parseScript(data.params.source || "").name;
    } catch {
      detail = t("editor.script_node_summary");
    }
  } else if (data.kind === "extract")
    detail = data.params.target || t("editor.extractor_target_placeholder");
  else if (data.kind === "denormalize")
    detail = t("editor.inverse_of_linked_normalization");
  else detail = t("editor.connected_prediction_metrics");
  return (
    <div
      className={`stage ${data.kind} ${selected ? "selected" : ""} ${data.state || ""} ${data.compatible ? "compatible-target" : ""}`}
    >
      {data.legacy && data.kind !== "dataset" && (
        <PortSlot
          legacy
          kind={data.kind}
          port={{ name: "data", type: "paired_data", required: true }}
          direction="inputs"
        />
      )}
      <div className="stage-eyebrow">
        <span>
          {data.kind === "dataset"
            ? t("editor.source")
            : data.kind === "evaluate"
              ? t("editor.output")
              : t("editor.transform")}
        </span>
        {data.state === "completed" ? (
          <Check size={13} />
        ) : data.state === "running" ? (
          <LoaderCircle size={13} className="spin" />
        ) : (
          <span className="stage-dot" />
        )}
      </div>
      <div className="stage-title">
        <span className="stage-icon">
          <Icon size={18} />
        </span>
        {titles[data.kind]}
      </div>
      <div className="stage-detail">
        {data.kind === "dataset" && data.dataset && data.renameDataset ? (
          <EditableDatasetName
            dataset={data.dataset}
            onRename={data.renameDataset}
          />
        ) : (
          detail
        )}
      </div>
      <div className="stage-foot">
        {data.kind === "model"
          ? pretty(data.params.task || "")
          : data.kind === "dataset"
            ? images
              ? data.params.pairing_layout === "side_by_side"
                ? t("editor.image_pair_half_summary", {
                    value1: pretty(data.params.input_half || "left"),
                  })
                : t("editor.paired_input_output_folders")
              : data.params.target
                ? t("editor.extractor_target_summary", {
                    value1: data.params.target,
                  })
                : t("editor.no_target_selected")
            : data.kind === "split"
              ? t("editor.split_seed_summary", {
                  value1: data.params.seed,
                })
              : data.kind === "preprocess"
                ? images
                  ? t("editor.aligned_image_transforms")
                  : t("editor.normalization_fit_scope")
                : t("editor.export_model_predictions")}
      </div>
      {!data.legacy && (
        <div className="port-columns">
          {(["inputs", "outputs"] as const).map((direction) => (
            <div key={direction} className={direction}>
              {data.ports[direction].map((port) => (
                <PortSlot
                  key={port.name}
                  kind={data.kind}
                  port={port}
                  direction={direction}
                />
              ))}
            </div>
          ))}
        </div>
      )}
      {data.compatible && (
        <span className="compatible-label">
          {t("editor.compatible_connection")}
        </span>
      )}
      {data.legacy && data.kind !== "evaluate" && (
        <PortSlot
          legacy
          kind={data.kind}
          port={{
            name: "data",
            type: data.kind === "dataset" ? "dataset" : "paired_data",
            required: false,
          }}
          direction="outputs"
        />
      )}
    </div>
  );
}
const nodeTypes = { stage: memo(Stage) };
const fitViewOptions = { padding: 0.2 };
export function Editor({
  graph,
  onChange,
  datasets,
  selected,
  onSelect,
  run,
  onRenameDataset,
}: {
  graph: Graph;
  onChange: (graph: Graph) => void;
  datasets: Dataset[];
  selected: string | null;
  onSelect: (id: string | null, configure?: boolean) => void;
  run: Run | null;
  onRenameDataset: (id: string, name: string) => Promise<Dataset>;
}) {
  const { i18n: editorI18n } = useTranslation();
  const [connection, setConnection] = useState<{
    nodeId: string;
    handleId: string | null;
    type: "source" | "target";
  } | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<string | null>(null);
  const reconnecting = useRef<string | undefined>(undefined);
  const viewNodes = useMemo<StageNode[]>(
    () =>
      graph.nodes.map((node) => ({
        id: node.id,
        type: "stage",
        position: node.position,
        selected: node.id === selected,
        ariaLabel: t("editor.stage_selection_label", {
          value1: titles[node.kind],
          lng: editorI18n.language,
        }),
        data: {
          imageTask: graph.nodes.some(
            (n) => n.kind === "model" && isImageTask(n.params.task),
          ),
          compatible: connection
            ? connection.type === "source"
              ? getPorts(node).inputs.some((port) =>
                  canConnect(
                    graph,
                    connection.nodeId,
                    connection.handleId,
                    node.id,
                    port.name,
                    {
                      replaceExisting: true,
                      reconnectingEdgeId: reconnecting.current,
                    },
                  ),
                )
              : getPorts(node).outputs.some((port) =>
                  canConnect(
                    graph,
                    node.id,
                    port.name,
                    connection.nodeId,
                    connection.handleId,
                    {
                      replaceExisting: true,
                      reconnectingEdgeId: reconnecting.current,
                    },
                  ),
                )
            : false,
          kind: node.kind,
          ports: getPorts(node),
          legacy: graph.version !== 2,
          params: node.params,
          datasetName: datasets.find((d) => d.id === node.params.dataset_id)
            ?.name,
          state: run?.node_states[node.id],
          dataset: datasets.find((d) => d.id === node.params.dataset_id),
          renameDataset: onRenameDataset,
        },
      })),
    [
      graph,
      connection,
      datasets,
      selected,
      run,
      onRenameDataset,
      editorI18n.language,
    ],
  );
  const viewEdges = useMemo(
    () =>
      graph.edges.map((edge) => ({
        ...edge,
        type: "bezier",
        reconnectable: edge.id === selectedEdge,
        animated: run?.status === "running",
        ariaLabel: t("flow.edge_label", {
          source: edge.source,
          target: edge.target,
          lng: editorI18n.language,
        }),
        style: { stroke: "#8279be", strokeWidth: 2 },
      })),
    [graph.edges, run?.status, editorI18n.language, selectedEdge],
  );
  const [nodes, setNodes] = useState<StageNode[]>(viewNodes);
  const [edges, setEdges] = useState<Edge[]>(viewEdges);
  useEffect(() => {
    setNodes((previous) =>
      viewNodes.map((view) => {
        const existing = previous.find((node) => node.id === view.id);
        return {
          ...existing,
          ...view,
          position: existing?.dragging ? existing.position : view.position,
        };
      }),
    );
  }, [viewNodes]);
  useEffect(() => {
    setEdges((previous) =>
      viewEdges.map((view) => ({
        ...view,
        selected:
          previous.find((edge) => edge.id === view.id)?.selected || false,
      })),
    );
  }, [viewEdges]);
  const commitPositions = useCallback(
    (moved: StageNode[]) => {
      const positions = new Map(moved.map((node) => [node.id, node.position]));
      const changed = graph.nodes.some((node) => {
        const position = positions.get(node.id);
        return (
          position &&
          (position.x !== node.position.x || position.y !== node.position.y)
        );
      });
      if (changed)
        onChange({
          ...graph,
          nodes: graph.nodes.map((node) => ({
            ...node,
            position: positions.get(node.id) || node.position,
          })),
        });
    },
    [graph, onChange],
  );
  const connect = useCallback(
    (connection: Connection, edgeId?: string) => {
      const next = connectGraph(graph, connection, edgeId);
      if (next) onChange(next);
    },
    [graph, onChange],
  );
  const selectedLink = graph.edges.find((edge) => edge.id === selectedEdge);
  return (
    <ReactFlow
      nodes={nodes}
      edges={edges}
      nodeTypes={nodeTypes}
      ariaLabelConfig={{
        "node.a11yDescription.default": t("flow.node_description"),
        "node.a11yDescription.keyboardDisabled": t(
          "flow.node_description_keyboard",
        ),
        "node.a11yDescription.ariaLiveMessage": ({ direction, x, y }) =>
          t("flow.node_moved", { direction: pretty(direction), x, y }),
        "edge.a11yDescription.default": t("flow.edge_description"),
        "controls.ariaLabel": t("flow.controls"),
        "controls.zoomIn.ariaLabel": t("flow.zoom_in"),
        "controls.zoomOut.ariaLabel": t("flow.zoom_out"),
        "controls.fitView.ariaLabel": t("flow.fit_view"),
        "controls.interactive.ariaLabel": t("flow.interactivity"),
        "minimap.ariaLabel": t("flow.minimap"),
        "handle.ariaLabel": t("flow.handle"),
      }}
      onConnect={(connection) => connect(connection)}
      onReconnect={(edge, connection) => connect(connection, edge.id)}
      onReconnectStart={(_event, edge, handleType) => {
        reconnecting.current = edge.id;
        setConnection({
          nodeId: handleType === "target" ? edge.source : edge.target,
          handleId:
            (handleType === "target" ? edge.sourceHandle : edge.targetHandle) ||
            null,
          type: handleType === "target" ? "source" : "target",
        });
      }}
      onReconnectEnd={() => {
        reconnecting.current = undefined;
        setConnection(null);
      }}
      onConnectStart={(_event, params) => {
        if (params.nodeId && params.handleType)
          setConnection({
            nodeId: params.nodeId,
            handleId: params.handleId,
            type: params.handleType,
          });
      }}
      onConnectEnd={() => setConnection(null)}
      onNodesChange={(changes) => {
        setNodes((previous) => applyNodeChanges(changes, previous));
        const selection = changes.find(
          (change) => change.type === "select" && change.selected,
        );
        if (selection?.type === "select") onSelect(selection.id, false);
        const removed = new Set(
          changes
            .filter((change) => change.type === "remove")
            .map((change) => change.id),
        );
        if (removed.size)
          onChange({
            ...graph,
            nodes: graph.nodes.filter((node) => !removed.has(node.id)),
            edges: graph.edges.filter(
              (edge) => !removed.has(edge.source) && !removed.has(edge.target),
            ),
          });
      }}
      onNodeDragStop={(_event, node, moved) =>
        commitPositions([...moved, node])
      }
      onSelectionDragStop={(_event, moved) => commitPositions(moved)}
      onEdgesChange={(changes) => {
        setEdges((previous) => applyEdgeChanges(changes, previous));
        const removed = new Set(
          changes
            .filter((change) => change.type === "remove")
            .map((change) => change.id),
        );
        if (removed.size) {
          onChange({
            ...graph,
            edges: graph.edges.filter((edge) => !removed.has(edge.id)),
          });
          if (selectedEdge && removed.has(selectedEdge)) setSelectedEdge(null);
        }
      }}
      onEdgeClick={(_event, edge) => {
        setSelectedEdge(edge.id);
        onSelect(null);
      }}
      onNodeClick={(_event, node) => {
        setSelectedEdge(null);
        onSelect(node.id);
      }}
      onPaneClick={() => {
        setSelectedEdge(null);
        onSelect(null);
      }}
      fitView
      fitViewOptions={fitViewOptions}
      minZoom={0.3}
      maxZoom={1.8}
      deleteKeyCode={[
        t("editor.delete_selection_backspace_key"),
        t("editor.delete_selection_key"),
      ]}
      colorMode="dark"
      proOptions={{ hideAttribution: false }}
    >
      {selectedLink && (
        <Panel position="top-center">
          <div className="link-actions nodrag nopan">
            <span>
              {selectedLink.source}
              {t("editor.link_direction_separator")}
              {selectedLink.target}
            </span>
            <button
              className="button secondary compact"
              onClick={() => {
                onChange({
                  ...graph,
                  edges: graph.edges.filter(
                    (edge) => edge.id !== selectedLink.id,
                  ),
                });
                setSelectedEdge(null);
              }}
            >
              {t("editor.remove_connection")}
            </button>
          </div>
        </Panel>
      )}
      <Background color="#363440" gap={24} size={1} />
      <Controls showInteractive={false} />
      <MiniMap
        nodeColor={(node) =>
          node.data.kind === "dataset"
            ? "#4cae9d"
            : node.data.kind === "evaluate"
              ? "#d0a35d"
              : "#9381de"
        }
        maskColor="rgba(17,18,24,.7)"
      />
    </ReactFlow>
  );
}
export function NodeLibrary({
  graph,
  onChange,
}: {
  graph: Graph;
  onChange: (graph: Graph) => void;
}) {
  useTranslation();
  if (graph.version !== 2)
    return (
      <div className="node-library">
        <button onClick={() => onChange(upgradeGraph(graph))}>
          {t("editor.upgrade_to_typed_graph")}
        </button>
        <p>{t("editor.legacy_upgrade_hint")}</p>
      </div>
    );
  return (
    <div className="node-library">
      <div className="section-label">{t("editor.add_a_node")}</div>
      {kinds.map((kind) => {
        const Icon = icons[kind];
        return (
          <button
            key={kind}
            onClick={() =>
              onChange({
                ...graph,
                nodes: [
                  ...graph.nodes,
                  {
                    id: crypto.randomUUID(),
                    kind,
                    position: stagePosition(kind),
                    params: { ...defaults[kind] },
                  },
                ],
              })
            }
          >
            <Icon size={15} />
            <span>{titles[kind]}</span>
            <Plus size={13} />
          </button>
        );
      })}
      <button
        className="connect-stages"
        onClick={() => onChange(connectStages(graph))}
      >
        <Link2 size={15} />
        {t("editor.connect_stages")}
      </button>
      <button
        className="connect-stages"
        onClick={() => onChange(trainingOnly(graph))}
      >
        {t("editor.training_only")}
      </button>
      <p>{t("editor.optional_stages_hint")}</p>
    </div>
  );
}
export function Inspector({
  graph,
  selected,
  datasets,
  onChange,
}: {
  graph: Graph;
  selected: string | null;
  datasets: Dataset[];
  onChange: (graph: Graph) => void;
}) {
  useTranslation();
  const node = graph.nodes.find((n) => n.id === selected);
  if (!node)
    return (
      <div className="inspector-empty">
        <SlidersHorizontal size={28} />
        <h3>{t("editor.stage_library_title")}</h3>
        <p>{t("editor.stage_configuration_empty")}</p>
        <div className="tip">{t("editor.stage_configuration_hint")}</div>
      </div>
    );
  const Icon = icons[node.kind];
  const params = node.params;
  const update = (patch: Params) =>
    onChange({
      ...graph,
      nodes: graph.nodes.map((n) =>
        n.id === node.id ? { ...n, params: { ...n.params, ...patch } } : n,
      ),
    });
  const source = sourceFor(graph, node.id);
  const dataset = datasets.find((d) => d.id === source?.params.dataset_id);
  const imageTask =
    dataset?.type === "images" ||
    graph.nodes.some((n) => n.kind === "model" && isImageTask(n.params.task));
  const number = (
    label: string,
    key:
      | "seed"
      | "history"
      | "horizon"
      | "n_clusters"
      | "n_components"
      | "n_neighbors"
      | "alpha"
      | "quantile"
      | "contamination"
      | "eps"
      | "min_samples"
      | "n_estimators"
      | "max_depth"
      | "c"
      | "epochs"
      | "batch_size"
      | "learning_rate"
      | "l1_weight",
    min: number,
    max: number,
    step = 1,
  ) => (
    <label>
      {label}
      <input
        type="number"
        value={params[key] ?? defaults[node.kind][key] ?? 0}
        min={min}
        max={max}
        step={step}
        onChange={(e) => update({ [key]: Number(e.target.value) })}
      />
    </label>
  );
  const selectDataset = (id: string) => {
    const next = datasets.find((d) => d.id === id);
    const images = next?.type === "images";
    onChange({
      ...graph,
      nodes: graph.nodes.map((n) =>
        n.id === node.id
          ? {
              ...n,
              params: {
                ...defaults.dataset,
                dataset_id: id,
                ...(images
                  ? {
                      pairing_layout: "side_by_side",
                      input_dir: ".",
                      ...next?.image_config,
                    }
                  : {}),
              },
            }
          : graph.version === 2 &&
              n.kind === "extract" &&
              sourceFor(graph, n.id)?.id === node.id
            ? {
                ...n,
                params: {
                  ...defaults.extract,
                  dataset_id: id,
                  ...(images
                    ? {
                        pairing_layout: "side_by_side" as const,
                        input_dir: ".",
                        ...next?.image_config,
                      }
                    : {}),
                },
              }
            : graph.version !== 2 && n.kind === "model"
              ? {
                  ...n,
                  params: {
                    ...n.params,
                    task: images
                      ? "image_translation"
                      : isImageTask(n.params.task)
                        ? "classification"
                        : n.params.task || "classification",
                    algorithm: images
                      ? "pix2pix"
                      : n.params.algorithm === "pix2pix"
                        ? "random_forest"
                        : n.params.algorithm || "random_forest",
                  },
                }
              : n,
      ),
    });
  };
  return (
    <div className="inspector-content">
      <div className={`inspector-icon ${node.kind}`}>
        <Icon size={22} />
      </div>
      <h3>{titles[node.kind]}</h3>
      <p className="muted">{node.id}</p>
      {(node.kind === "dataset" || node.kind === "extract") && (
        <>
          {node.kind === "dataset" && (
            <label>
              {t("editor.dataset")}
              <select
                value={params.dataset_id}
                onChange={(e) => selectDataset(e.target.value)}
              >
                <option value="">{t("editor.select_a_dataset")}</option>
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name}
                    {d.type === "images" ? t("editor.image_count_suffix") : ""}
                  </option>
                ))}
              </select>
            </label>
          )}
          {(node.kind === "extract" || graph.version !== 2) &&
            (dataset?.type === "images" ? (
              <ImageDatasetControls
                dataset={dataset}
                params={params}
                update={update}
              />
            ) : (
              <>
                <label>
                  {t("editor.target_column")}
                  <select
                    value={params.target}
                    onChange={(e) =>
                      update({
                        target: e.target.value,
                        features: (params.features || []).filter(
                          (f) => f !== e.target.value,
                        ),
                      })
                    }
                  >
                    <option value="">{t("families.no_target")}</option>
                    {dataset?.columns.map((c) => (
                      <option key={c.name} value={c.name}>
                        {c.name}
                        {t("editor.feature_detail_separator")}
                        {pretty(c.type)}
                      </option>
                    ))}
                  </select>
                </label>
                {dataset && (
                  <>
                    <div className="field-heading">
                      {t("editor.feature_columns")}{" "}
                      <small>
                        {params.features?.length ||
                          t("editor.all_columns_option")}
                      </small>
                    </div>
                    <p className="field-hint">
                      {t("editor.feature_selection_hint")}
                    </p>
                    <div className="feature-options">
                      {dataset.columns
                        .filter((c) => c.name !== params.target)
                        .map((c) => (
                          <label className="check" key={c.name}>
                            <input
                              type="checkbox"
                              checked={
                                params.features?.includes(c.name) || false
                              }
                              onChange={(e) =>
                                update({
                                  features: e.target.checked
                                    ? [...(params.features || []), c.name]
                                    : params.features?.filter(
                                        (f) => f !== c.name,
                                      ),
                                })
                              }
                            />
                            <span>{c.name}</span>
                            <small>
                              {c.type === "numeric"
                                ? "123"
                                : t("editor.categorical_type_marker")}
                            </small>
                          </label>
                        ))}
                    </div>
                    <div className="tip">
                      {dataset.rows.toLocaleString()}
                      {t("editor.row_count_suffix")} {dataset.columns.length}
                      {t("editor.column_count_suffix")}
                    </div>
                  </>
                )}
              </>
            ))}
        </>
      )}
      {node.kind === "split" && (
        <>
          <label>
            {t("forecasting.split_strategy")}
            <select
              value={params.strategy || "random"}
              onChange={(e) =>
                update({
                  strategy: e.target.value as Params["strategy"],
                  stratify:
                    e.target.value === "chronological"
                      ? false
                      : params.stratify,
                })
              }
            >
              <option value="random">{t("forecasting.random")}</option>
              <option value="chronological">
                {t("forecasting.chronological")}
              </option>
            </select>
          </label>
          <label>
            {t("editor.test_partition")}{" "}
            <strong>
              {Math.round((params.test_size ?? 0.2) * 100)}
              {t("editor.split_percentage_unit")}
            </strong>
            <input
              type="range"
              min="0.1"
              max="0.5"
              step="0.05"
              value={params.test_size}
              onChange={(e) => update({ test_size: Number(e.target.value) })}
            />
          </label>
          <div className="split-bar">
            <span
              style={{ width: `${(1 - (params.test_size ?? 0.2)) * 100}%` }}
            />
          </div>
          <div className="split-caption">
            <span>
              {t("editor.split_training_prefix")}
              {imageTask ? "pairs" : "data"}
            </span>
            <span>
              {t("editor.split_testing_prefix")}
              {imageTask ? "pairs" : "data"}
            </span>
          </div>
          {number(t("editor.random_seed"), "seed", 0, 2147483647)}
          {imageTask ? (
            <div className="tip">{t("editor.paired_split_hint")}</div>
          ) : (
            <>
              <label className="check">
                <input
                  type="checkbox"
                  checked={params.stratify}
                  onChange={(e) => update({ stratify: e.target.checked })}
                />
                {t("editor.stratify_classification_classes")}
              </label>
              <p className="field-hint">{t("editor.stratification_hint")}</p>
            </>
          )}
        </>
      )}
      {node.kind === "preprocess" &&
        (imageTask ? (
          <ImagePreprocessControls params={params} update={update} />
        ) : (
          <>
            <label>
              {t("editor.scaling_method")}
              <select
                value={params.method || "standard"}
                onChange={(e) =>
                  update({ method: e.target.value as Params["method"] })
                }
              >
                <option value="standard">
                  {t("editor.scaling_standard_option")}
                </option>
                <option value="minmax">{t("editor.min_max")}</option>
              </select>
            </label>
            <label className="check">
              <input
                type="checkbox"
                checked={params.normalize_targets || false}
                onChange={(e) =>
                  update({ normalize_targets: e.target.checked })
                }
              />
              {t("editor.normalize_numeric_targets")}
            </label>
            <label>
              {t("editor.numeric_missing_values")}
              <select
                value={params.impute}
                onChange={(e) => update({ impute: e.target.value })}
              >
                <option value="median">
                  {t("editor.fill_with_training_median")}
                </option>
                <option value="mean">
                  {t("editor.fill_with_training_mean")}
                </option>
              </select>
            </label>
            <label className="check">
              <input
                type="checkbox"
                checked={params.scale}
                onChange={(e) => update({ scale: e.target.checked })}
              />
              {t("editor.standardize_numeric_features")}
            </label>
            <div className="tip">{t("editor.tabular_normalization_hint")}</div>
          </>
        ))}
      {node.kind === "model" && (
        <>
          <label>
            {t("editor.learning_task")}
            <select
              value={params.task}
              onChange={(e) =>
                update({
                  task: e.target.value as Task,
                  resume_checkpoint_id: "",
                  algorithm: modelCatalog[e.target.value as Task][0],
                })
              }
            >
              {(Object.keys(modelCatalog) as Task[]).map((task) => (
                <option key={task} value={task}>
                  {t(`families.task.${task}`)}
                </option>
              ))}
            </select>
          </label>
          <label>
            {t("editor.algorithm")}
            <select
              value={params.algorithm}
              onChange={(e) => update({ algorithm: e.target.value })}
            >
              {modelCatalog[params.task || "classification"].map(
                (algorithm) => (
                  <option key={algorithm} value={algorithm}>
                    {t(`families.algorithm.${algorithm}`)}
                  </option>
                ),
              )}
            </select>
          </label>
          {isImageTask(params.task) ? (
            <>
              <ImagePreprocessControls params={params} update={update} />
              <p className="field-hint">
                {t("editor.linked_image_settings_hint")}
              </p>
              <CheckpointControls params={params} update={update} />
              {number(t("editor.epochs"), "epochs", 1, 1000)}
              {number(t("editor.batch_size"), "batch_size", 1, 16)}
              {number(
                t("editor.learning_rate"),
                "learning_rate",
                0.000001,
                0.01,
                0.00001,
              )}
              {params.task === "image_translation" &&
                number(
                  t("editor.l1_reconstruction_weight"),
                  "l1_weight",
                  0,
                  1000,
                )}
              <label>
                {t("editor.base_filters")}
                <select
                  value={params.base_filters || 16}
                  onChange={(e) =>
                    update({
                      base_filters: Number(
                        e.target.value,
                      ) as Params["base_filters"],
                    })
                  }
                >
                  {[8, 16, 32, 64].map((n) => (
                    <option key={n} value={n}>
                      {n}
                      {n === 64
                        ? t("editor.original_capacity_suffix")
                        : n === 8
                          ? t("editor.fast_cpu_preset_suffix")
                          : ""}
                    </option>
                  ))}
                </select>
              </label>
              <div className="tip">
                {t(
                  params.task === "image_translation"
                    ? "editor.pix2pix_training_hint"
                    : params.task === "image_segmentation"
                      ? "image_tasks.segmentation_hint"
                      : "image_tasks.restoration_hint",
                )}
              </div>
            </>
          ) : (
            <>
              {params.task === "forecasting" && (
                <>
                  {number(t("forecasting.history"), "history", 1, 128)}
                  {number(t("forecasting.horizon"), "horizon", 1, 128)}
                  {number(t("families.alpha"), "alpha", 0.001, 1000, 0.1)}
                  <p className="field-hint">{t("forecasting.hint")}</p>
                </>
              )}
              {["clustering"].includes(params.task || "") &&
                !["dbscan"].includes(params.algorithm || "") &&
                number(t("families.n_clusters"), "n_clusters", 2, 100)}
              {params.task === "dimensionality_reduction" &&
                number(t("families.n_components"), "n_components", 1, 100)}
              {["knn", "nearest_neighbors", "text_retrieval"].includes(
                params.algorithm || "",
              ) && number(t("families.n_neighbors"), "n_neighbors", 1, 100)}
              {["ridge", "lasso", "elastic_net", "tfidf_naive_bayes"].includes(
                params.algorithm || "",
              ) && number(t("families.alpha"), "alpha", 0.001, 1000, 0.1)}
              {params.algorithm === "quantile" &&
                number(t("families.quantile"), "quantile", 0.01, 0.99, 0.01)}
              {params.task === "anomaly_detection" &&
                number(
                  t("families.contamination"),
                  "contamination",
                  0.001,
                  0.5,
                  0.01,
                )}
              {params.algorithm === "dbscan" && (
                <>
                  {number(t("families.eps"), "eps", 0.001, 1000, 0.1)}
                  {number(t("families.min_samples"), "min_samples", 2, 1000)}
                </>
              )}
              {params.algorithm === "mlp" &&
                number(t("editor.epochs"), "epochs", 1, 1000)}
              {["text_classification", "retrieval"].includes(
                params.task || "",
              ) && <p className="field-hint">{t("families.text_hint")}</p>}
              {["dbscan", "agglomerative"].includes(params.algorithm || "") && (
                <p className="field-hint">{t("families.assignment_hint")}</p>
              )}
              {params.task &&
                [
                  "clustering",
                  "anomaly_detection",
                  "dimensionality_reduction",
                  "retrieval",
                ].includes(params.task) && (
                  <p className="field-hint">{t("families.unlabeled_hint")}</p>
                )}
              {[
                "random_forest",
                "gradient_boosting",
                "quantile",
                "isolation_forest",
              ].includes(params.algorithm || "") &&
                number(t("editor.number_of_trees"), "n_estimators", 10, 300)}
              {["random_forest", "decision_tree"].includes(
                params.algorithm || "",
              ) && number(t("editor.maximum_tree_depth"), "max_depth", 1, 30)}
              {["logistic_regression", "tfidf_logistic", "svm", "svr"].includes(
                params.algorithm || "",
              ) && number(t("editor.regularization_c"), "c", 0.001, 1000, 0.1)}
              <div className="tip">{t("editor.split_seed_hint")}</div>
            </>
          )}
        </>
      )}
      {node.kind === "script" && (
        <ScriptControls params={node.params} update={update} />
      )}
      {node.kind === "denormalize" && (
        <div className="tip">{t("editor.denormalization_hint")}</div>
      )}
      {node.kind === "evaluate" && (
        <>
          <div className="tip">
            {imageTask
              ? t("editor.image_evaluation_summary")
              : t("editor.tabular_evaluation_hint")}
          </div>
          <p className="field-hint">{t("editor.image_evaluation_hint")}</p>
        </>
      )}
      <button
        className="danger subtle inspector-delete"
        onClick={() =>
          onChange({
            ...graph,
            nodes: graph.nodes.filter((n) => n.id !== node.id),
            edges: graph.edges.filter(
              (e) => e.source !== node.id && e.target !== node.id,
            ),
          })
        }
      >
        <Trash2 size={14} />
        {t("editor.remove_stage")}
      </button>
    </div>
  );
}
