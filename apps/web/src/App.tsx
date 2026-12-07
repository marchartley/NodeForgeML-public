import { ExampleGallery } from "./ExampleGallery";
import { t } from "./i18n";
import { useTranslation, Trans } from "react-i18next";
import { PipelineHistory } from "./PipelineHistory";
import { Models } from "./Models";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowDownToLine,
  ArrowUpFromLine,
  Check,
  ChevronDown,
  Database,
  FlaskConical,
  GitBranch,
  LoaderCircle,
  PanelRightClose,
  Play,
  Plus,
  Save,
  Trash2,
  Workflow,
  X,
} from "lucide-react";
import { api } from "./api";
import type { Dataset, Graph, Run, SavedPipeline, Validation } from "./types";
import { active, executionFingerprint, template } from "./types";
import { Editor, Inspector, NodeLibrary } from "./Editor";
import { Datasets } from "./Datasets";
import { RunDetail, Runs, Status } from "./Runs";
type Page = "examples" | "editor" | "datasets" | "runs" | "models";
const message = (error: unknown) =>
  error instanceof Error ? error.message : t("app.unknown_error");
function download(name: string, body: unknown) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(body, null, 2)], { type: "application/json" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  URL.revokeObjectURL(url);
}
export default function App() {
  useTranslation();
  const [page, setPage] = useState<Page>("editor");
  const [pipelines, setPipelines] = useState<SavedPipeline[]>([]);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [graph, setGraph] = useState<Graph>(() => template());
  const [pipelineId, setPipelineId] = useState<string | undefined>();
  const [name, setName] = useState(t("app.untitled_pipeline"));
  const [description, setDescription] = useState("");
  const [dirty, setDirty] = useState(false);
  const [selected, setSelected] = useState<string | null>("dataset");
  const [currentRun, setCurrentRun] = useState<Run | null>(null);
  const [validation, setValidation] = useState<Validation | null>(null);
  const [notice, setNotice] = useState<{
    text: string;
    error: boolean;
  } | null>(null);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [online, setOnline] = useState(false);
  const [showInspector, setShowInspector] = useState(true);
  const [help, setHelp] = useState(false);
  const [showHistory, setShowHistory] = useState(false);
  const importInput = useRef<HTMLInputElement>(null);
  const helpPanel = useRef<HTMLElement>(null);
  const editorRevision = useRef(0);
  const notify = (text: string, error = false) => setNotice({ text, error });
  useEffect(() => {
    if (!help) return;
    const previous = document.activeElement as HTMLElement | null;
    const panel = helpPanel.current;
    panel?.focus();
    const keyboard = (event: KeyboardEvent) => {
      if (event.key === t("app.help_dismiss_key")) setHelp(false);
      if (event.key !== t("app.help_focus_cycle_key") || !panel) return;
      const controls = [
        ...panel.querySelectorAll<HTMLElement>(
          t("app.help_focusable_selector"),
        ),
      ];
      const first = controls[0];
      const last = controls.at(-1);
      if (
        event.shiftKey &&
        (document.activeElement === first || document.activeElement === panel)
      ) {
        event.preventDefault();
        last?.focus();
      } else if (
        !event.shiftKey &&
        (document.activeElement === last || document.activeElement === panel)
      ) {
        event.preventDefault();
        first?.focus();
      }
    };
    document.addEventListener("keydown", keyboard);
    return () => {
      document.removeEventListener("keydown", keyboard);
      previous?.focus();
    };
  }, [help]);
  const reload = useCallback(async () => {
    const [saved, data, history] = await Promise.all([
      api.pipelines(),
      api.datasets(),
      api.runs(),
    ]);
    setPipelines(saved);
    setDatasets(data);
    setRuns(history);
    setOnline(true);
    return saved;
  }, []);
  useEffect(() => {
    let disposed = false;
    void reload()
      .then((saved) => {
        if (disposed) return;
        const first = saved[0];
        if (first) {
          setGraph(first.graph);
          setName(first.name);
          setDescription(first.description);
          setPipelineId(first.id);
          setSelected(first.graph.nodes[0]?.id || null);
        }
      })
      .catch((error) => {
        if (!disposed) {
          setOnline(false);
          notify(message(error), true);
        }
      })
      .finally(() => {
        if (!disposed) setLoading(false);
      });
    return () => {
      disposed = true;
    };
  }, [reload]);
  useEffect(() => {
    if (!dirty) return;
    const warn = (event: BeforeUnloadEvent) => {
      event.preventDefault();
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);
  const runId = currentRun?.id;
  const shouldPoll =
    runs.some(active) || (currentRun ? active(currentRun) : false);
  useEffect(() => {
    if (!shouldPoll) return;
    let disposed = false;
    const poll = async () => {
      try {
        const [history, detail] = await Promise.all([
          api.runs(),
          runId ? api.run(runId) : Promise.resolve(null),
        ]);
        if (!disposed) {
          setRuns(history);
          if (detail) setCurrentRun(detail);
          setOnline(true);
        }
      } catch (error) {
        if (!disposed) {
          setOnline(false);
          notify(
            t("app.run_polling_error", {
              value1: message(error),
            }),
            true,
          );
        }
      }
    };
    const timer = window.setInterval(() => void poll(), 1000);
    void poll();
    return () => {
      disposed = true;
      window.clearInterval(timer);
    };
  }, [shouldPoll, runId]);
  useEffect(() => {
    if (!notice || notice.error) return;
    const timer = window.setTimeout(() => setNotice(null), 5000);
    return () => window.clearTimeout(timer);
  }, [notice]);
  const renameDataset = useCallback(async (id: string, name: string) => {
    const updated = await api.renameDataset(id, name);
    setDatasets((previous) =>
      previous.map((dataset) => (dataset.id === id ? updated : dataset)),
    );
    const renameRun = (run: Run): Run =>
      run.dataset.id === id
        ? {
            ...run,
            dataset: {
              ...run.dataset,
              name_at_run: run.dataset.name_at_run || run.dataset.name,
              name: updated.name,
            },
          }
        : run;
    setRuns((previous) => previous.map(renameRun));
    setCurrentRun((previous) => (previous ? renameRun(previous) : previous));
    setNotice({
      text: t("app.dataset_renamed"),
      error: false,
    });
    return updated;
  }, []);
  const changeGraph = (next: Graph) => {
    editorRevision.current += 1;
    setGraph(next);
    setDirty(true);
    if (executionFingerprint(graph) !== executionFingerprint(next))
      setValidation(null);
  };
  const changeMetadata = () => {
    editorRevision.current += 1;
    setDirty(true);
  };
  const discard = () => !dirty || confirm(t("app.discard_draft_confirmation"));
  const load = (saved: SavedPipeline) => {
    if (!discard()) return;
    editorRevision.current += 1;
    setGraph(saved.graph);
    setName(saved.name);
    setDescription(saved.description);
    setPipelineId(saved.id);
    setDirty(false);
    setValidation(null);
    setSelected(saved.graph.nodes[0]?.id || null);
    setPage("editor");
    setCurrentRun(null);
  };
  const newPipeline = (dataset?: Dataset) => {
    if (!discard()) return;
    editorRevision.current += 1;
    const task =
      dataset?.type === "images"
        ? "image_translation"
        : dataset?.name === "diabetes.csv"
          ? "regression"
          : "classification";
    const next = template(dataset, task);
    const source = next.nodes.find((n) => n.kind === "extract");
    if (source && dataset && !dataset.columns.some((c) => c.name === "target"))
      source.params.target = "";
    setGraph(next);
    setName(
      dataset
        ? `${dataset.name.replace(/\.csv$/i, "")} ${task === "image_translation" ? "pix2pix" : task}`
        : t("app.untitled_pipeline"),
    );
    setDescription("");
    setPipelineId(undefined);
    setDirty(true);
    setValidation(null);
    setSelected(dataset ? "extract" : "dataset");
    setCurrentRun(null);
    setPage("editor");
  };
  const action = async (work: () => Promise<void>) => {
    setBusy(true);
    try {
      await work();
    } catch (error) {
      notify(message(error), true);
    } finally {
      setBusy(false);
    }
  };
  const save = async () => {
    if (!name.trim()) throw new Error(t("app.pipeline_name_required"));
    const revision = editorRevision.current;
    const saved = await api.save(
      { name: name.trim(), description, graph },
      pipelineId,
    );
    setPipelineId(saved.id);
    if (editorRevision.current === revision) setDirty(false);
    setPipelines((previous) => [
      saved,
      ...previous.filter((p) => p.id !== saved.id),
    ]);
    return saved;
  };
  const start = () =>
    action(async () => {
      const check = await api.validate(graph);
      setValidation(check);
      if (!check.valid) {
        notify(t("app.run_validation_error"), true);
        return;
      }
      const saved = await save();
      const scripts = graph.nodes.some((n) => n.kind === "script");
      if (scripts && !window.confirm(t("app.script_run_confirmation"))) return;
      const run = scripts
        ? await api.start(saved.id, true)
        : await api.start(saved.id);
      setCurrentRun(run);
      setRuns((previous) => [run, ...previous]);
      notify(t("app.run_queued_notice"));
    });
  const openRun = (id: string) =>
    action(async () => {
      const run = await api.run(id);
      setCurrentRun(run);
    });
  const addSample = (sample: "iris" | "diabetes", open = false) =>
    action(async () => {
      if (open && !discard()) return;
      const dataset = await api.sample(sample);
      setDatasets((previous) => [dataset, ...previous]);
      if (open) {
        editorRevision.current += 1;
        setGraph(
          template(
            dataset,
            sample === "iris" ? "classification" : "regression",
          ),
        );
        setName(
          sample === "iris" ? t("app.iris_sample") : t("app.diabetes_sample"),
        );
        setDescription("");
        setPipelineId(undefined);
        setDirty(true);
        setSelected("extract");
        setValidation(null);
        setCurrentRun(null);
        setPage("editor");
      }
      notify(
        t("app.sample_dataset_added", {
          value1: dataset.name,
        }),
      );
    });
  const restore = (run: Run) => {
    if (!run.snapshot || !discard()) return;
    editorRevision.current += 1;
    setGraph(run.snapshot);
    setName(
      t("app.pipeline_copy_name", {
        value1: run.pipeline_name,
      }),
    );
    setDescription(
      t("app.source_run_summary", {
        value1: run.id.slice(0, 8),
      }),
    );
    setPipelineId(undefined);
    setDirty(true);
    setValidation(null);
    setSelected(run.snapshot.nodes[0]?.id || null);
    setCurrentRun(null);
    setPage("editor");
  };
  const importGraph = (file: File) =>
    action(async () => {
      if (!discard()) return;
      if (file.size > 1024 * 1024)
        throw new Error(t("app.pipeline_import_size_error"));
      const input: unknown = JSON.parse(await file.text());
      if (
        !input ||
        typeof input !== "object" ||
        !("graph" in input) ||
        !("name" in input) ||
        typeof input.name !== "string"
      )
        throw new Error(t("app.pipeline_import_file_type_error"));
      // The API validates all node types and parameters before this graph is used.
      const next = input.graph as Graph;
      const check = await api.validate(next);
      const saved = await api.save({
        name: t("app.pipeline_copy_name", {
          value1: input.name.slice(0, 90),
        }),
        description: t("app.imported_pipeline_description"),
        graph: next,
      });
      editorRevision.current += 1;
      setPipelines((previous) => [saved, ...previous]);
      setGraph(saved.graph);
      setName(saved.name);
      setDescription(saved.description);
      setPipelineId(saved.id);
      setDirty(false);
      setValidation(check);
      setSelected(saved.graph.nodes[0]?.id || null);
      setCurrentRun(null);
      setPage("editor");
      notify(t("app.pipeline_imported_notice"));
    });
  const runMatches =
    currentRun !== null &&
    currentRun.pipeline_id === pipelineId &&
    currentRun.snapshot !== undefined &&
    executionFingerprint(currentRun.snapshot) === executionFingerprint(graph);
  return (
    <div className="app-shell">
      <aside className="rail">
        <a
          className="brand-mark"
          href="#"
          aria-label={t("app.nodeforge_home")}
          onClick={(e) => {
            e.preventDefault();
            setPage("editor");
          }}
        >
          <Workflow size={25} />
        </a>
        <nav aria-label={t("app.main_navigation")}>
          <button
            aria-label={t("gallery.title")}
            title={t("gallery.title")}
            className={page === "examples" ? "active" : ""}
            onClick={() => setPage("examples")}
          >
            <Workflow size={21} />
          </button>
          <button
            className={page === "editor" ? "active" : ""}
            onClick={() => setPage("editor")}
            title={t("app.pipeline_editor")}
            aria-label={t("app.pipeline_editor")}
          >
            <GitBranch size={21} />
          </button>
          <button
            className={page === "datasets" ? "active" : ""}
            onClick={() => setPage("datasets")}
            title={t("app.datasets_nav")}
            aria-label={t("app.datasets_nav")}
          >
            <Database size={21} />
          </button>
          <button
            className={page === "runs" ? "active" : ""}
            onClick={() => setPage("runs")}
            title={t("app.experiments_nav")}
            aria-label={t("app.experiments_nav")}
          >
            <FlaskConical size={21} />
            {runs.some(active) && <span className="notification-dot" />}
          </button>
          <button
            className={page === "models" ? "active" : ""}
            onClick={() => setPage("models")}
            title={t("app.checkpoints_inference")}
            aria-label={t("app.checkpoints_inference")}
          >
            <Workflow size={21} />
          </button>
        </nav>
      </aside>
      <div className="app-main">
        <header className="topbar">
          <div className="wordmark">
            {t("app.wordmark")}
            <span>{t("app.wordmark_suffix")}</span>
          </div>
        </header>
        {loading ? (
          <div className="empty loading-screen">
            <LoaderCircle size={30} className="spin" />
            <h2>{t("app.workspace_loading")}</h2>
          </div>
        ) : !online && pipelines.length === 0 && datasets.length === 0 ? (
          <div className="empty">
            <Activity size={32} />
            <h2>{t("app.api_connection_title")}</h2>
            <p>
              {
                <Trans
                  i18nKey="app.api_startup_instructions"
                  components={{ part0: <code /> }}
                  values={{ value1: " " }}
                />
              }
            </p>
            <button
              className="button primary"
              onClick={() =>
                void action(async () => {
                  await reload();
                  setNotice(null);
                })
              }
            >
              {t("app.retry_connection")}
            </button>
          </div>
        ) : (
          <>
            {page === "editor" && (
              <div className="editor-workspace">
                <aside className="pipeline-sidebar">
                  <div className="sidebar-heading">
                    <span>{t("app.saved_pipelines_title")}</span>
                    <button
                      className="icon-button"
                      aria-label={t("app.new_pipeline")}
                      disabled={busy}
                      onClick={() => newPipeline()}
                    >
                      <Plus size={17} />
                    </button>
                  </div>
                  <div className="pipeline-list">
                    {pipelines.map((saved) => (
                      <button
                        key={saved.id}
                        disabled={busy}
                        className={`pipeline-list-item ${saved.id === pipelineId ? "active" : ""}`}
                        onClick={() => load(saved)}
                      >
                        <GitBranch size={16} />
                        <span>{saved.name}</span>
                        {saved.id === pipelineId && <i />}
                      </button>
                    ))}
                    {pipelines.length === 0 && (
                      <p className="sidebar-empty">
                        {t("app.saved_pipelines_empty")}
                      </p>
                    )}
                  </div>
                  <div className="sidebar-divider" />
                  <NodeLibrary graph={graph} onChange={changeGraph} />
                </aside>
                <div className="editor-main">
                  <div className="editor-heading">
                    <div className="breadcrumb">
                      {t("app.workspace")}
                      <span>{t("app.breadcrumb_separator")}</span>
                      {t("app.pipeline_editor")}
                    </div>
                    <div className="mobile-workspace-tools">
                      <select
                        aria-label={t("app.open_saved_pipeline")}
                        value={pipelineId || ""}
                        disabled={busy}
                        onChange={(event) => {
                          const saved = pipelines.find(
                            (p) => p.id === event.target.value,
                          );
                          if (saved) load(saved);
                        }}
                      >
                        <option value="" disabled>
                          {t("app.unsaved_pipeline")}
                        </option>
                        {pipelines.map((saved) => (
                          <option key={saved.id} value={saved.id}>
                            {saved.name}
                          </option>
                        ))}
                      </select>
                      <button
                        className="icon-button"
                        aria-label={t("app.create_pipeline")}
                        disabled={busy}
                        onClick={() => newPipeline()}
                      >
                        <Plus size={17} />
                      </button>
                      <details>
                        <summary>{t("app.stage_list_title")}</summary>
                        <NodeLibrary graph={graph} onChange={changeGraph} />
                      </details>
                    </div>
                    <div className="editor-title-row">
                      <div className="pipeline-title">
                        <input
                          aria-label={t("app.pipeline_name")}
                          value={name}
                          maxLength={100}
                          onChange={(e) => {
                            setName(e.target.value);
                            changeMetadata();
                          }}
                        />
                        <span
                          className={`save-state ${dirty ? "unsaved" : ""}`}
                        >
                          {dirty ? (
                            t("app.unsaved_changes")
                          ) : pipelineId ? (
                            <>
                              <Check size={11} />
                              {t("app.pipeline_saved_status")}
                            </>
                          ) : (
                            t("app.new_pipeline")
                          )}
                        </span>
                      </div>
                      <div className="toolbar-actions">
                        <button
                          className="icon-button"
                          aria-label={t("app.import_pipeline_json")}
                          title={t("app.import_pipeline_json")}
                          disabled={busy}
                          onClick={() => importInput.current?.click()}
                        >
                          <ArrowUpFromLine size={16} />
                        </button>
                        <input
                          ref={importInput}
                          type="file"
                          accept=".json,application/json"
                          hidden
                          aria-label={t("app.import_pipeline_file")}
                          onChange={(e) => {
                            const file = e.target.files?.[0];
                            if (file) void importGraph(file);
                            e.target.value = "";
                          }}
                        />
                        <button
                          className="icon-button"
                          aria-label={t("app.export_pipeline_json")}
                          title={t("app.export_pipeline_json")}
                          onClick={() =>
                            download(`${name || "pipeline"}.json`, {
                              version: 1,
                              name,
                              description,
                              graph,
                            })
                          }
                        >
                          <ArrowDownToLine size={16} />
                        </button>
                        {pipelineId && (
                          <button
                            className="button secondary compact"
                            onClick={() => setShowHistory(true)}
                          >
                            {t("app.revision_history")}
                          </button>
                        )}
                        {pipelineId && (
                          <button
                            className="icon-button danger"
                            aria-label={t("app.delete_pipeline")}
                            title={t("app.delete_pipeline")}
                            disabled={busy}
                            onClick={() => {
                              if (
                                confirm(t("app.pipeline_delete_confirmation"))
                              )
                                void action(async () => {
                                  await api.deletePipeline(pipelineId);
                                  setPipelines((previous) =>
                                    previous.filter((p) => p.id !== pipelineId),
                                  );
                                  setPipelineId(undefined);
                                  setDirty(true);
                                  notify(t("app.pipeline_deleted_notice"));
                                });
                            }}
                          >
                            <Trash2 size={15} />
                          </button>
                        )}
                        <button
                          className="button secondary"
                          disabled={busy}
                          onClick={() =>
                            void action(async () => {
                              await save();
                              notify(t("app.pipeline_saved_notice"));
                            })
                          }
                        >
                          <Save size={15} />
                          {t("app.save")}
                        </button>
                        <button
                          className="button primary"
                          disabled={busy}
                          onClick={() => void start()}
                        >
                          {busy ? (
                            <LoaderCircle size={15} className="spin" />
                          ) : (
                            <Play size={14} fill="currentColor" />
                          )}
                          {t("app.run_pipeline")}
                        </button>
                      </div>
                    </div>
                    <input
                      className="description-input"
                      aria-label={t("app.pipeline_description")}
                      placeholder={t("app.experiment_note_placeholder")}
                      value={description}
                      maxLength={2000}
                      onChange={(e) => {
                        setDescription(e.target.value);
                        changeMetadata();
                      }}
                    />
                  </div>
                  <div className="canvas-toolbar">
                    <div>
                      <span className="canvas-label">
                        <GitBranch size={13} />
                        {t("app.pipeline_canvas")}
                      </span>
                      <span className="canvas-count">
                        {graph.nodes.length}
                        {t("app.stage_count_suffix")}
                        {graph.edges.length} {t("app.connections")}
                      </span>
                    </div>
                    <div>
                      <button
                        className="text-button"
                        disabled={busy}
                        onClick={() =>
                          void action(async () => {
                            const result = await api.validate(graph);
                            setValidation(result);
                            if (result.valid)
                              notify(t("app.validation_success"));
                          })
                        }
                      >
                        <Check size={14} />
                        {t("app.validate")}
                      </button>
                      <button
                        className={`icon-button ${showInspector ? "highlight" : ""}`}
                        aria-label={t("app.toggle_configuration_panel")}
                        onClick={() => setShowInspector(!showInspector)}
                      >
                        <PanelRightClose size={17} />
                      </button>
                    </div>
                  </div>
                  {validation && !validation.valid && (
                    <div className="validation-panel" role="alert">
                      <div>
                        <strong>{t("app.editor_title")}</strong>
                        <button
                          className="icon-button"
                          aria-label={t("app.close_validation")}
                          onClick={() => setValidation(null)}
                        >
                          <X size={14} />
                        </button>
                      </div>
                      <ul>
                        {validation.errors.map((error) => (
                          <li key={error}>{error}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                  <div className="canvas-layout">
                    <div className="canvas" data-testid="pipeline-canvas">
                      <Editor
                        graph={graph}
                        onChange={changeGraph}
                        datasets={datasets}
                        selected={selected}
                        onSelect={(id, configure = true) => {
                          setSelected(id);
                          if (id && configure) setShowInspector(true);
                        }}
                        run={runMatches ? currentRun : null}
                        onRenameDataset={renameDataset}
                      />
                      {datasets.length === 0 && (
                        <div className="canvas-welcome">
                          <span className="welcome-badge">
                            <FlaskConical size={14} />
                            {t("app.canvas_welcome_badge")}
                          </span>
                          <h2>
                            {
                              <Trans
                                i18nKey="app.canvas_welcome_title"
                                components={{ part0: <br />, part1: <span /> }}
                              />
                            }
                          </h2>
                          <p>{t("app.canvas_welcome_body")}</p>
                          <button
                            className="button primary"
                            disabled={busy}
                            onClick={() => void addSample("iris", true)}
                          >
                            <Play size={14} />
                            {t("app.open_iris_sample")}
                          </button>
                          <button
                            className="text-button"
                            onClick={() => setPage("datasets")}
                          >
                            {t("app.upload_csv_link")}
                          </button>
                        </div>
                      )}
                      <div className="canvas-footer">
                        <span>
                          <i />
                          {t("app.local_execution")}
                        </span>
                        <span>{t("app.canvas_navigation_hint")}</span>
                      </div>
                    </div>
                    {showInspector && (
                      <aside className="inspector">
                        <div className="inspector-heading">
                          <SlidersIcon />
                          {t("app.configuration")}
                          <button
                            className="icon-button"
                            aria-label={t("app.close_configuration_panel")}
                            onClick={() => setShowInspector(false)}
                          >
                            <X size={15} />
                          </button>
                        </div>
                        <Inspector
                          graph={graph}
                          selected={selected}
                          datasets={datasets}
                          onChange={changeGraph}
                        />
                      </aside>
                    )}
                  </div>
                  <div className="editor-statusbar">
                    {currentRun ? (
                      <button onClick={() => setPage("runs")}>
                        <Status run={currentRun} />
                        {t("app.view_experiment")}
                        <ChevronDown size={13} />
                      </button>
                    ) : (
                      <span>
                        <Check size={13}></Check>
                        {t("app.editor_idle_status")}
                      </span>
                    )}
                  </div>
                </div>
              </div>
            )}
            {page === "examples" && (
              <ExampleGallery
                onOpen={(pipeline, dataset) => {
                  setDatasets((previous) => [dataset, ...previous]);
                  setPipelines((previous) => [pipeline, ...previous]);
                  load(pipeline);
                }}
              />
            )}
            {page === "datasets" && (
              <Datasets
                datasets={datasets}
                busy={busy}
                onUpload={(file) =>
                  action(async () => {
                    const dataset = await api.upload(file);
                    setDatasets((previous) => [dataset, ...previous]);
                    notify(
                      t("app.csv_imported_notice", {
                        value1: dataset.name,
                      }),
                    );
                  })
                }
                onRename={renameDataset}
                onRegisterPaths={(body) =>
                  action(async () => {
                    const dataset = await api.registerImagePaths(body);
                    setDatasets((previous) => [dataset, ...previous]);
                    notify(
                      t("app.image_paths_registered_notice", {
                        value1: dataset.name,
                        value2: dataset.rows,
                      }),
                    );
                  })
                }
                onUploadDirectory={(files, options) =>
                  action(async () => {
                    const dataset = await api.uploadDirectory(files, options);
                    setDatasets((previous) => [dataset, ...previous]);
                    notify(
                      t("app.image_upload_notice", {
                        value1: dataset.name,
                        value2: dataset.rows,
                      }),
                    );
                  })
                }
                onSample={(sample) => addSample(sample)}
                onDelete={(id) =>
                  action(async () => {
                    await api.deleteDataset(id);
                    setDatasets((previous) =>
                      previous.filter((d) => d.id !== id),
                    );
                    notify(t("app.dataset_deleted"));
                  })
                }
                onUse={newPipeline}
              />
            )}
            {page === "models" && (
              <Models
                datasets={datasets}
                onResume={(snapshot, checkpoint) => {
                  if (!snapshot || !discard()) return;
                  const next = structuredClone(snapshot);
                  const model = next.nodes.find(
                    (n) => n.id === checkpoint.node_id,
                  );
                  if (!model || model.kind !== "model") return;
                  model.params.resume_checkpoint_id = checkpoint.id;
                  model.params.epochs = 1;
                  setGraph(next);
                  setName(
                    t("app.checkpoint_continuation_name", {
                      value1: checkpoint.pipeline_name.slice(0, 75),
                    }),
                  );
                  setDescription(
                    t("app.checkpoint_origin_summary", {
                      value1: checkpoint.id,
                    }),
                  );
                  setPipelineId(undefined);
                  setDirty(true);
                  setValidation(null);
                  setCurrentRun(null);
                  setSelected(model.id);
                  setPage("editor");
                  editorRevision.current += 1;
                }}
              />
            )}
            {page === "runs" && (
              <Runs
                runs={runs}
                selected={currentRun?.id || null}
                onSelect={(id) => void openRun(id)}
                onDelete={(id) =>
                  action(async () => {
                    await api.deleteRun(id);
                    setRuns((previous) => previous.filter((r) => r.id !== id));
                    if (currentRun?.id === id) setCurrentRun(null);
                    notify(t("app.run_deleted_notice"));
                  })
                }
              />
            )}
            {currentRun && page !== "datasets" && page !== "models" && (
              <section className="run-drawer" aria-label={t("app.run_details")}>
                <RunDetail
                  key={currentRun.id}
                  run={currentRun}
                  onClose={() => setCurrentRun(null)}
                  onCancel={() =>
                    action(async () => {
                      const run = await api.cancel(currentRun.id);
                      setCurrentRun(run);
                    })
                  }
                  onRestore={restore}
                />
              </section>
            )}
          </>
        )}
      </div>
      {notice && (
        <div
          className={`toast ${notice.error ? "error" : ""}`}
          role={notice.error ? "alert" : "status"}
        >
          <span>{notice.text}</span>
          <button
            className="icon-button"
            aria-label={t("app.dismiss_notification")}
            onClick={() => setNotice(null)}
          >
            <X size={16} />
          </button>
        </div>
      )}
      {showHistory && pipelineId && (
        <PipelineHistory
          key={pipelineId}
          pipelineId={pipelineId}
          busy={busy}
          onClose={() => setShowHistory(false)}
          onRestore={(revision) => {
            if (!discard()) return;
            void action(async () => {
              const saved = await api.restorePipeline(pipelineId, revision);
              editorRevision.current += 1;
              setGraph(saved.graph);
              setName(saved.name);
              setDescription(saved.description);
              setDirty(false);
              setValidation(null);
              setCurrentRun(null);
              setSelected(saved.graph.nodes[0]?.id || null);
              setShowHistory(false);
              setPipelines((previous) => [
                saved,
                ...previous.filter((p) => p.id !== saved.id),
              ]);
              notify(
                t("app.revision_restored_notice", {
                  value1: saved.revision,
                }),
              );
            });
          }}
        />
      )}
      {help && (
        <div className="modal-backdrop" onClick={() => setHelp(false)}>
          <section
            className="help-modal"
            ref={helpPanel}
            tabIndex={-1}
            role="dialog"
            aria-modal="true"
            aria-label={t("app.help_title")}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="panel-heading">
              <Workflow size={20} />
              <h2>{t("app.brand_tagline")}</h2>
              <button
                className="icon-button"
                aria-label={t("app.close_help")}
                onClick={() => setHelp(false)}
              >
                <X size={18} />
              </button>
            </div>
            <ol>
              <li>
                <strong>{t("app.help_data_title")}</strong>
                {t("app.help_data_body")}
              </li>
              <li>
                <strong>{t("app.help_pipeline_title")}</strong>
                {t("app.help_pipeline_body")}
              </li>
              <li>
                <strong>{t("app.help_connections_title")}</strong>
                {t("app.help_connections_body")}
              </li>
              <li>
                <strong>{t("app.help_run_title")}</strong>
                {t("app.help_run_body")}
              </li>
              <li>
                <strong>{t("app.help_results_title")}</strong>
                {t("app.help_results_body")}
              </li>
            </ol>
            <p className="tip">{t("app.help_persistence_note")}</p>
            <button className="button primary" onClick={() => setHelp(false)}>
              {t("app.help_done")}
            </button>
          </section>
        </div>
      )}
    </div>
  );
}
function SlidersIcon() {
  useTranslation();
  return <Workflow size={15} />;
}
