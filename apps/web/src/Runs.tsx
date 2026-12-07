import { EvaluationResults, ComparisonContext } from "./EvaluationResults";
import { DataViewer } from "./DataViewer";
import { t } from "./i18n";
import { useTranslation } from "react-i18next";
import { useState } from "react";
import {
  ArrowDownToLine,
  ChevronRight,
  Clock3,
  GitBranch,
  LoaderCircle,
  Play,
  Square,
  Trash2,
  X,
  CheckCircle2,
  AlertCircle,
  Terminal,
  BarChart3,
} from "lucide-react";
import type { Run } from "./types";
import { active, date, pretty, isImageTask } from "./types";
import { DataTable } from "./Datasets";
import { ImageResults, TrainingProgress } from "./ImageResults";
export function Status({ run }: { run: Run }) {
  useTranslation();
  return (
    <span className={`status-badge ${run.status}`}>
      {active(run) ? (
        <LoaderCircle size={12} className="spin" />
      ) : run.status === "succeeded" ? (
        <CheckCircle2 size={12} />
      ) : run.status === "failed" ? (
        <AlertCircle size={12} />
      ) : (
        <Square size={10} />
      )}
      {run.cancel_requested && active(run)
        ? t("runs.cancelling_status")
        : pretty(run.status)}
    </span>
  );
}
const metricLabel = (name: string) =>
  ({
    accuracy: t("runs.accuracy"),
    precision_weighted: t("runs.precision_weighted"),
    recall_weighted: t("runs.recall_weighted"),
    f1_weighted: t("runs.f1_weighted"),
    mae: t("runs.mean_absolute_error"),
    rmse: t("runs.root_mean_squared_error"),
    r2: t("runs.r_squared"),
    psnr: t("runs.psnr_db"),
  })[name] || pretty(name);
export const metricValue = (name: string, value: number | null) =>
  value === null
    ? t("runs.n_a")
    : [
          "accuracy",
          "precision_weighted",
          "recall_weighted",
          "f1_weighted",
        ].includes(name)
      ? `${(value * 100).toFixed(1)}%`
      : value.toFixed(4);
export function RunDetail({
  run,
  onClose,
  onCancel,
  onRestore,
}: {
  run: Run;
  onClose: () => void;
  onCancel: () => Promise<void>;
  onRestore: (run: Run) => void;
}) {
  useTranslation();
  const [tab, setTab] = useState<"results" | "logs" | "definition">("results");
  return (
    <div className="run-detail">
      <div className="panel-heading">
        <BarChart3 size={17} />
        <h2>{run.pipeline_name}</h2>
        <Status run={run} />
        <span className="mono run-id">{run.id.slice(0, 8)}</span>
        {active(run) && (
          <button
            className="button secondary compact"
            disabled={run.cancel_requested}
            onClick={() => void onCancel()}
          >
            <Square size={12} />
            {run.cancel_requested
              ? t("runs.cancelling_button")
              : t("runs.cancel_run")}
          </button>
        )}
        <button
          className="icon-button"
          aria-label={t("runs.close_run_details")}
          onClick={onClose}
        >
          <X size={18} />
        </button>
      </div>
      <div className="run-detail-meta">
        <span>{date(run.created_at)}</span>
        <span>{run.dataset.name}</span>
        {run.result && (
          <>
            <span>
              {run.result.train_rows}
              {t("runs.training_count_suffix")}
              {run.result.test_rows}
              {t("runs.testing_count_suffix")}{" "}
              {isImageTask(run.result.task) ? pretty("pairs") : pretty("rows")}
            </span>
            <span>
              {run.result.duration_seconds.toFixed(2)}
              {t("runs.duration_unit")}
            </span>
          </>
        )}
      </div>
      <div className="detail-tabs">
        <button
          className={tab === "results" ? "active" : ""}
          onClick={() => setTab("results")}
        >
          <BarChart3 size={14} />
          {t("runs.results")}
        </button>
        <button
          className={tab === "logs" ? "active" : ""}
          onClick={() => setTab("logs")}
        >
          <Terminal size={14} />
          {t("runs.execution_log")}
        </button>
        <button
          className={tab === "definition" ? "active" : ""}
          onClick={() => setTab("definition")}
        >
          <GitBranch size={14} />
          {t("runs.saved_definition")}
        </button>
      </div>
      <div className="detail-body">
        {run.error && (
          <div className="error-box" role="alert">
            {run.error}
          </div>
        )}
        {tab === "results" && active(run) && <TrainingProgress run={run} />}
        {tab === "results" && (
          <>
            {active(run) ? (
              <div className="empty small">
                <LoaderCircle size={26} className="spin" />
                <h3>
                  {run.status === "queued"
                    ? t("runs.queued_results_title")
                    : t("runs.pending_results_title")}
                </h3>
                <p>
                  {run.cancel_requested
                    ? t("runs.cancel_delay_hint")
                    : t("runs.pending_results_hint")}
                </p>
              </div>
            ) : run.status === "succeeded" && run.result ? (
              <>
                <div className="evaluation-scope">
                  {run.result.evaluation_scope === "not_evaluated"
                    ? t("runs.evaluation_skipped_hint")
                    : run.result.evaluation_scope === "training"
                      ? t("runs.training_evaluation_scope")
                      : t("runs.testing_evaluation_scope")}
                </div>
                <div className="metric-grid">
                  {Object.entries(run.metrics).map(([name, value]) => (
                    <div className="metric" key={name}>
                      <span>{metricLabel(name)}</span>
                      <strong>{metricValue(name, value)}</strong>
                      <small>
                        {["mae", "rmse"].includes(name)
                          ? t("runs.lower_is_better")
                          : t("runs.higher_is_better")}
                      </small>
                    </div>
                  ))}
                </div>
                {run.result.warnings.length > 0 && (
                  <div className="warning-box">
                    {run.result.warnings.map((warning, i) => (
                      <p key={i}>{warning}</p>
                    ))}
                  </div>
                )}
                {isImageTask(run.result.task) && <ImageResults run={run} />}
                <EvaluationResults run={run} />
                <div className="result-columns">
                  {run.result.confusion_matrix && run.result.labels && (
                    <section>
                      <h3>{t("runs.confusion_matrix")}</h3>
                      <p className="field-hint">
                        {t("runs.confusion_matrix_hint")}
                      </p>
                      <div className="table-scroll">
                        <table className="confusion">
                          <thead>
                            <tr>
                              <th>{t("runs.actual_predicted")}</th>
                              {run.result.labels.map((label) => (
                                <th key={label}>{label}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {run.result.confusion_matrix.map((row, i) => (
                              <tr key={i}>
                                <th>{run.result?.labels?.[i]}</th>
                                {row.map((value, j) => (
                                  <td
                                    key={j}
                                    className={i === j ? "diagonal" : ""}
                                  >
                                    {value}
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </section>
                  )}
                  {run.result.feature_importance && (
                    <section>
                      <h3>{t("runs.feature_importance")}</h3>
                      <p className="field-hint">
                        {t("runs.feature_importance_hint")}
                      </p>
                      <div className="importance-list">
                        {run.result.feature_importance
                          .slice(0, 10)
                          .map((item) => (
                            <div key={item.feature}>
                              <span title={item.feature}>
                                {item.feature.replace(
                                  /^(numeric|categorical)__/,
                                  "",
                                )}
                              </span>
                              <div>
                                <i
                                  style={{ width: `${item.importance * 100}%` }}
                                />
                              </div>
                              <small>
                                {(item.importance * 100).toFixed(1)}
                                {t("runs.importance_percentage_unit")}
                              </small>
                            </div>
                          ))}
                      </div>
                    </section>
                  )}
                </div>
                <div className="artifact-row">
                  <div>
                    <h3>{t("runs.downloads_title")}</h3>
                    <p className="field-hint">
                      {isImageTask(run.result.task)
                        ? t("runs.checkpoint_download_hint")
                        : t("runs.model_download_hint")}
                    </p>
                  </div>
                  {run.artifacts
                    .filter((name) => !name.endsWith(".png"))
                    .map((name) => (
                      <a
                        key={name}
                        className="button secondary compact"
                        href={`/api/v1/runs/${run.id}/artifacts/${name}`}
                        download
                      >
                        <ArrowDownToLine size={14} />
                        {name}
                      </a>
                    ))}
                </div>
                {!isImageTask(run.result.task) &&
                  run.result.predictions.length > 0 && (
                    <>
                      <h3>{t("runs.predictions")}</h3>
                      <p className="field-hint">
                        {t("runs.prediction_preview_hint", {
                          value1: run.result.predictions.length,
                        })}
                      </p>
                      <DataViewer
                        key={run.id}
                        rows={run.result.predictions}
                        total={run.result.test_rows}
                      />
                      <DataTable rows={run.result.predictions} />
                    </>
                  )}
              </>
            ) : (
              <div className="empty small">
                <p>
                  {run.status === "cancelled"
                    ? t("runs.cancelled_results_hint")
                    : t("runs.evaluation_missing_hint")}
                </p>
              </div>
            )}
          </>
        )}
        {tab === "logs" && (
          <div className="log-view">
            {run.logs?.length ? (
              run.logs.map((log, i) => (
                <div key={i}>
                  <time>{new Date(log.time).toLocaleTimeString()}</time>
                  <span>{log.message}</span>
                </div>
              ))
            ) : (
              <p>{t("runs.worker_waiting_status")}</p>
            )}
          </div>
        )}
        {tab === "definition" && (
          <>
            <div className="definition-heading">
              <div>
                <h3>{t("runs.saved_definition_badge")}</h3>
                <p className="field-hint">{t("runs.saved_definition_hint")}</p>
              </div>
              <button
                className="button secondary compact"
                disabled={!run.snapshot}
                onClick={() => onRestore(run)}
              >
                <GitBranch size={14} />
                {t("runs.open_as_new_pipeline")}
              </button>
            </div>
            <p className="field-hint">
              {t("runs.dataset_digest_summary", {
                value1: run.dataset.sha256,
              })}
            </p>
            <p className="field-hint">
              {Object.entries(run.versions)
                .map(([key, value]) => `${key} ${value}`)
                .join(" · ")}
            </p>
            <pre className="definition-json">
              {JSON.stringify(run.snapshot, null, 2)}
            </pre>
          </>
        )}
      </div>
    </div>
  );
}
export function Runs({
  runs,
  selected,
  onSelect,
  onDelete,
}: {
  runs: Run[];
  selected: string | null;
  onSelect: (id: string) => void;
  onDelete: (id: string) => Promise<void>;
}) {
  useTranslation();
  const [compare, setCompare] = useState<string[]>([]);
  const compared = runs.filter((r) => compare.includes(r.id));
  const names = [
    ...new Set(compared.flatMap((run) => Object.keys(run.metrics))),
  ];
  return (
    <div className="page runs-page">
      <div className="page-heading">
        <div>
          <h1>{t("runs.title")}</h1>
          <p>{t("runs.history_intro")}</p>
        </div>
        <span className="count-badge">
          {t("runs.run_count", { count: runs.length })}
        </span>
      </div>
      {compared.length > 0 && (
        <section className="panel comparison">
          <div className="panel-heading">
            <BarChart3 size={16} />
            <h2>{t("runs.compare_selected_runs")}</h2>
            <button
              className="button subtle compact"
              onClick={() => setCompare([])}
            >
              {t("runs.clear_selection")}
            </button>
          </div>
          <p className="field-hint">{t("runs.comparison_hint")}</p>
          <ComparisonContext runs={compared} />
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>{t("runs.run")}</th>
                  <th>{t("runs.dataset")}</th>
                  {names.map((name) => (
                    <th key={name}>{metricLabel(name)}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {compared.map((run) => (
                  <tr key={run.id}>
                    <td>
                      {run.pipeline_name}{" "}
                      <small className="mono">{run.id.slice(0, 8)}</small>
                    </td>
                    <td>{run.dataset.name}</td>
                    {names.map((name) => (
                      <td key={name}>
                        {name in run.metrics
                          ? metricValue(name, run.metrics[name] ?? null)
                          : "—"}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
      <section className="panel">
        <div className="panel-heading">
          <Clock3 size={16} />
          <h2>{t("runs.run_history")}</h2>
          <small>{t("runs.comparison_selection_hint")}</small>
        </div>
        {runs.length === 0 ? (
          <div className="empty">
            <Play size={32} />
            <h3>{t("runs.history_empty_title")}</h3>
            <p>{t("runs.history_empty_hint")}</p>
          </div>
        ) : (
          <div className="table-scroll">
            <table className="runs-table">
              <thead>
                <tr>
                  <th>{t("runs.compare")}</th>
                  <th>{t("runs.pipeline_run")}</th>
                  <th>{t("runs.dataset")}</th>
                  <th>{t("runs.status")}</th>
                  <th>{t("runs.primary_metric")}</th>
                  <th>{t("runs.started")}</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {runs.map((run) => {
                  const metric = Object.entries(run.metrics)[0];
                  return (
                    <tr
                      key={run.id}
                      className={selected === run.id ? "selected" : ""}
                    >
                      <td>
                        <input
                          aria-label={t("runs.compare_run_label", {
                            value1: run.id.slice(0, 8),
                          })}
                          type="checkbox"
                          disabled={run.status !== "succeeded"}
                          checked={compare.includes(run.id)}
                          onChange={(e) =>
                            setCompare(
                              e.target.checked
                                ? [...compare, run.id]
                                : compare.filter((id) => id !== run.id),
                            )
                          }
                        />
                      </td>
                      <td>
                        <button
                          className="table-link"
                          onClick={() => onSelect(run.id)}
                        >
                          <strong>{run.pipeline_name}</strong>
                          <small className="mono">{run.id.slice(0, 8)}</small>
                        </button>
                      </td>
                      <td>{run.dataset.name}</td>
                      <td>
                        <Status run={run} />
                      </td>
                      <td>
                        {metric ? (
                          <>
                            <strong>{metricValue(metric[0], metric[1])}</strong>
                            <small> {pretty(metric[0])}</small>
                          </>
                        ) : (
                          "—"
                        )}
                      </td>
                      <td>{date(run.created_at)}</td>
                      <td>
                        <div className="row-actions">
                          <button
                            className="icon-button"
                            aria-label={t("runs.open_run_label", {
                              value1: run.id.slice(0, 8),
                            })}
                            onClick={() => onSelect(run.id)}
                          >
                            <ChevronRight size={17} />
                          </button>
                          <button
                            className="icon-button danger"
                            aria-label={t("runs.delete_run_label", {
                              value1: run.id.slice(0, 8),
                            })}
                            disabled={active(run)}
                            onClick={() => {
                              if (confirm(t("runs.delete_run_confirmation"))) {
                                setCompare(
                                  compare.filter((id) => id !== run.id),
                                );
                                void onDelete(run.id);
                              }
                            }}
                          >
                            <Trash2 size={14} />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
