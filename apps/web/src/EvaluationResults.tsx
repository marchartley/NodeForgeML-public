import { repeatedSeedSummaries, configurationKey } from "./repeatedSeeds";
import { QualityTradeoffs } from "./QualityTradeoffs";
import { api } from "./api";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { DiagnosticPlot } from "./DiagnosticPlot";
import { DataTable } from "./Datasets";
import type { Run } from "./types";
type Row = Record<string, string | number | null>;
export interface Evaluation {
  kind: "regression" | "classification";
  samples: number;
  confidence_interval?: {
    metric: string;
    method: string;
    level: number;
    lower: number;
    upper: number;
    samples: number;
    resamples: number;
    seed: number | null;
  };
  bias?: number;
  quantiles?: Row[];
  plot_rows?: Row[];
  worst_rows?: Row[];
  groups?: Row[];
  wrong_rows?: Row[];
  misclassified?: number;
  probability_classes?: number;
  curves?: {
    label: string;
    auc: number;
    brier: number;
    roc: { fpr: number; tpr: number }[];
    pr: { recall: number; precision: number }[];
    calibration: { probability: number; frequency: number; samples: number }[];
  }[];
}
function ThresholdExplorer({ runId, label }: { runId: string; label: string }) {
  const { t } = useTranslation();
  const [threshold, setThreshold] = useState(0.5);
  const [data, setData] = useState<Row | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    const timer = setTimeout(() => {
      void api
        .threshold(runId, label, threshold)
        .then((data) => {
          if (active) {
            setData(data);
            setError("");
          }
        })
        .catch((error) => {
          if (active) setError(String(error));
        });
    }, 250);
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [runId, label, threshold]);
  return (
    <section>
      <h3>{t("evaluation.threshold_title")}</h3>
      <p>{t("evaluation.threshold_note")}</p>
      <label>
        {t("evaluation.threshold")}
        <input
          type="range"
          min="0"
          max="1"
          step="0.01"
          value={threshold}
          onChange={(event) => {
            setThreshold(Number(event.target.value));
            setData(null);
          }}
        />
        <output>{threshold.toFixed(2)}</output>
      </label>
      {error && <p role="alert">{error}</p>}
      {data && <DataTable rows={[data]} />}
    </section>
  );
}

export function EvaluationResults({ run }: { run: Run }) {
  const { t } = useTranslation();
  const [label, setLabel] = useState("");
  const evaluation = run.result?.evaluation;
  if (!evaluation) return null;
  const rows = evaluation.plot_rows || [];
  const curve =
    evaluation.curves?.find((curve) => curve.label === label) ||
    evaluation.curves?.[0];
  const point = (x: string, y: string) => [
    {
      type: "scatter",
      mode: "markers",
      x: rows.map((row) => row[x]),
      y: rows.map((row) => row[y]),
      text: rows.map((row) => row.sample_id),
    },
  ];
  const reference = {
    type: "scatter",
    mode: "lines",
    x: [0, 1],
    y: [0, 1],
    line: { dash: "dash", color: "#999" },
    showlegend: false,
  };
  const values = rows
    .flatMap((row) => [row.actual, row.predicted])
    .filter(
      (value): value is number =>
        typeof value === "number" && Number.isFinite(value),
    );
  const extent = values.length
    ? [Math.min(...values), Math.max(...values)]
    : [0, 1];
  const perClass = Object.entries(
    run.result?.classification_report || {},
  ).flatMap(([label, value]) =>
    typeof value === "object" && value !== null && "precision" in value
      ? [{ label, ...value }]
      : [],
  ) as Row[];
  return (
    <section aria-label={t("evaluation.title")}>
      <h2>{t("evaluation.title")}</h2>
      <p>{t("evaluation.full_set", { count: evaluation.samples })}</p>
      {evaluation.confidence_interval && (
        <section>
          <h3>{t("evaluation.confidence")}</h3>
          <p>{t("evaluation.confidence_note")}</p>
          <DataTable
            rows={[
              {
                ...evaluation.confidence_interval,
                method: t(
                  `evaluation.method.${evaluation.confidence_interval.method}`,
                ),
              },
            ]}
          />
        </section>
      )}
      {evaluation.kind === "regression" && (
        <>
          <p>{t("evaluation.bias", { value: evaluation.bias?.toFixed(4) })}</p>
          <DiagnosticPlot
            title={t("evaluation.actual_predicted")}
            traces={[
              ...point("actual", "predicted"),
              { ...reference, x: extent, y: extent },
            ]}
            x={t("evaluation.actual")}
            y={t("evaluation.predicted")}
          />
          <DiagnosticPlot
            title={t("evaluation.residual_plot")}
            traces={[
              ...point("predicted", "residual"),
              { ...reference, x: extent, y: [0, 0] },
            ]}
            x={t("evaluation.predicted")}
            y={t("evaluation.residual")}
          />
          <DiagnosticPlot
            title={t("evaluation.error_histogram")}
            traces={[{ type: "histogram", x: rows.map((row) => row.residual) }]}
            x={t("evaluation.residual")}
            y={t("viewer.count")}
          />
          <p>{t("evaluation.plot_sample", { shown: rows.length })}</p>
          <h3>{t("evaluation.quantiles")}</h3>
          <DataTable rows={evaluation.quantiles || []} />
          {!!evaluation.groups?.length && (
            <>
              <h3>{t("evaluation.groups")}</h3>
              <DataTable rows={evaluation.groups} />
            </>
          )}
          <h3>{t("evaluation.worst")}</h3>
          <DataTable rows={evaluation.worst_rows || []} />
        </>
      )}
      {evaluation.kind === "classification" && (
        <>
          {!!evaluation.groups?.length && (
            <>
              <h3>{t("evaluation.groups")}</h3>
              <DataTable rows={evaluation.groups} />
            </>
          )}
          <h3>{t("evaluation.per_class")}</h3>
          <DataTable rows={perClass} />
          <p>
            {t("evaluation.misclassified", { count: evaluation.misclassified })}
          </p>
          <DataTable rows={evaluation.wrong_rows || []} />
          {curve ? (
            <>
              <p>{t("evaluation.probability_note")}</p>
              <label>
                {t("evaluation.class")}
                <select
                  value={curve.label}
                  onChange={(event) => setLabel(event.target.value)}
                >
                  {evaluation.curves?.map((curve) => (
                    <option key={curve.label}>{curve.label}</option>
                  ))}
                </select>
              </label>
              <p>
                {t("evaluation.probability_metrics", {
                  auc: curve.auc.toFixed(4),
                  brier: curve.brier.toFixed(4),
                })}
              </p>
              <ThresholdExplorer
                key={curve.label}
                runId={run.id}
                label={curve.label}
              />
              <DiagnosticPlot
                title={t("evaluation.roc")}
                traces={[
                  {
                    type: "scatter",
                    mode: "lines",
                    x: curve.roc.map((row) => row.fpr),
                    y: curve.roc.map((row) => row.tpr),
                  },
                  reference,
                ]}
                x={t("evaluation.fpr")}
                y={t("evaluation.tpr")}
              />
              <DiagnosticPlot
                title={t("evaluation.pr")}
                traces={[
                  {
                    type: "scatter",
                    mode: "lines",
                    x: curve.pr.map((row) => row.recall),
                    y: curve.pr.map((row) => row.precision),
                  },
                ]}
                x={t("evaluation.recall")}
                y={t("evaluation.precision")}
              />
              <DiagnosticPlot
                title={t("evaluation.calibration")}
                traces={[
                  {
                    type: "scatter",
                    mode: "lines+markers",
                    x: curve.calibration.map((row) => row.probability),
                    y: curve.calibration.map((row) => row.frequency),
                    text: curve.calibration.map((row) => row.samples),
                  },
                  reference,
                ]}
                x={t("evaluation.probability")}
                y={t("evaluation.frequency")}
              />
            </>
          ) : (
            <p>{t("evaluation.no_probabilities")}</p>
          )}
        </>
      )}
    </section>
  );
}

export function ComparisonContext({ runs }: { runs: Run[] }) {
  const { t } = useTranslation();
  const [details, setDetails] = useState<Run[]>([]);
  const [sizes, setSizes] = useState<Record<string, number>>({});
  const [error, setError] = useState("");
  const ids = runs.map((run) => run.id).join(",");
  useEffect(() => {
    let active = true;
    void Promise.all([
      Promise.all(
        ids
          .split(",")
          .filter(Boolean)
          .map((id) => api.run(id)),
      ),
      api.checkpoints(),
    ])
      .then(([values, checkpoints]) => {
        if (active) {
          setDetails(values);
          setSizes(
            Object.fromEntries(
              values.flatMap((run) => {
                const models = checkpoints.filter(
                  (checkpoint) =>
                    checkpoint.run_id === run.id && checkpoint.final,
                );
                return models.length
                  ? [
                      [
                        run.id,
                        models.reduce(
                          (sum, checkpoint) => sum + checkpoint.size_bytes,
                          0,
                        ),
                      ],
                    ]
                  : [];
              }),
            ),
          );
          setError("");
        }
      })
      .catch((error) => {
        if (active) setError(String(error));
      });
    return () => {
      active = false;
    };
  }, [ids]);
  const selected =
    details.map((run) => run.id).join(",") === ids ? details : runs;
  const differences = [
    ["dataset", selected.map((run) => run.dataset.sha256)],
    ["task", selected.map((run) => run.result?.task)],
    ["target", selected.map((run) => run.result?.target)],
    ["scope", selected.map((run) => run.result?.evaluation_scope || "unknown")],
    ["units", selected.map((run) => run.result?.evaluation_units || "unknown")],
    [
      "environment",
      selected.map((run) =>
        JSON.stringify(Object.entries(run.versions).sort()),
      ),
    ],
    ["configuration", selected.map((run) => configurationKey(run.snapshot))],
  ] as const;
  const warnings = differences.filter(([, values]) => new Set(values).size > 1);
  return (
    <section aria-label={t("evaluation.comparison_context")}>
      {error && <p role="alert">{error}</p>}
      {warnings.length > 0 && (
        <div className="warning-box" role="status">
          {warnings.map(([key]) => (
            <p key={key}>{t(`evaluation.difference.${key}`)}</p>
          ))}
        </div>
      )}
      <DataTable
        rows={selected.map((run) => ({
          run: run.pipeline_name,
          id: run.id,
          dataset_revision: run.dataset.sha256,
          algorithm: run.result?.algorithm || "",
          scope: run.result?.evaluation_scope || "unknown",
          units: run.result?.evaluation_units || "unknown",
          seconds: run.result?.duration_seconds ?? null,
          checkpoint_bytes: sizes[run.id] ?? null,
          split: JSON.stringify(
            run.snapshot?.nodes
              .filter((node) => node.kind === "split")
              .map((node) => node.params) || [],
          ),
          transforms: JSON.stringify(
            run.snapshot?.nodes
              .filter((node) => node.kind === "preprocess")
              .map((node) => node.params) || [],
          ),
        }))}
      />
      <QualityTradeoffs runs={selected} sizes={sizes} />
      {!!repeatedSeedSummaries(selected).length && (
        <section>
          <h3>{t("evaluation.repeated_seeds")}</h3>
          <p>{t("evaluation.repeated_note")}</p>
          <DataTable rows={repeatedSeedSummaries(selected)} />
        </section>
      )}
    </section>
  );
}
