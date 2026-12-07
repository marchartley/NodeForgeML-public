import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { Run } from "./types";
import { DiagnosticPlot } from "./DiagnosticPlot";
import { DataTable } from "./Datasets";
export type QualityPoint = {
  id: string;
  name: string;
  cost: number;
  quality: number;
};
export function paretoFront(
  points: QualityPoint[],
  lower: boolean,
): Set<string> {
  return new Set(
    points
      .filter(
        (point) =>
          !points.some(
            (other) =>
              other.id !== point.id &&
              other.cost <= point.cost &&
              (lower
                ? other.quality <= point.quality
                : other.quality >= point.quality) &&
              (other.cost < point.cost || other.quality !== point.quality),
          ),
      )
      .map((point) => point.id),
  );
}
export function QualityTradeoffs({
  runs,
  sizes,
}: {
  runs: Run[];
  sizes: Record<string, number>;
}) {
  const { t } = useTranslation();
  const [metric, setMetric] = useState("");
  const [cost, setCost] = useState("duration");
  const [direction, setDirection] = useState("");
  const metrics = [
    ...new Set(
      runs.flatMap((run) =>
        Object.entries(run.metrics || {})
          .filter(
            ([, value]) => typeof value === "number" && Number.isFinite(value),
          )
          .map(([key]) => key),
      ),
    ),
  ];
  const selected = metrics.includes(metric)
    ? metric
    : metrics.includes("accuracy")
      ? "accuracy"
      : metrics.includes("mae")
        ? "mae"
        : metrics[0];
  const lower = direction
    ? direction === "lower"
    : ["mae", "rmse", "duration_seconds", "brier", "noise_fraction"].includes(
        selected || "",
      );
  const points: QualityPoint[] = runs.flatMap((run) => {
    const quality = run.metrics?.[selected || ""],
      resource =
        cost === "duration" ? run.result?.duration_seconds : sizes[run.id];
    return typeof quality === "number" &&
      Number.isFinite(quality) &&
      typeof resource === "number" &&
      Number.isFinite(resource)
      ? [{ id: run.id, name: run.pipeline_name, quality, cost: resource }]
      : [];
  });
  const front = paretoFront(points, lower);
  if (!metrics.length) return null;
  return (
    <section aria-label={t("evaluation.tradeoffs")}>
      <h3>{t("evaluation.tradeoffs")}</h3>
      <p>{t("evaluation.tradeoff_note")}</p>
      <label>
        {t("evaluation.quality_metric")}
        <select
          value={selected}
          onChange={(event) => {
            setMetric(event.target.value);
            setDirection("");
          }}
        >
          {metrics.map((metric) => (
            <option key={metric}>{metric}</option>
          ))}
        </select>
      </label>
      <label>
        {t("evaluation.direction")}
        <select
          value={lower ? "lower" : "higher"}
          onChange={(event) => setDirection(event.target.value)}
        >
          <option value="lower">{t("runs.lower_is_better")}</option>
          <option value="higher">{t("runs.higher_is_better")}</option>
        </select>
      </label>
      <label>
        {t("evaluation.resource")}
        <select value={cost} onChange={(event) => setCost(event.target.value)}>
          <option value="duration">{t("evaluation.duration")}</option>
          <option value="size">{t("evaluation.checkpoint_size")}</option>
        </select>
      </label>
      {!!points.length && (
        <DiagnosticPlot
          title={t("evaluation.tradeoffs")}
          x={t(
            cost === "duration"
              ? "evaluation.duration"
              : "evaluation.checkpoint_size",
          )}
          y={selected || ""}
          traces={[
            {
              type: "scatter",
              mode: "markers+text",
              x: points.map((point) => point.cost),
              y: points.map((point) => point.quality),
              text: points.map((point) => point.id.slice(0, 8)),
              textposition: "top center",
              marker: {
                color: points.map((point) =>
                  front.has(point.id) ? "#38bda4" : "#a7a7a7",
                ),
                size: 12,
              },
            },
          ]}
        />
      )}
      <DataTable
        rows={points.map((point) => ({
          run: point.name,
          id: point.id,
          metric: selected || "",
          value: point.quality,
          cost: point.cost,
          pareto: front.has(point.id)
            ? t("evaluation.nondominated")
            : t("evaluation.dominated"),
        }))}
      />
    </section>
  );
}
