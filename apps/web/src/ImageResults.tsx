import { DataTable } from "./Datasets";
import { ImageComparison } from "./ImageComparison";
import { t } from "./i18n";
import { useTranslation } from "react-i18next";
import type { LossPoint, Run } from "./types";
export function LossHistory({
  points,
  task = "image_translation",
}: {
  points: LossPoint[];
  task?: string;
}) {
  useTranslation();
  if (!points.length) return null;
  const series = [
    {
      key: "generator",
      title: t(
        task === "image_translation"
          ? "imageresults.generator_loss"
          : task === "image_segmentation"
            ? "image_tasks.bce_loss"
            : "image_tasks.l1_loss",
      ),
      color: "#c2a0f0",
    },
    {
      key: "discriminator",
      title: t("imageresults.discriminator_adversarial"),
      color: "#83c6af",
    },
    {
      key: "l1",
      title: t("imageresults.reconstruction_loss"),
      color: "#d3b17c",
    },
  ] as const;
  return (
    <section className="loss-history">
      <h3>{t("imageresults.training_loss_history")}</h3>
      <div className="loss-charts">
        {series
          .filter(
            (series) =>
              task === "image_translation" || series.key === "generator",
          )
          .map(({ key, title, color }) => {
            const maximum = Math.max(
              ...points.map((point) => point[key]),
              0.000001,
            );
            const line = points
              .map(
                (point, i) =>
                  `${35 + (i / Math.max(points.length - 1, 1)) * 255},${100 - (point[key] / maximum) * 85}`,
              )
              .join(" ");
            const last = points.at(-1)!;
            return (
              <figure key={key}>
                <figcaption>
                  {title}
                  <strong style={{ color }}>{last[key].toFixed(4)}</strong>
                </figcaption>
                <svg
                  viewBox="0 0 310 130"
                  role="img"
                  aria-label={t("imageresults.epoch_completion_label", {
                    value1: title,
                    value2: points.length,
                  })}
                >
                  <path d="M35 10V100H295" stroke="#55435f" fill="none" />
                  <text x="0" y="18">
                    {maximum.toFixed(2)}
                  </text>
                  <text x="17" y="102">
                    {t("imageresults.loss_axis_origin")}
                  </text>
                  <polyline
                    points={line}
                    stroke={color}
                    fill="none"
                    strokeWidth="2"
                  />
                  {points.length === 1 && (
                    <circle
                      cx="35"
                      cy={100 - (last[key] / maximum) * 85}
                      r="3"
                      fill={color}
                    />
                  )}
                  <text x="35" y="120">
                    {t("imageresults.loss_axis_first_epoch")}
                  </text>
                  <text x="250" y="120">
                    {last.epoch}
                  </text>
                </svg>
              </figure>
            );
          })}
      </div>
    </section>
  );
}
export function TrainingProgress({ run }: { run: Run }) {
  useTranslation();
  if (!run.training) return null;
  const progress = Math.min(
    100,
    ((run.training.epoch - 1 + run.training.batch / run.training.batches) /
      run.training.epochs) *
      100,
  );
  return (
    <div className="training-progress">
      <div>
        <strong>
          {t("imageresults.progress_epoch_prefix")}
          {run.training.epoch}
          {t("imageresults.progress_fraction_separator")}
          {run.training.epochs}
        </strong>
        <span>
          {t("imageresults.batch")}
          {run.training.batch}
          {t("imageresults.progress_fraction_separator")}
          {run.training.batches}
          {t("imageresults.progress_device_separator")}{" "}
          {run.training.device.toUpperCase()}
        </span>
      </div>
      <progress
        max="100"
        value={progress}
        aria-label={t("imageresults.training_progress_label")}
      />
      <LossHistory
        points={run.training.history}
        task={run.snapshot?.nodes.find((n) => n.kind === "model")?.params.task}
      />
    </div>
  );
}
export function ImageResults({ run }: { run: Run }) {
  useTranslation();
  return (
    <>
      <LossHistory
        points={run.result?.loss_history || []}
        task={run.result?.task}
      />
      {!!run.result?.channel_metrics?.length && (
        <section>
          <h3>{t("evaluation.channel_metrics")}</h3>
          <p>{t("evaluation.channel_units")}</p>
          <DataTable rows={run.result.channel_metrics} />
        </section>
      )}
      <section className="generated-previews">
        <h3>{t("imageresults.sample_comparison_title")}</h3>
        <p className="field-hint">{t("imageresults.sample_comparison_hint")}</p>
        <div className="generated-gallery">
          {run.result?.image_previews?.map((preview) => (
            <figure key={preview.artifact}>
              <div className="image-comparison-labels">
                <span>{t("imageresults.input")}</span>
                <span>{t("imageresults.generated")}</span>
                <span>{t("imageresults.target")}</span>
              </div>
              <img
                src={`/api/v1/runs/${run.id}/artifacts/${preview.artifact}`}
                alt={t("imageresults.sample_comparison_label", {
                  value1: preview.name,
                })}
              />
              <figcaption>{preview.name}</figcaption>
              <ImageComparison
                src={`/api/v1/runs/${run.id}/artifacts/${preview.artifact}`}
              />
            </figure>
          ))}
        </div>
      </section>
    </>
  );
}
