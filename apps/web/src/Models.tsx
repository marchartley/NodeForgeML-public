import { DataViewer } from "./DataViewer";
import { t } from "./i18n";
import { useTranslation } from "react-i18next";
import { ModelImport } from "./ModelImport";
import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import { DataTable } from "./Datasets";
import type { Checkpoint, InferenceJob } from "./checkpointTypes";
import { pretty } from "./types";
import type { Dataset, Graph } from "./types";
export function Models({
  datasets,
  onResume,
}: {
  datasets: Dataset[];
  onResume: (graph: Graph, checkpoint: Checkpoint) => void;
}) {
  useTranslation();
  const [checkpoints, setCheckpoints] = useState<Checkpoint[]>([]);
  const [selected, setSelected] = useState<Checkpoint | null>(null);
  const [history, setHistory] = useState<InferenceJob[]>([]);
  const [job, setJob] = useState<InferenceJob | null>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [datasetId, setDatasetId] = useState("");
  const [mode, setMode] = useState("upload");
  const [half, setHalf] = useState("full");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const refresh = useCallback(async () => {
    try {
      const [items, jobs] = await Promise.all([
        api.checkpoints(),
        api.inferences(),
      ]);
      setCheckpoints(items);
      setHistory(jobs);
    } catch (error) {
      setError(String(error));
    }
  }, []);
  useEffect(() => {
    void refresh();
  }, [refresh]);
  useEffect(() => {
    if (!job || !["running", "queued"].includes(job.status)) return;
    let active = true;
    const timer = window.setInterval(() => {
      void api
        .inference(job.id)
        .then((next) => {
          if (active) {
            setJob(next);
            if (!["running", "queued"].includes(next.status)) void refresh();
          }
        })
        .catch((error) => {
          if (active) setError(String(error));
        });
    }, 700);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [job, refresh]);
  const choose = async (id: string) => {
    setError("");
    try {
      setSelected(await api.checkpoint(id));
      setFiles([]);
      setDatasetId("");
    } catch (error) {
      setError(String(error));
    }
  };
  const start = async () => {
    if (!selected) return;
    setBusy(true);
    setError("");
    try {
      const scripts = selected.provenance?.scripts as
        Record<string, unknown> | undefined;
      const hasScripts = scripts && Object.keys(scripts).length > 0;
      if (
        hasScripts &&
        !window.confirm(t("models.inference_script_confirmation"))
      )
        return;
      const form = new FormData();
      form.append("checkpoint_id", selected.id);
      form.append("input_half", half);
      form.append("allow_scripts", hasScripts ? "true" : "false");
      if (mode === "dataset") form.append("dataset_id", datasetId);
      else {
        files.forEach((file) => form.append("files", file));
        form.append(
          "paths",
          JSON.stringify(
            files.map((file) => file.webkitRelativePath || file.name),
          ),
        );
      }
      const next = await api.startInference(form);
      setJob(next);
      void refresh();
    } catch (error) {
      setError(String(error));
    } finally {
      setBusy(false);
    }
  };
  const images = selected?.format === "pix2pix";
  const matching = datasets.filter((d) => (d.type === "images") === images);
  return (
    // <div className="models-workspace">
    <div className="page runs-page models-workspace">
      <div className="page-heading">
        <div>
          <h1>{t("models.checkpoints_inference")}</h1>
          <br />
          <p>{t("models.checkpoint_picker_hint")}</p>
        </div>
        <button className="button secondary" onClick={() => void refresh()}>
          {t("models.refresh_checkpoints")}
        </button>
      </div>
      <ModelImport
        onImported={(checkpoint) => {
          setSelected(checkpoint);
          void refresh();
        }}
      />
      {error && (
        <p role="alert" className="error-box">
          {error}
        </p>
      )}
      <label>
        {t("models.model_checkpoint")}
        <select
          aria-label={t("models.model_checkpoint")}
          value={selected?.id || ""}
          onChange={(event) => void choose(event.target.value)}
        >
          <option value="" disabled>
            {t("models.select_a_checkpoint")}
          </option>
          {checkpoints.map((c) => (
            <option key={c.id} value={c.id}>
              {c.pipeline_name}
              {t("models.item_detail_separator")}{" "}
              {c.format === "pix2pix"
                ? t("models.checkpoint_epoch_summary", {
                    value1: c.epoch,
                  })
                : t("models.fitted_model")}
              {t("models.item_detail_separator")}{" "}
              {c.final ? "final" : "periodic"}
              {t("models.metadata_separator")}
              {c.id.slice(0, 8)}
            </option>
          ))}
        </select>
      </label>
      {!checkpoints.length && <p>{t("models.checkpoint_list_empty")}</p>}
      {selected && (
        <>
          <section className="checkpoint-summary">
            <h3>{t("models.checkpoint_lineage")}</h3>
            <p>
              {t("models.checkpoint_file_summary", {
                value1: selected.id,
                value2: new Date(selected.created_at).toLocaleString(),
                value3: " ",
                value4: Math.round(selected.size_bytes / 1024),
              })}
            </p>
            <a
              className="button secondary"
              href={`/api/v1/checkpoints/${selected.id}/bundle`}
              download
            >
              {t("models.download_portable_bundle")}
            </a>
            {selected.parent_checkpoint_id && (
              <p>
                {t("models.checkpoint_origin_summary", {
                  value1: selected.parent_checkpoint_id,
                })}
              </p>
            )}
            <a
              className="button secondary"
              href={`/api/v1/checkpoints/${selected.id}/download/model`}
              download
            >
              {t("models.download_model")}
            </a>{" "}
            <a
              className="button secondary"
              href={`/api/v1/checkpoints/${selected.id}/download/manifest`}
              download
            >
              {t("models.download_provenance")}
            </a>{" "}
            {selected.resumable &&
              (selected.provenance?.graph as Graph | undefined)?.nodes.some(
                (n) => n.id === selected.node_id,
              ) && (
                <button
                  className="button secondary"
                  onClick={() =>
                    onResume(selected.provenance?.graph as Graph, selected)
                  }
                >
                  {t("models.continue_training_in_editor")}
                </button>
              )}
            <button
              className="button secondary"
              onClick={() => {
                if (window.confirm(t("models.checkpoint_delete_confirmation")))
                  void api
                    .deleteCheckpoint(selected.id)
                    .then(() => {
                      setSelected(null);
                      void refresh();
                    })
                    .catch((error) => setError(String(error)));
              }}
            >
              {t("models.delete_checkpoint")}
            </button>
            <details>
              <summary>{t("models.provenance_label")}</summary>
              <pre>{JSON.stringify(selected.provenance, null, 2)}</pre>
            </details>
          </section>
          <section>
            <h3>{t("models.inference_mode")}</h3>
            <p>
              {images
                ? t("models.image_input_hint")
                : t("models.csv_input_hint")}
            </p>
            <label>
              {t("models.input_source")}
              <select
                value={mode}
                onChange={(event) => setMode(event.target.value)}
              >
                <option value="upload">
                  {t("models.upload")}
                  {images
                    ? t("models.image_or_image_directory")
                    : t("models.csv")}
                </option>
                <option value="dataset">
                  {t("models.register_path_option")}
                </option>
              </select>
            </label>
            {mode === "dataset" ? (
              <label>
                {t("models.inference_dataset")}
                <select
                  value={datasetId}
                  onChange={(event) => setDatasetId(event.target.value)}
                >
                  <option value="" disabled>
                    {t("models.select_registered_data")}
                  </option>
                  {matching.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name}
                      {d.source_mode === "path"
                        ? t("models.path_reference")
                        : ""}
                    </option>
                  ))}
                </select>
              </label>
            ) : (
              <>
                <label>
                  {images
                    ? t("models.image_input_option")
                    : t("models.input_csv")}
                  <input
                    aria-label={
                      images
                        ? t("models.inference_images")
                        : t("models.inference_csv")
                    }
                    type="file"
                    accept={images ? "image/*" : ".csv,text/csv"}
                    multiple={images}
                    onChange={(event) =>
                      setFiles(Array.from(event.target.files || []))
                    }
                  />
                </label>
                {images && (
                  <label>
                    {t("models.image_directory")}
                    <input
                      type="file"
                      aria-label={t("models.inference_image_directory")}
                      {...({ webkitdirectory: "", directory: "" } as Record<
                        string,
                        string
                      >)}
                      multiple
                      onChange={(event) =>
                        setFiles(
                          Array.from(event.target.files || []).filter((file) =>
                            /\.(png|jpe?g|webp|bmp|tiff?)$/i.test(file.name),
                          ),
                        )
                      }
                    />
                  </label>
                )}
                <p>
                  {t("models.selected_files_summary", {
                    value1: files.length,
                  })}
                </p>
              </>
            )}
            {images && (
              <label>
                {t("models.image_layout")}
                <select
                  value={half}
                  onChange={(event) => setHalf(event.target.value)}
                >
                  <option value="full">
                    {t("models.standalone_image_layout_option")}
                  </option>
                  <option value="left">
                    {t("models.left_half_layout_option")}
                  </option>
                  <option value="right">
                    {t("models.right_half_layout_option")}
                  </option>
                </select>
              </label>
            )}
            <button
              className="button primary"
              disabled={
                busy || (mode === "dataset" ? !datasetId : !files.length)
              }
              onClick={() => void start()}
            >
              {t("models.run_inference")}
            </button>
          </section>
        </>
      )}
      {job && (
        <section aria-label={t("models.inference_results")}>
          <h3>
            {t("models.inference_session_label", {
              value1: pretty(job.status),
            })}
          </h3>
          {!["queued", "running"].includes(job.status) && (
            <button
              className="button secondary"
              onClick={() => {
                if (window.confirm(t("models.inference_delete_confirmation")))
                  void api
                    .deleteInference(job.id)
                    .then(() => {
                      setJob(null);
                      void refresh();
                    })
                    .catch((error) => setError(String(error)));
              }}
            >
              {t("models.delete_inference_session")}
            </button>
          )}
          {job.error && (
            <p role="alert" className="error-box">
              {job.error}
            </p>
          )}
          {["queued", "running"].includes(job.status) && (
            <>
              <p>
                {t("models.image_completion_summary", {
                  value1: job.processed,
                  value2: job.total,
                })}
              </p>
              <button
                className="button secondary"
                onClick={() =>
                  void api
                    .cancelInference(job.id)
                    .then(setJob)
                    .catch((error) => setError(String(error)))
                }
              >
                {t("models.cancel_inference")}
              </button>
            </>
          )}
          {job.result && (
            <>
              <p>
                {t("models.prediction_count_summary", {
                  value1: job.result.rows,
                })}
              </p>
              {job.result.predictions.length > 0 && (
                <>
                  <DataViewer
                    key={job.id}
                    rows={job.result.predictions}
                    total={job.result.rows}
                  />
                  <DataTable rows={job.result.predictions} />
                </>
              )}
              <div className="inference-gallery">
                {job.result.images.map((image) => (
                  <figure key={image.artifact}>
                    <img
                      src={`/api/v1/inferences/${job.id}/artifacts/${image.artifact}`}
                      alt={t("models.prediction_image_alt", {
                        value1: image.name,
                      })}
                    />
                    <figcaption>{image.name}</figcaption>
                  </figure>
                ))}
              </div>
              {job.artifacts
                .filter((name) => !name.endsWith(".png"))
                .map((name) => (
                  <a
                    className="button secondary"
                    key={name}
                    href={`/api/v1/inferences/${job.id}/artifacts/${name}`}
                    download
                  >
                    {name}
                  </a>
                ))}
            </>
          )}
        </section>
      )}
      <section>
        <h3>{t("models.inference_history")}</h3>
        {history.map((item) => (
          <button
            className="button secondary"
            key={item.id}
            onClick={() =>
              void api
                .inference(item.id)
                .then(setJob)
                .catch((error) => setError(String(error)))
            }
          >
            {item.checkpoint_name}
            {t("models.metadata_separator")}
            {pretty(item.status)}
            {t("models.item_detail_separator")}{" "}
            {new Date(item.created_at).toLocaleString()}
          </button>
        ))}
      </section>
    </div>
  );
}
