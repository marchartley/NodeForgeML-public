import { DatasetPlot } from "./DataViewer";
import { pretty } from "./types";
import { t } from "./i18n";
import { useTranslation } from "react-i18next";
import { useRef, useState } from "react";
import {
  Upload,
  Database,
  Flower2,
  Activity,
  Trash2,
  Table2,
  FileSpreadsheet,
  ArrowUpRight,
} from "lucide-react";
import type { Dataset, ImagePathInput, ImageUploadOptions } from "./types";
import { date } from "./types";
import { ImageSourceForm } from "./ImageSourceForm";
import { EditableDatasetName } from "./EditableDatasetName";
export function DataTable({
  rows,
  columns,
}: {
  rows: Record<string, string | number | null>[];
  columns?: string[];
}) {
  useTranslation();
  const names = columns || Object.keys(rows[0] || {});
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            {names.map((name) => (
              <th key={name}>{name}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index}>
              {names.map((name) => (
                <td key={name}>
                  {row[name] === null || row[name] === undefined ? (
                    <span className="null">{t("datasets.null")}</span>
                  ) : (
                    String(row[name])
                  )}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
export function Datasets({
  datasets,
  busy,
  onUpload,
  onSample,
  onUploadDirectory,
  onRegisterPaths,
  onRename,
  onDelete,
  onUse,
}: {
  datasets: Dataset[];
  busy: boolean;
  onUpload: (file: File) => Promise<void>;
  onUploadDirectory: (
    files: File[],
    options?: ImageUploadOptions,
  ) => Promise<void>;
  onRegisterPaths: (body: ImagePathInput) => Promise<void>;
  onRename: (id: string, name: string) => Promise<Dataset>;
  onSample: (name: "iris" | "diabetes") => Promise<void>;
  onDelete: (id: string) => Promise<void>;
  onUse: (dataset: Dataset) => void;
}) {
  useTranslation();
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const selected = datasets.find((d) => d.id === selectedId) || datasets[0];
  return (
    <div className="page datasets-page">
      <div className="page-heading">
        <div>
          <h1>{t("datasets.workspace_badge")}</h1>
          <p>{t("datasets.library_intro")}</p>
        </div>
        <span className="count-badge">
          {t("datasets.dataset_count", { count: datasets.length })}
        </span>
      </div>
      <div
        className={`upload-zone ${dragging ? "dragging" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          const file = e.dataTransfer.files[0];
          if (file && !busy)
            void onUpload(file).then(() => setSelectedId(null));
        }}
      >
        <span className="upload-icon">
          <Upload size={23} />
        </span>
        <div>
          <h3>{t("datasets.csv_upload_title")}</h3>
          <p>{t("datasets.csv_upload_requirements")}</p>
        </div>
        <button
          className="button secondary"
          disabled={busy}
          onClick={() => input.current?.click()}
        >
          <Upload size={15} />
          {busy ? t("datasets.importing") : t("datasets.browse_files")}
        </button>
        <input
          ref={input}
          aria-label={t("datasets.upload_csv_dataset")}
          type="file"
          accept=".csv,text/csv"
          hidden
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) void onUpload(file).then(() => setSelectedId(null));
            e.target.value = "";
          }}
        />
      </div>
      <ImageSourceForm
        busy={busy}
        onUpload={async (files, options) => {
          await onUploadDirectory(files, options);
          setSelectedId(null);
        }}
        onRegister={async (body) => {
          await onRegisterPaths(body);
          setSelectedId(null);
        }}
      />
      <div className="sample-grid">
        <button
          disabled={busy}
          onClick={() => void onSample("iris").then(() => setSelectedId(null))}
        >
          <span className="sample-icon green">
            <Flower2 size={20} />
          </span>
          <div>
            <strong>{t("datasets.iris_sample")}</strong>
            <small>{t("datasets.iris_sample_summary")}</small>
          </div>
          <span className="sample-tag">
            {t("datasets.sample_section_title")}
          </span>
          <ArrowUpRight size={17} />
        </button>
        <button
          disabled={busy}
          onClick={() =>
            void onSample("diabetes").then(() => setSelectedId(null))
          }
        >
          <span className="sample-icon amber">
            <Activity size={20} />
          </span>
          <div>
            <strong>{t("datasets.diabetes_sample")}</strong>
            <small>{t("datasets.diabetes_sample_summary")}</small>
          </div>
          <span className="sample-tag">
            {t("datasets.sample_section_title")}
          </span>
          <ArrowUpRight size={17} />
        </button>
      </div>
      <div className="data-layout">
        <section className="panel dataset-list">
          <div className="panel-heading">
            <Database size={15} />
            <h2>{t("datasets.dataset_library")}</h2>
          </div>
          {datasets.length === 0 ? (
            <div className="empty small">
              <FileSpreadsheet size={30} />
              <h3>{t("datasets.no_datasets_yet")}</h3>
              <p>{t("datasets.library_empty_hint")}</p>
            </div>
          ) : (
            datasets.map((dataset) => (
              <div
                className={`dataset-row ${selected?.id === dataset.id ? "active" : ""}`}
                key={dataset.id}
                onClick={() => setSelectedId(dataset.id)}
              >
                <button
                  className="icon-button"
                  aria-label={t("datasets.open_dataset_label", {
                    value1: dataset.name,
                  })}
                  onClick={() => setSelectedId(dataset.id)}
                >
                  <FileSpreadsheet size={18} />
                </button>
                <div>
                  <EditableDatasetName dataset={dataset} onRename={onRename} />
                  <small>
                    {dataset.type === "images"
                      ? t("datasets.image_dataset_summary", {
                          value1: dataset.rows.toLocaleString(),
                          value2:
                            dataset.source_mode === "path"
                              ? t("datasets.local_path")
                              : "uploaded",
                        })
                      : t("datasets.tabular_dataset_summary", {
                          value1: dataset.rows.toLocaleString(),
                          value2: dataset.columns.length,
                        })}
                  </small>
                </div>
                <span>
                  {Math.max(1, Math.round(dataset.size_bytes / 1024))}
                  {t("datasets.file_size_unit")}
                </span>
              </div>
            ))
          )}
        </section>
        <section className="panel dataset-preview">
          {selected ? (
            <>
              <div className="panel-heading">
                <Table2 size={16} />
                <h2>
                  <EditableDatasetName
                    key={selected.id}
                    dataset={selected}
                    onRename={onRename}
                  />
                </h2>
                <button
                  className="icon-button danger"
                  title={t("datasets.delete_dataset")}
                  aria-label={t("datasets.delete_dataset")}
                  disabled={busy}
                  onClick={() => {
                    if (
                      confirm(
                        t("datasets.delete_confirmation", {
                          value1: selected.name,
                        }),
                      )
                    )
                      void onDelete(selected.id);
                  }}
                >
                  <Trash2 size={15} />
                </button>
                <button
                  className="button primary compact"
                  onClick={() => onUse(selected)}
                >
                  {t("datasets.build_a_pipeline")}
                  <ArrowUpRight size={14} />
                </button>
              </div>
              {selected.type === "images" ? (
                <ImageDirectoryPreview dataset={selected} />
              ) : (
                <>
                  {" "}
                  <div className="dataset-facts">
                    <span>
                      <strong>{selected.rows.toLocaleString()}</strong>
                      {t("datasets.row_count_suffix")}
                    </span>
                    <span>
                      <strong>{selected.columns.length}</strong>
                      {t("datasets.column_count_suffix")}
                    </span>
                    <span>
                      <strong>
                        {selected.columns.reduce(
                          (sum, c) => sum + c.missing,
                          0,
                        )}
                      </strong>{" "}
                      {t("datasets.missing_values")}
                    </span>
                    <span>
                      {t("datasets.date_added_prefix")}
                      {date(selected.created_at)}
                    </span>
                  </div>
                  <div className="preview-caption">
                    {t("datasets.first_n_rows", {
                      count: selected.preview.length,
                    })}
                    {/* {selected.preview.length} */}
                  </div>
                  <DataTable
                    rows={selected.preview}
                    columns={selected.columns.map((c) => c.name)}
                  />
                  <DatasetPlot key={selected.id} id={selected.id} />
                  <details className="schema-details">
                    <summary>{t("datasets.column_types_data_quality")}</summary>
                    <table>
                      <thead>
                        <tr>
                          <th>{t("datasets.column")}</th>
                          <th>{t("datasets.type")}</th>
                          <th>{t("datasets.missing")}</th>
                          <th>{t("datasets.unique")}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {selected.columns.map((c) => (
                          <tr key={c.name}>
                            <td>{c.name}</td>
                            <td>{pretty(c.type)}</td>
                            <td>{c.missing}</td>
                            <td>{c.unique}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <p className="field-hint">
                      {t("datasets.digest_summary", {
                        value1: selected.sha256,
                      })}
                    </p>
                  </details>
                </>
              )}
            </>
          ) : (
            <div className="empty">
              <Table2 size={32} />
              <h3>{t("datasets.preview_empty_title")}</h3>
              <p>{t("datasets.preview_empty_hint")}</p>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
function ImageDirectoryPreview({ dataset }: { dataset: Dataset }) {
  useTranslation();
  return (
    <>
      <div className="dataset-facts">
        <span>
          <strong>{dataset.rows}</strong>
          {t("datasets.image_count_suffix")}
        </span>
        <span>
          <strong>{dataset.folders?.length || 0}</strong>
          {t("datasets.subfolder_count_suffix")}
        </span>
        <span>
          {dataset.source_mode === "path"
            ? t("datasets.read_from_local_paths")
            : t("datasets.uploaded_snapshot")}
        </span>
        <span>
          {t("datasets.date_added_prefix")}
          {date(dataset.created_at)}
        </span>
      </div>
      <div className="image-dataset-description">
        <p>{t("datasets.image_pipeline_hint")}</p>
        <p>
          {dataset.source_mode === "path"
            ? t("datasets.local_path_storage_hint")
            : t("datasets.uploaded_storage_hint")}
        </p>
      </div>
      {dataset.source_mode === "path" && (
        <div className="image-source-paths">
          {Object.entries(dataset.source_paths || {}).map(([role, path]) => (
            <p key={role}>
              <strong>{role}</strong>
              <code>{path}</code>
            </p>
          ))}
        </div>
      )}
      <div className="image-gallery">
        {dataset.images?.slice(0, 12).map((image) => (
          <figure key={image.index}>
            <img
              loading="lazy"
              src={`/api/v1/datasets/${dataset.id}/images/${image.index}`}
              alt={image.path}
            />
            <figcaption title={image.path}>
              {image.path}
              <small>
                {image.width}
                {t("datasets.image_dimensions_separator")}
                {image.height}
                {t("datasets.image_detail_separator")}
                {image.mode}
              </small>
            </figcaption>
          </figure>
        ))}
      </div>
      <p className="field-hint image-dataset-description">
        {t("datasets.image_preview_summary", {
          value1: " ",
          value2:
            dataset.fingerprint_method === "file_metadata"
              ? t("datasets.file_index_fingerprint")
              : t("datasets.content_sha_256"),
          value3: dataset.sha256,
        })}
      </p>
    </>
  );
}
