import { t } from "./i18n";
import { useTranslation } from "react-i18next";
import { useState, useRef } from "react";
import { api } from "./api";
import type { Checkpoint } from "./checkpointTypes";
interface Inspection {
  filename: string;
  format: string;
  sha256: string;
  size_bytes: number;
  requires_trust: boolean;
  metadata: unknown;
  inspection: string;
}
export function ModelImport({
  onImported,
}: {
  onImported: (checkpoint: Checkpoint) => void;
}) {
  useTranslation();
  const fileInput = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [metadata, setMetadata] = useState("");
  const [inspection, setInspection] = useState<Inspection | null>(null);
  const [trusted, setTrusted] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const form = () => {
    const value = new FormData();
    if (file) value.append("file", file);
    value.append("metadata", metadata);
    value.append("trusted", String(trusted));
    return value;
  };
  const inspect = async () => {
    setBusy(true);
    setError("");
    setInspection(null);
    setTrusted(false);
    try {
      setInspection(await api.inspectModel(form()));
    } catch (error) {
      setError(String(error));
    } finally {
      setBusy(false);
    }
  };
  const load = async () => {
    setBusy(true);
    setError("");
    try {
      const checkpoint = await api.importModel(form());
      onImported(checkpoint);
      setFile(null);
      if (fileInput.current) fileInput.current.value = "";
      setInspection(null);
      setTrusted(false);
      setMetadata("");
    } catch (error) {
      setError(String(error));
    } finally {
      setBusy(false);
    }
  };
  return (
    <details className="model-import">
      <summary>{t("modelimport.dialog_title")}</summary>
      <p>{t("modelimport.supported_formats_hint")}</p>
      <label>
        {t("modelimport.model_file")}
        <input
          ref={fileInput}
          aria-label={t("modelimport.import_model_file")}
          type="file"
          accept=".zip,.pt,.pth,.joblib,.pkl,.pickle"
          disabled={busy}
          onChange={(event) => {
            setFile(event.target.files?.[0] || null);
            setInspection(null);
            setTrusted(false);
            setError("");
          }}
        />
      </label>
      <label>
        {t("modelimport.metadata_file_label")}
        <textarea
          aria-label={t("modelimport.import_metadata_json")}
          rows={8}
          value={metadata}
          disabled={busy}
          placeholder={t("modelimport.metadata_format_example")}
          onChange={(event) => {
            setMetadata(event.target.value);
            setInspection(null);
            setTrusted(false);
          }}
        />
      </label>
      <button
        className="button secondary"
        disabled={busy || !file}
        onClick={() => void inspect()}
      >
        {t("modelimport.inspect_model_metadata")}
      </button>
      {inspection && (
        <>
          <p>{inspection.inspection}</p>
          <pre aria-label={t("modelimport.model_inspection")}>
            {JSON.stringify(inspection, null, 2)}
          </pre>
          {inspection.requires_trust && (
            <label className="check">
              <input
                type="checkbox"
                checked={trusted}
                disabled={busy}
                onChange={(event) => setTrusted(event.target.checked)}
              />
              {t("modelimport.model_trust_confirmation")}
            </label>
          )}
          <button
            className="button primary"
            disabled={busy || (inspection.requires_trust && !trusted)}
            onClick={() => void load()}
          >
            {busy
              ? t("modelimport.importing")
              : t("modelimport.import_inspected_model")}
          </button>
        </>
      )}
      {error && (
        <p role="alert" className="error-box">
          {error}
        </p>
      )}
    </details>
  );
}
