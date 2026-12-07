import { t } from "./i18n";
import { useTranslation } from "react-i18next";
import { useRef, useState } from "react";
import { Pencil } from "lucide-react";
import type { Dataset } from "./types";
export function EditableDatasetName({
  dataset,
  onRename,
}: {
  dataset: Dataset;
  onRename: (id: string, name: string) => Promise<Dataset>;
}) {
  useTranslation();
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(dataset.name);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const cancelled = useRef(false);
  const pending = useRef(false);
  const input = useRef<HTMLInputElement>(null);
  const commit = async () => {
    if (cancelled.current || pending.current) return;
    const name = draft.trim();
    if (!name) {
      setError(t("editabledatasetname.name_required"));
      input.current?.focus();
      return;
    }
    if (name === dataset.name) {
      setEditing(false);
      return;
    }
    pending.current = true;
    setSaving(true);
    setError("");
    try {
      await onRename(dataset.id, name);
      setEditing(false);
    } catch (failure) {
      setError(
        failure instanceof Error
          ? failure.message
          : t("editabledatasetname.could_not_rename_dataset"),
      );
    } finally {
      pending.current = false;
      setSaving(false);
    }
  };
  return (
    <span
      className="editable-dataset-name nodrag nowheel"
      onClick={(event) => event.stopPropagation()}
      onKeyDown={(event) => event.stopPropagation()}
    >
      {editing ? (
        <>
          <input
            ref={input}
            autoFocus
            aria-label={t("editabledatasetname.dataset_name")}
            aria-invalid={Boolean(error)}
            maxLength={150}
            disabled={saving}
            value={draft}
            onChange={(event) => {
              setDraft(event.target.value);
              setError("");
            }}
            onBlur={() => void commit()}
            onKeyDown={(event) => {
              if (event.key === t("editabledatasetname.rename_submit_key")) {
                event.preventDefault();
                void commit();
              }
              if (event.key === t("editabledatasetname.rename_cancel_key")) {
                event.preventDefault();
                cancelled.current = true;
                setEditing(false);
                setError("");
              }
            }}
          />
          {error && (
            <small className="rename-error" role="alert">
              {error}
            </small>
          )}
        </>
      ) : (
        <button
          className="dataset-name-button"
          title={t("editabledatasetname.click_to_rename_dataset")}
          aria-label={t("editabledatasetname.rename_button_label", {
            value1: dataset.name,
          })}
          onClick={() => {
            cancelled.current = false;
            setDraft(dataset.name);
            setError("");
            setEditing(true);
          }}
        >
          <span>{dataset.name}</span>
          <Pencil size={11} />
        </button>
      )}
    </span>
  );
}
