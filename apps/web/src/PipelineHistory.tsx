import { pretty } from "./types";
import { t } from "./i18n";
import { useTranslation } from "react-i18next";
import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { Graph } from "./types";
export interface PipelineRevision {
  id: string;
  pipeline_id: string;
  revision: number;
  name: string;
  description: string;
  created_at: string;
  graph: Graph;
  sha256: string;
  restored_from_revision: number | null;
}
export interface RevisionDiff {
  added_nodes: string[];
  removed_nodes: string[];
  changed_nodes: Record<string, string[]>;
  added_connections: string[];
  removed_connections: string[];
  changed_connections: string[];
  metadata_changes: string[];
}
export function PipelineHistory({
  pipelineId,
  onClose,
  onRestore,
  busy,
}: {
  pipelineId: string;
  onClose: () => void;
  onRestore: (revision: number) => void;
  busy: boolean;
}) {
  useTranslation();
  const panel = useRef<HTMLDialogElement>(null);
  const [revisions, setRevisions] = useState<PipelineRevision[]>([]);
  const [selected, setSelected] = useState(0);
  const [diff, setDiff] = useState<RevisionDiff | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    const dialog = panel.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);
  useEffect(() => {
    let active = true;
    void api
      .pipelineHistory(pipelineId)
      .then((items) => {
        if (active) {
          setRevisions(items);
          setSelected(items[0]?.revision || 0);
        }
      })
      .catch((error) => {
        if (active) setError(String(error));
      });
    return () => {
      active = false;
    };
  }, [pipelineId]);
  const current = revisions[0];
  const revision = revisions.find((item) => item.revision === selected);
  useEffect(() => {
    if (!selected || !current) return;
    let active = true;
    void api
      .pipelineDiff(pipelineId, selected, current.revision)
      .then((next) => {
        if (active) setDiff(next);
      })
      .catch((error) => {
        if (active) setError(String(error));
      });
    return () => {
      active = false;
    };
  }, [pipelineId, selected, current]);
  return (
    <dialog
      ref={panel}
      className="revision-dialog"
      aria-label={t("pipelinehistory.pipeline_revision_history")}
      onCancel={onClose}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="panel-heading">
        <h2>{t("pipelinehistory.pipeline_revision_history")}</h2>
        <button className="button secondary" onClick={onClose}>
          {t("pipelinehistory.close_revision_history")}
        </button>
      </div>
      {error && <p role="alert">{error}</p>}
      <p>{t("pipelinehistory.restore_hint")}</p>
      <label>
        {t("pipelinehistory.saved_revision")}
        <select
          aria-label={t("pipelinehistory.saved_revision")}
          value={selected}
          onChange={(event) => setSelected(Number(event.target.value))}
        >
          {revisions.map((item) => (
            <option key={item.id} value={item.revision}>
              {t("pipelinehistory.revision")}
              {item.revision}
              {t("pipelinehistory.revision_label_separator")}{" "}
              {new Date(item.created_at).toLocaleString()}
              {t("pipelinehistory.changed_node_separator")}
              {item.name}
            </option>
          ))}
        </select>
      </label>
      {revision && (
        <>
          <p>
            {t("pipelinehistory.revision_content_summary", {
              value1: revision.graph.nodes.length,
              value2: revision.graph.edges.length,
              value3: " ",
              value4: revision.sha256,
            })}
          </p>
          {revision.restored_from_revision && (
            <p>
              {t("pipelinehistory.restored_revision_summary", {
                value1: revision.restored_from_revision,
              })}
            </p>
          )}
          {diff && (
            <section aria-label={t("pipelinehistory.revision_diff_title")}>
              <h3>
                {t("pipelinehistory.revision_diff_caption", {
                  value1: selected,
                  value2: " ",
                  value3: current?.revision,
                })}
              </h3>
              <p>
                {t("pipelinehistory.node_diff_summary", {
                  value1: diff.added_nodes.join(", ") || pretty("none"),
                  value2: diff.removed_nodes.join(", ") || pretty("none"),
                })}
              </p>
              {Object.entries(diff.changed_nodes).map(([id, fields]) => (
                <p key={id}>
                  {id}
                  {t("pipelinehistory.revision_date_separator")}
                  {fields.join(", ")}
                </p>
              ))}
              <p>
                {t("pipelinehistory.connection_diff_summary", {
                  value1: diff.added_connections.length,
                  value2: " ",
                  value3: diff.removed_connections.length,
                  value4: " ",
                  value5: diff.changed_connections.length,
                })}
              </p>
              {diff.metadata_changes.length > 0 && (
                <p>
                  {t("pipelinehistory.metadata_diff_summary", {
                    value1: diff.metadata_changes.join(", "),
                  })}
                </p>
              )}
            </section>
          )}
          <details>
            <summary>{t("pipelinehistory.saved_pipeline_definition")}</summary>
            <pre>{JSON.stringify(revision.graph, null, 2)}</pre>
          </details>
          <a
            className="button secondary"
            href={`/api/v1/pipelines/${pipelineId}/revisions/${selected}`}
            download={`pipeline-revision-${selected}.json`}
          >
            {t("pipelinehistory.export_this_revision")}
          </a>{" "}
          <button
            className="button primary"
            disabled={busy || selected === current?.revision}
            onClick={() => onRestore(selected)}
          >
            {t("pipelinehistory.restore_selected_revision")}
          </button>
        </>
      )}
    </dialog>
  );
}
