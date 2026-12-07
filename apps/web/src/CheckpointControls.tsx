import { t } from "./i18n";
import { useTranslation } from "react-i18next";
import { useEffect, useState } from "react";
import { api } from "./api";
import type { Params } from "./types";
import type { Checkpoint } from "./checkpointTypes";
export function CheckpointControls({
  params,
  update,
}: {
  params: Params;
  update: (params: Params) => void;
}) {
  useTranslation();
  const [items, setItems] = useState<Checkpoint[]>([]);
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    void api
      .checkpoints()
      .then((list) => {
        if (active) setItems(list.filter((c) => c.resumable));
      })
      .catch((error) => {
        if (active) setError(String(error));
      });
    return () => {
      active = false;
    };
  }, []);
  return (
    <fieldset>
      <legend>{t("checkpointcontrols.training_checkpoints")}</legend>
      <label>
        {t("checkpointcontrols.save_every_n_epochs")}
        <input
          type="number"
          min={1}
          max={1000}
          value={params.checkpoint_interval ?? 1}
          onChange={(event) =>
            update({ checkpoint_interval: Number(event.target.value) })
          }
        />
      </label>
      <label>
        {t("checkpointcontrols.resume_from_checkpoint")}
        <select
          value={params.resume_checkpoint_id || ""}
          onChange={(event) =>
            update({ resume_checkpoint_id: event.target.value })
          }
        >
          <option value="">{t("checkpointcontrols.start_new_training")}</option>
          {items
            .filter((c) => c.signature.task === params.task)
            .map((c) => (
              <option key={c.id} value={c.id}>
                {c.pipeline_name}
                {t("checkpointcontrols.checkpoint_epoch_prefix")}
                {c.epoch}
                {t("checkpointcontrols.checkpoint_detail_separator")}{" "}
                {t(
                  c.final
                    ? "checkpointcontrols.final"
                    : "checkpointcontrols.periodic",
                )}
                {t("checkpointcontrols.checkpoint_date_separator")}
                {c.id.slice(0, 8)}
              </option>
            ))}
        </select>
      </label>
      <p className="field-hint">{t("checkpointcontrols.resume_hint")}</p>
      {error && <p role="alert">{error}</p>}
    </fieldset>
  );
}
