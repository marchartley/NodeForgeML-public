import { t } from "./i18n";
import { useTranslation } from "react-i18next";
import { useState } from "react";
import { api } from "./api";
import { parseScript } from "./scriptContract";
import type { Params } from "./types";
export function ScriptControls({
  params,
  update,
}: {
  params: Params;
  update: (params: Params) => void;
}) {
  useTranslation();
  const [feedback, setFeedback] = useState("");
  const [checking, setChecking] = useState(false);
  const source = params.source || "";
  let description: string;
  try {
    const contract = parseScript(source);
    description = t("scriptcontrols.declaration_summary", {
      value1: contract.name,
      value2: contract.inputs.length,
      value3: contract.outputs.length,
    });
  } catch (error) {
    description =
      error instanceof Error
        ? error.message
        : t("scriptcontrols.invalid_declaration");
  }
  const inspect = async (value: string) => {
    setChecking(true);
    try {
      const contract = await api.inspectScript(value);
      setFeedback(
        t("scriptcontrols.inspection_success", {
          value1: contract.name,
        }),
      );
    } catch (error) {
      setFeedback(
        error instanceof Error
          ? error.message
          : t("scriptcontrols.inspection_failed"),
      );
    } finally {
      setChecking(false);
    }
  };
  return (
    <section className="script-controls">
      <p className="tip">{t("scriptcontrols.script_permissions_hint")}</p>
      <label>
        {t("scriptcontrols.python_file")}
        <input
          type="file"
          accept=".py,text/x-python"
          aria-label={t("scriptcontrols.upload_python_script")}
          onChange={(event) => {
            const file = event.target.files?.[0];
            event.target.value = "";
            if (!file) return;
            if (file.size > 65536) {
              setFeedback(t("scriptcontrols.script_file_size_error"));
              return;
            }
            void file
              .text()
              .then((value) => {
                update({ source: value });
                void inspect(value);
              })
              .catch((error) => setFeedback(String(error)));
          }}
        />
      </label>
      <label>
        {t("scriptcontrols.python_source")}
        <textarea
          className="script-source"
          aria-label={t("scriptcontrols.python_source")}
          rows={16}
          spellCheck={false}
          value={source}
          onChange={(event) => {
            update({ source: event.target.value });
            setFeedback("");
          }}
        />
      </label>
      <p className="field-hint">
        {t("scriptcontrols.port_declaration_hint", {
          value1: description,
        })}
      </p>
      <label>
        {t("scriptcontrols.script_timeout_seconds")}
        <input
          type="number"
          min="1"
          max="3600"
          value={params.timeout_seconds ?? 60}
          onChange={(event) =>
            update({ timeout_seconds: Number(event.target.value) })
          }
        />
      </label>
      <button
        className="button secondary"
        disabled={checking}
        onClick={() => void inspect(source)}
      >
        {checking
          ? t("scriptcontrols.inspecting")
          : t("scriptcontrols.inspect_script")}
      </button>
      {feedback && (
        <p role="status" className="field-hint">
          {feedback}
        </p>
      )}
    </section>
  );
}
