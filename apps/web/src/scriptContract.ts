import { t } from "./i18n";
import type { Definition, Port } from "./ports";
export const scriptTypes = [
  "dataset",
  "paired_data",
  "features",
  "targets",
  "normalization",
  "model",
  "predictions",
  "metrics",
];
export interface ScriptContract extends Definition {
  version: 1;
  name: string;
  description: string;
}
export function parseScript(source: string): ScriptContract {
  let header: unknown;
  for (const line of source.split(/\r?\n/)) {
    const text = line.trim();
    if (!text) continue;
    if (!text.startsWith("#")) break;
    if (text.startsWith("# nodeforge:")) {
      if (header !== undefined)
        throw new Error(t("scriptcontract.duplicate_script_header"));
      header = JSON.parse(text.slice(text.indexOf(":") + 1));
    }
  }
  if (!header || typeof header !== "object")
    throw new Error(t("scriptcontract.script_header_missing"));
  const declaration = header as Record<string, unknown>;
  if (declaration.version !== 1)
    throw new Error(t("scriptcontract.unsupported_header_version"));
  const result: ScriptContract = {
    version: 1,
    name: String(declaration.name || t("scriptcontract.python_script")),
    description: String(declaration.description || ""),
    inputs: [],
    outputs: [],
  };
  for (const direction of ["inputs", "outputs"] as const) {
    const ports = declaration[direction];
    if (!ports || typeof ports !== "object" || Array.isArray(ports))
      throw new Error(
        t("scriptcontract.invalid_port_group", {
          value1: direction,
        }),
      );
    const entries = Object.entries(ports);
    if (entries.length > 16 || (direction === "outputs" && !entries.length))
      throw new Error(t("scriptcontract.invalid_port_count"));
    result[direction] = entries.map(([name, value]): Port => {
      const spec = typeof value === "string" ? { type: value } : value;
      if (
        !/^[a-zA-Z][a-zA-Z0-9_]{0,39}$/.test(name) ||
        !spec ||
        typeof spec !== "object" ||
        !scriptTypes.includes(spec.type) ||
        (spec.required !== undefined && typeof spec.required !== "boolean")
      )
        throw new Error(
          t("scriptcontract.invalid_port", {
            value1: name,
          }),
        );
      return { name, type: spec.type, required: spec.required ?? true };
    });
  }
  return result;
}
export const defaultScript =
  '# nodeforge: {"version":1,"name":"Paired data passthrough","inputs":{"data":"paired_data"},"outputs":{"data":"paired_data"}}\ndef run(inputs, context):\n    print("Processing", len(inputs["data"]["ids"]), "samples")\n    return {"data": inputs["data"]}\n';
