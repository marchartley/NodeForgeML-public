import { t, i18n } from "./i18n";
import type { PipelineRevision, RevisionDiff } from "./PipelineHistory";
import type { Checkpoint, InferenceJob } from "./checkpointTypes";
import type { ScriptContract } from "./scriptContract";
import type {
  Dataset,
  Graph,
  ImageFile,
  ImagePathInput,
  ImageUploadOptions,
  Params,
  Run,
  SavedPipeline,
  Validation,
} from "./types";
export interface HealthResponse {
  status: "ok";
  service: "nodeforge-api";
}
function isHealthResponse(value: unknown): value is HealthResponse {
  return (
    typeof value === "object" &&
    value !== null &&
    "status" in value &&
    value.status === "ok" &&
    "service" in value &&
    value.service === "nodeforge-api"
  );
}
export async function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await fetch("/api/v1/health", { signal });
  if (!response.ok)
    throw new Error(
      t("api.health_http_error", {
        value1: response.status,
      }),
    );
  const body: unknown = await response.json();
  if (!isHealthResponse(body))
    throw new Error(t("api.invalid_health_response"));
  return body;
}
async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`/api/v1${path}`, {
    ...options,
    headers: {
      ...options?.headers,
      "Accept-Language": i18n.resolvedLanguage || "en",
    },
  });
  if (!response.ok) {
    let message = t("api.request_error", {
      value1: response.status,
    });
    try {
      const body = (await response.json()) as {
        detail?: unknown;
      };
      if (typeof body.detail === "string") message = body.detail;
      else if (Array.isArray(body.detail))
        message = body.detail
          .map((item: unknown) => {
            if (typeof item === "string") return item;
            if (item && typeof item === "object" && "msg" in item) {
              const value = item as { msg: unknown; loc?: unknown };
              const field = Array.isArray(value.loc)
                ? value.loc.filter((part) => part !== "body").join(".")
                : "";
              return field
                ? t("api.field_error", { field, message: value.msg })
                : String(value.msg);
            }
            return JSON.stringify(item);
          })
          .join("\n");
    } catch {
      /* Keep the HTTP error when the response is not JSON. */
    }
    throw new Error(message);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}
const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});
export const api = {
  pipelines: () => request<SavedPipeline[]>("/pipelines"),
  save: (
    body: Pick<SavedPipeline, "name" | "description" | "graph">,
    id?: string,
  ) =>
    request<SavedPipeline>(
      id ? `/pipelines/${id}` : "/pipelines",
      json(id ? "PUT" : "POST", body),
    ),
  pipelineHistory: (id: string) =>
    request<PipelineRevision[]>(`/pipelines/${id}/revisions`),
  pipelineDiff: (id: string, revision: number, against: number) =>
    request<RevisionDiff>(
      `/pipelines/${id}/revisions/${revision}/diff?against=${against}`,
    ),
  restorePipeline: (id: string, revision: number) =>
    request<SavedPipeline>(`/pipelines/${id}/revisions/${revision}/restore`, {
      method: "POST",
    }),
  deletePipeline: (id: string) =>
    request<void>(`/pipelines/${id}`, { method: "DELETE" }),
  datasets: () => request<Dataset[]>("/datasets"),
  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<Dataset>("/datasets", { method: "POST", body: form });
  },
  uploadDirectory: (files: File[], options: ImageUploadOptions = {}) => {
    const images = files
      .map((file, index) => ({
        file,
        path: options.paths?.[index] || file.webkitRelativePath || file.name,
      }))
      .filter(({ file }) => /\.(png|jpe?g|webp|bmp|tiff?)$/i.test(file.name));
    if (!images.length)
      return Promise.reject(new Error(t("api.empty_image_directory")));
    if (
      images.length > 1000 ||
      images.reduce((sum, { file }) => sum + file.size, 0) > 256 * 1024 * 1024
    )
      return Promise.reject(new Error(t("api.image_upload_limit")));
    const form = new FormData();
    images.forEach(({ file }) => form.append("files", file));
    form.append("paths", JSON.stringify(images.map(({ path }) => path)));
    form.append(
      "name",
      options.name?.trim() ||
        (images[0]?.file.webkitRelativePath || "").split("/")[0] ||
        t("api.image_directory"),
    );
    form.append("pairing_layout", options.pairing_layout || "side_by_side");
    form.append("input_half", options.input_half || "left");
    return request<Dataset>("/datasets/images", { method: "POST", body: form });
  },
  registerImagePaths: (body: ImagePathInput) =>
    request<Dataset>("/datasets/images/path", json("POST", body)),
  renameDataset: (id: string, name: string) =>
    request<Dataset>(`/datasets/${id}`, json("PATCH", { name })),
  previewPairs: (id: string, params: Params) =>
    request<{
      count: number;
      input: ImageFile;
      output: ImageFile;
    }>(`/datasets/${id}/pairs/preview`, json("POST", params)),
  sample: (name: "iris" | "diabetes") =>
    request<Dataset>(`/datasets/sample/${name}`, { method: "POST" }),
  deleteDataset: (id: string) =>
    request<void>(`/datasets/${id}`, { method: "DELETE" }),
  validate: (graph: Graph) =>
    request<Validation>("/validate", json("POST", graph)),
  startInference: (form: FormData) =>
    request<InferenceJob>("/inferences", { method: "POST", body: form }),
  inferences: () => request<InferenceJob[]>("/inferences"),
  inference: (id: string) => request<InferenceJob>(`/inferences/${id}`),
  cancelInference: (id: string) =>
    request<InferenceJob>(`/inferences/${id}/cancel`, { method: "POST" }),
  deleteInference: (id: string) =>
    request<void>(`/inferences/${id}`, { method: "DELETE" }),
  inspectModel: (form: FormData) =>
    request<{
      filename: string;
      format: string;
      sha256: string;
      size_bytes: number;
      requires_trust: boolean;
      metadata: unknown;
      inspection: string;
    }>("/model-imports/inspect", { method: "POST", body: form }),
  importModel: (form: FormData) =>
    request<Checkpoint>("/model-imports", { method: "POST", body: form }),
  deleteCheckpoint: (id: string) =>
    request<void>(`/checkpoints/${id}`, { method: "DELETE" }),
  checkpoints: () => request<Checkpoint[]>("/checkpoints"),
  checkpoint: (id: string) => request<Checkpoint>(`/checkpoints/${id}`),
  runs: () => request<Run[]>("/runs"),
  threshold: (id: string, label: string, threshold: number) =>
    request<Record<string, string | number | null>>(
      `/runs/${id}/threshold?positive_class=${encodeURIComponent(label)}&threshold=${threshold}`,
    ),
  run: (id: string) => request<Run>(`/runs/${id}`),
  start: (pipeline_id: string, allow_scripts = false) =>
    request<Run>("/runs", json("POST", { pipeline_id, allow_scripts })),
  inspectScript: (source: string) =>
    request<ScriptContract>("/scripts/inspect", json("POST", { source })),
  cancel: (id: string) =>
    request<Run>(`/runs/${id}/cancel`, { method: "POST" }),
  deleteRun: (id: string) => request<void>(`/runs/${id}`, { method: "DELETE" }),
};
