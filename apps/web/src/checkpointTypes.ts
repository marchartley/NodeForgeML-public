export interface Checkpoint {
  id: string;
  created_at: string;
  run_id: string;
  pipeline_name: string;
  node_id: string;
  format: "pix2pix" | "sklearn";
  epoch: number;
  final: boolean;
  resumable: boolean;
  signature: {
    task: string;
    features?: string[];
    preprocess?: Record<string, unknown>;
  };
  parent_checkpoint_id: string | null;
  sha256: string;
  size_bytes: number;
  provenance?: Record<string, unknown>;
}

export interface InferenceJob {
  id: string;
  checkpoint_id: string;
  checkpoint_name: string;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  cancel_requested: boolean;
  created_at: string;
  error: string | null;
  processed: number;
  total: number;
  result: {
    rows: number;
    predictions: Record<string, string | number | null>[];
    images: { name: string; artifact: string }[];
  } | null;
  artifacts: string[];
}
