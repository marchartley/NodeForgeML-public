"""Versioned, closed contracts for executable pipeline graphs."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from nodeforge_api.localization import message


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Position(Contract):
    x: float = 0
    y: float = 0


class DatasetParams(Contract):
    dataset_id: str = ""
    pairing_layout: Literal["folders", "side_by_side"] = "folders"
    input_half: Literal["left", "right"] = "left"
    input_dir: str = ""
    output_dir: str = ""
    target: str = ""
    features: list[str] = Field(default_factory=list, max_length=100)


class SplitParams(Contract):
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    seed: int = Field(default=42, ge=0, le=2147483647)
    strategy: Literal["random", "chronological"] = "random"
    stratify: bool = True


class PreprocessParams(Contract):
    impute: Literal["median", "mean"] = "median"
    scale: bool = True
    pixel_normalized: bool = True
    image_size: Literal[64, 128, 256] = 128
    input_channels: Literal[1, 3] = 3
    output_channels: Literal[1, 3] = 3
    output_interpolation: Literal["bicubic", "nearest"] = "bicubic"
    horizontal_flip: bool = True


class NormalizeParams(PreprocessParams):
    method: Literal["standard", "minmax"] = "standard"
    normalize_targets: bool = False


class ModelParams(Contract):
    checkpoint_interval: int = Field(default=1, ge=1, le=1000)
    resume_checkpoint_id: str = Field(default="", max_length=100)
    image_size: Literal[64, 128, 256] = 128
    input_channels: Literal[1, 3] = 3
    output_channels: Literal[1, 3] = 3
    task: Literal[
        "classification",
        "regression",
        "image_translation",
        "clustering",
        "anomaly_detection",
        "dimensionality_reduction",
        "retrieval",
        "text_classification",
        "forecasting",
        "image_segmentation",
        "image_restoration",
    ] = "classification"
    algorithm: Literal[
        "random_forest",
        "logistic_regression",
        "linear_regression",
        "decision_tree",
        "pix2pix",
        "lagged_ridge",
        "unet_binary",
        "unet_l1",
        "svm",
        "knn",
        "naive_bayes",
        "gradient_boosting",
        "mlp",
        "ridge",
        "lasso",
        "elastic_net",
        "svr",
        "quantile",
        "kmeans",
        "gaussian_mixture",
        "dbscan",
        "agglomerative",
        "isolation_forest",
        "one_class_svm",
        "pca",
        "truncated_svd",
        "nearest_neighbors",
        "text_retrieval",
        "tfidf_logistic",
        "tfidf_naive_bayes",
    ] = "random_forest"
    history: int = Field(default=8, ge=1, le=128)
    horizon: int = Field(default=1, ge=1, le=128)
    n_clusters: int = Field(default=3, ge=2, le=100)
    n_components: int = Field(default=2, ge=1, le=100)
    n_neighbors: int = Field(default=5, ge=1, le=100)
    alpha: float = Field(default=1, gt=0, le=1000)
    quantile: float = Field(default=0.5, gt=0, lt=1)
    contamination: float = Field(default=0.1, gt=0, le=0.5)
    eps: float = Field(default=0.5, gt=0, le=1000)
    min_samples: int = Field(default=5, ge=2, le=1000)
    n_estimators: int = Field(default=100, ge=10, le=300)
    max_depth: int = Field(default=8, ge=1, le=30)
    c: float = Field(default=1, ge=0.001, le=1000)
    epochs: int = Field(default=20, ge=1, le=1000)
    batch_size: int = Field(default=1, ge=1, le=16)
    learning_rate: float = Field(default=0.0002, ge=0.000001, le=0.01)
    l1_weight: float = Field(default=100, ge=0, le=1000)
    base_filters: Literal[8, 16, 32, 64] = 16
    device: Literal["cpu", "cuda", "auto"] = "cpu"


class DatasetNode(Contract):
    id: str = Field(min_length=1, max_length=100)
    kind: Literal["dataset"]
    position: Position = Field(default_factory=Position)
    params: DatasetParams = Field(default_factory=DatasetParams)


class SplitNode(Contract):
    id: str = Field(min_length=1, max_length=100)
    kind: Literal["split"]
    position: Position = Field(default_factory=Position)
    params: SplitParams = Field(default_factory=SplitParams)


class ExtractNode(Contract):
    id: str = Field(min_length=1, max_length=100)
    kind: Literal["extract"]
    position: Position = Field(default_factory=Position)
    params: DatasetParams = Field(default_factory=DatasetParams)


class DenormalizeNode(Contract):
    id: str = Field(min_length=1, max_length=100)
    kind: Literal["denormalize"]
    position: Position = Field(default_factory=Position)
    params: Contract = Field(default_factory=Contract)


class PreprocessNode(Contract):
    id: str = Field(min_length=1, max_length=100)
    kind: Literal["preprocess"]
    position: Position = Field(default_factory=Position)
    params: NormalizeParams = Field(default_factory=NormalizeParams)


class ModelNode(Contract):
    id: str = Field(min_length=1, max_length=100)
    kind: Literal["model"]
    position: Position = Field(default_factory=Position)
    params: ModelParams = Field(default_factory=ModelParams)


class EvaluateNode(Contract):
    id: str = Field(min_length=1, max_length=100)
    kind: Literal["evaluate"]
    position: Position = Field(default_factory=Position)
    params: Contract = Field(default_factory=Contract)


class ScriptParams(Contract):
    source: str = Field(default="", max_length=65536)
    timeout_seconds: int = Field(default=60, ge=1, le=3600)


class ScriptNode(Contract):
    id: str = Field(min_length=1, max_length=100)
    kind: Literal["script"]
    position: Position = Field(default_factory=Position)
    params: ScriptParams = Field(default_factory=ScriptParams)


Node = Annotated[
    DatasetNode
    | ExtractNode
    | SplitNode
    | PreprocessNode
    | DenormalizeNode
    | ModelNode
    | EvaluateNode
    | ScriptNode,
    Field(discriminator="kind"),
]


class Edge(Contract):
    id: str = Field(min_length=1, max_length=100)
    source: str
    target: str
    sourceHandle: str | None = None
    targetHandle: str | None = None


class Graph(Contract):
    version: Literal[1, 2] = 1
    nodes: list[Node] = Field(default_factory=list, max_length=30)
    edges: list[Edge] = Field(default_factory=list, max_length=50)


class PipelineInput(Contract):
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=2000)
    graph: Graph


class ImagePathInput(Contract):
    name: str = Field(default="", max_length=150)
    pairing_layout: Literal["side_by_side", "folders"] = "side_by_side"
    input_half: Literal["left", "right"] = "left"
    path: str = Field(default="", max_length=4096)
    input_path: str = Field(default="", max_length=4096)
    output_path: str = Field(default="", max_length=4096)


class DatasetRename(Contract):
    name: str = Field(min_length=1, max_length=150)


class RunInput(Contract):
    allow_scripts: bool = False
    pipeline_id: str


KINDS = ["dataset", "split", "preprocess", "model", "evaluate"]

CATALOG: list[dict[str, Any]] = [
    {
        "kind": "dataset",
        "title": message("models.dataset_105268"),
        "description": message("models.choose_a_csv_target_and_feature_columns_b43988"),
        "input": None,
        "output": "table",
        "defaults": DatasetParams().model_dump(),
    },
    {
        "kind": "split",
        "title": message("models.train_test_split_c3fe03"),
        "description": message(
            "models.reserve_unseen_test_rows_before_fitting_any_t_422d93"
        ),
        "input": "table",
        "output": "split",
        "defaults": SplitParams().model_dump(),
    },
    {
        "kind": "preprocess",
        "title": message("models.preprocess_989311"),
        "description": message(
            "models.impute_numeric_values_encode_categories_and_o_e243e2"
        ),
        "input": "split",
        "output": "prepared",
        "defaults": PreprocessParams().model_dump(),
    },
    {
        "kind": "model",
        "title": message("models.train_model_6a118c"),
        "description": message(
            "models.fit_a_classifier_or_regressor_on_the_training_76238c"
        ),
        "input": "prepared",
        "output": "model",
        "defaults": ModelParams().model_dump(),
    },
    {
        "kind": "evaluate",
        "title": message("models.evaluate_d71325"),
        "description": message(
            "models.compute_held_out_metrics_and_export_predictio_b42031"
        ),
        "input": "model",
        "output": None,
        "defaults": {},
    },
]
