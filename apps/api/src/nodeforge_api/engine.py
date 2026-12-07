"""One local worker; immutable run snapshots and train-only preprocessing."""

import json
import math
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from nodeforge_api.datasets import preview, read_frame
from nodeforge_api.localization import language, message, reset_language, set_language
from nodeforge_api.models import Graph
from nodeforge_api.storage import Store, now

ACTIVE = ("queued", "running")


class Cancelled(Exception):
    pass


class Engine:
    def __init__(self, store: Store):
        self.store = store
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nodeforge")
        self.lock = threading.RLock()
        self.stopping = False

    def shutdown(self) -> None:
        self.stopping = True
        with self.lock:
            for run in self.store.list("runs"):
                if run["status"] in ACTIVE:
                    run.update(cancel_requested=True)
                    self.store.put("runs", run)
        self.pool.shutdown(wait=True, cancel_futures=False)

    def submit(
        self, pipeline: dict[str, Any], allow_scripts: bool = False
    ) -> dict[str, Any]:
        with self.lock:
            if (
                sum(
                    r["status"] in ACTIVE
                    for r in self.store.list("runs") + self.store.list("inferences")
                )
                >= 5
            ):
                raise ValueError(
                    message(
                        "engine.five_runs_are_already_queued_or_running_wait__b9b291"
                    )
                )
            dataset_node = next(
                (n for n in pipeline["graph"]["nodes"] if n["kind"] == "dataset"), None
            )
            dataset = (
                self.store.get("datasets", dataset_node["params"]["dataset_id"])
                if dataset_node
                else {
                    "id": "script",
                    "name": message("engine.script_data_32f4d6"),
                    "sha256": "",
                }
            )
            run = {
                "id": uuid4().hex,
                "pipeline_id": pipeline["id"],
                "allow_scripts": allow_scripts,
                "locale": language(),
                "dataset_ids": [
                    n["params"]["dataset_id"]
                    for n in pipeline["graph"]["nodes"]
                    if n["kind"] == "dataset"
                ],
                "pipeline_name": pipeline["name"],
                "pipeline_revision": pipeline.get(
                    "revision",
                    pipeline.get("updated_at", pipeline.get("created_at", "")),
                ),
                "pipeline_revision_sha256": pipeline.get("revision_sha256"),
                "dataset_snapshots": {
                    n["params"]["dataset_id"]: self.store.get(
                        "datasets", n["params"]["dataset_id"]
                    )
                    for n in pipeline["graph"]["nodes"]
                    if n["kind"] == "dataset"
                },
                "snapshot": pipeline["graph"],
                "dataset": {
                    "id": dataset["id"],
                    "name": dataset["name"],
                    "sha256": dataset["sha256"],
                },
                "status": "queued",
                "created_at": now(),
                "started_at": None,
                "finished_at": None,
                "cancel_requested": False,
                "error": None,
                "metrics": {},
                "result": None,
                "logs": [],
                "node_states": {
                    node["id"]: "pending" for node in pipeline["graph"]["nodes"]
                },
                "artifacts": [],
                "versions": {
                    "scikit_learn": sklearn.__version__,
                    "pandas": pd.__version__,
                    "numpy": np.__version__,
                },
            }
            self.store.put("runs", run)
            self.pool.submit(self.execute, run["id"])
            return run

    def cancel(self, identifier: str) -> dict[str, Any]:
        with self.lock:
            run = self.store.get("runs", identifier)
            if run["status"] in ACTIVE:
                run["cancel_requested"] = True
                self.store.put("runs", run)
            return run

    def update(self, identifier: str, **values: Any) -> dict[str, Any]:
        with self.lock:
            run = self.store.get("runs", identifier)
            run.update(values)
            self.store.put("runs", run)
            return run

    def checkpoint(self, identifier: str) -> None:
        run = self.store.get("runs", identifier)
        if run["cancel_requested"] or self.stopping:
            raise Cancelled()

    def step(self, identifier: str, node_id: str, message: str) -> None:
        self.checkpoint(identifier)
        run = self.store.get("runs", identifier)
        states = {
            key: "completed" if value == "running" else value
            for key, value in run["node_states"].items()
        }
        states[node_id] = "running"
        logs = [*run["logs"], {"time": now(), "message": message}]
        self.update(identifier, node_states=states, logs=logs)

    def execute(self, identifier: str) -> None:
        token = set_language(self.store.get("runs", identifier).get("locale", "en"))
        started = time.monotonic()
        try:
            self.checkpoint(identifier)
            run = self.update(identifier, status="running", started_at=now())
            graph = Graph.model_validate(run["snapshot"])
            if graph.version == 2:
                from nodeforge_api.runtime import execute

                execute(self, run, graph, started)
                return
            nodes: dict[str, Any] = {node.kind: node for node in graph.nodes}
            if nodes["model"].params.task == "image_translation":
                from nodeforge_api.pix2pix import train

                train(self, run, graph, started)
                return
            source, split, prepare, model, evaluate = (
                nodes[k]
                for k in ("dataset", "split", "preprocess", "model", "evaluate")
            )
            config = {kind: node.params.model_dump() for kind, node in nodes.items()}
            self.step(
                identifier,
                source.id,
                message("engine.reading_the_immutable_dataset_and_selecting_f_bbe957"),
            )
            frame = read_frame(self.store.csv(config["dataset"]["dataset_id"]))
            target = config["dataset"]["target"]
            features = config["dataset"]["features"] or [
                c for c in frame.columns if c != target
            ]
            x, y = frame[features].copy(), frame[target].copy()
            classification = config["model"]["task"] == "classification"
            if classification:
                y = y.astype(str)
            numeric = list(x.select_dtypes(include="number").columns)
            categorical = [c for c in features if c not in numeric]
            # Avoid mixed categorical scalar types while preserving missing values.
            for column in categorical:
                x[column] = x[column].map(
                    lambda value: str(value) if pd.notna(value) else np.nan
                )
                if x[column].nunique() > 1000:
                    raise ValueError(
                        message(
                            "engine.column_value_has_more_than_1_000_categories_e_68d6bd",
                            value1=f"{column}",
                        )
                    )
            self.step(
                identifier,
                split.id,
                message("engine.splitting_rows_into_training_and_held_out_tes_665661"),
            )
            stratify = y if classification and config["split"]["stratify"] else None
            x_train, x_test, y_train, y_test = train_test_split(
                x,
                y,
                test_size=config["split"]["test_size"],
                random_state=config["split"]["seed"],
                stratify=stratify,
            )
            if classification and y_train.nunique() < 2:
                raise ValueError(
                    message(
                        "engine.training_partition_contains_only_one_class_us_95a66c"
                    )
                )
            self.step(
                identifier,
                prepare.id,
                message("engine.building_train_only_imputation_categorical_en_d96b6a"),
            )
            numeric_steps: list[tuple[str, Any]] = [
                (
                    "impute",
                    SimpleImputer(
                        strategy=config["preprocess"]["impute"],
                        keep_empty_features=True,
                    ),
                )
            ]
            if config["preprocess"]["scale"]:
                numeric_steps.append(("scale", StandardScaler()))
            transformers: list[tuple[str, Any, list[str]]] = []
            if numeric:
                transformers.append(("numeric", Pipeline(numeric_steps), numeric))
            if categorical:
                transformers.append(
                    (
                        "categorical",
                        Pipeline(
                            [
                                (
                                    "impute",
                                    SimpleImputer(
                                        strategy="constant",
                                        fill_value="(missing)",
                                        keep_empty_features=True,
                                    ),
                                ),
                                (
                                    "encode",
                                    OneHotEncoder(
                                        handle_unknown="ignore", sparse_output=True
                                    ),
                                ),
                            ]
                        ),
                        categorical,
                    )
                )
            processor = ColumnTransformer(transformers, sparse_threshold=1.0)
            algorithm = config["model"]["algorithm"]
            seed = config["split"]["seed"]
            parameters = config["model"]
            if parameters["resume_checkpoint_id"]:
                raise ValueError(
                    message(
                        "engine.training_resumption_is_supported_for_pix2pix__572df5"
                    )
                )
            estimator: Any
            if algorithm == "random_forest":
                cls = (
                    RandomForestClassifier if classification else RandomForestRegressor
                )
                estimator = cls(
                    n_estimators=parameters["n_estimators"],
                    max_depth=parameters["max_depth"],
                    random_state=seed,
                    n_jobs=1,
                )
            elif algorithm == "decision_tree":
                cls = (
                    DecisionTreeClassifier if classification else DecisionTreeRegressor
                )
                estimator = cls(max_depth=parameters["max_depth"], random_state=seed)
            elif algorithm == "logistic_regression":
                estimator = LogisticRegression(
                    C=parameters["c"], max_iter=2000, random_state=seed
                )
            else:
                estimator = LinearRegression()
            trained = Pipeline([("preprocess", processor), ("model", estimator)])
            self.step(
                identifier,
                model.id,
                message(
                    "engine.fitting_value_on_value_training_rows_b9c6a9",
                    value1=f"{algorithm.replace('_', ' ')}",
                    value2=f"{len(x_train)}",
                ),
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                trained.fit(x_train, y_train)
            self.checkpoint(identifier)
            self.step(
                identifier,
                evaluate.id,
                message(
                    "engine.evaluating_on_value_unseen_test_rows_28cd3f",
                    value1=f"{len(x_test)}",
                ),
            )
            predicted = trained.predict(x_test)
            result: dict[str, Any] = {
                "task": parameters["task"],
                "algorithm": algorithm,
                "target": target,
                "features": features,
                "train_rows": len(x_train),
                "test_rows": len(x_test),
                "seed": seed,
                "duration_seconds": round(time.monotonic() - started, 3),
                "warnings": list(dict.fromkeys(str(w.message) for w in caught))[:10],
            }
            metrics: dict[str, Any]
            if classification:
                labels = sorted(set(y) | set(predicted))
                metrics = {
                    "accuracy": float(accuracy_score(y_test, predicted)),
                    "precision_weighted": float(
                        precision_score(
                            y_test, predicted, average="weighted", zero_division=0
                        )
                    ),
                    "recall_weighted": float(
                        recall_score(
                            y_test, predicted, average="weighted", zero_division=0
                        )
                    ),
                    "f1_weighted": float(
                        f1_score(y_test, predicted, average="weighted", zero_division=0)
                    ),
                }
                result.update(
                    labels=labels,
                    confusion_matrix=confusion_matrix(
                        y_test, predicted, labels=labels
                    ).tolist(),
                    classification_report=classification_report(
                        y_test,
                        predicted,
                        labels=labels,
                        output_dict=True,
                        zero_division=0,
                    ),
                )
            else:
                score = (
                    float(r2_score(y_test, predicted))
                    if len(y_test) > 1
                    else float("nan")
                )
                metrics = {
                    "mae": float(mean_absolute_error(y_test, predicted)),
                    "rmse": math.sqrt(float(mean_squared_error(y_test, predicted))),
                    "r2": score if math.isfinite(score) else None,
                }
            # Prefix output columns without overwriting user feature names.
            predictions = pd.DataFrame(
                {
                    "row_index": x_test.index,
                    "actual": y_test.to_numpy(),
                    "predicted": predicted,
                }
            )
            result["predictions"] = preview(predictions, 1000)
            if hasattr(estimator, "feature_importances_"):
                names = processor.get_feature_names_out()
                importance: list[dict[str, Any]] = [
                    {"feature": str(name), "importance": float(value)}
                    for name, value in zip(
                        names, estimator.feature_importances_, strict=True
                    )
                ]
                result["feature_importance"] = sorted(
                    importance, key=lambda item: float(item["importance"]), reverse=True
                )[:20]
            directory = self.store.directory / "artifacts" / identifier
            directory.mkdir(exist_ok=True)
            predictions.to_csv(directory / "predictions.csv", index=False)
            joblib.dump(trained, directory / "model.joblib")
            from nodeforge_api.checkpoints import register

            register(
                self.store,
                self.store.get("runs", identifier),
                model.id,
                directory / "model.joblib",
                "sklearn",
                signature={
                    "task": config["model"]["task"],
                    "features": features,
                    "target": target,
                },
                details={"legacy": True},
            )
            report = {
                "metrics": metrics,
                "result": result,
                "graph": run["snapshot"],
                "dataset": run["dataset"],
                "versions": run["versions"],
            }
            (directory / "report.json").write_text(
                json.dumps(report, indent=2, allow_nan=False)
            )
            self.checkpoint(identifier)
            current = self.store.get("runs", identifier)
            self.update(
                identifier,
                status="succeeded",
                finished_at=now(),
                metrics=metrics,
                result=result,
                artifacts=["report.json", "predictions.csv", "model.joblib"],
                node_states={node.id: "completed" for node in graph.nodes},
                logs=[
                    *current["logs"],
                    {
                        "time": now(),
                        "message": (
                            message(
                                "engine.run_completed_metrics_predictions_and_fitted__08e07d"
                            )
                        ),
                    },
                ],
            )
        except Exception as exc:
            current = self.store.get("runs", identifier)
            cancelled = isinstance(exc, Cancelled)
            error = (
                message("engine.cancelled_by_user_9c2189")
                if cancelled
                else str(exc)[:2000]
            )
            states = {
                key: ("cancelled" if cancelled else "failed")
                if value == "running"
                else value
                for key, value in current["node_states"].items()
            }
            self.update(
                identifier,
                status="cancelled" if cancelled else "failed",
                finished_at=now(),
                error=error,
                node_states=states,
                logs=[*current["logs"], {"time": now(), "message": error}],
            )

        finally:
            reset_language(token)
