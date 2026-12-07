"""Typed DAG executor. Connections, rather than canvas order, determine execution."""

import hashlib
import json
import math
import shutil
import time
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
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
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from nodeforge_api.datasets import preview, read_frame
from nodeforge_api.evaluation import classification_details, regression_details
from nodeforge_api.images import paired_images
from nodeforge_api.localization import message
from nodeforge_api.model_families import (
    CLASSIFICATION,
    IMAGE_TASKS,
    UNSUPERVISED,
    estimator_for,
    fit,
    predict,
    prediction_frame,
    unsupervised_score,
)
from nodeforge_api.models import Graph, PreprocessParams
from nodeforge_api.ports import validate_ports
from nodeforge_api.storage import now

Payload = dict[str, Any]


def bundle_parts(bundle: Payload) -> dict[str, Payload]:
    if bundle["mode"] == "images":
        x, y = (
            [p["input"] for p in bundle["pairs"]],
            [p["output"] for p in bundle["pairs"]],
        )
    else:
        x, y = bundle["X"], bundle["y"]
    return {
        "pairs": bundle,
        "input": {
            "type": "features",
            "data": x,
            "ids": bundle["ids"],
            "bundle": bundle,
        },
        "output": {
            "type": "targets",
            "data": y,
            "ids": bundle["ids"],
            "bundle": bundle,
        },
    }


def join_parts(inputs: dict[str, Payload], key: str, x: str, y: str) -> Payload:
    if key in inputs:
        return inputs[key]
    a, b = inputs[x], inputs[y]
    if a["ids"] != b["ids"] or len(a["data"]) != len(b["data"]):
        raise ValueError(
            message("runtime.input_and_target_sample_ids_order_do_not_matc_73e467")
        )
    bundle = {**a["bundle"], "ids": list(a["ids"])}
    if bundle["mode"] == "images":
        bundle["pairs"] = [
            {**pair, "input": a["data"][i], "output": b["data"][i]}
            for i, pair in enumerate(bundle["pairs"])
        ]
    else:
        bundle.update(X=a["data"], y=b["data"])
    return bundle


def subset(bundle: Payload, indices: list[int], scope: str) -> Payload:
    result = {**bundle, "ids": [bundle["ids"][i] for i in indices], "scope": scope}
    if bundle["mode"] == "images":
        result["pairs"] = [bundle["pairs"][i] for i in indices]
    else:
        result.update(X=bundle["X"].iloc[indices], y=bundle["y"].iloc[indices])
    return result


def normalize(
    bundle: Payload, params: dict[str, Any], artifact: Payload | None = None
) -> tuple[Payload, Payload]:
    if artifact is None:
        artifact = {
            "type": "normalization",
            "id": uuid4().hex,
            "mode": bundle["mode"],
            "params": params,
            "y_offset": 0.0,
            "y_scale": 1.0,
        }
        if bundle["mode"] == "tabular":
            numeric = list(bundle["X"].select_dtypes(include="number").columns)
            categorical = [c for c in bundle["X"].columns if c not in numeric]
            transforms: list[tuple[str, Any, list[str]]] = []
            scaler = StandardScaler if params["method"] == "standard" else MinMaxScaler
            numeric_steps: list[tuple[str, Any]] = [
                (
                    "impute",
                    SimpleImputer(strategy=params["impute"], keep_empty_features=True),
                )
            ]
            if params["scale"]:
                numeric_steps.append(("scale", scaler()))
            if numeric:
                transforms.append(("numeric", Pipeline(numeric_steps), numeric))
            if categorical:
                transforms.append(
                    (
                        "categorical",
                        Pipeline(
                            [
                                (
                                    "impute",
                                    SimpleImputer(
                                        strategy="most_frequent",
                                        keep_empty_features=True,
                                    ),
                                ),
                                (
                                    "encode",
                                    OneHotEncoder(
                                        handle_unknown="ignore", sparse_output=False
                                    ),
                                ),
                            ]
                        ),
                        categorical,
                    )
                )
            artifact["X"] = ColumnTransformer(transforms).fit(bundle["X"])
            artifact.update(
                columns=list(bundle["X"].columns),
                numeric=numeric,
                categorical=categorical,
            )
            if params["normalize_targets"]:
                values = np.asarray(bundle["y"], dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError(message("families.target_normalization"))
                offset = float(
                    values.mean() if params["method"] == "standard" else values.min()
                )
                scale = float(
                    values.std() if params["method"] == "standard" else np.ptp(values)
                )
                artifact.update(y_offset=offset, y_scale=scale or 1.0)
    if artifact["mode"] != bundle["mode"]:
        raise ValueError(
            message("runtime.normalization_artifact_does_not_match_the_inp_47df61")
        )
    result = {**bundle, "normalization": artifact}
    if bundle["mode"] == "images":
        result["image_config"] = {**artifact["params"], "pixel_normalized": True}
    else:
        transformed = artifact["X"].transform(bundle["X"])
        result["X"] = pd.DataFrame(transformed, index=bundle["X"].index)
        if artifact["params"]["normalize_targets"]:
            result["y"] = (bundle["y"].astype(float) - artifact["y_offset"]) / artifact[
                "y_scale"
            ]
        result["original_X"] = bundle["X"]
    return result, artifact


def inverse(payload: Payload, artifact: Payload) -> Payload:
    if (payload.get("normalization") or {}).get("id") != artifact["id"]:
        raise ValueError(
            message("runtime.use_the_transformation_produced_by_this_data__13fdb6")
        )
    result = {**payload, "normalization": None}
    if payload["type"] == "paired_data":
        if payload["mode"] == "images":
            result["image_config"] = {
                **payload.get("image_config", {}),
                "pixel_normalized": False,
            }
        else:
            matrix = np.asarray(payload["X"])
            columns = {}
            n = len(artifact["numeric"])
            if n:
                numeric = matrix[:, :n]
                scaler = (
                    artifact["X"]
                    .named_transformers_["numeric"]
                    .named_steps.get("scale")
                )
                if scaler is not None:
                    numeric = scaler.inverse_transform(numeric)
                columns.update(
                    {name: numeric[:, i] for i, name in enumerate(artifact["numeric"])}
                )
            if artifact["categorical"]:
                categorical = (
                    artifact["X"]
                    .named_transformers_["categorical"]
                    .named_steps["encode"]
                    .inverse_transform(matrix[:, n:])
                )
                columns.update(
                    {
                        name: categorical[:, i]
                        for i, name in enumerate(artifact["categorical"])
                    }
                )
            result["X"] = pd.DataFrame(columns, index=payload["X"].index)[
                artifact["columns"]
            ]
            if artifact["params"]["normalize_targets"]:
                result["y"] = payload["y"] * artifact["y_scale"] + artifact["y_offset"]
    elif payload.get("mode") == "images":
        import io
        import zipfile

        destination = payload["directory"] / "denormalized_predictions.zip"
        with (
            zipfile.ZipFile(payload["raw_archive"]) as source,
            zipfile.ZipFile(
                destination, "w", compression=zipfile.ZIP_DEFLATED
            ) as output,
        ):
            for name in source.namelist():
                with np.load(
                    io.BytesIO(source.read(name)), allow_pickle=False
                ) as arrays:
                    buffer = io.BytesIO()
                    np.savez(
                        buffer,
                        **{key: arrays[key] * 127.5 + 127.5 for key in arrays.files},
                    )
                    output.writestr(name, buffer.getvalue())
        result["raw_archive"] = destination
    else:
        result["actual"] = (
            np.asarray(payload["actual"]) * artifact["y_scale"] + artifact["y_offset"]
        )
        result["predicted"] = (
            np.asarray(payload["predicted"]) * artifact["y_scale"]
            + artifact["y_offset"]
        )
    return result


def score(payload: Payload) -> tuple[dict[str, Any], dict[str, Any]]:
    if payload.get("mode") == "images":
        return payload["metrics"], payload["result"]
    if payload["task"] in UNSUPERVISED:
        return unsupervised_score(payload), {}
    actual, predicted = payload["actual"], payload["predicted"]
    details: dict[str, Any] = {}
    if payload["task"] == "forecasting":
        keep = np.isfinite(actual)
        actual, predicted = actual[keep], predicted[keep]
        details["scored_samples"] = len(actual)
        if not len(actual):
            return {"mae": None, "rmse": None, "r2": None, "scored_samples": 0}, details
    metrics: dict[str, Any]
    if payload["task"] in CLASSIFICATION:
        labels = sorted(set(map(str, actual)) | set(map(str, predicted)))
        actual, predicted = (
            np.asarray(actual).astype(str),
            np.asarray(predicted).astype(str),
        )
        metrics = {
            "accuracy": float(accuracy_score(actual, predicted)),
            "precision_weighted": float(
                precision_score(actual, predicted, average="weighted", zero_division=0)
            ),
            "recall_weighted": float(
                recall_score(actual, predicted, average="weighted", zero_division=0)
            ),
            "f1_weighted": float(
                f1_score(actual, predicted, average="weighted", zero_division=0)
            ),
        }
        details.update(
            labels=labels,
            confusion_matrix=confusion_matrix(
                actual, predicted, labels=labels
            ).tolist(),
            classification_report=classification_report(
                actual, predicted, labels=labels, output_dict=True, zero_division=0
            ),
        )
    else:
        r2 = float(r2_score(actual, predicted)) if len(actual) > 1 else float("nan")
        metrics = {
            "mae": float(mean_absolute_error(actual, predicted)),
            "rmse": math.sqrt(float(mean_squared_error(actual, predicted))),
            "r2": r2 if math.isfinite(r2) else None,
        }
    details["evaluation_units"] = (
        "normalized_target"
        if (payload.get("normalization") or {})
        .get("params", {})
        .get("normalize_targets")
        else "target"
    )
    details["evaluation"] = (
        classification_details(payload)
        if payload["task"] in CLASSIFICATION
        else regression_details(payload)
    )
    return metrics, details


class PixWorker:
    """Reuse the existing streaming trainer without completing the enclosing DAG."""

    def __init__(self, worker: Any, model_id: str):
        self.worker, self.model_id, self.store = worker, model_id, worker.store

    def checkpoint(self, identifier: str) -> None:
        self.worker.checkpoint(identifier)

    def step(self, identifier: str, node_id: str, message: str) -> None:
        if node_id == self.model_id:
            self.worker.step(identifier, node_id, message)

    def update(self, identifier: str, **values: Any) -> dict[str, Any]:
        if values.get("status") == "succeeded":
            for key in ("status", "finished_at", "node_states"):
                values.pop(key, None)
        result: dict[str, Any] = self.worker.update(identifier, **values)
        return result


def execute_node(
    worker: Any,
    run: Payload,
    node: Any,
    inputs: dict[str, Payload],
    directory: Any,
    started: float,
) -> dict[str, Payload]:
    if node.kind == "script":
        from nodeforge_api.script_execution import execute_script

        return execute_script(worker, run, node, inputs, directory)
    params = node.params.model_dump()
    if node.kind == "dataset":
        dataset = run.get("dataset_snapshots", {}).get(
            params["dataset_id"]
        ) or worker.store.get("datasets", params["dataset_id"])
        return {
            "data": {
                "type": "dataset",
                "dataset": dataset,
                "frame": None
                if dataset.get("type") == "images"
                else read_frame(worker.store.csv(dataset["id"])),
            }
        }
    if node.kind == "extract":
        source = inputs["data"]
        dataset = source["dataset"]
        if dataset.get("type") == "images":
            pairs = paired_images(
                dataset,
                params["input_dir"],
                params["output_dir"],
                params["pairing_layout"],
                params["input_half"],
                min_pairs=1,
            )
            bundle = {
                "type": "paired_data",
                "mode": "images",
                "dataset": dataset,
                "pairs": pairs,
                "ids": [f"{dataset['id']}:{p['key']}" for p in pairs],
                "extract": params,
            }
        else:
            frame = source["frame"]
            target = params["target"]
            features = params["features"] or [c for c in frame.columns if c != target]
            if (
                (target and target not in frame.columns)
                or target in features
                or not features
            ):
                raise ValueError(
                    message(
                        "runtime.choose_a_target_and_separate_feature_columns__9675bb"
                    )
                )
            bundle = {
                "type": "paired_data",
                "mode": "tabular",
                "dataset": dataset,
                "X": frame[features].copy(),
                "y": frame[target].copy()
                if target
                else pd.Series(np.nan, index=frame.index),
                "ids": [f"{dataset['id']}:{i}" for i in frame.index],
                "target": target,
                "features": features,
            }
        return bundle_parts(bundle)
    if node.kind == "split":
        if "dataset" in inputs:
            raw = inputs["dataset"]
            image_groups = None
            if raw["dataset"].get("type") == "images":
                config = raw["dataset"]["image_config"]
                image_groups = paired_images(
                    raw["dataset"],
                    config["input_dir"],
                    config["output_dir"],
                    config["pairing_layout"],
                    config["input_half"],
                    min_pairs=1,
                )
            count = len(image_groups) if image_groups is not None else len(raw["frame"])
            a, b = train_test_split(
                list(range(count)),
                test_size=params["test_size"],
                random_state=params["seed"] if params["strategy"] == "random" else None,
                shuffle=params["strategy"] == "random",
            )

            def raw_subset(indices: list[int]) -> Payload:
                if raw["dataset"].get("type") == "images":
                    assert image_groups is not None
                    paths = {
                        image_groups[i][role]["path"]
                        for i in indices
                        for role in ("input", "output")
                    }
                    return {
                        **raw,
                        "dataset": {
                            **raw["dataset"],
                            "images": [
                                entry
                                for entry in raw["dataset"]["images"]
                                if entry["path"] in paths
                            ],
                            "rows": len(indices),
                        },
                    }
                return {**raw, "frame": raw["frame"].iloc[indices]}

            return {"training_dataset": raw_subset(a), "testing_dataset": raw_subset(b)}
        data = join_parts(inputs, "data", "input", "output")
        labels = (
            data["y"]
            if data["mode"] == "tabular"
            and params["strategy"] == "random"
            and params["stratify"]
            and data["y"].notna().all()
            and data["y"].nunique() <= 100
            else None
        )
        train, test = train_test_split(
            list(range(len(data["ids"]))),
            test_size=params["test_size"],
            random_state=params["seed"] if params["strategy"] == "random" else None,
            shuffle=params["strategy"] == "random",
            stratify=labels,
        )
        return {
            "training": subset(data, train, "training"),
            "testing": subset(data, test, "testing"),
        }
    if node.kind == "preprocess":
        data, artifact = normalize(inputs["data"], params, inputs.get("transform"))
        return {"data": data, "transform": artifact}
    if node.kind == "denormalize":
        key = "predictions" if "predictions" in inputs else "data"
        return {key: inverse(inputs[key], inputs["transform"])}
    if node.kind == "model":
        directory = directory / (
            "node-" + hashlib.sha256(node.id.encode()).hexdigest()[:12]
        )
        directory.mkdir(exist_ok=True)
        training = join_parts(inputs, "training", "training_input", "training_output")
        testing = inputs.get("testing")
        normalization = training.get("normalization")
        overlap = bool(testing and set(training["ids"]) & set(testing["ids"]))
        scope = "training" if overlap else "testing" if testing else "not_evaluated"
        warnings = (
            [message("runtime.evaluation_includes_training_samples_cdcd9d")]
            if overlap
            else []
        )
        if training["mode"] == "images":
            if params["task"] not in IMAGE_TASKS:
                raise ValueError(
                    message("runtime.image_pairs_require_the_pix2pix_model_d215ca")
                )
            from nodeforge_api.pix2pix import train as pix_train

            prepare = {
                **PreprocessParams().model_dump(),
                "output_interpolation": "nearest"
                if params["task"] == "image_segmentation"
                else "bicubic",
                "image_size": params["image_size"],
                "input_channels": params["input_channels"],
                "output_channels": params["output_channels"],
                **training.get("image_config", {}),
                "pixel_normalized": bool(normalization),
            }
            if testing and bool(testing.get("normalization")) != bool(normalization):
                raise ValueError(
                    message(
                        "runtime.use_matching_image_ranges_for_training_and_te_47a72c"
                    )
                )
            synthetic = Graph.model_validate(
                {
                    "nodes": [
                        {
                            "id": "source",
                            "kind": "dataset",
                            "params": {
                                **training["extract"],
                                "dataset_id": training["dataset"]["id"],
                            },
                        },
                        {"id": "partition", "kind": "split"},
                        {"id": "transform", "kind": "preprocess", "params": prepare},
                        {"id": node.id, "kind": "model", "params": params},
                        {"id": "metrics", "kind": "evaluate"},
                    ]
                }
            )
            pix_train(
                PixWorker(worker, node.id),
                run,
                synthetic,
                started,
                plan={
                    "training": training["pairs"],
                    "testing": testing["pairs"] if testing else [],
                    "directory": directory,
                },
            )
            completed = worker.store.get("runs", run["id"])
            result = {
                **completed["result"],
                "evaluation_scope": scope,
                "warnings": warnings,
                "image_previews": [
                    {**item, "artifact": directory.name + "-" + item["artifact"]}
                    for item in completed["result"]["image_previews"]
                ],
            }
            prediction = {
                "type": "predictions",
                "mode": "images",
                "normalization": normalization,
                "metrics": completed["metrics"],
                "result": result,
                "directory": directory,
                "raw_archive": directory / "raw_predictions.zip",
                "scope": scope,
            }
            return {
                "model": {
                    "type": "model",
                    "path": directory / "pix2pix.pt",
                    "result": result,
                },
                "predictions": prediction,
            }
        if params["task"] in IMAGE_TASKS:
            raise ValueError(message("runtime.pix2pix_requires_image_pairs_519230"))
        if params["resume_checkpoint_id"]:
            raise ValueError(
                message("runtime.these_tabular_estimators_do_not_support_train_ae65c8")
            )
        if (
            params["task"] == "forecasting"
            and testing
            and (
                not training["X"].index.is_monotonic_increasing
                or not testing["X"].index.is_monotonic_increasing
                or training["X"].index.max() >= testing["X"].index.min()
            )
        ):
            raise ValueError(message("forecasting.chronological"))
        estimator = estimator_for(params)
        fit(estimator, params, training)
        result = {
            "task": params["task"],
            "algorithm": params["algorithm"],
            "target": training.get("target", ""),
            "features": training.get("features", []),
            "train_rows": len(training["ids"]),
            "test_rows": len(testing["ids"]) if testing else 0,
            "seed": 42,
            "duration_seconds": round(time.monotonic() - started, 3),
            "warnings": warnings,
            "predictions": [],
            **(
                {
                    "history": params["history"],
                    "horizon": params["horizon"],
                    "training_windows": estimator.training_windows_,
                }
                if params["task"] == "forecasting"
                else {}
            ),
            "evaluation_scope": scope,
        }
        model = {
            "type": "model",
            "inference_graph": run["snapshot"],
            "model_node_id": node.id,
            "normalizations": run.get("_normalizations", {}),
            "estimator": estimator,
            "normalization": normalization,
            "result": result,
        }
        joblib.dump(model, directory / "model.joblib")
        from nodeforge_api.checkpoints import register

        register(
            worker.store,
            worker.store.get("runs", run["id"]),
            node.id,
            directory / "model.joblib",
            "sklearn",
            signature={
                "task": params["task"],
                "features": training.get("features", []),
                "target": training.get("target", ""),
                **(
                    {"history": params["history"], "horizon": params["horizon"]}
                    if params["task"] == "forecasting"
                    else {}
                ),
            },
            details={
                "training_ids": training["ids"],
                "testing_ids": testing["ids"] if testing else [],
            },
        )
        outputs = {"model": model}
        if testing:
            if testing["mode"] != "tabular":
                raise ValueError(
                    message("runtime.training_and_testing_modalities_differ_423b5d")
                )
            predicted = predict(estimator, params["task"], testing["X"])
            outputs["predictions"] = {
                "type": "predictions",
                "mode": "tabular",
                "task": params["task"],
                "actual": (
                    testing["y"].shift(-params["horizon"])
                    if params["task"] == "forecasting"
                    else testing["y"]
                ).to_numpy()
                if params["task"] not in UNSUPERVISED
                else None,
                "features": testing["X"],
                "estimator": estimator,
                "predicted": predicted,
                "ids": testing["ids"],
                "normalization": testing.get("normalization"),
                "scope": scope,
                "result": result,
            }
        if (
            testing
            and params["task"] in CLASSIFICATION
            and callable(getattr(estimator, "predict_proba", None))
        ):
            outputs["predictions"]["probabilities"] = estimator.predict_proba(
                testing["X"]
            )
            outputs["predictions"]["probability_labels"] = list(estimator.classes_)
        return outputs
    if node.kind == "evaluate":
        payload = inputs["predictions"]
        metrics, details = score(payload)
        return {
            "metrics": {
                "type": "metrics",
                "metrics": metrics,
                "result": {
                    **payload["result"],
                    **details,
                    "evaluation_scope": payload["scope"],
                },
            }
        }
    raise ValueError(
        message("runtime.unsupported_node_value_a9e2aa", value1=f"{node.kind}")
    )


def execute(worker: Any, run: Payload, graph: Graph, started: float) -> None:
    validation = validate_ports(graph)
    if not validation["valid"]:
        raise ValueError("; ".join(validation["errors"]))
    directory = worker.store.directory / "artifacts" / run["id"]
    directory.mkdir(exist_ok=True)
    values: dict[tuple[str, str], Payload] = {}
    original_frames: dict[str, Any] = {}
    nodes = {n.id: n for n in graph.nodes}
    reports: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    result: dict[str, Any] = {
        "task": "classification",
        "algorithm": "graph",
        "target": "",
        "features": [],
        "train_rows": 0,
        "test_rows": 0,
        "seed": 42,
        "duration_seconds": 0,
        "warnings": [],
        "predictions": [],
        "evaluation_scope": "not_evaluated",
    }
    for identifier in validation["order"]:
        node = nodes[identifier]
        worker.step(
            run["id"],
            identifier,
            message(
                "runtime.executing_value_value_1ab58f",
                value1=f"{node.kind}",
                value2=f"{identifier}",
            ),
        )
        inputs: dict[str, Payload] = {}
        for edge in graph.edges:
            if edge.target == identifier:
                key = (edge.source, edge.sourceHandle or "")
                if key not in values:
                    raise ValueError(
                        message(
                            "runtime.output_value_is_unavailable_connect_testing_d_be7bd2",
                            value1=f"{edge.sourceHandle}",
                        )
                    )
                inputs[edge.targetHandle or ""] = values[key]
        run["_normalizations"] = {
            key: value
            for (key, port), value in values.items()
            if port == "transform" and value.get("type") == "normalization"
        }
        outputs = execute_node(worker, run, node, inputs, directory, started)
        for port, payload in outputs.items():
            if node.kind == "dataset" and payload.get("frame") is not None:
                original_frames[payload["dataset"]["id"]] = payload["frame"]
            values[(identifier, port)] = payload
            if payload["type"] == "model":
                result = payload["result"]
            if payload["type"] == "metrics":
                metrics, result = (
                    payload["metrics"],
                    {**payload["result"], "output_node": identifier},
                )
                reports[identifier] = {
                    "metrics": metrics,
                    "evaluation_scope": result["evaluation_scope"],
                }
            if payload["type"] == "predictions" and payload.get("mode") == "tabular":
                frame = prediction_frame(
                    payload["ids"],
                    payload["predicted"],
                    payload["actual"],
                    payload["task"],
                )
                metadata = []
                for sample_id in payload["ids"]:
                    source_id, _, row_id = sample_id.rpartition(":")
                    original = original_frames.get(source_id)
                    metadata.append(
                        {
                            f"input.{column}": value
                            for column, value in original.loc[int(row_id)].items()
                        }
                        if original is not None
                        and row_id.isdigit()
                        and int(row_id) in original.index
                        else {}
                    )
                frame = pd.concat(
                    [frame.reset_index(drop=True), pd.DataFrame(metadata)], axis=1
                )
                payload["source_metadata"] = preview(
                    frame.filter(like="input."),
                    1000,  # len(frame)
                )
                if payload["task"] in ("regression", "forecasting"):
                    frame["residual"] = frame["predicted"] - frame["actual"]
                    frame["absolute_error"] = frame["residual"].abs()
                if "probabilities" in payload:
                    for index, label in enumerate(payload["probability_labels"]):
                        frame[f"probability.{label}"] = payload["probabilities"][
                            :, index
                        ]
                frame.to_csv(directory / "predictions.csv", index=False)
                result["predictions"] = preview(frame, 1000)
    worker.checkpoint(run["id"])
    for scope_dir in directory.iterdir():
        if scope_dir.is_dir():
            for artifact in scope_dir.iterdir():
                if artifact.is_file():
                    shutil.move(
                        str(artifact),
                        str(directory / (scope_dir.name + "-" + artifact.name)),
                    )
            scope_dir.rmdir()
    result["duration_seconds"] = round(time.monotonic() - started, 3)
    (directory / "report.json").write_text(
        json.dumps(
            {
                "metrics": metrics,
                "result": result,
                "evaluations": reports,
                "graph": run["snapshot"],
                "dataset": run["dataset"],
                "versions": worker.store.get("runs", run["id"])["versions"],
            },
            indent=2,
            allow_nan=False,
        )
    )
    current = worker.store.get("runs", run["id"])
    from nodeforge_api.evaluation_report import write_report

    write_report(directory, json.loads((directory / "report.json").read_text()))
    worker.update(
        run["id"],
        status="succeeded",
        finished_at=now(),
        metrics=metrics,
        result=result,
        artifacts=sorted(path.name for path in directory.iterdir() if path.is_file()),
        node_states={key: "completed" for key in nodes},
        logs=[
            *current["logs"],
            {
                "time": now(),
                "message": message(
                    "runtime.run_completed_graph_outputs_and_artifacts_sav_840336"
                ),
            },
        ],
    )
