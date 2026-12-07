"""Convenience payload factories for custom nodes; all data remain local."""

import hashlib
from typing import Any

import numpy as np
import pandas as pd

from nodeforge_api.localization import message


def dataset(
    frame: Any, name: str = message("script_api.python_data_0454e2")
) -> dict[str, Any]:
    frame = pd.DataFrame(frame)
    digest = hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
    return {
        "type": "dataset",
        "dataset": {
            "id": "script-" + digest[:16],
            "name": name,
            "sha256": digest,
            "rows": len(frame),
        },
        "frame": frame,
    }


def paired(
    frame: Any, target: str, name: str = message("script_api.python_data_0454e2")
) -> dict[str, Any]:
    raw = dataset(frame, name)
    table = raw["frame"]
    features = [c for c in table.columns if c != target]
    return dict(
        type="paired_data",
        mode="tabular",
        dataset=raw["dataset"],
        X=table[features],
        y=table[target],
        target=target,
        features=features,
        ids=[f"{raw['dataset']['id']}:{i}" for i in range(len(table))],
    )


def result(
    training: dict[str, Any],
    testing: dict[str, Any] | None = None,
    task: str = "regression",
    algorithm: str = message("script_api.python_6e3604"),
) -> dict[str, Any]:
    scope = (
        "training"
        if testing and set(training["ids"]) & set(testing["ids"])
        else "testing"
        if testing
        else "not_evaluated"
    )
    return dict(
        task=task,
        algorithm=algorithm,
        target=training.get("target", ""),
        features=training.get("features", []),
        train_rows=len(training["ids"]),
        test_rows=len(testing["ids"]) if testing else 0,
        seed=42,
        duration_seconds=0,
        warnings=[message("script_api.evaluation_includes_training_samples_cdcd9d")]
        if scope == "training"
        else [],
        predictions=[],
        evaluation_scope=scope,
    )


def predictions(
    actual: Any,
    predicted: Any,
    ids: list[str],
    details: dict[str, Any],
    normalization: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if len(actual) != len(predicted) or len(actual) != len(ids):
        raise ValueError(
            message("script_api.prediction_counts_and_sample_ids_must_match_2bac24")
        )
    return dict(
        type="predictions",
        mode="tabular",
        task=details["task"],
        actual=np.asarray(actual),
        predicted=np.asarray(predicted),
        ids=ids,
        normalization=normalization,
        scope=details["evaluation_scope"],
        result=details,
    )
