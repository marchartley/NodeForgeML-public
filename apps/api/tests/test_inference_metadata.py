import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_workflow import client as client

from nodeforge_api.inference import aligned_predictions


def test_metadata_follows_reordered_filtered_ids() -> None:
    frame = pd.DataFrame(
        {"target": ["setosa", "versicolor", "virginica"], "component_1": [10, 20, 30]}
    )
    result = aligned_predictions(
        frame,
        ["inference-job:2", "inference-job:0"],
        np.array([[1, 2], [3, 4]]),
        "dimensionality_reduction",
        "job",
    )
    assert result["sample_id"].tolist() == [2, 0]
    assert result["input.target"].tolist() == ["virginica", "setosa"]
    assert result["component_1"].tolist() == [1, 3]
    assert result["input.component_1"].tolist() == [30, 10]


def test_unknown_identity_cannot_silently_mislabel_predictions() -> None:
    with pytest.raises(ValueError, match="sample IDs"):
        aligned_predictions(
            pd.DataFrame({"target": ["a"]}), ["aggregate"], [1], "regression", "job"
        )


def test_iris_pca_labels_remain_display_metadata(client: TestClient) -> None:
    from sklearn.datasets import load_iris
    from test_inference import predict
    from test_typed_graph import example, run_graph
    from test_workflow import API

    iris = load_iris(as_frame=True)
    frame = iris.frame.copy()
    frame["target"] = frame["target"].map(dict(enumerate(iris.target_names)))
    dataset = client.post(
        f"{API}/datasets",
        files={"file": ("iris.csv", frame.to_csv(index=False).encode())},
    ).json()
    body = example("family-dimensionality_reduction", dataset["id"])
    next(n for n in body["graph"]["nodes"] if n["kind"] == "extract")["params"] = {
        "features": list(iris.feature_names)
    }
    run = run_graph(client, body)
    assert run["result"]["predictions"]
    for row in run["result"]["predictions"]:
        source_index = int(row["sample_id"].rsplit(":", 1)[1])
        assert row["input.target"] == frame.loc[source_index, "target"]
    checkpoint = next(
        c for c in client.get(f"{API}/checkpoints").json() if c["run_id"] == run["id"]
    )
    labeled = predict(
        client, checkpoint["id"], frame.head(3).to_csv(index=False).encode(), "iris.csv"
    )
    unlabeled = predict(
        client,
        checkpoint["id"],
        frame.head(3).drop(columns="target").to_csv(index=False).encode(),
        "iris.csv",
    )
    assert labeled["status"] == unlabeled["status"] == "succeeded"
    for a, b in zip(
        labeled["result"]["predictions"],
        unlabeled["result"]["predictions"],
        strict=True,
    ):
        assert a["input.target"] == "setosa"
        assert "input.target" not in b
        assert a["component_1"] == b["component_1"]
        assert a["component_2"] == b["component_2"]
