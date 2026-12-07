"""Every catalog entry executes a saved graph and replays its checkpoint on new rows."""

import io
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_inference import predict
from test_typed_graph import example, run_graph
from test_workflow import API
from test_workflow import client as client

from nodeforge_api.model_families import (
    CATALOG,
    IMAGE_TASKS,
    UNSUPERVISED,
    ClusterAssignment,
)
from nodeforge_api.model_families import predict as model_predict


def definition(task: str, algorithm: str, dataset: str) -> dict[str, Any]:
    recipe = f"family-{task}"
    body = example(
        recipe
        if (Path(__file__).parent / "fixtures/pipelines" / f"{recipe}.json").exists()
        else "classification",
        dataset,
    )
    for node in body["graph"]["nodes"]:
        if node["kind"] == "model":
            node["params"] = dict(
                task=task, algorithm=algorithm, n_estimators=10, epochs=2
            )
        elif node["kind"] == "extract":
            node["params"] = dict(
                target="" if task in UNSUPERVISED else "target", features=["x", "y"]
            )
        elif node["kind"] == "split":
            node["params"]["stratify"] = False
            if task == "forecasting":
                node["params"]["strategy"] = "chronological"
    if task == "text_classification" or algorithm == "text_retrieval":
        for node in body["graph"]["nodes"]:
            if node["kind"] == "extract":
                node["params"]["features"] = ["text"]
        graph = body["graph"]
        graph["nodes"] = [n for n in graph["nodes"] if n["kind"] != "preprocess"]
        graph["edges"] = [
            e
            for e in graph["edges"]
            if e["source"] not in ("preprocess", "test-normalization")
            and e["target"] not in ("preprocess", "test-normalization")
        ]
        graph["edges"] = [e for e in graph["edges"] if e["target"] != "model"]
        for port in ("training", "testing"):
            graph["edges"].append(
                dict(
                    id=port,
                    source="split",
                    sourceHandle=port,
                    target="model",
                    targetHandle=port,
                )
            )
    return body


@pytest.mark.parametrize(
    "task,algorithm",
    [
        (t, a)
        for t, algorithms in CATALOG.items()
        if t not in IMAGE_TASKS
        for a in algorithms
    ],
)
def test_family_lifecycle(client: TestClient, task: str, algorithm: str) -> None:
    rng = np.random.default_rng(12)
    x = rng.normal(size=(60, 2))
    target = (
        (x[:, 0] > 0).astype(int)
        if task in ("classification", "text_classification")
        else x[:, 0] * 3
    )
    frame = pd.DataFrame(
        dict(
            x=x[:, 0],
            y=x[:, 1],
            target=target,
            text=[
                "urgent win prize now" if i else "meeting with friends tomorrow"
                for i in (x[:, 0] > 0)
            ],
        )
    )
    dataset = client.post(
        f"{API}/datasets",
        files={"file": ("samples.csv", frame.to_csv(index=False).encode())},
    ).json()
    body = definition(task, algorithm, dataset["id"])
    run = run_graph(client, body)
    assert run["metrics"]
    for value in run["metrics"].values():
        assert value is None or np.isfinite(value)
    checkpoints = client.get(f"{API}/checkpoints").json()
    checkpoint = next(c for c in checkpoints if c["run_id"] == run["id"])
    assert checkpoint["signature"]["task"] == task
    checkpoint = client.get(f"{API}/checkpoints/{checkpoint['id']}").json()
    assert checkpoint["provenance"]["graph"]["version"] == 2
    # Incoming rows have no target; preprocessing replays the fitted training graph.
    incoming = frame.drop(columns="target").head(4)
    result = predict(
        client, checkpoint["id"], incoming.to_csv(index=False).encode(), "new.csv"
    )
    assert result["status"] == "succeeded", result.get("error")
    assert result["result"]["rows"] == 4
    rows = result["result"]["predictions"]
    if task == "dimensionality_reduction":
        assert {"sample_id", "component_1", "component_2"}.issubset(rows[0])
        assert rows[0]["input.x"] == pytest.approx(incoming.iloc[0]["x"])
    elif task == "retrieval":
        assert "neighbor_1" in rows[0] and "distance_1" in rows[0]
        assert rows[0]["neighbor_1"].startswith(dataset["id"] + ":")
    else:
        assert "predicted" in rows[0]
    # Native model bundles must also import without losing the task-specific contract.
    exported = client.get(f"{API}/checkpoints/{checkpoint['id']}/bundle")
    assert exported.status_code == 200
    response = client.post(
        f"{API}/model-imports",
        data={"trusted": "true"},
        files={"file": ("model.zip", exported.content, "application/zip")},
    )
    assert response.status_code == 201, response.text
    loaded_artifact = next(a for a in run["artifacts"] if a.endswith("model.joblib"))
    model = joblib.load(
        io.BytesIO(
            client.get(f"{API}/runs/{run['id']}/artifacts/{loaded_artifact}").content
        )
    )
    assert hasattr(model["estimator"], "fit")


def test_cluster_assignment_noise() -> None:
    params = {"eps": 0.2, "min_samples": 2, "n_clusters": 2}
    model = ClusterAssignment("dbscan", params).fit([[0, 0], [0.01, 0], [10, 10]])
    assert model.predict([[0, 0], [100, 100]]).tolist() == [0, -1]
    noise = ClusterAssignment("dbscan", params).fit([[0, 0], [10, 10]])
    assert model_predict(noise, "clustering", [[0, 0]]).tolist() == [-1]


def test_incompatible_algorithm_is_rejected_before_training(client: TestClient) -> None:
    dataset = client.post(f"{API}/datasets/sample/iris").json()
    body = example("classification", dataset["id"])
    model = next(node for node in body["graph"]["nodes"] if node["kind"] == "model")
    model["params"] = {"task": "clustering", "algorithm": "random_forest"}
    response = client.post(f"{API}/validate", json=body["graph"])
    assert response.status_code == 200
    assert not response.json()["valid"]
    assert "compatible" in " ".join(response.json()["errors"])
