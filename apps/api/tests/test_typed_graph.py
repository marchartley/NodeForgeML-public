"""Executable stored graphs and typed execution invariants."""

import copy
import io
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_workflow import API, wait_run
from test_workflow import client as client

from nodeforge_api.models import Graph, NormalizeParams
from nodeforge_api.ports import validate_ports
from nodeforge_api.runtime import inverse, join_parts, normalize

FIXTURES = Path(__file__).parent / "fixtures"


def example(name: str, dataset: str) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(
        (FIXTURES / "pipelines" / f"{name}.json")
        .read_text()
        .replace("$DATASET", dataset)
    )
    return result


def run_graph(client: TestClient, body: dict[str, Any]) -> dict[str, Any]:
    validation = client.post(f"{API}/validate", json=body["graph"])
    assert validation.json()["valid"], validation.text
    saved = client.post(f"{API}/pipelines", json=body)
    assert saved.status_code == 201, saved.text
    started = client.post(f"{API}/runs", json={"pipeline_id": saved.json()["id"]})
    assert started.status_code == 202, started.text
    run = wait_run(client, started.json()["id"])
    assert run["status"] == "succeeded", run["error"]
    assert set(run["node_states"].values()) == {"completed"}
    for artifact in run["artifacts"]:
        assert (
            client.get(f"{API}/runs/{run['id']}/artifacts/{artifact}").status_code
            == 200
        )
    return run


@pytest.mark.parametrize(
    "name",
    [
        "training-only",
        "classification",
        "regression-inverse",
        "split-before-extraction",
    ],
)
def test_stored_graphs(client: TestClient, name: str) -> None:
    if name == "regression-inverse":
        dataset = client.post(
            f"{API}/datasets",
            files={
                "file": (
                    "linear.csv",
                    (FIXTURES / "linear.csv").read_bytes(),
                    "text/csv",
                )
            },
        ).json()
    else:
        dataset = client.post(f"{API}/datasets/sample/iris").json()
    run = run_graph(client, example(name, dataset["id"]))
    if name == "training-only":
        assert run["metrics"] == {}
        assert run["result"]["evaluation_scope"] == "not_evaluated"
        assert run["result"]["train_rows"] == 150
    elif name == "regression-inverse":
        assert run["metrics"]["mae"] < 1e-10
        predictions = pd.read_csv(
            io.BytesIO(
                client.get(f"{API}/runs/{run['id']}/artifacts/predictions.csv").content
            )
        )
        assert predictions.actual.min() >= 7
        assert np.allclose(predictions.actual, predictions.predicted)
    else:
        assert run["metrics"]["accuracy"] >= 0.8
        assert run["result"]["evaluation_scope"] == "testing"
    model_name = next(n for n in run["artifacts"] if n.endswith("model.joblib"))
    model = joblib.load(
        io.BytesIO(client.get(f"{API}/runs/{run['id']}/artifacts/{model_name}").content)
    )
    assert hasattr(model["estimator"], "predict")


def test_shared_fit_and_inverse() -> None:
    data = {
        "type": "paired_data",
        "mode": "tabular",
        "X": pd.DataFrame({"x": [1.0, 3.0], "color": ["a", "b"]}),
        "y": pd.Series([10.0, 30.0]),
        "ids": ["a", "b"],
    }
    params = NormalizeParams(normalize_targets=True).model_dump()
    transformed, artifact = normalize(data, params)
    heldout = {
        **data,
        "X": pd.DataFrame({"x": [11.0], "color": ["a"]}),
        "y": pd.Series([50.0]),
        "ids": ["c"],
    }
    testing, reused = normalize(heldout, params, artifact)
    assert reused is artifact
    assert testing["X"].iloc[0, 0] == 9
    restored = inverse(testing, artifact)
    pd.testing.assert_frame_equal(restored["X"], heldout["X"], check_dtype=False)
    assert restored["y"].tolist() == [50.0]
    with pytest.raises(ValueError, match="Normalization node"):
        inverse(transformed, {**artifact, "id": "different"})
    with pytest.raises(ValueError, match="sample IDs"):
        join_parts(
            {"x": {"ids": ["a"], "data": [1]}, "y": {"ids": ["b"], "data": [2]}},
            "data",
            "x",
            "y",
        )


def test_invalid_connections() -> None:
    graph = example("classification", "any")["graph"]
    mismatch = copy.deepcopy(graph)
    mismatch["edges"][0]["targetHandle"] = "transform"
    assert not validate_ports(Graph.model_validate(mismatch))["valid"]
    occupied = copy.deepcopy(graph)
    occupied["edges"].append({**occupied["edges"][0], "id": "duplicate-input"})
    assert any(
        "only one" in e
        for e in validate_ports(Graph.model_validate(occupied))["errors"]
    )
    cycle = copy.deepcopy(graph)
    cycle["edges"].append(
        dict(
            id="cycle",
            source="test-normalization",
            sourceHandle="transform",
            target="preprocess",
            targetHandle="transform",
        )
    )
    assert any(
        "cycle" in e for e in validate_ports(Graph.model_validate(cycle))["errors"]
    )


def test_training_evaluation_is_labelled(client: TestClient) -> None:
    dataset = client.post(f"{API}/datasets/sample/iris").json()
    body = example("classification", dataset["id"])
    graph = body["graph"]
    graph["edges"] = [
        e
        for e in graph["edges"]
        if not (e["target"] == "model" and e["targetHandle"] == "testing")
    ]
    graph["edges"].append(
        dict(
            id="train-test",
            source="preprocess",
            sourceHandle="data",
            target="model",
            targetHandle="testing",
        )
    )
    run = run_graph(client, body)
    assert run["result"]["evaluation_scope"] == "training"
    assert run["result"]["warnings"]


@pytest.mark.parametrize("normalized", [False, True])
def test_optional_image_stages(client: TestClient, normalized: bool) -> None:
    from test_pix2pix import png, upload

    dataset = upload(
        client,
        [f"pairs/p{i}.png" for i in range(6)],
        [png((180, i * 20, 40), (64, 32), True) for i in range(6)],
    ).json()
    body = example("classification" if normalized else "training-only", dataset["id"])
    for node in body["graph"]["nodes"]:
        if node["kind"] == "extract":
            node["params"] = dict(pairing_layout="side_by_side", input_dir=".")
        if node["kind"] == "preprocess":
            node["params"] = dict(
                image_size=64, input_channels=1, horizontal_flip=False
            )
        if node["kind"] == "model":
            node["params"] = dict(
                task="image_translation",
                algorithm="pix2pix",
                epochs=1,
                base_filters=8,
                image_size=64,
                input_channels=1,
            )
    run = run_graph(client, body)
    assert run["result"]["train_rows"] == (4 if normalized else 6)
    assert any(a.endswith("pix2pix.pt") for a in run["artifacts"])
    if normalized:
        assert 0 <= run["metrics"]["mae"] <= 1
        assert run["result"]["image_previews"]
    else:
        assert run["metrics"] == {}
        assert run["result"]["test_rows"] == 0
