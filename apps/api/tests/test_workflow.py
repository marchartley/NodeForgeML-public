"""Real ML, persistence and API integration tests, isolated in temporary storage."""

import io
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split

from nodeforge_api.datasets import read_frame
from nodeforge_api.main import create_app
from nodeforge_api.models import KINDS
from nodeforge_api.storage import Store

API = "/api/v1"


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(tmp_path)) as instance:
        yield instance


def definition(
    dataset_id: str, task: str = "classification", algorithm: str = "random_forest"
) -> dict[str, Any]:
    nodes = [{"id": kind, "kind": kind, "params": {}} for kind in KINDS]
    nodes[0]["params"] = {"dataset_id": dataset_id, "target": "target", "features": []}
    nodes[3]["params"] = {"task": task, "algorithm": algorithm, "n_estimators": 10}
    return {
        "name": "Test pipeline",
        "description": "Integration test",
        "graph": {
            "nodes": nodes,
            "edges": [
                {"id": f"e{i}", "source": KINDS[i], "target": KINDS[i + 1]}
                for i in range(4)
            ],
        },
    }


def wait_run(client: TestClient, identifier: str) -> dict[str, Any]:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        run: dict[str, Any] = client.get(f"{API}/runs/{identifier}").json()
        if run["status"] not in ("queued", "running"):
            return run
        time.sleep(0.02)
    pytest.fail("Run did not finish in 20 seconds")


@pytest.mark.parametrize(
    ("task", "algorithm", "sample"),
    [
        ("classification", "random_forest", "iris"),
        ("classification", "logistic_regression", "iris"),
        ("classification", "decision_tree", "iris"),
        ("regression", "random_forest", "diabetes"),
        ("regression", "linear_regression", "diabetes"),
        ("regression", "decision_tree", "diabetes"),
    ],
)
def test_real_training_and_downloads(
    client: TestClient, task: str, algorithm: str, sample: str
) -> None:
    dataset = client.post(f"{API}/datasets/sample/{sample}").json()
    body = definition(dataset["id"], task, algorithm)
    validation = client.post(f"{API}/validate", json=body["graph"])
    assert validation.json()["valid"], validation.text
    saved = client.post(f"{API}/pipelines", json=body).json()
    response = client.post(f"{API}/runs", json={"pipeline_id": saved["id"]})
    assert response.status_code == 202, response.text
    run = wait_run(client, response.json()["id"])
    assert run["status"] == "succeeded", run["error"]
    assert run["result"]["train_rows"] + run["result"]["test_rows"] == dataset["rows"]
    assert set(run["node_states"].values()) == {"completed"}
    assert run["dataset"]["sha256"] == dataset["sha256"]
    if task == "classification":
        assert run["metrics"]["accuracy"] >= 0.8
        assert (
            sum(sum(row) for row in run["result"]["confusion_matrix"])
            == run["result"]["test_rows"]
        )
    else:
        assert run["metrics"]["rmse"] > 0
        assert run["metrics"]["mae"] > 0
    for filename in run["artifacts"]:
        artifact = client.get(f"{API}/runs/{run['id']}/artifacts/{filename}")
        assert artifact.status_code == 200
        assert len(artifact.content) > 0
    report = client.get(f"{API}/runs/{run['id']}/artifacts/report.json").json()
    assert report["metrics"] == run["metrics"]
    assert report["versions"]["scikit_learn"]
    assert client.get(f"{API}/runs/{run['id']}/artifacts/not-a-file").status_code == 404
    # Editing or deleting the source pipeline cannot mutate the run snapshot.
    body["name"] = "Edited later"
    body["graph"]["nodes"][1]["params"] = {"seed": 7}
    assert client.put(f"{API}/pipelines/{saved['id']}", json=body).status_code == 200
    assert client.get(f"{API}/runs/{run['id']}").json()["snapshot"] == run["snapshot"]
    assert client.delete(f"{API}/datasets/{dataset['id']}").status_code == 409
    assert client.delete(f"{API}/pipelines/{saved['id']}").status_code == 204
    assert client.get(f"{API}/runs/{run['id']}").status_code == 200
    assert client.delete(f"{API}/datasets/{dataset['id']}").status_code == 409
    assert client.delete(f"{API}/runs/{run['id']}").status_code == 204
    assert client.delete(f"{API}/datasets/{dataset['id']}").status_code == 204


def test_preprocessing_fits_training_only_and_accepts_missing_categories(
    client: TestClient,
) -> None:
    content = b"value,category,target\n" + b"\n".join(
        f"{i if i % 4 else ''},{'a' if i % 3 else ''},{i % 2}".encode()
        for i in range(80)
    )
    dataset = client.post(
        f"{API}/datasets", files={"file": ("mixed.csv", content, "text/csv")}
    ).json()
    body = definition(dataset["id"], algorithm="logistic_regression")
    body["graph"]["nodes"][2]["params"] = {"impute": "mean"}
    saved = client.post(f"{API}/pipelines", json=body).json()
    identifier = client.post(f"{API}/runs", json={"pipeline_id": saved["id"]}).json()[
        "id"
    ]
    run = wait_run(client, identifier)
    assert run["status"] == "succeeded", run["error"]
    model = joblib.load(
        io.BytesIO(
            client.get(f"{API}/runs/{identifier}/artifacts/model.joblib").content
        )
    )
    frame = read_frame(content)
    train, _test = train_test_split(
        frame, test_size=0.2, random_state=42, stratify=frame["target"].astype(str)
    )
    learned = (
        model.named_steps["preprocess"]
        .named_transformers_["numeric"]
        .named_steps["impute"]
        .statistics_[0]
    )
    assert learned == pytest.approx(float(train["value"].mean()))
    assert not np.isclose(learned, frame["value"].mean())
    assert len(model.predict(frame[["value", "category"]].head())) == 5


@pytest.mark.parametrize(
    "content",
    [
        b"a,a,target\n1,2,x\n" * 6,
        b"a,b\n1,2,3\n" * 6,
        b"a,b\n1,2\n",
        b"\xff\xfe",
        b"",
        b"a,,target\n1,2,x\n" * 6,
    ],
)
def test_invalid_csv_rejected(client: TestClient, content: bytes) -> None:
    response = client.post(
        f"{API}/datasets", files={"file": ("bad.csv", content, "text/csv")}
    )
    assert response.status_code == 422
    assert client.get(f"{API}/datasets").json() == []


def test_graph_validation_blocks_invalid_execution(client: TestClient) -> None:
    dataset = client.post(f"{API}/datasets/sample/iris").json()
    body = definition(dataset["id"])
    body["graph"]["edges"].append(
        {"id": "cycle", "source": "evaluate", "target": "dataset"}
    )
    check = client.post(f"{API}/validate", json=body["graph"]).json()
    assert not check["valid"]
    assert any("cycle" in error for error in check["errors"])
    saved = client.post(f"{API}/pipelines", json=body).json()
    assert (
        client.post(f"{API}/runs", json={"pipeline_id": saved["id"]}).status_code == 422
    )
    body = definition(dataset["id"])
    body["graph"]["nodes"][0]["params"]["features"] = ["target"]
    assert not client.post(f"{API}/validate", json=body["graph"]).json()["valid"]
    body["graph"]["nodes"][0]["params"]["target"] = "missing"
    assert not client.post(f"{API}/validate", json=body["graph"]).json()["valid"]
    body["graph"]["nodes"][3]["params"]["algorithm"] = "arbitrary_python"
    assert client.post(f"{API}/validate", json=body["graph"]).status_code == 422


def test_failed_run_explains_insufficient_class_samples(client: TestClient) -> None:
    content = b"feature,target\n1,a\n2,a\n3,a\n4,a\n5,b\n"
    dataset = client.post(
        f"{API}/datasets", files={"file": ("small.csv", content)}
    ).json()
    saved = client.post(f"{API}/pipelines", json=definition(dataset["id"])).json()
    response = client.post(f"{API}/runs", json={"pipeline_id": saved["id"]})
    run = wait_run(client, response.json()["id"])
    assert run["status"] == "failed"
    assert run["error"]
    assert run["artifacts"] == []


def test_queued_cancellation(client: TestClient) -> None:
    blocker = threading.Event()
    engine = client.app.state.engine  # type: ignore[attr-defined]
    engine.pool.submit(blocker.wait, 10)
    try:
        dataset = client.post(f"{API}/datasets/sample/iris").json()
        saved = client.post(f"{API}/pipelines", json=definition(dataset["id"])).json()
        run = client.post(f"{API}/runs", json={"pipeline_id": saved["id"]}).json()
        assert client.delete(f"{API}/runs/{run['id']}").status_code == 409
        assert client.post(f"{API}/runs/{run['id']}/cancel").json()["cancel_requested"]
    finally:
        blocker.set()
    result = wait_run(client, run["id"])
    assert result["status"] == "cancelled"
    assert result["artifacts"] == []


def test_persistence_and_restart_recovery(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path)) as client:
        dataset = client.post(f"{API}/datasets/sample/iris").json()
        saved = client.post(f"{API}/pipelines", json=definition(dataset["id"])).json()
    with TestClient(create_app(tmp_path)) as client:
        assert client.get(f"{API}/pipelines/{saved['id']}").json() == saved
        assert client.get(f"{API}/datasets/{dataset['id']}").json() == dataset
    store = Store(tmp_path)
    store.put("runs", {"id": "interrupted", "status": "running"})
    restarted = Store(tmp_path)
    assert restarted.get("runs", "interrupted")["status"] == "failed"
