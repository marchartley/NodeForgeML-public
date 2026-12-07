"""Trusted scripts replace real stages; inspection itself never runs code."""

import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_typed_graph import FIXTURES, example
from test_workflow import API, wait_run
from test_workflow import client as client

from nodeforge_api.scripts import inspect_script, validate_outputs


def script_node(source: str, timeout: int = 10) -> dict[str, Any]:
    return dict(
        id="python", kind="script", params=dict(source=source, timeout_seconds=timeout)
    )


def script_graph(source: str, timeout: int = 10) -> dict[str, Any]:
    return dict(
        name="Script test",
        graph=dict(version=2, nodes=[script_node(source, timeout)], edges=[]),
    )


def source_code(tail: str) -> str:
    return (
        '# nodeforge: {"version":1,"inputs":{},"outputs":{"data":"dataset"}}\n' + tail
    )


def start(
    client: TestClient, body: dict[str, Any], allow: bool = True
) -> dict[str, Any]:
    saved = client.post(f"{API}/pipelines", json=body)
    assert saved.status_code == 201, saved.text
    response = client.post(
        f"{API}/runs", json=dict(pipeline_id=saved.json()["id"], allow_scripts=allow)
    )
    assert response.status_code == 202, response.text
    result: dict[str, Any] = response.json()
    return result


def test_inspection_does_not_execute(client: TestClient, tmp_path: Path) -> None:
    sentinel = tmp_path / "executed"
    source = source_code(
        f"from pathlib import Path\nPath({str(sentinel)!r}).touch()\n"
        "def run(inputs, context):\n    return {}\n"
    )
    contract = client.post(f"{API}/scripts/inspect", json={"source": source})
    assert contract.status_code == 200, contract.text
    assert contract.json()["outputs"] == [
        dict(name="data", type="dataset", required=True)
    ]
    assert not sentinel.exists()
    body = script_graph(source)
    saved = client.post(f"{API}/pipelines", json=body).json()
    refused = client.post(f"{API}/runs", json={"pipeline_id": saved["id"]})
    assert refused.status_code == 422
    assert not sentinel.exists()


@pytest.mark.parametrize(
    "source",
    [
        "print('oops')",
        source_code("def run(:\n pass"),
        '# nodeforge: {"version":1,"inputs":{},"outputs":{"x":"unknown"}}'
        "\ndef run(a,b): pass",
        '# nodeforge: {"version":1,"inputs":{},"outputs":{"x":{"type":[]}}}'
        "\ndef run(a,b): pass",
    ],
)
def test_invalid_headers_are_reported(client: TestClient, source: str) -> None:
    assert (
        client.post(f"{API}/scripts/inspect", json={"source": source}).status_code
        == 422
    )
    validation = client.post(
        f"{API}/validate", json=script_graph(source)["graph"]
    ).json()
    assert not validation["valid"]


def test_custom_source_model_and_evaluator(client: TestClient) -> None:
    body = example("custom-regression", "unused")
    started = start(client, body)
    # Editing the saved pipeline must not change its already submitted source.
    edited = json.loads(json.dumps(body))
    edited["graph"]["nodes"][0]["params"]["source"] = source_code(
        "def run(a,b): raise RuntimeError('edited')"
    )
    client.put(f"{API}/pipelines/{started['pipeline_id']}", json=edited)
    run = wait_run(client, started["id"])
    assert run["status"] == "succeeded", run["error"]
    assert run["metrics"]["mae"] < 1e-10
    assert run["snapshot"] == started["snapshot"]
    assert any(a.endswith("custom-model.joblib") for a in run["artifacts"])
    assert sum(a.endswith("source.py") for a in run["artifacts"]) == 3
    assert not any(a.endswith(".pkl") for a in run["artifacts"])
    report = client.get(f"{API}/runs/{run['id']}/artifacts/report.json").json()
    assert report["graph"] == run["snapshot"]


def test_transform_replacement(client: TestClient) -> None:
    dataset = client.post(f"{API}/datasets/sample/iris").json()
    body = example("classification", dataset["id"])
    graph = body["graph"]
    graph["nodes"].append(
        dict(
            id="python",
            kind="script",
            params=dict(source=(FIXTURES / "scripts/passthrough.py").read_text()),
        )
    )
    for edge in graph["edges"]:
        if edge["source"] == "extract":
            edge["source"], edge["sourceHandle"] = "python", "data"
    graph["edges"].append(
        dict(
            id="to-python",
            source="extract",
            sourceHandle="pairs",
            target="python",
            targetHandle="data",
        )
    )
    run = wait_run(client, start(client, body)["id"])
    assert run["status"] == "succeeded", run["error"]
    assert run["metrics"]["accuracy"] > 0.8
    assert any("Preserving 150" in log["message"] for log in run["logs"])


@pytest.mark.parametrize(
    ("tail", "message", "timeout"),
    [
        (
            "def run(a,b):\n    return {'data': {'type':'metrics'}}",
            "must be a dataset",
            10,
        ),
        ("import time\ndef run(a,b):\n    time.sleep(10)\n    return {}", "timeout", 1),
        (
            "def run(a,b):\n    raise RuntimeError('intentional failure')",
            "intentional failure",
            10,
        ),
    ],
)
def test_failure_and_timeout(
    client: TestClient, tail: str, message: str, timeout: int
) -> None:
    run = wait_run(
        client, start(client, script_graph(source_code(tail), timeout))["id"]
    )
    assert run["status"] == "failed"
    assert message in run["error"]


def test_script_cancellation(client: TestClient) -> None:
    source = source_code(
        "import time\ndef run(a,b):\n    time.sleep(60)\n    return {}"
    )
    run = start(client, script_graph(source, 120))
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = client.get(f"{API}/runs/{run['id']}").json()
        if state["node_states"]["python"] == "running":
            break
        time.sleep(0.02)
    client.post(f"{API}/runs/{run['id']}/cancel")
    assert wait_run(client, run["id"])["status"] == "cancelled"


def test_sample_alignment_contract() -> None:
    contract = inspect_script((FIXTURES / "scripts/passthrough.py").read_text())
    with pytest.raises(ValueError, match="unique string"):
        validate_outputs(
            {
                "data": dict(
                    type="paired_data", mode="tabular", dataset={}, ids=["a", "a"]
                )
            },
            contract,
        )
