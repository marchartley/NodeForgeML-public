"""Durable checkpoint lineage and deterministic epoch-boundary resumption."""

import io
from typing import Any

import torch
from fastapi.testclient import TestClient
from test_pix2pix import definition, png, upload, wait
from test_workflow import API
from test_workflow import client as client


def train(client: TestClient, body: dict[str, Any]) -> dict[str, Any]:
    saved = client.post(f"{API}/pipelines", json=body).json()
    started = client.post(f"{API}/runs", json={"pipeline_id": saved["id"]})
    assert started.status_code == 202, started.text
    run = wait(client, started.json()["id"])
    assert run["status"] == "succeeded", run["error"]
    return run


def test_periodic_final_resume_and_provenance(client: TestClient) -> None:
    dataset = upload(
        client,
        [f"pairs/p{i}.png" for i in range(6)],
        [png((i * 20, 80, 140), (64, 32), True) for i in range(6)],
    ).json()
    body = definition(dataset)
    model = body["graph"]["nodes"][3]
    model["params"].update(epochs=2, checkpoint_interval=1)
    run = train(client, body)
    checkpoints = [
        c for c in client.get(f"{API}/checkpoints").json() if c["run_id"] == run["id"]
    ]
    assert sorted(c["epoch"] for c in checkpoints) == [1, 2]
    initial = next(c for c in checkpoints if c["epoch"] == 1)
    final = next(c for c in checkpoints if c["final"])
    manifest = client.get(f"{API}/checkpoints/{initial['id']}").json()
    assert manifest["provenance"]["graph"] == run["snapshot"]
    assert (
        manifest["provenance"]["datasets"][dataset["id"]]["sha256"] == dataset["sha256"]
    )
    model["params"].update(epochs=1, resume_checkpoint_id=initial["id"])
    resumed = train(client, body)
    child = next(
        c
        for c in client.get(f"{API}/checkpoints").json()
        if c["run_id"] == resumed["id"]
    )
    assert child["parent_checkpoint_id"] == initial["id"]
    assert child["epoch"] == 2
    assert client.delete(f"{API}/checkpoints/{initial['id']}").status_code == 409

    def weights(identifier: str) -> Any:
        response = client.get(f"{API}/checkpoints/{identifier}/download/model")
        assert response.status_code == 200
        return torch.load(
            io.BytesIO(response.content), map_location="cpu", weights_only=True
        )

    original, continued = weights(final["id"]), weights(child["id"])
    assert all(
        torch.equal(value, continued["generator"][key])
        for key, value in original["generator"].items()
    )
    assert len(continued["history"]) == 2
    # Registry snapshots outlive run artifact deletion.
    assert client.delete(f"{API}/runs/{run['id']}").status_code == 204
    assert (
        client.get(f"{API}/checkpoints/{initial['id']}/download/model").status_code
        == 200
    )
    assert (
        client.get(f"{API}/checkpoints/{initial['id']}/download/manifest").status_code
        == 200
    )
