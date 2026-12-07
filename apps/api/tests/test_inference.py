"""Checkpoint inference with unlabeled inputs, fitted transforms and image streams."""

import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from test_checkpoints import train
from test_pix2pix import definition, png, upload
from test_typed_graph import FIXTURES, example, run_graph
from test_workflow import API
from test_workflow import client as client

from nodeforge_api.storage import Store


def wait(client: TestClient, identifier: str) -> dict[str, Any]:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        job: dict[str, Any] = client.get(f"{API}/inferences/{identifier}").json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.03)
    pytest.fail("Inference did not finish")


def predict(
    client: TestClient, checkpoint: str, content: bytes, filename: str, **fields: Any
) -> dict[str, Any]:
    response = client.post(
        f"{API}/inferences",
        data={"checkpoint_id": checkpoint, **fields},
        files=[("files", (filename, content))],
    )
    assert response.status_code == 202, response.text
    return wait(client, response.json()["id"])


def regression(client: TestClient, script: bool = False) -> dict[str, Any]:
    dataset = client.post(
        f"{API}/datasets",
        files={"file": ("linear.csv", (FIXTURES / "linear.csv").read_bytes())},
    ).json()
    body = example("regression-inverse", dataset["id"])
    if script:
        for node in body["graph"]["nodes"]:
            if node["kind"] == "extract":
                # Test an approved script in the prediction preprocessing branch.
                body["graph"]["nodes"].append(
                    {
                        "id": "identity",
                        "kind": "script",
                        "params": {
                            "source": (FIXTURES / "scripts/passthrough.py").read_text()
                        },
                    }
                )
                break
        for edge in body["graph"]["edges"]:
            if edge["source"] == "extract":
                edge["source"], edge["sourceHandle"] = "identity", "data"
        body["graph"]["edges"].append(
            dict(
                id="script-input",
                source="extract",
                sourceHandle="pairs",
                target="identity",
                targetHandle="data",
            )
        )
        saved = client.post(f"{API}/pipelines", json=body).json()
        response = client.post(
            f"{API}/runs", json={"pipeline_id": saved["id"], "allow_scripts": True}
        )
        from test_workflow import wait_run

        run = wait_run(client, response.json()["id"])
        assert run["status"] == "succeeded", run["error"]
    else:
        run = run_graph(client, body)
    return next(
        c for c in client.get(f"{API}/checkpoints").json() if c["run_id"] == run["id"]
    )


@pytest.mark.parametrize("script", [False, True])
def test_unlabelled_csv_saved_transforms_and_script_replay(
    client: TestClient, script: bool
) -> None:
    checkpoint = regression(client, script)
    if script:
        refused = client.post(
            f"{API}/inferences",
            data={"checkpoint_id": checkpoint["id"]},
            files=[("files", ("new.csv", b"x\n100\n"))],
        )
        assert refused.status_code == 422
    job = predict(
        client,
        checkpoint["id"],
        b"x\n100\n",
        "new.csv",
        allow_scripts="true" if script else "false",
    )
    assert job["status"] == "succeeded", job["error"]
    assert job["result"]["rows"] == 1
    assert job["result"]["predictions"][0]["predicted"] == pytest.approx(307.0)
    report = client.get(f"{API}/inferences/{job['id']}/artifacts/report.json").json()
    assert report["checkpoint"]["id"] == checkpoint["id"]
    assert report["checkpoint"]["provenance"]["datasets"]
    if script:
        assert report["checkpoint"]["provenance"]["scripts"]["identity"]["sha256"]
    assert (
        client.get(f"{API}/inferences/{job['id']}/artifacts/inputs").status_code == 404
    )
    bad = predict(
        client, checkpoint["id"], b"wrong_column\n1\n", "bad.csv", allow_scripts="true"
    )
    assert bad["status"] == "failed"
    assert (
        client.get(f"{API}/checkpoints/{checkpoint['id']}").json()["sha256"]
        == checkpoint["sha256"]
    )


def test_images_single_directory_upload_and_path_source(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = upload(
        client,
        [f"pairs/p{i}.png" for i in range(6)],
        [png((i * 20, 80, 140), (64, 32), True) for i in range(6)],
    ).json()
    run = train(client, definition(dataset))
    checkpoint = next(
        c for c in client.get(f"{API}/checkpoints").json() if c["run_id"] == run["id"]
    )
    single = predict(client, checkpoint["id"], png((100, 40, 60)), "single.png")
    assert single["status"] == "succeeded", single["error"]
    assert single["result"]["rows"] == 1
    image_response = client.get(
        f"{API}/inferences/{single['id']}/artifacts/preview-0.png"
    )
    assert Image.open(io.BytesIO(image_response.content)).size == (64, 64)
    directory = client.post(
        f"{API}/inferences",
        data={
            "checkpoint_id": checkpoint["id"],
            "paths": json.dumps(["new/a.png", "new/b.png"]),
        },
        files=[
            ("files", ("a.png", png((2, 4, 6)))),
            ("files", ("b.png", png((8, 10, 12)))),
        ],
    )
    job = wait(client, directory.json()["id"])
    assert job["status"] == "succeeded", job["error"]
    archive = client.get(f"{API}/inferences/{job['id']}/artifacts/generated_images.zip")
    assert len(zipfile.ZipFile(io.BytesIO(archive.content)).namelist()) == 2
    root = tmp_path / "new-inputs"
    root.mkdir()
    (root / "sample.png").write_bytes(png((10, 20, 30)))
    monkeypatch.setenv("NODEFORGE_IMAGE_ROOTS", str(tmp_path))
    # A path source containing side-by-side files is cropped only on explicit request.
    for i in range(5):
        (root / f"pair{i}.png").write_bytes(png((20, 40, 60), (64, 32), True))
    registered = client.post(
        f"{API}/datasets/images/path",
        json={"path": str(root), "pairing_layout": "side_by_side"},
    )
    assert registered.status_code == 201, registered.text
    started = client.post(
        f"{API}/inferences",
        data={
            "checkpoint_id": checkpoint["id"],
            "dataset_id": registered.json()["id"],
            "input_half": "left",
        },
    )
    result = wait(client, started.json()["id"])
    assert result["status"] == "succeeded", result["error"]
    assert result["result"]["rows"] == 6
    assert client.delete(f"{API}/datasets/{registered.json()['id']}").status_code == 409
    assert client.delete(f"{API}/checkpoints/{checkpoint['id']}").status_code == 409
    assert client.delete(f"{API}/inferences/{result['id']}").status_code == 204
    assert client.delete(f"{API}/datasets/{registered.json()['id']}").status_code == 204


def test_integrity_and_restart_recovery(client: TestClient, tmp_path: Path) -> None:
    checkpoint = regression(client)
    assert isinstance(client.app, FastAPI)
    store = client.app.state.store
    path = store.directory / "checkpoints" / checkpoint["id"] / "model.joblib"
    path.write_bytes(b"corrupted")
    response = client.post(
        f"{API}/inferences",
        data={"checkpoint_id": checkpoint["id"]},
        files=[("files", ("new.csv", b"x\n100\n"))],
    )
    assert response.status_code == 422
    assert "integrity" in response.text
    isolated = Store(tmp_path / "recovery")
    isolated.put("inferences", {"id": "interrupted", "status": "running"})
    restored = Store(tmp_path / "recovery")
    assert restored.get("inferences", "interrupted")["status"] == "failed"
