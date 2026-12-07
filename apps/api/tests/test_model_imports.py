"""Portable model roundtrips, explicit pickle trust and strict weight signatures."""

import io
import json
import pickle
import zipfile
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import torch
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression
from test_checkpoints import train
from test_inference import predict, regression
from test_pix2pix import definition, png, upload
from test_workflow import API
from test_workflow import client as client

from nodeforge_api.pix2pix import UNet


def send(
    client: TestClient,
    content: bytes,
    filename: str,
    metadata: dict[str, Any] | None = None,
    trusted: bool = False,
    inspect: bool = False,
) -> Any:
    return client.post(
        f"{API}/model-imports" + ("/inspect" if inspect else ""),
        data={
            "metadata": json.dumps(metadata) if metadata else "",
            "trusted": str(trusted).lower(),
        },
        files={"file": (filename, content)},
    )


def test_bundle_roundtrip_preserves_predictions_and_provenance(
    client: TestClient,
) -> None:
    checkpoint = regression(client)
    bundle = client.get(f"{API}/checkpoints/{checkpoint['id']}/bundle")
    assert bundle.status_code == 200, bundle.text
    inspection = send(client, bundle.content, "checkpoint.zip", inspect=True)
    assert inspection.status_code == 200, inspection.text
    assert inspection.json()["requires_trust"]
    assert send(client, bundle.content, "checkpoint.zip").status_code == 422
    imported = send(client, bundle.content, "checkpoint.zip", trusted=True)
    assert imported.status_code == 201, imported.text
    record = imported.json()
    assert record["id"] != checkpoint["id"]
    assert record["details"]["source_checkpoint_id"] == checkpoint["id"]
    original = client.get(f"{API}/checkpoints/{checkpoint['id']}").json()
    assert record["provenance"]["graph"] == original["provenance"]["graph"]
    assert record["provenance"]["datasets"] == original["provenance"]["datasets"]
    result = predict(client, record["id"], b"x\n100\n", "new.csv")
    assert result["status"] == "succeeded", result["error"]
    assert abs(result["result"]["predictions"][0]["predicted"] - 307) < 1e-9
    # A changed model payload must fail the bundle checksum before loading.
    with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
        manifest = archive.read("manifest.json")
    corrupt = io.BytesIO()
    with zipfile.ZipFile(corrupt, "w") as archive:
        archive.writestr("manifest.json", manifest)
        archive.writestr("model.joblib", b"modified")
    assert (
        send(client, corrupt.getvalue(), "corrupt.zip", trusted=True).status_code == 422
    )


def test_inspection_and_refused_pickle_import_never_execute(
    client: TestClient, tmp_path: Path
) -> None:
    marker = tmp_path / "executed"

    class Payload:
        def __reduce__(self) -> Any:
            return eval, (f"__import__('pathlib').Path({str(marker)!r}).touch()",)

    content = pickle.dumps(Payload())
    metadata = dict(
        version=1, name="Test", format="sklearn", task="regression", features=["x"]
    )
    assert send(client, content, "model.pkl", metadata, inspect=True).status_code == 200
    assert not marker.exists()
    assert send(client, content, "model.pkl", metadata).status_code == 422
    assert not marker.exists()


def test_raw_sklearn_manifest_and_schema(client: TestClient) -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    estimator = LinearRegression().fit(frame, [10.0, 20.0, 30.0])
    stream = io.BytesIO()
    joblib.dump(estimator, stream)
    metadata = dict(version=1, format="sklearn", task="regression", features=["x"])
    response = send(
        client, stream.getvalue(), "external.joblib", metadata, trusted=True
    )
    assert response.status_code == 201, response.text
    result = predict(client, response.json()["id"], b"x\n7\n", "new.csv")
    assert result["status"] == "succeeded", result["error"]
    assert abs(result["result"]["predictions"][0]["predicted"] - 70) < 1e-9
    assert (
        send(
            client,
            stream.getvalue(),
            "external.joblib",
            {**metadata, "features": ["wrong"]},
            trusted=True,
        ).status_code
        == 422
    )
    assert (
        send(
            client,
            stream.getvalue(),
            "external.joblib",
            {**metadata, "task": "classification"},
            trusted=True,
        ).status_code
        == 422
    )


def test_raw_pth_requires_matching_architecture_and_can_predict(
    client: TestClient,
) -> None:
    stream = io.BytesIO()
    torch.save(UNet(1, 3, 64, 8).state_dict(), stream)
    content = stream.getvalue()
    assert send(client, content, "generator.pth").status_code == 422
    metadata = dict(
        version=1,
        name="External pix2pix",
        format="pix2pix",
        task="image_translation",
        architecture="nodeforge_pix2pix_unet_v1",
        base_filters=8,
        preprocess=dict(image_size=64, input_channels=1, output_channels=3),
    )
    imported = send(client, content, "generator.pth", metadata)
    assert imported.status_code == 201, imported.text
    assert not imported.json()["resumable"]
    result = predict(client, imported.json()["id"], png((10, 20, 30)), "new.png")
    assert result["status"] == "succeeded", result["error"]
    assert result["result"]["rows"] == 1
    assert (
        send(
            client, content, "generator.pth", {**metadata, "base_filters": 16}
        ).status_code
        == 422
    )


def test_native_pix2pix_import_remains_resumable(client: TestClient) -> None:
    dataset = upload(
        client,
        [f"pairs/{i}.png" for i in range(6)],
        [png((i * 20, 60, 120), (64, 32), True) for i in range(6)],
    ).json()
    body = definition(dataset)
    trained = train(client, body)
    checkpoint = next(
        c
        for c in client.get(f"{API}/checkpoints").json()
        if c["run_id"] == trained["id"]
    )
    model = client.get(f"{API}/checkpoints/{checkpoint['id']}/download/model")
    imported = send(client, model.content, "native.pt")
    assert imported.status_code == 201, imported.text
    record = imported.json()
    assert record["resumable"]
    body["graph"]["nodes"][3]["params"]["resume_checkpoint_id"] = record["id"]
    resumed = train(client, body)
    child = next(
        c
        for c in client.get(f"{API}/checkpoints").json()
        if c["run_id"] == resumed["id"]
    )
    assert child["epoch"] == 2
    assert child["parent_checkpoint_id"] == record["id"]
