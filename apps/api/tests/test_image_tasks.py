"""Image baselines own their loss, masks, metrics and resumable checkpoint contract."""

import io
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from test_inference import predict
from test_pix2pix import upload
from test_typed_graph import example, run_graph
from test_workflow import API
from test_workflow import client as client


def pair(index: int, mask: bool) -> tuple[bytes, bytes]:
    image = Image.new("L", (64, 64), 0)
    ImageDraw.Draw(image).rectangle((5 + index, 8, 38 + index, 48), fill=255)
    array = np.asarray(image).astype(float)
    noise = np.random.default_rng(index).normal(0, 15, array.shape)
    noisy = Image.fromarray(np.clip(array + noise, 0, 255).astype("uint8"))
    buffers = []
    for picture in (noisy, image if mask else image.convert("L")):
        stream = io.BytesIO()
        picture.save(stream, format="PNG")
        buffers.append(stream.getvalue())
    return buffers[0], buffers[1]


@pytest.mark.parametrize("normalized", [True, False])
@pytest.mark.parametrize("task", ["image_segmentation", "image_restoration"])
def test_image_task_checkpoint_roundtrip(
    client: TestClient, task: str, normalized: bool
) -> None:
    paths, content = [], []
    for i in range(6):
        source, target = pair(i, task == "image_segmentation")
        paths.extend([f"inputs/{i}.png", f"outputs/{i}.png"])
        content.extend([source, target])
    dataset = upload(client, paths, content).json()
    body = example(f"family-{task}", dataset["id"])
    if not normalized:
        graph = body["graph"]
        graph["nodes"] = [n for n in graph["nodes"] if n["kind"] != "preprocess"]
        graph["edges"] = [
            e
            for e in graph["edges"]
            if e["source"] not in ("preprocess", "test-normalization")
            and e["target"] not in ("preprocess", "test-normalization")
        ]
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
    run = run_graph(client, body)
    assert run["result"]["task"] == task
    assert run["result"]["loss_history"][0]["discriminator"] == 0
    if task == "image_segmentation":
        assert set(run["metrics"]) == {"iou", "dice", "pixel_accuracy"}
        assert all(0 <= value <= 1 for value in run["metrics"].values())
    else:
        assert set(run["metrics"]) == {"mae", "psnr"}
    checkpoint: dict[str, Any] = next(
        c for c in client.get(f"{API}/checkpoints").json() if c["run_id"] == run["id"]
    )
    assert checkpoint["signature"]["task"] == task
    assert checkpoint["resumable"]
    inference = predict(client, checkpoint["id"], content[0], "new.png")
    assert inference["status"] == "succeeded", inference.get("error")
    preview = inference["result"]["images"][0]["artifact"]
    predicted = Image.open(
        io.BytesIO(
            client.get(
                f"{API}/inferences/{inference['id']}/artifacts/{preview}"
            ).content
        )
    )
    assert predicted.size == (64, 64)
    if task == "image_segmentation":
        assert set(np.unique(np.asarray(predicted))).issubset({0, 255})
    bundle = client.get(f"{API}/checkpoints/{checkpoint['id']}/bundle")
    imported = client.post(
        f"{API}/model-imports",
        files={"file": ("image.zip", bundle.content)},
        data={"trusted": "true"},
    )
    assert imported.status_code == 201, imported.text
    assert imported.json()["signature"]["task"] == task
    model = next(n for n in body["graph"]["nodes"] if n["kind"] == "model")
    model["params"]["resume_checkpoint_id"] = imported.json()["id"]
    resumed = run_graph(client, body)
    assert resumed["result"]["loss_history"][-1]["epoch"] == 2


def test_segmentation_rejects_multichannel_output(client: TestClient) -> None:
    # Architecture choices stay explicit, including incompatible mask channel settings.
    dataset = upload(
        client,
        [f"inputs/{i}.png" for i in range(6)] + [f"outputs/{i}.png" for i in range(6)],
        [pair(0, True)[0]] * 12,
    ).json()
    body = example("family-image_segmentation", dataset["id"])
    for node in body["graph"]["nodes"]:
        if node["kind"] == "preprocess":
            node["params"]["output_channels"] = 3
    saved = client.post(f"{API}/pipelines", json=body).json()
    started = client.post(f"{API}/runs", json={"pipeline_id": saved["id"]}).json()
    from test_workflow import wait_run

    failed = wait_run(client, started["id"])
    assert failed["status"] == "failed"
    assert "one output channel" in failed["error"]
