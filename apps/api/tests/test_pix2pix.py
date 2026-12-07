"""Real CPU cGAN updates, image ingestion, pairing and run artifacts."""

import io
import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from nodeforge_api.images import paired_images
from nodeforge_api.main import create_app
from nodeforge_api.models import KINDS
from nodeforge_api.pix2pix import ImagePairs, UNet

API = "/api/v1"


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(tmp_path)) as instance:
        yield instance


def png(
    color: tuple[int, int, int], size: tuple[int, int] = (32, 32), side: bool = False
) -> bytes:
    image = Image.new("RGB", size, color)
    if side:
        image.paste(
            Image.new("RGB", (size[0] // 2, size[1]), (0, 255, 0)), (size[0] // 2, 0)
        )
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def upload(client: TestClient, paths: list[str], content: list[bytes]) -> Any:
    return client.post(
        f"{API}/datasets/images",
        data={"paths": json.dumps(paths), "name": "Test image directory"},
        files=[("files", ("image.png", value, "image/png")) for value in content],
    )


def definition(dataset: dict[str, Any], layout: str = "side_by_side") -> dict[str, Any]:
    nodes = [{"id": kind, "kind": kind, "params": {}} for kind in KINDS]
    nodes[0]["params"] = {
        "dataset_id": dataset["id"],
        "pairing_layout": layout,
        "input_dir": "." if layout == "side_by_side" else "inputs",
        "output_dir": "" if layout == "side_by_side" else "outputs",
        "input_half": "left",
    }
    nodes[2]["params"] = {
        "image_size": 64,
        "input_channels": 1,
        "output_channels": 3,
        "horizontal_flip": False,
    }
    nodes[3]["params"] = {
        "task": "image_translation",
        "algorithm": "pix2pix",
        "epochs": 1,
        "base_filters": 8,
        "batch_size": 1,
    }
    return {
        "name": "Real pix2pix",
        "graph": {
            "nodes": nodes,
            "edges": [
                {"id": f"e{i}", "source": KINDS[i], "target": KINDS[i + 1]}
                for i in range(4)
            ],
        },
    }


def wait(client: TestClient, identifier: str) -> dict[str, Any]:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        run: dict[str, Any] = client.get(f"{API}/runs/{identifier}").json()
        if run["status"] not in ("queued", "running"):
            return run
        time.sleep(0.02)
    pytest.fail("Image training did not finish")


@pytest.mark.parametrize("layout", ["side_by_side", "folders"])
def test_cpu_training_checkpoint_and_image_artifacts(
    client: TestClient, layout: str
) -> None:
    if layout == "side_by_side":
        paths = [f"root/pair{i}.png" for i in range(6)]
        contents = [png((200, i * 20, 0), (64, 32), True) for i in range(6)]
    else:
        paths = [
            f"root/{folder}/pair{i}.png"
            for folder in ("inputs", "outputs")
            for i in range(6)
        ]
        contents = [png((i * 10, 120, 200)) for i in range(12)]
    response = upload(client, paths, contents)
    assert response.status_code == 201, response.text
    dataset = response.json()
    assert dataset["type"] == "images"
    assert (
        client.get(f"{API}/datasets/{dataset['id']}/images/0").headers["content-type"]
        == "image/png"
    )
    assert client.get(f"{API}/datasets/{dataset['id']}/images/-1").status_code == 404
    body = definition(dataset, layout)
    assert client.post(f"{API}/validate", json=body["graph"]).json()["valid"]
    saved = client.post(f"{API}/pipelines", json=body).json()
    started = client.post(f"{API}/runs", json={"pipeline_id": saved["id"]})
    assert started.status_code == 202, started.text
    run = wait(client, started.json()["id"])
    assert run["status"] == "succeeded", run["error"]
    assert run["result"]["task"] == "image_translation"
    assert run["training"]["epoch"] == 1
    assert run["training"]["history"][0]["discriminator"] > 0
    assert run["training"]["history"][0]["adversarial"] > 0
    assert 0 <= run["metrics"]["mae"] <= 1
    assert 0 <= run["metrics"]["psnr"] <= 100
    checkpoint = torch.load(
        io.BytesIO(client.get(f"{API}/runs/{run['id']}/artifacts/pix2pix.pt").content),
        map_location="cpu",
        weights_only=True,
    )
    model = UNet(1, 3, 64, 8)
    model.load_state_dict(checkpoint["generator"])
    model.eval()
    with torch.no_grad():
        output = model(torch.zeros(1, 1, 64, 64))
    assert output.shape == (1, 3, 64, 64)
    assert bool(torch.isfinite(output).all())
    assert checkpoint["generator_optimizer"]["state"]
    assert checkpoint["discriminator_optimizer"]["state"]
    manifest = client.get(f"{API}/runs/{run['id']}/artifacts/pairs.json").json()
    assert not set(manifest["train"]) & set(manifest["test"])
    assert len(manifest["train"]) + len(manifest["test"]) == 6
    for filename in run["artifacts"]:
        artifact = client.get(f"{API}/runs/{run['id']}/artifacts/{filename}")
        assert artifact.status_code == 200
        assert len(artifact.content)
        if filename.endswith(".png"):
            with Image.open(io.BytesIO(artifact.content)) as image:
                assert image.size == (192, 64)
    assert client.delete(f"{API}/datasets/{dataset['id']}").status_code == 409
    client.delete(f"{API}/pipelines/{saved['id']}")
    client.delete(f"{API}/runs/{run['id']}")
    assert client.delete(f"{API}/datasets/{dataset['id']}").status_code == 204


def test_side_by_side_direction_and_channels(
    client: TestClient, tmp_path: Path
) -> None:
    dataset = upload(
        client,
        [f"root/{i}.png" for i in range(5)],
        [png((255, 0, 0), (64, 32), True)] * 5,
    ).json()
    config = {
        "input_channels": 3,
        "output_channels": 1,
        "image_size": 64,
        "output_interpolation": "nearest",
    }
    pairs = paired_images(dataset, ".", "", "side_by_side", "left")
    directory = tmp_path / "images" / dataset["id"]
    a, b = ImagePairs(directory, pairs, config)[0]
    assert a.shape == (3, 64, 64) and b.shape == (1, 64, 64)
    assert a[0].mean() == pytest.approx(1)
    assert a[1].mean() == pytest.approx(-1)
    reverse = paired_images(dataset, ".", "", "side_by_side", "right")
    a, _ = ImagePairs(directory, reverse, config)[0]
    assert a[0].mean() == pytest.approx(-1)
    assert a[1].mean() == pytest.approx(1)


@pytest.mark.parametrize(
    "paths",
    [
        ["../escape.png"],
        ["/absolute.png"],
        ["root/../escape.png"],
        ["root/a.png", "root/a.png"],
    ],
)
def test_unsafe_and_duplicate_paths_rejected(
    client: TestClient, paths: list[str], tmp_path: Path
) -> None:
    assert upload(client, paths, [png((0, 0, 0))] * len(paths)).status_code == 422
    assert client.get(f"{API}/datasets").json() == []
    assert not (tmp_path / "escape.png").exists()


def test_corrupt_file_cleanup(client: TestClient, tmp_path: Path) -> None:
    response = upload(
        client, ["root/good.png", "root/bad.png"], [png((0, 0, 0)), b"not an image"]
    )
    assert response.status_code == 422
    assert list((tmp_path / "images").iterdir()) == []
    assert client.get(f"{API}/datasets").json() == []


def test_pairing_errors_and_odd_widths(client: TestClient) -> None:
    dataset = upload(
        client,
        [f"root/inputs/{i}.png" for i in range(5)] + ["root/outputs/other.png"],
        [png((0, 0, 0))] * 6,
    ).json()
    graph = definition(dataset, "folders")["graph"]
    validation = client.post(f"{API}/validate", json=graph).json()
    assert not validation["valid"]
    assert "Unpaired images" in str(validation["errors"])
    odd = upload(
        client, [f"root/{i}.png" for i in range(5)], [png((0, 0, 0), (63, 32))] * 5
    ).json()
    validation = client.post(f"{API}/validate", json=definition(odd)["graph"]).json()
    assert not validation["valid"]
    assert "even width" in str(validation["errors"])


def test_image_cancellation_between_batches(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = upload(
        client,
        [f"root/{i}.png" for i in range(8)],
        [png((0, 0, 0), (64, 32), True)] * 8,
    ).json()
    saved = client.post(f"{API}/pipelines", json=definition(dataset)).json()
    entered, resume = threading.Event(), threading.Event()
    original = torch.optim.Adam.step

    def pause(optimizer: Any, *args: Any, **kwargs: Any) -> Any:
        entered.set()
        assert resume.wait(10)
        return original(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", pause)
    run = client.post(f"{API}/runs", json={"pipeline_id": saved["id"]}).json()
    try:
        assert entered.wait(10)
        client.post(f"{API}/runs/{run['id']}/cancel")
    finally:
        resume.set()
    result = wait(client, run["id"])
    assert result["status"] == "cancelled"
    assert result["artifacts"] == []
