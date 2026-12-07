"""Path-only datasets load lazily; renames preserve all stable references."""

from pathlib import Path
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from test_pix2pix import definition, png, wait

from nodeforge_api.images import image_file, paired_images
from nodeforge_api.main import create_app
from nodeforge_api.pix2pix import ImagePairs
from nodeforge_api.storage import Store

API = "/api/v1"


def create_images(root: Path, count: int = 6, paired: bool = True) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        (root / f"{index:04d}.png").write_bytes(
            png((index % 255, 120, 80), (64, 32), paired)
        )


def app_store(client: TestClient) -> Store:
    result: Store = cast(FastAPI, client.app).state.store
    return result


def test_registration_reads_headers_without_copying_or_decoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, data = tmp_path / "source", tmp_path / "app"
    create_images(source, count=20)
    monkeypatch.setenv("NODEFORGE_IMAGE_ROOTS", str(source))
    with TestClient(create_app(data)) as client:
        with monkeypatch.context() as context:

            def forbidden_load(*_args: Any, **_kwargs: Any) -> Any:
                raise AssertionError("Registration must not decode image pixels")

            context.setattr(Image.Image, "load", forbidden_load)
            response = client.post(
                f"{API}/datasets/images/path", json={"path": str(source)}
            )
        assert response.status_code == 201, response.text
        dataset = response.json()
        assert dataset["rows"] == 20
        assert dataset["source_mode"] == "path"
        assert len(dataset["images"]) == 12
        assert not (data / "images" / dataset["id"]).exists()
        store = app_store(client)
        full = store.get("datasets", dataset["id"])
        pairs = paired_images(full, ".", "", "side_by_side")
        opened = []
        original = Image.open

        def tracked_open(*args: Any, **kwargs: Any) -> Image.Image:
            opened.append(args[0])
            return original(*args, **kwargs)

        monkeypatch.setattr(Image, "open", tracked_open)
        lazy = ImagePairs(
            data / "images" / dataset["id"],
            pairs,
            {
                "input_channels": 3,
                "output_channels": 3,
                "image_size": 64,
                "output_interpolation": "bicubic",
            },
            dataset=full,
        )
        assert opened == []
        a, b = lazy[0]
        assert a.shape == b.shape == (3, 64, 64)
        assert len(opened) == 2
        assert client.get(f"{API}/datasets/{dataset['id']}/images/0").status_code == 200
        assert not list((data / "images" / dataset["id"]).glob("*.image"))
        assert client.delete(f"{API}/datasets/{dataset['id']}").status_code == 204
        assert len(list(source.glob("*.png"))) == 20


@pytest.mark.parametrize("layout", ["side_by_side", "folders"])
def test_real_training_from_referenced_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    source, data = tmp_path / "source", tmp_path / "app"
    create_images(source / "input", paired=layout == "side_by_side")
    create_images(source / "output", paired=False)
    monkeypatch.setenv("NODEFORGE_IMAGE_ROOTS", str(source))
    with TestClient(create_app(data)) as client:
        body = {
            "pairing_layout": layout,
            "path": str(source / "input"),
            "input_path": str(source / "input"),
            "output_path": str(source / "output"),
        }
        response = client.post(f"{API}/datasets/images/path", json=body)
        assert response.status_code == 201, response.text
        dataset = response.json()
        pipeline = definition(dataset, layout)
        pipeline["graph"]["nodes"][0]["params"].update(dataset["image_config"])
        saved = client.post(f"{API}/pipelines", json=pipeline).json()
        run = client.post(f"{API}/runs", json={"pipeline_id": saved["id"]}).json()
        result = wait(client, run["id"])
        assert result["status"] == "succeeded", result["error"]
        assert result["result"]["train_rows"] + result["result"]["test_rows"] == 6
        assert result["metrics"]["mae"] >= 0
        assert not (data / "images" / dataset["id"]).exists()
        client.delete(f"{API}/pipelines/{saved['id']}")
        client.delete(f"{API}/runs/{run['id']}")
        assert client.delete(f"{API}/datasets/{dataset['id']}").status_code == 204
        assert len(list(source.rglob("*.png"))) == 12


def test_changed_missing_and_escaping_sources_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "allowed"
    source = root / "source"
    create_images(source)
    monkeypatch.setenv("NODEFORGE_IMAGE_ROOTS", str(root))
    with TestClient(create_app(tmp_path / "app")) as client:
        dataset = client.post(
            f"{API}/datasets/images/path", json={"path": str(source)}
        ).json()
        full = app_store(client).get("datasets", dataset["id"])
        (source / "0000.png").write_bytes(png((0, 0, 0), (64, 32), True))
        with pytest.raises(ValueError, match="changed"):
            image_file(tmp_path, full, full["images"][0])
        assert client.get(f"{API}/datasets/{dataset['id']}/images/0").status_code == 422
        (source / "0001.png").unlink()
        with pytest.raises(ValueError, match="missing"):
            image_file(tmp_path, full, full["images"][1])
        outside = tmp_path / "outside"
        create_images(outside)
        assert (
            client.post(
                f"{API}/datasets/images/path", json={"path": str(outside)}
            ).status_code
            == 422
        )
        (source / "escape.png").symlink_to(outside / "0000.png")
        assert (
            client.post(
                f"{API}/datasets/images/path", json={"path": str(source)}
            ).status_code
            == 422
        )


def test_reference_mode_supports_more_than_upload_file_limit(tmp_path: Path) -> None:
    source = tmp_path / "large"
    create_images(source, count=1001)
    with TestClient(create_app(tmp_path / "app")) as client:
        response = client.post(
            f"{API}/datasets/images/path", json={"path": str(source)}
        )
        assert response.status_code == 201, response.text
        assert response.json()["rows"] == 1001
        assert len(response.json()["images"]) == 12
        assert len(client.get(f"{API}/datasets").json()[0]["images"]) == 12
        assert (
            client.patch(
                f"{API}/datasets/{response.json()['id']}",
                json={"name": "Large renamed source"},
            ).status_code
            == 200
        )
        assert (
            len(app_store(client).get("datasets", response.json()["id"])["images"])
            == 1001
        )
        preview = client.post(
            f"{API}/datasets/{response.json()['id']}/pairs/preview",
            json={"input_dir": ".", "pairing_layout": "side_by_side"},
        )
        assert preview.json()["count"] == 1001
        assert not (tmp_path / "app" / "images").exists()


def test_rename_preserves_bytes_pipelines_and_historical_reports(
    tmp_path: Path,
) -> None:
    with TestClient(create_app(tmp_path)) as client:
        dataset = client.post(f"{API}/datasets/sample/iris").json()
        store = app_store(client)
        before = store.csv(dataset["id"])
        pipeline = definition(dataset)
        pipeline["graph"]["nodes"][0]["params"] = {
            "dataset_id": dataset["id"],
            "target": "target",
        }
        pipeline["graph"]["nodes"][3]["params"] = {
            "task": "classification",
            "algorithm": "random_forest",
            "n_estimators": 10,
        }
        saved = [
            client.post(f"{API}/pipelines", json={**pipeline, "name": name}).json()
            for name in ("First pipeline", "Second pipeline")
        ]
        started = client.post(
            f"{API}/runs", json={"pipeline_id": saved[0]["id"]}
        ).json()
        run = wait(client, started["id"])
        assert run["status"] == "succeeded"
        report_url = f"{API}/runs/{run['id']}/artifacts/report.json"
        original_report = client.get(report_url).content
        updated = client.patch(
            f"{API}/datasets/{dataset['id']}", json={"name": "  Renamed flowers  "}
        )
        assert updated.status_code == 200
        assert updated.json()["name"] == "Renamed flowers"
        assert updated.json()["id"] == dataset["id"]
        assert updated.json()["sha256"] == dataset["sha256"]
        assert store.csv(dataset["id"]) == before
        for item in saved:
            assert client.get(f"{API}/pipelines/{item['id']}").json() == item
        detail = client.get(f"{API}/runs/{run['id']}").json()
        assert detail["dataset"]["name"] == "Renamed flowers"
        assert detail["dataset"]["name_at_run"] == dataset["name"]
        assert client.get(report_url).content == original_report
        newer = client.post(f"{API}/runs", json={"pipeline_id": saved[1]["id"]}).json()
        assert wait(client, newer["id"])["status"] == "succeeded"


@pytest.mark.parametrize("name", ["", "   ", "x" * 151])
def test_invalid_dataset_names_are_rejected(tmp_path: Path, name: str) -> None:
    with TestClient(create_app(tmp_path)) as client:
        dataset = client.post(f"{API}/datasets/sample/iris").json()
        assert (
            client.patch(
                f"{API}/datasets/{dataset['id']}", json={"name": name}
            ).status_code
            == 422
        )
        assert (
            client.get(f"{API}/datasets/{dataset['id']}").json()["name"]
            == dataset["name"]
        )
