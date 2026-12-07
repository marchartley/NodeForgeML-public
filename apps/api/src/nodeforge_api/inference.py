"""Background prediction using immutable locally trained model checkpoints."""

import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image, ImageOps

from nodeforge_api.checkpoints import model_path
from nodeforge_api.datasets import preview, read_frame
from nodeforge_api.engine import Cancelled
from nodeforge_api.images import MAX_PIXELS, image_file
from nodeforge_api.localization import message, reset_language, set_language
from nodeforge_api.model_families import predict, prediction_frame
from nodeforge_api.models import Graph
from nodeforge_api.runtime import execute_node, join_parts, normalize
from nodeforge_api.storage import Store, now


class InferenceWorker:
    run_table = "inferences"

    def __init__(self, engine: Any):
        self.engine = engine
        self.store: Store = engine.store

    def checkpoint(self, identifier: str) -> None:
        if (
            self.engine.stopping
            or self.store.get("inferences", identifier)["cancel_requested"]
        ):
            raise Cancelled()

    def update(self, identifier: str, **values: Any) -> dict[str, Any]:
        with self.engine.lock:
            run = self.store.get("inferences", identifier)
            run.update(values)
            self.store.put("inferences", run)
            return run

    def step(self, identifier: str, node_id: str, message: str) -> None:
        self.checkpoint(identifier)
        current = self.store.get("inferences", identifier)
        self.update(
            identifier, logs=[*current["logs"], {"time": now(), "message": message}]
        )


def tabular_inputs(
    worker: InferenceWorker,
    run: dict[str, Any],
    bundle: dict[str, Any],
    frame: Any,
    directory: Path,
) -> Any:
    if "inference_graph" not in bundle:
        return frame[
            bundle.get("features", run["checkpoint"]["signature"]["features"])
        ], [f"inference-{run['id']}:{i}" for i in frame.index]
    graph = Graph.model_validate(bundle["inference_graph"])
    target_id = bundle["model_node_id"]
    needed = {target_id}
    pending = [target_id]
    while pending:
        identifier = pending.pop()
        for edge in graph.edges:
            if (
                edge.target == identifier
                and edge.source not in needed
                and not (identifier == target_id and edge.targetHandle == "testing")
            ):
                needed.add(edge.source)
                pending.append(edge.source)
    sources = [n for n in graph.nodes if n.id in needed and n.kind == "dataset"]
    if len(sources) != 1:
        raise ValueError(
            message("inference.inference_requires_exactly_one_registered_dat_582c85")
        )
    values: dict[tuple[str, str], dict[str, Any]] = {}
    nodes = {n.id: n for n in graph.nodes if n.id in needed and n.id != target_id}
    # Reuse the saved training branch, bypass partitioning, never fit transforms.
    while nodes:
        ready = [
            n
            for n in nodes.values()
            if all(
                (e.source, e.sourceHandle or "") in values
                for e in graph.edges
                if e.target == n.id
            )
        ]
        if not ready:
            raise ValueError(
                message(
                    "inference.the_saved_preprocessing_graph_cannot_be_execu_698cfc"
                )
            )
        for node in ready:
            worker.step(
                run["id"],
                node.id,
                message(
                    "inference.inference_preprocessing_value_1d8049",
                    value1=f"{node.kind}",
                ),
            )
            inputs = {
                e.targetHandle or "": values[(e.source, e.sourceHandle or "")]
                for e in graph.edges
                if e.target == node.id
            }
            if node.kind == "dataset":
                table = frame.copy()
                for extractor in graph.nodes:
                    if (
                        extractor.kind == "extract"
                        and extractor.params.target
                        and extractor.params.target not in table
                    ):
                        table[extractor.params.target] = np.nan
                outputs = {
                    "data": {
                        "type": "dataset",
                        "dataset": {
                            "id": "inference-" + run["id"],
                            "name": message("inference.inference_data_e1a16c"),
                        },
                        "frame": table,
                    }
                }
            elif node.kind == "split":
                data = inputs.get("dataset") or join_parts(
                    inputs, "data", "input", "output"
                )
                outputs = {
                    key: data
                    for key in (
                        "training",
                        "testing",
                        "training_dataset",
                        "testing_dataset",
                    )
                }
            elif node.kind == "preprocess":
                artifact = bundle["normalizations"].get(node.id)
                if artifact is None:
                    raise ValueError(
                        message(
                            "inference.checkpoint_does_not_contain_this_fitted_norma_0c78f0"
                        )
                    )
                data, artifact = normalize(inputs["data"], artifact["params"], artifact)
                outputs = {"data": data, "transform": artifact}
            elif node.kind == "model":
                raise ValueError(
                    message(
                        "inference.inference_through_another_model_requires_a_de_569311"
                    )
                )
            else:
                outputs = execute_node(
                    worker, run, node, inputs, directory, time.monotonic()
                )
            for port, value in outputs.items():
                values[(node.id, port)] = value
            del nodes[node.id]
    model_inputs = {
        e.targetHandle or "": values[(e.source, e.sourceHandle or "")]
        for e in graph.edges
        if e.target == target_id and e.targetHandle != "testing"
    }
    data = join_parts(model_inputs, "training", "training_input", "training_output")
    return data["X"], data["ids"]


def aligned_predictions(
    frame: Any, sample_ids: list[str], predicted: Any, task: str, run_id: str
) -> Any:
    """Attach only original input metadata whose source identity is preserved."""
    source_rows = {f"inference-{run_id}:{i}": i for i in frame.index}
    if len(sample_ids) != len(predicted) or any(
        identifier not in source_rows for identifier in sample_ids
    ):
        raise ValueError(message("inference.metadata_identity"))
    indices = [source_rows[identifier] for identifier in sample_ids]
    result = prediction_frame(indices, predicted, task=task)
    original = frame.loc[indices].reset_index(drop=True)
    for column in original.columns:
        result[f"input.{column}"] = original[column]
    return result


def predict_tabular(
    worker: InferenceWorker, run: dict[str, Any], path: Path, directory: Path
) -> dict[str, Any]:
    source = run["input"]
    content = (
        worker.store.csv(source["dataset"]["id"])
        if "dataset" in source
        else (directory / "inputs" / "0").read_bytes()
    )
    frame = read_frame(content, min_rows=1)
    loaded = joblib.load(path)
    if isinstance(loaded, dict):
        estimator = loaded["estimator"]
        features, sample_ids = tabular_inputs(worker, run, loaded, frame, directory)
        normalization = loaded.get("normalization")
    else:
        # Legacy sklearn Pipeline already owns its fitted preprocessing.
        estimator, normalization = loaded, None
        features = frame[run["checkpoint"]["signature"]["features"]]
        sample_ids = [f"inference-{run['id']}:{i}" for i in frame.index]
    worker.checkpoint(run["id"])
    task = run["checkpoint"]["signature"]["task"]
    predicted = predict(estimator, task, features)
    if normalization and normalization["params"].get("normalize_targets"):
        predicted = predicted * normalization["y_scale"] + normalization["y_offset"]
    result = aligned_predictions(frame, sample_ids, predicted, task, run["id"])
    result.to_csv(directory / "predictions.csv", index=False)
    return {"rows": len(result), "predictions": preview(result, 1000), "images": []}


def predict_images(
    worker: InferenceWorker, run: dict[str, Any], path: Path, directory: Path
) -> dict[str, Any]:
    import torch

    from nodeforge_api.pix2pix import UNet, as_image

    torch.set_num_threads(1)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["preprocess"]
    generator = UNet(
        config["input_channels"],
        config["output_channels"],
        config["image_size"],
        checkpoint["model"]["base_filters"],
        normalized=config.get("pixel_normalized", True),
        segmentation=checkpoint["model"].get("task") == "image_segmentation",
    )
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()
    source = run["input"]
    dataset = source.get("dataset")
    entries = dataset["images"] if dataset else source["files"]
    previews = []
    with (
        zipfile.ZipFile(
            directory / "generated_images.zip", "w", compression=zipfile.ZIP_DEFLATED
        ) as archive,
        torch.no_grad(),
    ):
        for index, entry in enumerate(entries):
            worker.checkpoint(run["id"])
            image_path = (
                image_file(
                    worker.store.directory / "images" / dataset["id"], dataset, entry
                )
                if dataset
                else directory / "inputs" / str(index)
            )
            with Image.open(image_path) as original:
                if original.width * original.height > MAX_PIXELS:
                    raise ValueError(
                        message(
                            "inference.image_exceeds_the_decoded_pixel_limit_fd5622"
                        )
                    )
                image = ImageOps.exif_transpose(original)
                if run["input_half"] != "full":
                    if image.width % 2:
                        raise ValueError(
                            message(
                                "inference.side_by_side_inputs_require_an_even_width_4a2dc4"
                            )
                        )
                    half = image.width // 2
                    image = image.crop(
                        (
                            0 if run["input_half"] == "left" else half,
                            0,
                            half if run["input_half"] == "left" else image.width,
                            image.height,
                        )
                    )
                image = image.convert(
                    "L" if config["input_channels"] == 1 else "RGB"
                ).resize(
                    (config["image_size"], config["image_size"]),
                    Image.Resampling.BICUBIC,
                )
                array = np.asarray(image, dtype=np.float32)
            if array.ndim == 2:
                array = array[:, :, None]
            tensor = torch.from_numpy(array.transpose(2, 0, 1).copy())
            if config.get("pixel_normalized", True):
                tensor = tensor / 127.5 - 1
            output = generator(tensor.unsqueeze(0))[0]
            if checkpoint["model"].get("task") == "image_segmentation":
                output = (torch.sigmoid(output) >= 0.5).float() * (
                    2 if config.get("pixel_normalized", True) else 255
                ) - (1 if config.get("pixel_normalized", True) else 0)
            visual = as_image(output, config.get("pixel_normalized", True))
            buffer = io.BytesIO()
            visual.save(buffer, format="PNG")
            archive.writestr(f"{index:05d}.png", buffer.getvalue())
            if index < 12:
                name = f"preview-{index}.png"
                visual.save(directory / name)
                previews.append({"name": entry["path"], "artifact": name})
            worker.update(run["id"], processed=index + 1, total=len(entries))
    return {"rows": len(entries), "predictions": [], "images": previews}


def execute(engine: Any, identifier: str) -> None:
    token = set_language(engine.store.get("inferences", identifier).get("locale", "en"))
    worker = InferenceWorker(engine)
    directory = worker.store.directory / "inferences" / identifier
    try:
        run = worker.update(identifier, status="running", started_at=now())
        worker.checkpoint(identifier)
        record, path = model_path(worker.store, run["checkpoint_id"])
        run["checkpoint"] = record
        output = (
            predict_images(worker, run, path, directory)
            if record["format"] == "pix2pix"
            else predict_tabular(worker, run, path, directory)
        )
        worker.checkpoint(identifier)
        (directory / "report.json").write_text(
            json.dumps(
                dict(checkpoint=record, inference_input=run["input"], result=output),
                indent=2,
                allow_nan=False,
            )
        )
        # Publish inference outputs; script transport directories remain private.
        artifacts = [
            p.name
            for p in directory.iterdir()
            if p.is_file() and p.suffix in (".csv", ".zip", ".png", ".json")
        ]
        worker.update(
            identifier,
            status="succeeded",
            result=output,
            artifacts=artifacts,
            finished_at=now(),
        )
    except Cancelled:
        worker.update(identifier, status="cancelled", finished_at=now())
    except Exception as exc:
        worker.update(identifier, status="failed", error=str(exc), finished_at=now())

    finally:
        reset_language(token)
