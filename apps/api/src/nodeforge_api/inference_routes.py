"""Inference requests own their uploads and share the training worker queue."""

import hashlib
import io
import json
import shutil
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

from nodeforge_api.checkpoints import model_path
from nodeforge_api.datasets import MAX_BYTES, read_frame
from nodeforge_api.engine import ACTIVE
from nodeforge_api.images import MAX_PIXELS, safe_path
from nodeforge_api.inference import execute
from nodeforge_api.localization import language, message
from nodeforge_api.storage import Store, now


def routes(application: FastAPI) -> None:
    @application.post("/api/v1/inferences", status_code=202)
    async def start(
        request: Request,
        checkpoint_id: Annotated[str, Form()],
        files: Annotated[list[UploadFile] | None, File()] = None,
        dataset_id: Annotated[str, Form()] = "",
        paths: Annotated[str, Form()] = "",
        input_half: Annotated[Literal["full", "left", "right"], Form()] = "full",
        allow_scripts: Annotated[bool, Form()] = False,
    ) -> dict[str, Any]:
        files = files or []
        engine = request.app.state.engine
        store: Store = engine.store
        record, _ = model_path(store, checkpoint_id)
        if record["provenance"]["scripts"] and not allow_scripts:
            raise HTTPException(
                422,
                message(
                    "inference_routes.review_the_checkpoint_scripts_and_explicitly__462632"
                ),
            )
        if bool(files) == bool(dataset_id):
            raise ValueError(
                message(
                    "inference_routes.choose_uploaded_files_or_one_registered_datas_3cc89b"
                )
            )
        identifier = uuid4().hex
        directory = store.directory / "inferences" / identifier
        (directory / "inputs").mkdir(parents=True)
        try:
            if dataset_id:
                dataset = store.get("datasets", dataset_id)
                if (dataset.get("type") == "images") != (record["format"] == "pix2pix"):
                    raise ValueError(
                        message(
                            "inference_routes.dataset_type_does_not_match_the_model_checkpo_d8f4c0"
                        )
                    )
                source = {"dataset": dataset, "sha256": dataset["sha256"]}
            else:
                if not 1 <= len(files) <= 1000:
                    raise ValueError(
                        message(
                            "inference_routes.choose_between_1_and_1_000_files_4aa099"
                        )
                    )
                names = (
                    json.loads(paths)
                    if paths
                    else [f.filename or f"file-{i}" for i, f in enumerate(files)]
                )
                if (
                    not isinstance(names, list)
                    or len(names) != len(files)
                    or any(not isinstance(n, str) for n in names)
                ):
                    raise ValueError(
                        message(
                            "inference_routes.provide_one_relative_name_per_uploaded_file_bb41e1"
                        )
                    )
                names = [safe_path(name) for name in names]
                if len(set(names)) != len(names):
                    raise ValueError(
                        message(
                            "inference_routes.input_filenames_must_be_unique_cbac8d"
                        )
                    )
                entries, total = [], 0
                for index, upload in enumerate(files):
                    limit = (
                        MAX_BYTES
                        if record["format"] == "sklearn"
                        else 256 * 1024 * 1024 - total
                    )
                    content = await upload.read(limit + 1)
                    total += len(content)
                    if len(content) > limit:
                        raise ValueError(
                            message(
                                "inference_routes.input_exceeds_the_upload_size_limit_4981e0"
                            )
                        )
                    if record["format"] == "sklearn":
                        if len(files) != 1:
                            raise ValueError(
                                message(
                                    "inference_routes.choose_a_single_csv_file_for_a_tabular_model_0fb061"
                                )
                            )
                        read_frame(content, min_rows=1)
                    else:
                        with Image.open(io.BytesIO(content)) as image:
                            if image.width * image.height > MAX_PIXELS:
                                raise ValueError(
                                    message(
                                        "inference_routes.image_exceeds_the_decoded_pixel_limit_fd5622"
                                    )
                                )
                            image.verify()
                    (directory / "inputs" / str(index)).write_bytes(content)
                    entries.append(
                        {
                            "path": names[index],
                            "sha256": hashlib.sha256(content).hexdigest(),
                            "size_bytes": len(content),
                        }
                    )
                source = {"files": entries}
            document = dict(
                id=identifier,
                checkpoint_id=checkpoint_id,
                checkpoint_name=record["pipeline_name"],
                created_at=now(),
                started_at=None,
                finished_at=None,
                status="queued",
                cancel_requested=False,
                error=None,
                allow_scripts=allow_scripts,
                locale=language(),
                input_half=input_half,
                input=source,
                result=None,
                artifacts=[],
                logs=[],
                processed=0,
                total=len(source.get("files", [])),
            )
            with engine.lock:
                if (
                    sum(
                        r["status"] in ACTIVE
                        for r in store.list("inferences") + store.list("runs")
                    )
                    >= 5
                ):
                    raise ValueError(
                        message(
                            "inference_routes.five_jobs_are_already_queued_or_running_3503d5"
                        )
                    )
                store.put("inferences", document)
                engine.pool.submit(execute, engine, identifier)
            return document
        except (OSError, Image.DecompressionBombError) as exc:
            shutil.rmtree(directory, ignore_errors=True)
            raise ValueError(
                message(
                    "inference_routes.choose_readable_csv_or_supported_image_files_3a21db"
                )
            ) from exc
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise

    @application.get("/api/v1/inferences")
    def history(request: Request) -> list[dict[str, Any]]:
        return [
            {k: v for k, v in job.items() if k not in ("input", "logs")}
            for job in request.app.state.store.list("inferences")
        ]

    @application.get("/api/v1/inferences/{identifier}")
    def detail(request: Request, identifier: str) -> dict[str, Any]:
        return request.app.state.store.get("inferences", identifier)  # type: ignore[no-any-return]

    @application.post("/api/v1/inferences/{identifier}/cancel")
    def cancel(request: Request, identifier: str) -> dict[str, Any]:
        engine = request.app.state.engine
        with engine.lock:
            job = engine.store.get("inferences", identifier)
            job["cancel_requested"] = True
            engine.store.put("inferences", job)
            return job  # type: ignore[no-any-return]

    @application.get("/api/v1/inferences/{identifier}/artifacts/{filename}")
    def artifact(request: Request, identifier: str, filename: str) -> FileResponse:
        store = request.app.state.store
        job = store.get("inferences", identifier)
        if job["status"] != "succeeded" or filename not in job["artifacts"]:
            raise HTTPException(
                404, message("inference_routes.artifact_not_found_2e69de")
            )
        return FileResponse(
            store.directory / "inferences" / job["id"] / filename,
            filename=filename,
            content_disposition_type="inline"
            if filename.endswith(".png")
            else "attachment",
        )

    @application.delete("/api/v1/inferences/{identifier}", status_code=204)
    def delete(request: Request, identifier: str) -> None:
        engine = request.app.state.engine
        with engine.lock:
            job = engine.store.get("inferences", identifier)
            if job["status"] in ACTIVE:
                raise HTTPException(
                    409,
                    message(
                        "inference_routes.cancel_inference_and_wait_for_it_to_stop_firs_2498a4"
                    ),
                )
            shutil.rmtree(engine.store.directory / "inferences" / identifier)
            engine.store.delete("inferences", identifier)
