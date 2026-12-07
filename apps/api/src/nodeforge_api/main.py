"""Local application API. No network services beyond the browser are required."""

import os
import shutil
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ValidationError
from sklearn.datasets import load_diabetes, load_iris

from nodeforge_api.datasets import MAX_BYTES, ingest
from nodeforge_api.engine import ACTIVE, Engine
from nodeforge_api.graph import validate_graph
from nodeforge_api.images import (
    ingest_directory,
    paired_images,
    public_dataset,
    register_paths,
    thumbnail,
)
from nodeforge_api.localization import (
    message,
    reset_language,
    set_language,
    validation_errors,
)
from nodeforge_api.models import (
    CATALOG,
    DatasetParams,
    DatasetRename,
    Graph,
    ImagePathInput,
    PipelineInput,
    RunInput,
)
from nodeforge_api.pipeline_versions import difference, history
from nodeforge_api.pipeline_versions import save as save_version
from nodeforge_api.storage import Store, now


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: Literal["nodeforge-api"]


def create_app(data_dir: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        store = Store(data_dir or Path(os.environ.get("NODEFORGE_DATA_DIR", "./data")))
        application.state.store = store
        application.state.engine = Engine(store)
        yield
        application.state.engine.shutdown()

    application = FastAPI(
        title=message("main.nodeforge_ml_api_f7cd02"),
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def locale(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        token = set_language(request.headers.get("Accept-Language", "en"))
        try:
            return await call_next(request)
        finally:
            reset_language(token)

    @application.exception_handler(RequestValidationError)
    @application.exception_handler(ValidationError)
    async def invalid_fields(
        _request: Request, exc: RequestValidationError | ValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422, content={"detail": validation_errors(exc.errors())}
        )

    @application.exception_handler(KeyError)
    async def missing(_request: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc.args[0])})

    @application.exception_handler(ValueError)
    async def invalid(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @application.get("/api/v1/health", response_model=HealthResponse, tags=["health"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok", service="nodeforge-api")

    @application.get("/api/v1/ports")
    def ports() -> dict[str, Any]:
        from nodeforge_api.ports import catalog

        return catalog()

    @application.post("/api/v1/scripts/inspect")
    def inspect_python(body: dict[str, str]) -> dict[str, Any]:
        from nodeforge_api.scripts import inspect_script

        return inspect_script(body.get("source", ""))

    @application.get("/api/v1/catalog")
    def catalog() -> list[dict[str, Any]]:
        return CATALOG

    @application.get("/api/v1/datasets")
    def datasets(request: Request) -> list[dict[str, Any]]:
        return [
            public_dataset(dataset)
            for dataset in request.app.state.store.list("datasets")
        ]

    @application.post("/api/v1/datasets", status_code=201)
    async def upload(
        request: Request, file: Annotated[UploadFile, File()]
    ) -> dict[str, Any]:
        try:
            content = await file.read(MAX_BYTES + 1)
            return ingest(
                request.app.state.store,
                Path(file.filename or "dataset.csv").name,
                content,
            )
        finally:
            await file.close()

    @application.post("/api/v1/datasets/images", status_code=201)
    async def upload_images(
        request: Request,
        files: Annotated[list[UploadFile], File()],
        paths: Annotated[str, Form()],
        name: Annotated[str, Form()] = message("main.image_directory_73ec32"),
        pairing_layout: Annotated[
            Literal["side_by_side", "folders"], Form()
        ] = "side_by_side",
        input_half: Annotated[Literal["left", "right"], Form()] = "left",
    ) -> dict[str, Any]:
        try:
            return public_dataset(
                await ingest_directory(
                    request.app.state.store,
                    files,
                    paths,
                    name,
                    pairing_layout,
                    input_half,
                )
            )
        finally:
            for file in files:
                await file.close()

    @application.post("/api/v1/datasets/images/path", status_code=201)
    def reference_images(request: Request, body: ImagePathInput) -> dict[str, Any]:
        return public_dataset(register_paths(request.app.state.store, body))

    @application.post("/api/v1/datasets/{identifier}/pairs/preview")
    def pair_preview(
        request: Request, identifier: str, body: DatasetParams
    ) -> dict[str, Any]:
        dataset = request.app.state.store.get("datasets", identifier)
        pairs = paired_images(
            dataset,
            body.input_dir,
            body.output_dir,
            body.pairing_layout,
            body.input_half,
        )
        return {
            "count": len(pairs),
            "input": pairs[0]["input"],
            "output": pairs[0]["output"],
        }

    @application.patch("/api/v1/datasets/{identifier}")
    def rename_dataset(
        request: Request, identifier: str, body: DatasetRename
    ) -> dict[str, Any]:
        name = body.name.strip()
        if not name:
            raise ValueError(message("main.dataset_name_cannot_be_blank_9722b3"))
        with request.app.state.engine.lock:
            return public_dataset(
                request.app.state.store.rename_dataset(identifier, name)
            )

    @application.get("/api/v1/datasets/{identifier}/images/{index}")
    def image_preview(request: Request, identifier: str, index: int) -> FileResponse:
        store: Store = request.app.state.store
        document = store.get("datasets", identifier)
        if (
            document.get("type") != "images"
            or index < 0
            or index >= len(document["images"])
        ):
            raise HTTPException(404, message("main.image_not_found_5775af"))
        return FileResponse(
            thumbnail(store, document, index),
            media_type="image/png",
        )

    @application.post("/api/v1/datasets/sample/{name}", status_code=201)
    def sample(request: Request, name: Literal["iris", "diabetes"]) -> dict[str, Any]:
        data = (
            load_iris(as_frame=True) if name == "iris" else load_diabetes(as_frame=True)
        )
        frame = data.frame.copy()
        if name == "iris":
            frame["target"] = frame["target"].map(dict(enumerate(data.target_names)))
        return ingest(
            request.app.state.store, f"{name}.csv", frame.to_csv(index=False).encode()
        )

    @application.get("/api/v1/datasets/{identifier}")
    def dataset(request: Request, identifier: str) -> dict[str, Any]:
        return public_dataset(request.app.state.store.get("datasets", identifier))

    @application.get("/api/v1/datasets/{identifier}/plot-data")
    def plot_data(request: Request, identifier: str) -> dict[str, Any]:
        from nodeforge_api.datasets import preview, read_frame

        store = request.app.state.store
        dataset = store.get("datasets", identifier)
        if dataset.get("type") == "images":
            return {"rows": [], "total": dataset["rows"]}
        frame = read_frame(store.csv(identifier))
        sampled = (
            frame
            if len(frame) <= 5000
            else frame.iloc[sorted(frame.sample(5000, random_state=42).index)]
        )
        return {"rows": preview(sampled, 5000), "total": len(frame)}

    @application.delete("/api/v1/datasets/{identifier}", status_code=204)
    def delete_dataset(request: Request, identifier: str) -> None:
        store: Store = request.app.state.store
        with request.app.state.engine.lock:
            store.get("datasets", identifier)
            if any(
                job.get("input", {}).get("dataset", {}).get("id") == identifier
                for job in store.list("inferences")
            ):
                raise HTTPException(
                    409,
                    message(
                        "main.dataset_is_retained_by_inference_history_dele_6a1b30"
                    ),
                )
            for pipeline in store.list("pipelines") + store.list("pipeline_revisions"):
                if any(
                    n["kind"] == "dataset" and n["params"]["dataset_id"] == identifier
                    for n in pipeline["graph"]["nodes"]
                ):
                    raise HTTPException(
                        409,
                        message(
                            "main.dataset_is_used_by_a_saved_pipeline_remove_th_cc117d"
                        ),
                    )
            if any(
                identifier in run.get("dataset_ids", [run["dataset"]["id"]])
                for run in store.list("runs")
            ):
                raise HTTPException(
                    409,
                    message(
                        "main.dataset_is_retained_for_run_reproducibility_d_c0ff28"
                    ),
                )
            store.delete("datasets", identifier)
            shutil.rmtree(store.directory / "images" / identifier, ignore_errors=True)

    @application.post("/api/v1/validate")
    def validate(request: Request, graph: Graph) -> dict[str, Any]:
        return validate_graph(graph, request.app.state.store)

    @application.get("/api/v1/checkpoints")
    def checkpoints(request: Request) -> list[dict[str, Any]]:
        return [
            {key: value for key, value in record.items() if key != "provenance"}
            for record in request.app.state.store.list("checkpoints")
        ]

    @application.get("/api/v1/checkpoints/{identifier}")
    def checkpoint_detail(request: Request, identifier: str) -> dict[str, Any]:
        return request.app.state.store.get("checkpoints", identifier)  # type: ignore[no-any-return]

    @application.delete("/api/v1/checkpoints/{identifier}", status_code=204)
    def delete_checkpoint(request: Request, identifier: str) -> None:
        engine: Engine = request.app.state.engine
        with engine.lock:
            engine.store.get("checkpoints", identifier)
            if any(
                c.get("parent_checkpoint_id") == identifier
                for c in engine.store.list("checkpoints")
            ):
                raise HTTPException(
                    409, message("main.delete_descendant_checkpoints_first_e5f56f")
                )
            if any(
                n.get("params", {}).get("resume_checkpoint_id") == identifier
                for p in engine.store.list("pipelines")
                + engine.store.list("pipeline_revisions")
                for n in p["graph"]["nodes"]
            ):
                raise HTTPException(
                    409,
                    message("main.a_saved_pipeline_references_this_checkpoint_c2976a"),
                )
            if any(
                n.get("params", {}).get("resume_checkpoint_id") == identifier
                for r in engine.store.list("runs")
                if r["status"] in ACTIVE
                for n in r["snapshot"]["nodes"]
            ):
                raise HTTPException(
                    409, message("main.a_training_job_is_using_this_checkpoint_c5cf22")
                )
            if any(
                j["checkpoint_id"] == identifier
                for j in engine.store.list("inferences")
            ):
                raise HTTPException(
                    409,
                    message("main.delete_the_checkpoint_s_inference_jobs_first_5f2183"),
                )
            shutil.rmtree(engine.store.directory / "checkpoints" / identifier)
            engine.store.delete("checkpoints", identifier)

    @application.get("/api/v1/checkpoints/{identifier}/download/{file}")
    def checkpoint_download(
        request: Request, identifier: str, file: Literal["model", "manifest"]
    ) -> FileResponse:
        from nodeforge_api.checkpoints import model_path

        record, path = model_path(request.app.state.store, identifier)
        return FileResponse(
            path if file == "model" else path.parent / "manifest.json",
            filename=record["filename"] if file == "model" else "manifest.json",
        )

    @application.get("/api/v1/pipelines")
    def pipelines(request: Request) -> list[dict[str, Any]]:
        return request.app.state.store.list("pipelines")  # type: ignore[no-any-return]

    @application.post("/api/v1/pipelines", status_code=201)
    def create_pipeline(request: Request, body: PipelineInput) -> dict[str, Any]:
        timestamp = now()
        document = {
            **body.model_dump(),
            "name": body.name.strip() or message("main.untitled_pipeline_33f6eb"),
            "id": uuid4().hex,
            "created_at": timestamp,
            "updated_at": timestamp,
        }
        return save_version(request.app.state.store, document)

    @application.get("/api/v1/pipelines/{identifier}")
    def pipeline(request: Request, identifier: str) -> dict[str, Any]:
        return request.app.state.store.get("pipelines", identifier)  # type: ignore[no-any-return]

    @application.put("/api/v1/pipelines/{identifier}")
    def save_pipeline(
        request: Request, identifier: str, body: PipelineInput
    ) -> dict[str, Any]:
        with request.app.state.engine.lock:
            existing = request.app.state.store.get("pipelines", identifier)
            document = {
                **existing,
                **body.model_dump(),
                "name": body.name.strip() or message("main.untitled_pipeline_33f6eb"),
                "updated_at": now(),
            }
            return save_version(request.app.state.store, document)

    @application.get("/api/v1/pipelines/{identifier}/revisions")
    def revisions(request: Request, identifier: str) -> list[dict[str, Any]]:
        return history(request.app.state.store, identifier)

    @application.get("/api/v1/pipelines/{identifier}/revisions/{revision}")
    def revision_detail(
        request: Request, identifier: str, revision: int
    ) -> dict[str, Any]:
        store: Store = request.app.state.store
        return store.get("pipeline_revisions", f"{identifier}:{revision}")

    @application.get("/api/v1/pipelines/{identifier}/revisions/{revision}/diff")
    def revision_diff(
        request: Request, identifier: str, revision: int, against: int
    ) -> dict[str, Any]:
        store = request.app.state.store
        return difference(
            store.get("pipeline_revisions", f"{identifier}:{revision}"),
            store.get("pipeline_revisions", f"{identifier}:{against}"),
        )

    @application.post("/api/v1/pipelines/{identifier}/revisions/{revision}/restore")
    def restore_revision(
        request: Request, identifier: str, revision: int
    ) -> dict[str, Any]:
        with request.app.state.engine.lock:
            store = request.app.state.store
            current = store.get("pipelines", identifier)
            previous = store.get("pipeline_revisions", f"{identifier}:{revision}")
            document = {
                **current,
                **{key: previous[key] for key in ("name", "description", "graph")},
                "updated_at": now(),
            }
            return save_version(store, document, restored_from=revision)

    @application.delete("/api/v1/pipelines/{identifier}", status_code=204)
    def delete_pipeline(request: Request, identifier: str) -> None:
        request.app.state.store.delete("pipelines", identifier)

    def present_run(names: dict[str, str], document: dict[str, Any]) -> dict[str, Any]:
        result = {
            **document,
            "dataset": {
                **document["dataset"],
                "name_at_run": document["dataset"]["name"],
            },
        }
        result["dataset"]["name"] = names.get(
            document["dataset"]["id"], document["dataset"]["name"]
        )
        return result

    @application.get("/api/v1/runs")
    def runs(request: Request) -> list[dict[str, Any]]:
        # Detailed logs, predictions and snapshots are fetched only when opening a run.
        names = request.app.state.store.dataset_names()
        return [
            {
                key: value
                for key, value in present_run(names, run).items()
                if key not in ("snapshot", "logs", "result", "training")
            }
            for run in request.app.state.store.list("runs")
        ]

    @application.get("/api/v1/runs/{identifier}/threshold")
    def threshold_preview(
        request: Request,
        identifier: str,
        positive_class: str,
        threshold: float = Query(default=0.5, ge=0, le=1),
    ) -> dict[str, Any]:
        import pandas as pd

        from nodeforge_api.evaluation import threshold_details

        store = request.app.state.store
        run = store.get("runs", identifier)
        path = store.directory / "artifacts" / run["id"] / "predictions.csv"
        if run["status"] != "succeeded" or not path.is_file():
            raise HTTPException(422, message("evaluation.threshold_unavailable"))
        frame = pd.read_csv(
            path,
            dtype={"actual": str, "predicted": str, "sample_id": str},
            keep_default_na=False,
        )
        column = "probability." + positive_class
        if column not in frame or "actual" not in frame:
            raise HTTPException(422, message("evaluation.threshold_unavailable"))
        return threshold_details(
            frame["actual"], frame[column], positive_class, threshold
        )

    @application.post("/api/v1/runs", status_code=202)
    def start_run(request: Request, body: RunInput) -> dict[str, Any]:
        engine: Engine = request.app.state.engine
        with engine.lock:
            saved = engine.store.get("pipelines", body.pipeline_id)
            graph = Graph.model_validate(saved["graph"])
            validation = validate_graph(graph, engine.store)
            if not validation["valid"]:
                raise HTTPException(422, detail=validation["errors"])
            if (
                any(node.kind == "script" for node in graph.nodes)
                and not body.allow_scripts
            ):
                raise HTTPException(
                    422,
                    message(
                        "main.this_pipeline_executes_local_python_code_revi_506fea"
                    ),
                )
            return engine.submit(saved, allow_scripts=body.allow_scripts)

    @application.get("/api/v1/runs/{identifier}")
    def run(request: Request, identifier: str) -> dict[str, Any]:
        return present_run(
            request.app.state.store.dataset_names(),
            request.app.state.store.get("runs", identifier),
        )

    @application.post("/api/v1/runs/{identifier}/cancel")
    def cancel_run(request: Request, identifier: str) -> dict[str, Any]:
        return request.app.state.engine.cancel(identifier)  # type: ignore[no-any-return]

    @application.delete("/api/v1/runs/{identifier}", status_code=204)
    def delete_run(request: Request, identifier: str) -> None:
        engine: Engine = request.app.state.engine
        with engine.lock:
            document = engine.store.get("runs", identifier)
            if document["status"] in ACTIVE:
                raise HTTPException(
                    409,
                    message(
                        "main.cancel_this_run_and_wait_for_it_to_stop_befor_62f078"
                    ),
                )
            shutil.rmtree(
                engine.store.directory / "artifacts" / document["id"],
                ignore_errors=True,
            )
            engine.store.delete("runs", identifier)

    @application.get("/api/v1/runs/{identifier}/artifacts/{filename}")
    def artifact(request: Request, identifier: str, filename: str) -> FileResponse:
        store: Store = request.app.state.store
        document = store.get("runs", identifier)
        if document["status"] != "succeeded" or filename not in document["artifacts"]:
            raise HTTPException(404, message("main.artifact_not_found_2e69de"))
        path = store.directory / "artifacts" / document["id"] / filename
        if not path.is_file():
            raise HTTPException(404, message("main.artifact_file_is_missing_87512e"))
        return FileResponse(
            path,
            filename=f"{identifier[:8]}-{filename}",
            content_disposition_type="inline"
            if filename.endswith(".png")
            else "attachment",
        )

    from nodeforge_api.inference_routes import routes

    routes(application)
    from nodeforge_api.model_import_routes import routes as import_routes

    import_routes(application)
    return application


app = create_app()
