"""Import approval and metadata inspection, plus portable bundle downloads."""

import tempfile
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from nodeforge_api.localization import message
from nodeforge_api.model_imports import (
    MAX_MODEL_BYTES,
    export_bundle,
    import_model,
    inspect_file,
)


def routes(application: FastAPI) -> None:
    async def receive(file: UploadFile, directory: Path) -> Path:
        path = directory / "upload"
        total = 0
        try:
            with path.open("wb") as output:
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_MODEL_BYTES:
                        raise ValueError(
                            message(
                                "model_import_routes.model_uploads_must_be_at_most_512_mib_df9f8b"
                            )
                        )
                    output.write(chunk)
            if not total:
                raise ValueError(
                    message("model_import_routes.choose_a_nonempty_model_file_86b683")
                )
            return path
        finally:
            await file.close()

    @application.post("/api/v1/model-imports/inspect")
    async def inspect(
        file: Annotated[UploadFile, File()], metadata: Annotated[str, Form()] = ""
    ) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="nodeforge-inspect-") as temporary:
            directory = Path(temporary)
            path = await receive(file, directory)
            result, _, _, _ = inspect_file(
                path, file.filename or "model", metadata, directory
            )
            return result

    @application.post("/api/v1/model-imports", status_code=201)
    async def create(
        request: Request,
        file: Annotated[UploadFile, File()],
        metadata: Annotated[str, Form()] = "",
        trusted: Annotated[bool, Form()] = False,
    ) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="nodeforge-import-") as temporary:
            directory = Path(temporary)
            path = await receive(file, directory)
            try:
                return import_model(
                    request.app.state.store,
                    path,
                    file.filename or "model",
                    metadata,
                    trusted,
                    directory,
                )
            except (OSError, RuntimeError, TypeError, KeyError) as exc:
                raise ValueError(
                    message(
                        "model_import_routes.model_import_failed_value_bde5a3",
                        value1=f"{exc}",
                    )
                ) from exc

    @application.get("/api/v1/checkpoints/{identifier}/bundle")
    def bundle(request: Request, identifier: str) -> FileResponse:
        path = export_bundle(request.app.state.store, identifier)
        return FileResponse(
            path,
            filename=f"nodeforge-{identifier[:8]}.zip",
            background=BackgroundTask(path.unlink, missing_ok=True),
        )
