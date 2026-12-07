"""Immutable local model snapshots with full run and data lineage."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any
from uuid import uuid4

from nodeforge_api.localization import message
from nodeforge_api.storage import Store, now


def fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def provenance(run: dict[str, Any], node_id: str) -> dict[str, Any]:
    graph = run["snapshot"]
    return dict(
        run_id=run["id"],
        pipeline_id=run["pipeline_id"],
        pipeline_name=run["pipeline_name"],
        pipeline_revision=run.get("pipeline_revision", fingerprint(graph)),
        pipeline_revision_sha256=run.get("pipeline_revision_sha256"),
        graph_sha256=fingerprint(graph),
        graph=graph,
        model_node_id=node_id,
        datasets=run.get("dataset_snapshots", {}),
        scripts={
            n["id"]: dict(
                sha256=hashlib.sha256(
                    n["params"].get("source", "").encode()
                ).hexdigest(),
                source=n["params"].get("source", ""),
            )
            for n in graph["nodes"]
            if n["kind"] == "script"
        },
        versions=run["versions"],
    )


def register(
    store: Store,
    run: dict[str, Any],
    node_id: str,
    source: Path,
    format: str,
    *,
    epoch: int = 0,
    final: bool = True,
    signature: dict[str, Any],
    parent: str = "",
    details: dict[str, Any] | None = None,
    resumable: bool | None = None,
    provenance_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    identifier = uuid4().hex
    directory = store.directory / "checkpoints" / identifier
    directory.mkdir(parents=True)
    filename = "model.pt" if format == "pix2pix" else "model.joblib"
    destination = directory / filename
    temporary = directory / "model.tmp"
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
        with destination.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        record = dict(
            id=identifier,
            created_at=now(),
            run_id=run["id"],
            pipeline_name=run["pipeline_name"],
            node_id=node_id,
            format=format,
            epoch=epoch,
            final=final,
            resumable=format == "pix2pix" if resumable is None else resumable,
            filename=filename,
            sha256=digest,
            size_bytes=destination.stat().st_size,
            signature=signature,
            parent_checkpoint_id=parent or None,
            provenance=provenance_data or provenance(run, node_id),
            details=details or {},
        )
        (directory / "manifest.json").write_text(
            json.dumps(record, indent=2, allow_nan=False)
        )
        store.put("checkpoints", record)
        return record
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise


def model_path(store: Store, identifier: str) -> tuple[dict[str, Any], Path]:
    record = store.get("checkpoints", identifier)
    path = store.directory / "checkpoints" / record["id"] / record["filename"]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != record["sha256"]:
        raise ValueError(
            message("checkpoints.checkpoint_integrity_check_failed_70b6ee")
        )
    return record, path
