"""Local persistence. Connections are short-lived and safe across worker threads."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nodeforge_api.localization import message


def now() -> str:
    return datetime.now(UTC).isoformat()


class Store:
    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "artifacts").mkdir(exist_ok=True)
        self.path = directory / "nodeforge.sqlite3"
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS datasets (
                    id TEXT PRIMARY KEY, document TEXT NOT NULL, csv BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pipelines (
                    id TEXT PRIMARY KEY, document TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, document TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS checkpoints (
                    id TEXT PRIMARY KEY, document TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS inferences (
                    id TEXT PRIMARY KEY, document TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pipeline_revisions (
                    id TEXT PRIMARY KEY, document TEXT NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS pipeline_revision_number
                ON pipeline_revisions(json_extract(document, '$.pipeline_id'),
                json_extract(document, '$.revision'));
                PRAGMA user_version=3;
            """)
            from nodeforge_api.pipeline_versions import initialize

            initialize(db)
            for table in ("runs", "inferences"):
                for row in db.execute(f"SELECT id, document FROM {table}").fetchall():
                    run = json.loads(row["document"])
                    if run["status"] in ("queued", "running"):
                        run.update(
                            status="failed",
                            finished_at=now(),
                            error=(
                                message(
                                    "storage.application_stopped_before_this_run_finished__598c5b"
                                )
                            ),
                        )
                        db.execute(
                            f"UPDATE {table} SET document=? WHERE id=?",
                            (json.dumps(run), row["id"]),
                        )

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def list(self, table: str) -> list[dict[str, Any]]:
        assert table in (
            "datasets",
            "pipelines",
            "runs",
            "checkpoints",
            "inferences",
            "pipeline_revisions",
        )
        with self.connect() as db:
            return [
                json.loads(row[0])
                for row in db.execute(
                    f"SELECT document FROM {table} ORDER BY rowid DESC"
                )
            ]

    def get(self, table: str, identifier: str) -> dict[str, Any]:
        assert table in (
            "datasets",
            "pipelines",
            "runs",
            "checkpoints",
            "inferences",
            "pipeline_revisions",
        )
        with self.connect() as db:
            row = db.execute(
                f"SELECT document FROM {table} WHERE id=?", (identifier,)
            ).fetchone()
        if row is None:
            raise KeyError(
                message(
                    "storage.value_not_found_180bda",
                    value1=f"{table.rstrip('s').capitalize()}",
                )
            )
        result: dict[str, Any] = json.loads(row[0])
        return result

    def put(
        self, table: str, document: dict[str, Any], content: bytes | None = None
    ) -> None:
        assert table in (
            "datasets",
            "pipelines",
            "runs",
            "checkpoints",
            "inferences",
            "pipeline_revisions",
        )
        if table == "pipeline_revisions":
            raise ValueError(message("storage.pipeline_revisions_are_immutable_adf811"))
        encoded = json.dumps(document, allow_nan=False)
        with self.connect() as db:
            if table == "datasets":
                db.execute(
                    "INSERT INTO datasets VALUES (?, ?, ?)",
                    (document["id"], encoded, content),
                )
            else:
                db.execute(
                    f"INSERT INTO {table} VALUES (?, ?) "
                    "ON CONFLICT(id) DO UPDATE SET document=excluded.document",
                    (document["id"], encoded),
                )

    def dataset_names(self) -> dict[str, str]:
        # Resolve labels without materializing potentially large image indexes.
        with self.connect() as db:
            return {
                str(row[0]): str(row[1])
                for row in db.execute(
                    "SELECT id, json_extract(document, '$.name') FROM datasets"
                )
            }

    def rename_dataset(self, identifier: str, name: str) -> dict[str, Any]:
        # Update metadata only: CSV bytes, image references and dataset IDs stay intact.
        with self.connect() as db:
            row = db.execute(
                "SELECT document FROM datasets WHERE id=?", (identifier,)
            ).fetchone()
            if row is None:
                raise KeyError(message("storage.dataset_not_found_1821de"))
            document: dict[str, Any] = json.loads(row[0])
            document.update(name=name, updated_at=now())
            db.execute(
                "UPDATE datasets SET document=? WHERE id=?",
                (json.dumps(document), identifier),
            )
        return document

    def csv(self, identifier: str) -> bytes:
        with self.connect() as db:
            row = db.execute(
                "SELECT csv FROM datasets WHERE id=?", (identifier,)
            ).fetchone()
        if row is None:
            raise KeyError(message("storage.dataset_not_found_1821de"))
        return bytes(row[0])

    def delete(self, table: str, identifier: str) -> None:
        self.get(table, identifier)
        assert table in (
            "datasets",
            "pipelines",
            "runs",
            "checkpoints",
            "inferences",
            "pipeline_revisions",
        )
        with self.connect() as db:
            if table == "pipeline_revisions":
                raise ValueError(
                    message(
                        "storage.delete_the_owning_pipeline_to_remove_its_revi_19f78b"
                    )
                )
            if table == "pipelines":
                db.execute(
                    "DELETE FROM pipeline_revisions "
                    "WHERE json_extract(document, '$.pipeline_id')=?",
                    (identifier,),
                )
            db.execute(f"DELETE FROM {table} WHERE id=?", (identifier,))
