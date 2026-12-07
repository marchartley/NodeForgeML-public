"""Immutable numbered pipeline snapshots and transactional draft updates."""

import hashlib
import json
import sqlite3
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nodeforge_api.storage import Store


def content_hash(document: dict[str, Any]) -> str:
    content = {key: document.get(key, "") for key in ("name", "description", "graph")}
    return hashlib.sha256(
        json.dumps(
            content, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def snapshot(
    db: sqlite3.Connection,
    document: dict[str, Any],
    revision: int,
    restored_from: int | None = None,
) -> dict[str, Any]:
    value = dict(
        id=f"{document['id']}:{revision}",
        pipeline_id=document["id"],
        revision=revision,
        created_at=document["updated_at"],
        name=document["name"],
        description=document.get("description", ""),
        graph=document["graph"],
        sha256=content_hash(document),
        restored_from_revision=restored_from,
    )
    db.execute(
        "INSERT INTO pipeline_revisions VALUES (?, ?)",
        (value["id"], json.dumps(value, allow_nan=False)),
    )
    return value


def initialize(db: sqlite3.Connection) -> None:
    for row in db.execute("SELECT id, document FROM pipelines").fetchall():
        document = json.loads(row["document"])
        if "revision" not in document:
            document.setdefault("updated_at", document.get("created_at", ""))
            first = snapshot(db, document, 1)
            document.update(revision=1, revision_sha256=first["sha256"])
            db.execute(
                "UPDATE pipelines SET document=? WHERE id=?",
                (json.dumps(document), document["id"]),
            )


def save(
    store: "Store", document: dict[str, Any], restored_from: int | None = None
) -> dict[str, Any]:
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT document FROM pipelines WHERE id=?", (document["id"],)
        ).fetchone()
        existing = json.loads(row[0]) if row else None
        if existing and "revision" not in existing:
            first = snapshot(db, existing, 1)
            existing.update(revision=1, revision_sha256=first["sha256"])
            db.execute(
                "UPDATE pipelines SET document=? WHERE id=?",
                (json.dumps(existing), existing["id"]),
            )
        if existing and content_hash(document) == existing["revision_sha256"]:
            return existing  # type: ignore[no-any-return]
        revision = existing["revision"] + 1 if existing else 1
        saved = snapshot(db, document, revision, restored_from)
        updated = {**document, "revision": revision, "revision_sha256": saved["sha256"]}
        db.execute(
            "INSERT INTO pipelines VALUES (?, ?) "
            "ON CONFLICT(id) DO UPDATE SET document=excluded.document",
            (document["id"], json.dumps(updated, allow_nan=False)),
        )
        return updated


def history(store: "Store", identifier: str) -> list[dict[str, Any]]:
    store.get("pipelines", identifier)
    with store.connect() as db:
        return [
            json.loads(row[0])
            for row in db.execute(
                "SELECT document FROM pipeline_revisions "
                "WHERE json_extract(document, '$.pipeline_id')=? "
                "ORDER BY json_extract(document, '$.revision') DESC",
                (identifier,),
            )
        ]


def difference(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    a, b = ({node["id"]: node for node in doc["graph"]["nodes"]} for doc in (old, new))
    changes = {}
    for identifier in a.keys() & b.keys():
        fields = [
            key
            for key in ("kind", "params", "position")
            if a[identifier].get(key) != b[identifier].get(key)
        ]
        if fields:
            changes[identifier] = fields
    ea, eb = (
        {edge["id"]: edge for edge in doc["graph"]["edges"]} for doc in (old, new)
    )
    return dict(
        added_nodes=sorted(b.keys() - a.keys()),
        removed_nodes=sorted(a.keys() - b.keys()),
        changed_nodes=changes,
        added_connections=sorted(eb.keys() - ea.keys()),
        removed_connections=sorted(ea.keys() - eb.keys()),
        changed_connections=sorted(
            key for key in ea.keys() & eb.keys() if ea[key] != eb[key]
        ),
        metadata_changes=[
            key for key in ("name", "description") if old.get(key) != new.get(key)
        ],
    )
