"""Numbered revision history, restore semantics, migration and reference retention."""

import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from test_typed_graph import example
from test_workflow import API, wait_run
from test_workflow import client as client

from nodeforge_api.pipeline_versions import history, save
from nodeforge_api.storage import Store


def test_history_diff_restore_and_checkpoint_revision(client: TestClient) -> None:
    dataset = client.post(f"{API}/datasets/sample/iris").json()
    body = example("training-only", dataset["id"])
    first = client.post(f"{API}/pipelines", json=body).json()
    assert first["revision"] == 1
    # Saving identical content does not create meaningless revisions.
    same = client.put(f"{API}/pipelines/{first['id']}", json=body).json()
    assert same["revision"] == 1
    changed = copy.deepcopy(body)
    changed["graph"]["nodes"][-1]["params"]["max_depth"] = 3
    second = client.put(f"{API}/pipelines/{first['id']}", json=changed).json()
    assert second["revision"] == 2
    assert first["revision_sha256"] != second["revision_sha256"]
    diff = client.get(
        f"{API}/pipelines/{first['id']}/revisions/1/diff?against=2"
    ).json()
    assert diff["changed_nodes"] == {"model": ["params"]}
    restored = client.post(f"{API}/pipelines/{first['id']}/revisions/1/restore").json()
    assert restored["revision"] == 3
    assert restored["graph"] == first["graph"]
    assert restored["revision_sha256"] == first["revision_sha256"]
    revisions = client.get(f"{API}/pipelines/{first['id']}/revisions").json()
    assert [r["revision"] for r in revisions] == [3, 2, 1]
    assert revisions[0]["restored_from_revision"] == 1
    assert revisions[1]["graph"] == second["graph"]
    started = client.post(f"{API}/runs", json={"pipeline_id": first["id"]}).json()
    run = wait_run(client, started["id"])
    assert run["status"] == "succeeded", run["error"]
    checkpoint = next(
        c for c in client.get(f"{API}/checkpoints").json() if c["run_id"] == run["id"]
    )
    provenance = client.get(f"{API}/checkpoints/{checkpoint['id']}").json()[
        "provenance"
    ]
    assert provenance["pipeline_revision"] == 3
    assert provenance["pipeline_revision_sha256"] == restored["revision_sha256"]


def test_old_source_is_retained_by_revision_history(client: TestClient) -> None:
    one = client.post(f"{API}/datasets/sample/iris").json()
    two = client.post(f"{API}/datasets/sample/iris").json()
    body = example("training-only", one["id"])
    pipeline = client.post(f"{API}/pipelines", json=body).json()
    body["graph"]["nodes"][0]["params"]["dataset_id"] = two["id"]
    client.put(f"{API}/pipelines/{pipeline['id']}", json=body)
    assert client.delete(f"{API}/datasets/{one['id']}").status_code == 409
    assert client.delete(f"{API}/pipelines/{pipeline['id']}").status_code == 204
    assert (
        client.get(f"{API}/pipelines/{pipeline['id']}/revisions/1").status_code == 404
    )
    assert client.delete(f"{API}/datasets/{one['id']}").status_code == 204


def test_existing_workspace_backfill_and_concurrent_saves(tmp_path: Path) -> None:
    store = Store(tmp_path)
    original: dict[str, Any] = dict(
        id="existing",
        name="Old pipeline",
        description="",
        created_at="2020-01-01",
        updated_at="2020-01-01",
        graph=dict(nodes=[], edges=[]),
    )
    store.put("pipelines", original)
    migrated = Store(tmp_path)
    assert migrated.get("pipelines", "existing")["revision"] == 1
    assert history(migrated, "existing")[0]["graph"] == original["graph"]
    assert len(history(Store(tmp_path), "existing")) == 1

    def update(index: int) -> None:
        save(
            migrated,
            {
                **original,
                "description": f"Change {index}",
                "updated_at": f"2020-01-0{index + 2}",
            },
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(update, range(4)))
    revisions = history(migrated, "existing")
    assert [r["revision"] for r in revisions] == [5, 4, 3, 2, 1]
    assert migrated.get("pipelines", "existing")["revision"] == 5
