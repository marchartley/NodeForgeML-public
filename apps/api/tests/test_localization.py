"""Application messages are cataloged and locale context remains request-local."""

import ast
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_workflow import API
from test_workflow import client as client

from nodeforge_api import localization


def test_every_message_key_exists() -> None:
    root = Path(localization.__file__).parent
    catalog = localization.catalog("en")
    assert len(catalog) > 200
    for file in root.glob("*.py"):
        for node in ast.walk(ast.parse(file.read_text())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "message"
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                assert node.args[0].value in catalog, (file.name, node.lineno)


def test_request_locale_and_english_fallback(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    english = localization.catalog("en")
    key = next(
        key for key, value in english.items() if value == "Choose an available dataset."
    )
    (tmp_path / "en.json").write_text(json.dumps(english))
    (tmp_path / "fr.json").write_text(
        json.dumps(
            {
                key: "Choisissez un jeu de données disponible.",
                "validation.missing": "Ce champ est requis.",
            }
        )
    )
    monkeypatch.setattr(localization, "_directory", tmp_path)
    localization.catalog.cache_clear()
    try:
        graph = {
            "version": 2,
            "nodes": [{"id": "source", "kind": "dataset"}],
            "edges": [],
        }
        french = client.post(
            f"{API}/validate", json=graph, headers={"Accept-Language": "fr-FR,fr;q=0.9"}
        )
        assert "Choisissez" in french.text
        invalid = client.post(
            f"{API}/pipelines", json={"graph": graph}, headers={"Accept-Language": "fr"}
        )
        assert invalid.status_code == 422
        assert "Ce champ est requis." in invalid.text
        english_response = client.post(f"{API}/validate", json=graph)
        assert "Choose an available dataset." in english_response.text
        assert localization.message(key) == "Choose an available dataset."
    finally:
        localization.catalog.cache_clear()


def test_interpolated_values_are_not_translated_recursively() -> None:
    english = localization.catalog("en")
    key = next(
        key
        for key, value in english.items()
        if "{{value1}}" in value and "{{value2}}" in value
    )
    value = localization.message(key, value1="{{value2}}", value2="user data")
    assert "{{value2}}" in value
