from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nodeforge_api.main import create_app

API = "/api/v1"
health_api = API + "/health"


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(tmp_path)) as test_client:
        yield test_client


def test_health_return_expected_contract(client: TestClient) -> None:
    response = client.get(health_api)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {"status": "ok", "service": "nodeforge-api"}


def test_health_rejects_post(client: TestClient) -> None:
    response = client.post(health_api)

    assert response.status_code == 405


def test_unknown_route_returns_404(client: TestClient) -> None:
    response = client.get(API + "/inexistant-route")

    assert response.status_code == 404


def test_openapi_declares_health_response(client: TestClient) -> None:
    response = client.get("/openapi.json")

    assert response.status_code == 200

    document = response.json()
    operation = document["paths"][health_api]["get"]
    schema = operation["responses"]["200"]["content"]["application/json"]["schema"]

    assert schema["$ref"] == "#/components/schemas/HealthResponse"
