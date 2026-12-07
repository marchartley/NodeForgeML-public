from fastapi.testclient import TestClient
from test_workflow import API
from test_workflow import client as client


def test_plot_data_is_bounded_and_preserves_order(client: TestClient) -> None:
    content = "x,target\n" + "\n".join(f"{i},{i * 2}" for i in range(5100))
    dataset = client.post(
        f"{API}/datasets", files={"file": ("plot.csv", content.encode())}
    ).json()
    response = client.get(f"{API}/datasets/{dataset['id']}/plot-data")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 5100
    assert len(data["rows"]) == 5000
    values = [row["x"] for row in data["rows"]]
    assert values == sorted(values)
    assert client.get(f"{API}/datasets/{dataset['id']}/plot-data").json() == data
