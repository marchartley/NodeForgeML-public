"""Forecast origins never consume future observations; splits preserve time order."""

from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from test_inference import predict
from test_typed_graph import example, run_graph
from test_workflow import API
from test_workflow import client as client

from nodeforge_api.forecasting import LaggedForecaster


def test_forecaster_alignment_and_frozen_context() -> None:
    train = np.arange(40, dtype=float).reshape(-1, 1)
    model = LaggedForecaster(history=4, horizon=3, alpha=0.000001).fit(
        train, train[:, 0] * 10
    )
    incoming = np.arange(40, 46, dtype=float).reshape(-1, 1)
    prediction = model.predict(incoming)
    assert np.allclose(prediction, np.arange(43, 49) * 10)
    changed = incoming.copy()
    changed[2:] += 500
    assert np.allclose(model.predict(changed)[:2], prediction[:2])
    # Prediction does not mutate checkpoint history; repeated jobs are reproducible.
    assert np.array_equal(model.predict(incoming), prediction)
    assert model.training_windows_ == 34


def test_chronological_forecast_pipeline(client: TestClient) -> None:
    frame = pd.DataFrame({"value": np.arange(100), "target": np.arange(100) * 10})
    dataset = client.post(
        f"{API}/datasets",
        files={"file": ("time.csv", frame.to_csv(index=False).encode())},
    ).json()
    body = example("family-forecasting", dataset["id"])
    run = run_graph(client, body)
    assert run["result"]["horizon"] == 3
    assert run["result"]["scored_samples"] == 17
    assert run["metrics"]["mae"] < 0.01
    checkpoint: dict[str, Any] = next(
        c for c in client.get(f"{API}/checkpoints").json() if c["run_id"] == run["id"]
    )
    result = predict(client, checkpoint["id"], b"value\n80\n81\n", "new.csv")
    assert result["status"] == "succeeded", result.get("error")
    assert np.isclose(result["result"]["predictions"][0]["predicted"], 830, atol=0.01)
    # A random split is rejected before training; an unsplit series remains permitted.
    split = next(n for n in body["graph"]["nodes"] if n["kind"] == "split")
    split["params"]["strategy"] = "random"
    validated = client.post(f"{API}/validate", json=body["graph"]).json()
    assert not validated["valid"]
    assert "chronological" in " ".join(validated["errors"])
