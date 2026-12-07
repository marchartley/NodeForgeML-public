import json
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from test_typed_graph import example, run_graph
from test_workflow import API
from test_workflow import client as client

from nodeforge_api.evaluation import classification_details, regression_details
from nodeforge_api.evaluation_report import write_report


def test_regression_summaries_use_all_samples_and_align_missing_forecasts() -> None:
    payload: dict[str, Any] = {
        "actual": [1, 3, np.nan, 4],
        "predicted": [2, 1, 100, 7],
        "ids": ["a", "b", "c", "d"],
        "source_metadata": [
            {"input.group": "A"},
            {"input.group": "B"},
            {},
            {"input.group": "A"},
        ],
    }
    result = regression_details(payload)
    assert result["samples"] == 3
    assert result["bias"] == 2 / 3
    assert result["quantiles"][0]["absolute_error"] == 2
    assert result["worst_rows"][0]["sample_id"] == "d"
    assert result["worst_rows"][0]["input.group"] == "A"
    assert result["groups"][0]["mae"] == 2
    assert result["groups"][1]["mae"] == 2


def test_probability_curves_use_estimator_class_order_and_safe_bins() -> None:
    payload = {
        "actual": ["yes", "no", "yes", "no"],
        "predicted": ["yes", "no", "yes", "yes"],
        "ids": ["a", "b", "c", "d"],
        "probability_labels": ["yes", "no"],
        "probabilities": [[1, 0], [0.1, 0.9], [0.8, 0.2], [0.6, 0.4]],
    }
    result = classification_details(payload)
    assert result["misclassified"] == 1
    assert result["wrong_rows"][0]["sample_id"] == "d"
    assert result["curves"][0]["auc"] == 1
    assert sum(bin["samples"] for bin in result["curves"][0]["calibration"]) == 4
    payload["actual"] = ["yes"] * 4
    assert classification_details(payload)["curves"] == []


def test_diagnostic_display_sampling_does_not_change_metrics() -> None:
    result = regression_details(
        {
            "actual": np.arange(3000),
            "predicted": np.arange(3000) + 1,
            "ids": list(map(str, range(3000))),
        }
    )
    assert result["samples"] == 3000
    assert len(result["plot_rows"]) == 2000
    assert result["bias"] == 1
    assert result["quantiles"][3]["absolute_error"] == 1


def test_report_escapes_user_content_and_is_self_contained(tmp_path: Path) -> None:
    write_report(
        tmp_path,
        {
            "metrics": {"mae": 1},
            "result": {
                "evaluation": {
                    "worst_rows": [{"sample_id": "<script>alert(1)</script>"}]
                }
            },
            "graph": {"name": "<img src=x>"},
        },
    )
    text = (tmp_path / "evaluation.html").read_text()
    assert "<script>" not in text
    assert "&lt;script&gt;" in text
    assert "https://" not in text


def test_pipeline_exports_full_diagnostics_and_portable_report(
    client: TestClient,
) -> None:
    dataset = client.post(f"{API}/datasets/sample/iris").json()
    run = run_graph(client, example("classification", dataset["id"]))
    evaluation = run["result"]["evaluation"]
    assert evaluation["samples"] == run["result"]["test_rows"]
    assert len(evaluation["curves"]) == 3
    assert run["result"]["evaluation_units"] == "target"
    report = client.get(f"{API}/runs/{run['id']}/artifacts/evaluation.html")
    assert report.status_code == 200
    assert "ROC" not in report.text or "curves" in report.text
    saved = client.get(f"{API}/runs/{run['id']}/artifacts/report.json").json()
    assert saved["result"]["evaluation"] == evaluation
    assert (
        "probability."
        in client.get(f"{API}/runs/{run['id']}/artifacts/predictions.csv").text
    )
    json.dumps(saved, allow_nan=False)


def test_threshold_preview_preserves_metrics_and_evaluates_complete_set(
    client: TestClient,
) -> None:
    dataset = client.post(f"{API}/datasets/sample/iris").json()
    run = run_graph(client, example("classification", dataset["id"]))
    label = run["result"]["evaluation"]["curves"][0]["label"]
    response = client.get(
        f"{API}/runs/{run['id']}/threshold",
        params={"positive_class": label, "threshold": 0},
    )
    assert response.status_code == 200
    values = response.json()
    assert values["samples"] == run["result"]["test_rows"]
    assert values["fn"] == values["tn"] == 0
    assert values["tp"] + values["fp"] == values["samples"]
    assert client.get(f"{API}/runs/{run['id']}").json()["metrics"] == run["metrics"]
    assert (
        client.get(
            f"{API}/runs/{run['id']}/threshold",
            params={"positive_class": label, "threshold": 1.5},
        ).status_code
        == 422
    )
    assert (
        client.get(
            f"{API}/runs/{run['id']}/threshold", params={"positive_class": "missing"}
        ).status_code
        == 422
    )


def test_intervals_are_reproducible_and_wilson_handles_perfect_accuracy() -> None:
    from nodeforge_api.evaluation import confidence_interval

    wilson = confidence_interval([1] * 10, True)
    assert 0 < wilson["lower"] < 1
    assert wilson["upper"] == 1
    interval = confidence_interval([1, 2, 5, 10], False)
    assert interval == confidence_interval([1, 2, 5, 10], False)
    assert interval["lower"] <= 4.5 <= interval["upper"]
    assert interval["resamples"] == 200
