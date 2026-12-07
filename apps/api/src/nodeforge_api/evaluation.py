"""Bounded diagnostic displays computed from the complete connected evaluation set."""

from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve


def confidence_interval(values: Any, classification: bool) -> dict[str, Any]:
    scores = np.asarray(values, dtype=float)
    n = len(scores)
    mean = float(scores.mean())
    if classification:
        z = 1.959963984540054
        denominator = 1 + z * z / n
        center = (mean + z * z / (2 * n)) / denominator
        radius = z * np.sqrt(mean * (1 - mean) / n + z * z / (4 * n * n)) / denominator
        low, high = max(0.0, center - radius), min(1.0, center + radius)
        if mean == 1:
            high = 1.0
        if mean == 0:
            low = 0.0
        method, metric = "wilson", "accuracy"
    else:
        random = np.random.default_rng(42)
        means = [
            float(random.choice(scores, size=n, replace=True).mean())
            for _ in range(200)
        ]
        low, high = np.quantile(means, [0.025, 0.975])
        method, metric = "bootstrap_mean", "mae"
    return {
        "metric": metric,
        "method": method,
        "level": 0.95,
        "lower": float(low),
        "upper": float(high),
        "samples": n,
        "resamples": 0 if classification else 200,
        "seed": 42 if not classification else None,
    }


def regression_details(payload: dict[str, Any]) -> dict[str, Any]:
    actual = np.asarray(payload["actual"], dtype=float)
    predicted = np.asarray(payload["predicted"], dtype=float)
    keep = np.isfinite(actual) & np.isfinite(predicted)
    indices = np.flatnonzero(keep)
    residual = predicted[keep] - actual[keep]
    absolute = np.abs(residual)
    if not len(indices):
        return {}
    metadata = payload.get("source_metadata") or [{} for _ in actual]

    def row(i: int) -> dict[str, Any]:
        original = int(indices[i])
        return {
            "sample_id": payload["ids"][original],
            "actual": float(actual[original]),
            "predicted": float(predicted[original]),
            "residual": float(residual[i]),
            "absolute_error": float(absolute[i]),
            **metadata[original],
        }

    sampled = np.linspace(0, len(indices) - 1, min(2000, len(indices)), dtype=int)
    groups = []
    columns = sorted({key for item in metadata for key in item})
    for column in columns:
        values = [metadata[int(i)].get(column) for i in indices]
        labels = sorted({str(v) for v in values if isinstance(v, str)})
        if not 1 < len(labels) <= 20:
            continue
        for label in labels:
            mask = np.array([v == label for v in values])
            groups.append(
                {
                    "column": column,
                    "group": label,
                    "samples": int(mask.sum()),
                    "mae": float(absolute[mask].mean()),
                    "rmse": float(np.sqrt(np.mean(residual[mask] ** 2))),
                }
            )
    return {
        **(
            {"confidence_interval": confidence_interval(absolute, False)}
            if payload.get("task") == "regression" and len(absolute) > 1
            else {}
        ),
        "kind": "regression",
        "samples": len(indices),
        "bias": float(residual.mean()),
        "quantiles": [
            {"quantile": q, "absolute_error": float(np.quantile(absolute, q))}
            for q in (0.5, 0.9, 0.95, 0.99)
        ],
        "plot_rows": [row(int(i)) for i in sampled],
        "worst_rows": [row(int(i)) for i in np.argsort(-absolute, kind="stable")[:20]],
        "groups": groups,
    }


def classification_details(payload: dict[str, Any]) -> dict[str, Any]:
    actual = np.asarray(payload["actual"]).astype(str)
    predicted = np.asarray(payload["predicted"]).astype(str)
    wrong = np.flatnonzero(actual != predicted)
    metadata = payload.get("source_metadata") or [{} for _ in actual]
    result: dict[str, Any] = {
        "kind": "classification",
        "samples": len(actual),
        "wrong_rows": [
            {
                "sample_id": payload["ids"][int(i)],
                "actual": str(actual[i]),
                "predicted": str(predicted[i]),
                **metadata[int(i)],
            }
            for i in wrong[:20]
        ],
        "misclassified": len(wrong),
        "curves": [],
    }
    result["groups"] = []
    for column in sorted({key for row in metadata for key in row}):
        values = [row.get(column) for row in metadata]
        groups = sorted({value for value in values if isinstance(value, str)})
        if not 1 < len(groups) <= 20:
            continue
        for group in groups:
            mask = np.array([value == group for value in values])
            result["groups"].append(
                {
                    "column": column,
                    "group": group,
                    "samples": int(mask.sum()),
                    "accuracy": float((actual[mask] == predicted[mask]).mean()),
                }
            )
    if len(actual):
        result["confidence_interval"] = confidence_interval(actual == predicted, True)
    if "probabilities" not in payload:
        return result
    probabilities = np.asarray(payload["probabilities"], dtype=float)
    labels = payload["probability_labels"]
    for index, label in enumerate(labels[:20]):
        truth = actual == str(label)
        if not truth.any() or truth.all():
            continue
        scores = probabilities[:, index]
        fpr, tpr, _ = roc_curve(truth, scores)
        precision, recall, _ = precision_recall_curve(truth, scores)
        roc_indices = np.unique(
            np.linspace(0, len(fpr) - 1, min(200, len(fpr)), dtype=int)
        )
        pr_indices = np.unique(
            np.linspace(0, len(recall) - 1, min(200, len(recall)), dtype=int)
        )
        calibration = []
        bins = np.clip((scores * 10).astype(int), 0, 9)
        for bin_index in range(10):
            mask = bins == bin_index
            if mask.any():
                calibration.append(
                    {
                        "probability": float(scores[mask].mean()),
                        "frequency": float(truth[mask].mean()),
                        "samples": int(mask.sum()),
                    }
                )
        result["curves"].append(
            {
                "label": str(label),
                "auc": float(roc_auc_score(truth, scores)),
                "brier": float(np.mean((scores - truth) ** 2)),
                "roc": [
                    {"fpr": float(fpr[i]), "tpr": float(tpr[i])} for i in roc_indices
                ],
                "pr": [
                    {"recall": float(recall[i]), "precision": float(precision[i])}
                    for i in pr_indices
                ],
                "calibration": calibration,
            }
        )
    result["probability_classes"] = len(labels)
    return result


def threshold_details(
    actual: Any, probabilities: Any, label: str, threshold: float
) -> dict[str, Any]:
    truth = np.asarray(actual).astype(str) == label
    positive = np.asarray(probabilities, dtype=float) >= threshold
    tp = int((truth & positive).sum())
    fp = int((~truth & positive).sum())
    tn = int((~truth & ~positive).sum())
    fn = int((truth & ~positive).sum())
    return {
        "positive_class": label,
        "threshold": threshold,
        "samples": len(truth),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "accuracy": (tp + tn) / len(truth) if len(truth) else None,
    }
