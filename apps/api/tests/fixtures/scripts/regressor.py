# nodeforge: {"version":1,"name":"Custom linear regressor","inputs":{"training":"paired_data","testing":"paired_data"},"outputs":{"model":"model","predictions":"predictions"}}
from typing import Any


def run(inputs: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    from pathlib import Path

    import joblib
    from sklearn.linear_model import LinearRegression

    from nodeforge_api.script_api import predictions, result

    training, testing = inputs["training"], inputs["testing"]
    estimator = LinearRegression().fit(training["X"], training["y"])
    details = result(training, testing, task="regression", algorithm="custom_linear")
    model = {"type": "model", "estimator": estimator, "result": details}
    joblib.dump(model, Path(context["artifact_dir"]) / "custom-model.joblib")
    return {
        "model": model,
        "predictions": predictions(
            testing["y"],
            estimator.predict(testing["X"]),
            testing["ids"],
            details,
            testing.get("normalization"),
        ),
    }
