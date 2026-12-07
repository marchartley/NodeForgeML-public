# nodeforge: {"version":1,"name":"Custom metrics","inputs":{"predictions":"predictions"},"outputs":{"metrics":"metrics"}}
from typing import Any


def run(inputs: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    from nodeforge_api.runtime import score

    payload = inputs["predictions"]
    metrics, details = score(payload)
    return {
        "metrics": {
            "type": "metrics",
            "metrics": metrics,
            "result": {**payload["result"], **details},
        }
    }
