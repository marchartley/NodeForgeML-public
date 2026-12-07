# nodeforge: {"version":1,"name":"Paired data passthrough","inputs":{"data":"paired_data"},"outputs":{"data":"paired_data"}}
from typing import Any


def run(inputs: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    print("Preserving", len(inputs["data"]["ids"]), "aligned samples")
    return {"data": inputs["data"]}
