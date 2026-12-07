# nodeforge: {"version":1,"name":"Linear sample data","inputs":{},"outputs":{"data":"dataset"}}
from typing import Any


def run(inputs: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    from nodeforge_api.script_api import dataset

    return {
        "data": dataset(
            {"x": list(range(40)), "target": [3 * i + 7 for i in range(40)]}
        )
    }
