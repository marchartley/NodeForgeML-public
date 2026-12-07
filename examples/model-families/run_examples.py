"""Train and infer with saved examples against a running local API.

python3 examples/model-families/run_examples.py --api http://localhost:8000 --cleanup
Prepare CSVs with prepare_data.py first. Omit --cleanup to keep demo records.
"""

import argparse
import csv
import io
import json
import time
import urllib.request
from pathlib import Path
from uuid import uuid4


class API:
    def __init__(self, base: str):
        self.base = base.rstrip("/") + "/api/v1"

    def call(self, method: str, path: str, body: object = None) -> object:
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(self.base + path, data=data, method=method,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as response:
            content = response.read()
            return json.loads(content) if content else None

    def upload(self, path: str, field: str, name: str, content: bytes,
               fields: dict[str, str] | None = None) -> dict:
        boundary = uuid4().hex
        parts = []
        for key, value in (fields or {}).items():
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode())
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{name}"\r\nContent-Type: text/csv\r\n\r\n'.encode() + content + f'\r\n--{boundary}--\r\n'.encode())
        request = urllib.request.Request(self.base + path, data=b"".join(parts),
                                         headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)

    def wait(self, path: str) -> dict:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            record = self.call("GET", path)
            if record["status"] not in ("queued", "running"):
                if record["status"] != "succeeded":
                    raise RuntimeError(record)
                return record
            time.sleep(0.2)
        raise TimeoutError(path)


def run(api: API, folder: Path, cleanup: bool) -> None:
    recipes = [
        ("clustering", "clusters.csv"),
        ("anomaly_detection", "clusters.csv"),
        ("dimensionality_reduction", "clusters.csv"),
        ("retrieval", "clusters.csv"),
        ("regression", "regression.csv"),
        ("forecasting", "forecast.csv"),
        ("text_classification", "sms.csv" if (folder / "sms.csv").exists() else "text-smoke.csv"),
    ]
    fixtures = Path(__file__).resolve().parents[2] / "apps/api/tests/fixtures/pipelines"
    for task, filename in recipes:
        dataset = pipeline = training = checkpoint = inference = None
        try:
            content = (folder / filename).read_bytes()
            dataset = api.upload("/datasets", "file", filename, content)
            body = json.loads((fixtures / f"family-{task}.json").read_text().replace("$DATASET", dataset["id"]))
            pipeline = api.call("POST", "/pipelines", body)
            training = api.call("POST", "/runs", {"pipeline_id": pipeline["id"]})
            result = api.wait("/runs/" + training["id"])
            checkpoint = next(c for c in api.call("GET", "/checkpoints") if c["run_id"] == training["id"])
            rows = list(csv.DictReader(io.StringIO(content.decode())))
            rows = rows[int(len(rows) * 0.8):][:3] if task == "forecasting" else rows[:3]
            stream = io.StringIO()
            fields = [c for c in rows[0] if c != "target"]
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            inference = api.upload("/inferences", "files", "new.csv", stream.getvalue().encode(), {"checkpoint_id": checkpoint["id"]})
            predicted = api.wait("/inferences/" + inference["id"])
            assert predicted["result"]["rows"] == len(rows)
            print(json.dumps({"task": task, "dataset": filename, "metrics": result["metrics"], "predictions": predicted["result"]["predictions"]}, ensure_ascii=False))
        finally:
            if cleanup:
                for path, record in [("inferences", inference), ("pipelines", pipeline), ("runs", training), ("checkpoints", checkpoint), ("datasets", dataset)]:
                    if record:
                        api.call("DELETE", f"/{path}/{record['id']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--data", type=Path, default=Path("datasets/model-families"))
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()
    run(API(args.api), args.data, args.cleanup)
