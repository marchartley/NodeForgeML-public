"""Prepare bounded local examples; optionally fetch the attributed UCI SMS corpus.

Run from the repository root:
  python3 examples/model-families/prepare_data.py --download-sms
Generated data stays in the ignored datasets/model-families directory.
"""

import argparse
import csv
import hashlib
import io
import json
import random
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SHA256 = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"


def prepare(destination: Path, sms_archive: bytes | None = None) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    rows = []
    for i in range(180):
        group = i % 3
        x, y = rng.gauss(group * 4, 0.4), rng.gauss(group * 3, 0.4)
        rows.append([x, y, group])
    with (destination / "clusters.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["x", "y", "target"])
        writer.writerows(rows)
    with (destination / "regression.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["x", "y", "target"])
        writer.writerows([x, y, 3 * x - 2 * y + 7] for x, y, _ in rows)
    with (destination / "text-smoke.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["text", "target"])
        writer.writerows(
            [f"{('win prize urgent claim reward', 'meeting friends lunch tomorrow', 'project review schedule document')[i % 3]} message {i}", str(i % 3)]
            for i in range(90)
        )
    with (destination / "forecast.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["value", "target"])
        writer.writerows([i, i * 10] for i in range(180))
    if sms_archive is not None:
        if hashlib.sha256(sms_archive).hexdigest() != SHA256:
            raise ValueError("UCI archive checksum changed; inspect the source before use")
        with zipfile.ZipFile(io.BytesIO(sms_archive)) as archive:
            text = archive.read("SMSSpamCollection").decode("utf-8-sig")
        with (destination / "sms.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["target", "text"])
            for line in text.splitlines():
                if line:
                    writer.writerow(line.split("\t", 1))
        (destination / "sms-source.json").write_text(json.dumps({
            "url": URL, "sha256": SHA256, "license": "CC BY 4.0",
            "citation": "Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84",
            "license_source": "https://archive.ics.uci.edu/dataset/228/sms+spam+collection",
        }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-sms", action="store_true")
    parser.add_argument("--sms-archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("datasets/model-families"))
    args = parser.parse_args()
    content = args.sms_archive.read_bytes() if args.sms_archive else None
    if args.download_sms:
        with urllib.request.urlopen(URL, timeout=60) as response:
            content = response.read(2 * 1024 * 1024)
    prepare(args.output, content)
    print(f"Datasets prepared in {args.output}")
