"""Portable, inert HTML report: no external assets, scripts or network access."""

import base64
import html
import json
from pathlib import Path
from typing import Any

from nodeforge_api.localization import message


def write_report(directory: Path, report: dict[str, Any]) -> None:
    def escape(value: Any) -> str:
        return html.escape(str(value), quote=True)

    def table(rows: list[dict[str, Any]]) -> str:
        if not rows:
            return ""
        columns = list(dict.fromkeys(key for row in rows for key in row))
        return (
            "<table><thead><tr>"
            + "".join(f"<th>{escape(key)}</th>" for key in columns)
            + "</tr></thead><tbody>"
            + "".join(
                "<tr>"
                + "".join(f"<td>{escape(row.get(key, ''))}</td>" for key in columns)
                + "</tr>"
                for row in rows
            )
            + "</tbody></table>"
        )

    result = report["result"]
    evaluation = result.get("evaluation", {})
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width'><title>"
        + escape(message("evaluation_report.title"))
        + "</title><style>body{font:16px system-ui;margin:2rem;max-width:1200px}"
        "table{border-collapse:collapse;display:block;overflow:auto;margin:1rem 0}"
        "td,th{border:1px solid #aaa;padding:.4rem}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere}"
        "img{max-width:100%}</style></head><body>",
        "<h1>" + escape(message("evaluation_report.title")) + "</h1>",
        table([{"metric": k, "value": v} for k, v in report["metrics"].items()]),
    ]
    if evaluation.get("confidence_interval"):
        parts.extend(
            [
                "<h2>" + escape(message("evaluation_report.uncertainty")) + "</h2>",
                table([evaluation["confidence_interval"]]),
            ]
        )
    per_class = [
        {"class": label, **values}
        for label, values in result.get("classification_report", {}).items()
        if isinstance(values, dict)
    ]
    if per_class:
        parts.extend(
            [
                "<h2>" + escape(message("evaluation_report.per_class")) + "</h2>",
                table(per_class),
            ]
        )
    if result.get("channel_metrics"):
        parts.extend(
            [
                "<h2>" + escape(message("evaluation_report.channels")) + "</h2>",
                table(result["channel_metrics"]),
            ]
        )
    for key in ("quantiles", "groups", "worst_rows", "wrong_rows"):
        if evaluation.get(key):
            parts.extend(
                [
                    "<h2>" + escape(message(f"evaluation_report.{key}")) + "</h2>",
                    table(evaluation[key]),
                ]
            )
    for preview in result.get("image_previews", []):
        path = directory / Path(preview["artifact"]).name
        if path.is_file():
            data = base64.b64encode(path.read_bytes()).decode()
            parts.append(
                f"<figure><img src='data:image/png;base64,{data}' "
                f"alt='{escape(preview['name'])}'>"
                f"<figcaption>{escape(preview['name'])}</figcaption></figure>"
            )
    parts.extend(
        [
            "<h2>" + escape(message("evaluation_report.record")) + "</h2><pre>",
            escape(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)),
            "</pre></body></html>",
        ]
    )
    (directory / "evaluation.html").write_text("".join(parts), encoding="utf-8")
