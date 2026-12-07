"""Bounded CSV ingestion and JSON-safe previews."""

import csv
import hashlib
import io
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from nodeforge_api.localization import message
from nodeforge_api.storage import Store, now

MAX_BYTES = 10 * 1024 * 1024
MAX_ROWS = 50000
MAX_COLUMNS = 100


def read_frame(content: bytes, min_rows: int = 5) -> Any:
    try:
        text = content.decode("utf-8-sig")
        reader = csv.reader(io.StringIO(text), strict=True)
        header = next(reader)
        if not header or len(header) > MAX_COLUMNS:
            raise ValueError(
                message("datasets.csv_must_contain_between_1_and_100_columns_eb6bb7")
            )
        if any(not name.strip() for name in header) or len(set(header)) != len(header):
            raise ValueError(
                message("datasets.column_names_must_be_nonempty_and_unique_97f3ee")
            )
        count = 0
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(
                    message(
                        "datasets.every_csv_row_must_have_the_same_number_of_fi_473c62"
                    )
                )
            count += 1
            if count > MAX_ROWS:
                raise ValueError(
                    message("datasets.csv_exceeds_the_50_000_row_limit_e0bd71")
                )
        if count < min_rows:
            raise ValueError(
                message(
                    "datasets.csv_needs_at_least_value_data_rows_23ca60",
                    value1=f"{min_rows}",
                )
            )
        frame = pd.read_csv(io.StringIO(text))
        frame = frame.replace([np.inf, -np.inf], np.nan)
        return frame
    except (
        UnicodeError,
        csv.Error,
        StopIteration,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ) as exc:
        raise ValueError(
            message("datasets.upload_a_valid_utf_8_comma_separated_csv_with_c96c2c")
        ) from exc


def preview(frame: Any, limit: int = 10) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = (
        frame.head(limit)
        .astype(object)
        .where(pd.notna(frame.head(limit)), None)
        .to_dict(orient="records")
    )
    return result


def ingest(store: Store, filename: str, content: bytes) -> dict[str, Any]:
    if len(content) > MAX_BYTES:
        raise ValueError(message("datasets.csv_exceeds_the_10_mb_limit_0bde17"))
    frame = read_frame(content)
    document = {
        "id": uuid4().hex,
        "name": filename[:150],
        "created_at": now(),
        "rows": len(frame),
        "size_bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "columns": [
            {
                "name": str(name),
                "type": "numeric"
                if pd.api.types.is_numeric_dtype(frame[name])
                else "categorical",
                "missing": int(frame[name].isna().sum()),
                "unique": int(frame[name].nunique()),
            }
            for name in frame.columns
        ],
        "preview": preview(frame),
    }
    store.put("datasets", document, content)
    return document
