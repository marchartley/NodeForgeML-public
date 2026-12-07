"""Application-authored messages live in locale catalogs, independent of code."""

import json
import re
from collections.abc import Mapping, Sequence
from contextvars import ContextVar, Token
from functools import lru_cache
from pathlib import Path
from typing import Any

_directory = Path(__file__).parent / "locales"
_language: ContextVar[str] = ContextVar("language", default="en")


@lru_cache(maxsize=32)
def catalog(language: str) -> dict[str, str]:
    if not re.fullmatch(r"[a-z]{2,3}(?:-[a-z]{2})?", language):
        language = "en"
    path = _directory / f"{language}.json"
    if not path.exists():
        path = _directory / "en.json"
    with path.open() as stream:
        values: dict[str, str] = json.load(stream)
    return values


def set_language(header: str) -> Token[str]:
    requested = header.split(",")[0].split(";")[0].strip().lower()
    if not re.fullmatch(r"[a-z]{2,3}(?:-[a-z]{2})?", requested):
        requested = "en"
    if not (_directory / f"{requested}.json").is_file():
        requested = requested.split("-")[0]
    return _language.set(
        requested if re.fullmatch(r"[a-z]{2,3}(?:-[a-z]{2})?", requested) else "en"
    )


def reset_language(token: Token[str]) -> None:
    _language.reset(token)


def language() -> str:
    return _language.get()


def message(key: str, **values: Any) -> str:
    template = catalog(language()).get(key, catalog("en")[key])
    return re.sub(
        r"\{\{(\w+)\}\}",
        lambda match: str(values.get(match.group(1), match.group(0))),
        template,
    )


def validation_errors(errors: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for error in errors:
        key = "validation." + error["type"]
        if key not in catalog("en"):
            key = "validation.invalid"
        result.append(
            {
                "type": error["type"],
                "loc": list(error.get("loc", [])),
                "msg": message(key, **error.get("ctx", {})),
            }
        )
    return result
