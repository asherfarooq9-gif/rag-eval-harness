"""Load and validate JSONL datasets.

The JSON Schema is the contract for dataset authors; pydantic then gives typed objects. We
validate line by line so an error message can name the offending line, and we cap file size
and item count because datasets may come from third parties.
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from .models import DatasetItem


class DatasetError(ValueError):
    """Raised for any malformed dataset; the message names the file and line."""


@lru_cache(maxsize=1)
def item_schema() -> dict[str, Any]:
    text = resources.files("rag_eval").joinpath("schemas/dataset_item.schema.json").read_text()
    schema: dict[str, Any] = json.loads(text)
    return schema


def load_dataset(
    path: Path, max_bytes: int = 5_000_000, max_items: int = 5_000
) -> list[DatasetItem]:
    if path.suffix != ".jsonl":
        raise DatasetError(f"{path}: dataset must be a .jsonl file")
    if not path.is_file():
        raise DatasetError(f"{path}: not a file")
    size = path.stat().st_size
    if size > max_bytes:
        raise DatasetError(f"{path}: {size} bytes exceeds limit of {max_bytes}")
    validator = Draft202012Validator(item_schema())
    items: list[DatasetItem] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{path}:{lineno}: invalid JSON ({exc.msg})") from exc
            except RecursionError as exc:
                raise DatasetError(f"{path}:{lineno}: JSON nested too deeply") from exc
            errors = sorted(validator.iter_errors(obj), key=lambda e: list(e.path))
            if errors:
                first = errors[0]
                where = ".".join(str(p) for p in first.path) or "<item>"
                raise DatasetError(f"{path}:{lineno}: {where}: {first.message[:200]}")
            item = DatasetItem.model_validate(obj)
            if item.id in seen:
                raise DatasetError(f"{path}:{lineno}: duplicate id {item.id!r}")
            seen.add(item.id)
            items.append(item)
            if len(items) > max_items:
                raise DatasetError(f"{path}: more than {max_items} items")
    if not items:
        raise DatasetError(f"{path}: dataset is empty")
    return items
