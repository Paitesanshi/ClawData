from __future__ import annotations

import json
import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any


DEFAULT_DATASET = Path(
    "/Users/lyang03/Desktop/pinchbench-skill/0_sync_data_to_pinch_format/data/baifei_with_rubrics.jsonl"
)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_relpath(raw_path: str) -> str:
    text = str(raw_path or "").replace("\\", "/").strip()
    if not text:
        raise ValueError("empty relative path")
    parsed = PurePosixPath(text)
    if parsed.is_absolute() or ".." in parsed.parts:
        raise ValueError(f"unsafe relative path: {raw_path!r}")
    return parsed.as_posix()


def model_slug(model: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", model.strip().lower()).strip("-")
    return slug or "model"


def short_hash(value: Any, length: int = 10) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:length]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")


def load_json_text(text: str) -> Any | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def iter_json_objects(text: str) -> list[Any]:
    decoder = json.JSONDecoder()
    values: list[Any] = []
    index = 0
    while index < len(text):
        while index < len(text) and text[index].isspace():
            index += 1
        if index >= len(text):
            break
        try:
            value, end = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            index += 1
            continue
        values.append(value)
        index = end
    return values


def mean_numeric(mapping: dict[str, Any]) -> float | None:
    values = [
        float(value)
        for value in mapping.values()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    if not values:
        return None
    return sum(values) / len(values)
