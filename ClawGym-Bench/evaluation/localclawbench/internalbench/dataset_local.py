from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .common import safe_relpath


REWARD_FILE_PATHS = {"reward/test.py", "test.py", "grader.py", "reward/grader.py"}


@dataclass(frozen=True)
class PayloadRecord:
    line_number: int
    ordinal: int
    raw: dict[str, Any]

    @property
    def prompt(self) -> str:
        return str(self.raw["prompt"])

    @property
    def rules(self) -> list[dict[str, Any]]:
        rules = self.raw.get("rules") or []
        return rules if isinstance(rules, list) else []

    @property
    def input_files(self) -> list[dict[str, Any]]:
        files = self.raw.get("input_files") or []
        return files if isinstance(files, list) else []

    @property
    def target_files(self) -> list[str]:
        paths: list[str] = []
        seen: set[str] = set()
        for rule in self.rules:
            file_path = rule.get("file_path")
            if not file_path:
                continue
            try:
                normalized = safe_relpath(str(file_path))
            except ValueError:
                continue
            if normalized not in seen:
                paths.append(normalized)
                seen.add(normalized)
        return paths

    @property
    def has_rules(self) -> bool:
        return "rules" in self.raw and bool(self.raw.get("rules"))

    @property
    def has_reward_code(self) -> bool:
        return "hook_code" in self.raw and bool(str(self.raw.get("hook_code") or "").strip())


def _validate_record(value: Any, line_number: int, ordinal: int) -> PayloadRecord:
    if not isinstance(value, dict):
        raise ValueError(f"line {line_number}: expected JSON object")
    prompt = value.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"line {line_number}: missing prompt")
    if "input_files" in value and not isinstance(value["input_files"], list):
        raise ValueError(f"line {line_number}: input_files must be a list")
    if "rules" in value and value["rules"] is not None and not isinstance(value["rules"], list):
        raise ValueError(f"line {line_number}: rules must be a list or null")
    return PayloadRecord(line_number=line_number, ordinal=ordinal, raw=value)


def read_payload_jsonl(path: Path) -> list[PayloadRecord]:
    records: list[PayloadRecord] = []
    ordinal = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                continue
            ordinal += 1
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: invalid JSON: {exc}") from exc
            records.append(_validate_record(parsed, line_number, ordinal))
    if not records:
        raise ValueError(f"no records in {path}")
    return records


def select_records(
    records: list[PayloadRecord],
    *,
    start: int | None,
    end: int | None,
    limit: int | None,
    indices: set[int],
) -> list[PayloadRecord]:
    selected: list[PayloadRecord] = []
    for record in records:
        if indices and record.ordinal not in indices:
            continue
        if start is not None and record.ordinal < start:
            continue
        if end is not None and record.ordinal > end:
            continue
        selected.append(record)
        if limit is not None and len(selected) >= limit:
            break
    if not selected:
        raise ValueError("selection matched no records")
    return selected


def parse_indices(raw: str | None) -> set[int]:
    if not raw:
        return set()
    result: set[int] = set()
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        value = int(item)
        if value <= 0:
            raise ValueError("indices are 1-based and must be positive")
        result.add(value)
    return result
