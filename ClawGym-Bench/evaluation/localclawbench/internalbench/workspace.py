from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

from .common import safe_relpath
from .dataset import PayloadRecord, REWARD_FILE_PATHS


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _is_reward_file(file_path: str) -> bool:
    return file_path.replace("\\", "/") in REWARD_FILE_PATHS


def _write_file_from_spec(workspace: Path, item: dict[str, Any]) -> str:
    file_path = safe_relpath(str(item.get("file_path") or ""))
    destination = workspace / file_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    content: Any = item.get("content", "")
    if isinstance(content, bytes):
        destination.write_bytes(content)
    else:
        destination.write_text(str(content), encoding="utf-8")
    return file_path


def stage_payload_files(record: PayloadRecord, workspace: Path, *, include_reward: bool = False) -> list[str]:
    workspace.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for item in record.input_files:
        file_path = safe_relpath(str(item.get("file_path") or ""))
        if _is_reward_file(file_path) and not include_reward:
            continue
        written.append(_write_file_from_spec(workspace, item))
    return written


def stage_reward_file(record: PayloadRecord, workspace: Path) -> str | None:
    for item in record.input_files:
        file_path = safe_relpath(str(item.get("file_path") or ""))
        if _is_reward_file(file_path):
            return _write_file_from_spec(workspace, item)
    return None


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_files(workspace: Path, paths: list[str]) -> dict[str, dict[str, Any]]:
    snapshot: dict[str, dict[str, Any]] = {}
    for rel in paths:
        safe_rel = safe_relpath(rel)
        path = workspace / safe_rel
        if not path.is_file():
            continue
        stat_result = path.stat()
        snapshot[safe_rel] = {
            "size": stat_result.st_size,
            "sha256": _hash_file(path),
        }
    return snapshot


def _is_unchanged_initial(path: Path, rel: str, initial_snapshot: dict[str, Any]) -> bool:
    entry = initial_snapshot.get(rel)
    if not isinstance(entry, dict):
        return False
    try:
        stat_result = path.stat()
        return entry.get("size") == stat_result.st_size and entry.get("sha256") == _hash_file(path)
    except OSError:
        return False


def read_target_files(
    workspace: Path,
    paths: list[str],
    max_chars_per_file: int,
    *,
    initial_snapshot: dict[str, Any] | None = None,
    exclude_unchanged_initial: bool = True,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for rel in paths:
        safe_rel = safe_relpath(rel)
        path = workspace / safe_rel
        if not path.exists():
            result[safe_rel] = {"exists": False, "content": ""}
            continue
        if not path.is_file():
            result[safe_rel] = {"exists": False, "content": "", "error": "not a regular file"}
            continue
        if (
            exclude_unchanged_initial
            and initial_snapshot
            and _is_unchanged_initial(path, safe_rel, initial_snapshot)
        ):
            result[safe_rel] = {
                "exists": False,
                "content": "",
                "excluded": True,
                "reason": "unchanged preloaded input file",
            }
            continue
        try:
            result[safe_rel] = {
                "exists": True,
                "content": path.read_text(encoding="utf-8")[:max_chars_per_file],
            }
        except UnicodeDecodeError:
            result[safe_rel] = {"exists": True, "content": "", "error": "not utf-8 text"}
        except OSError as exc:
            result[safe_rel] = {"exists": False, "content": "", "error": str(exc)}
    return result
