#!/usr/bin/env python3
"""Local ClawGym trajectory viewer server."""

from __future__ import annotations

import argparse
import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "clawgym_runs"
HTML_PATH = Path(__file__).with_name("trajectory_viewer.html")


def read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def read_jsonl_line(path: Path, index: int) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        for current, line in enumerate(handle):
            if current == index:
                return json.loads(line)
    raise IndexError(index)


def jsonl_count(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    except OSError:
        return 0


def safe_run_dir(name: str) -> Path:
    if not name or "/" in name or "\\" in name or name in {".", ".."}:
        raise ValueError("invalid run name")
    run_dir = (RUNS_DIR / name).resolve()
    if RUNS_DIR.resolve() not in run_dir.parents and run_dir != RUNS_DIR.resolve():
        raise ValueError("run outside runs directory")
    if not run_dir.is_dir():
        raise FileNotFoundError(name)
    return run_dir


def chatml_path(run_dir: Path) -> Path:
    full = run_dir / "chatml_full.jsonl"
    if full.exists():
        return full
    messages = run_dir / "chatml_messages_only.jsonl"
    if messages.exists():
        return messages
    raise FileNotFoundError("chatml jsonl not found")


def compact_summary(summary: Any) -> dict[str, Any]:
    if not isinstance(summary, dict):
        return {}
    return {
        "created_at": summary.get("created_at"),
        "attempts": summary.get("attempts"),
        "scored_attempts": summary.get("scored_attempts"),
        "mean_score": summary.get("mean_score"),
    }


def run_info(run_dir: Path) -> dict[str, Any]:
    summary = read_json(run_dir / "summary.json")
    try:
        chatml = chatml_path(run_dir)
        records = jsonl_count(chatml)
    except FileNotFoundError:
        chatml = None
        records = 0
    trajectories = list(run_dir.rglob("trajectory.jsonl"))
    stat = run_dir.stat()
    return {
        "name": run_dir.name,
        "path": str(run_dir),
        "mtime": stat.st_mtime,
        "records": records,
        "trajectories": len(trajectories),
        "chatml_file": str(chatml) if chatml else None,
        "summary": compact_summary(summary),
    }


def list_runs() -> list[dict[str, Any]]:
    if not RUNS_DIR.exists():
        return []
    runs = [run_info(path) for path in RUNS_DIR.iterdir() if path.is_dir()]
    runs.sort(key=lambda item: item["mtime"], reverse=True)
    return runs


def load_summary_entries(run_dir: Path) -> list[dict[str, Any]]:
    summary = read_json(run_dir / "summary.json")
    if isinstance(summary, dict) and isinstance(summary.get("entries"), list):
        return [item for item in summary["entries"] if isinstance(item, dict)]
    return []


def source_attempt_dir(metadata: dict[str, Any]) -> Path | None:
    source = metadata.get("source_trajectory")
    if not isinstance(source, str) or not source:
        return None
    path = Path(source).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    try:
        path = path.resolve()
        ROOT.resolve()
    except OSError:
        return None
    if ROOT.resolve() not in path.parents:
        return None
    return path.parent if path.name == "trajectory.jsonl" else path


def record_list(run_dir: Path) -> dict[str, Any]:
    chatml = chatml_path(run_dir)
    entries = load_summary_entries(run_dir)
    records: list[dict[str, Any]] = []
    with chatml.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            item = json.loads(line)
            metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            entry = entries[index] if index < len(entries) else {}
            records.append(
                {
                    "index": index,
                    "ordinal": (entry.get("record") or {}).get("ordinal") if isinstance(entry, dict) else None,
                    "line_number": (entry.get("record") or {}).get("line_number") if isinstance(entry, dict) else None,
                    "score": entry.get("score") if isinstance(entry, dict) else None,
                    "code_score": entry.get("code_score") if isinstance(entry, dict) else None,
                    "rubric_score": entry.get("rubric_score") if isinstance(entry, dict) else None,
                    "messages": len(item.get("messages") or []),
                    "events": len(item.get("openclaw_trajectory") or []),
                    "status": metadata.get("final_status"),
                    "model": f"{metadata.get('provider')}/{metadata.get('model_id')}",
                    "started_at": metadata.get("started_at"),
                    "ended_at": metadata.get("ended_at"),
                    "workspace_dir": metadata.get("workspace_dir"),
                    "source_trajectory": metadata.get("source_trajectory"),
                }
            )
    return {
        "run": run_info(run_dir),
        "summary": read_json(run_dir / "summary.json") or {},
        "records": records,
    }


def full_record(run_dir: Path, index: int) -> dict[str, Any]:
    item = read_jsonl_line(chatml_path(run_dir), index)
    if not isinstance(item, dict):
        raise ValueError("record is not an object")
    metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    attempt = source_attempt_dir(metadata)
    reward = read_json(attempt / "reward.json") if attempt else None
    response = read_json(attempt / "response.json") if attempt else None
    return {
        "record": item,
        "reward": reward,
        "response": response,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[viewer] {self.address_string()} {fmt % args}", flush=True)

    def send_bytes(self, data: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status.value)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(data)))
        self.send_header("cache-control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, value: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_bytes(json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json", status)

    def send_error_json(self, status: HTTPStatus, message: str) -> None:
        self.send_json({"error": message}, status)

    def do_HEAD(self) -> None:
        if urlparse(self.path).path in {"/", "/index.html"}:
            size = HTML_PATH.stat().st_size
            self.send_response(HTTPStatus.OK.value)
            self.send_header("content-type", "text/html; charset=utf-8")
            self.send_header("content-length", str(size))
            self.send_header("cache-control", "no-store")
            self.end_headers()
            return
        self.send_response(HTTPStatus.NOT_FOUND.value)
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path in {"/", "/index.html"}:
                self.send_bytes(HTML_PATH.read_bytes(), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/runs":
                self.send_json({"runs": list_runs()})
                return
            if parsed.path == "/api/records":
                run_dir = safe_run_dir((query.get("run") or [""])[0])
                self.send_json(record_list(run_dir))
                return
            if parsed.path == "/api/record":
                run_dir = safe_run_dir((query.get("run") or [""])[0])
                index = int((query.get("index") or ["0"])[0])
                self.send_json(full_record(run_dir, index))
                return
            if parsed.path.startswith("/static/"):
                target = Path(__file__).with_name(parsed.path.rsplit("/", 1)[-1])
                if not target.is_file():
                    self.send_error_json(HTTPStatus.NOT_FOUND, "file not found")
                    return
                content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                self.send_bytes(target.read_bytes(), content_type)
                return
            self.send_error_json(HTTPStatus.NOT_FOUND, "not found")
        except FileNotFoundError as exc:
            self.send_error_json(HTTPStatus.NOT_FOUND, str(exc))
        except (ValueError, IndexError) as exc:
            self.send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self.send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"ClawGym trajectory viewer: http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
