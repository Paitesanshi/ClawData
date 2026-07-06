from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .common import model_slug


def _openclaw_binary() -> str:
    return os.environ.get("OPENCLAW_PATH", "openclaw")


def _openclaw_state_home() -> Path:
    raw_home = os.environ.get("OPENCLAW_HOME")
    if raw_home:
        return Path(raw_home).expanduser()
    return Path.home()


def _agents_root() -> Path:
    return _openclaw_state_home() / ".openclaw" / "agents"


def _agent_store_dir(agent_id: str) -> Path:
    root = _agents_root()
    normalized = agent_id.replace(":", "-").lower()
    exact = root / agent_id
    if exact.exists():
        return exact
    return root / normalized


def _agent_store_candidates(agent_id: str) -> list[Path]:
    root = _agents_root()
    normalized = agent_id.replace(":", "-").lower()
    candidates = [root / agent_id, root / normalized]
    result: list[Path] = []
    for path in candidates:
        if path not in result:
            result.append(path)
    return result


def _agent_workspace(agent_id: str) -> Path | None:
    completed = subprocess.run(
        [_openclaw_binary(), "agents", "list"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"openclaw agents list failed: {completed.stderr[:1000]}")
    normalized = agent_id.replace(":", "-").lower()
    found = False
    for line in completed.stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            name = stripped[2:].split()[0] if stripped[2:].strip() else ""
            if found:
                break
            found = name.lower() in {agent_id.lower(), normalized}
            continue
        if found and "Workspace:" in line:
            raw_workspace = line.split("Workspace:", 1)[1].strip()
            if raw_workspace.startswith("~/"):
                raw_workspace = str(Path.home() / raw_workspace[2:])
            return Path(raw_workspace)
    return None


def _delete_agent(agent_id: str) -> None:
    normalized = agent_id.replace(":", "-").lower()
    for name in {agent_id, normalized}:
        subprocess.run(
            [_openclaw_binary(), "agents", "delete", name, "--force"],
            capture_output=True,
            text=True,
            check=False,
        )


def _purge_agent_store(agent_id: str) -> None:
    for store_dir in _agent_store_candidates(agent_id):
        if not store_dir.exists():
            continue
        try:
            shutil.rmtree(store_dir)
        except OSError:
            pass


def recreate_agent(agent_id: str, model: str, workspace: Path) -> None:
    workspace.mkdir(parents=True, exist_ok=True)
    _delete_agent(agent_id)
    _purge_agent_store(agent_id)
    completed = subprocess.run(
        [
            _openclaw_binary(),
            "agents",
            "add",
            agent_id,
            "--model",
            model,
            "--workspace",
            str(workspace),
            "--non-interactive",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"openclaw agents add failed: {completed.stderr[:1000]}")
    current_workspace = _agent_workspace(agent_id)
    if current_workspace is None:
        raise RuntimeError(f"openclaw agent was added but could not be verified in agents list: {agent_id}")
    if current_workspace.resolve() != workspace.resolve():
        raise RuntimeError(
            f"openclaw agent workspace mismatch: expected {workspace}, got {current_workspace}"
        )


def _latest_session_file(agent_id: str, started_at: float) -> Path | None:
    sessions = _agent_store_dir(agent_id) / "sessions"
    if not sessions.exists():
        return None
    deadline = time.time() + 15
    while time.time() < deadline:
        trajectory_files = list(sessions.rglob("*.trajectory.jsonl"))
        files = trajectory_files or list(sessions.rglob("*.jsonl")) + list(sessions.rglob("*.ndjson"))
        files = [path for path in files if path.stat().st_mtime >= started_at - 2]
        if files:
            return max(files, key=lambda path: path.stat().st_mtime)
        time.sleep(1)
    return None


def _recent_session_file(agent_id: str, started_at: float) -> Path | None:
    sessions = _agent_store_dir(agent_id) / "sessions"
    if not sessions.exists():
        return None
    trajectory_files = list(sessions.rglob("*.trajectory.jsonl"))
    files = trajectory_files or list(sessions.rglob("*.jsonl")) + list(sessions.rglob("*.ndjson"))
    files = [path for path in files if path.stat().st_mtime >= started_at - 2]
    if not files:
        return None
    return max(files, key=lambda path: path.stat().st_mtime)


def _colors_enabled() -> bool:
    return sys.stderr.isatty() and not os.environ.get("NO_COLOR")


def _paint(text: str, color: str) -> str:
    if not _colors_enabled():
        return text
    palette = {
        "gray": "90",
        "red": "31",
        "green": "32",
        "yellow": "33",
        "blue": "34",
        "magenta": "35",
        "cyan": "36",
        "bold": "1",
    }
    return f"\033[{palette[color]}m{text}\033[0m"


def _emit(tag: str, message: str, color: str = "gray") -> None:
    if not message:
        return
    for line in str(message).splitlines() or [""]:
        print(f"{_paint(tag, color)} {line}", file=sys.stderr, flush=True)


def _stream_pipe(pipe: Any, name: str, output_queue: "queue.Queue[tuple[str, str]]") -> None:
    try:
        for line in iter(pipe.readline, ""):
            if not line:
                break
            output_queue.put((name, line.rstrip("\n")))
    finally:
        try:
            pipe.close()
        except Exception:
            pass


def _content_text(content: Any, limit: int = 800) -> str:
    if isinstance(content, str):
        return content[:limit]
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    chunks.append(str(item.get("text", "")))
                elif item.get("type") == "toolCall":
                    name = item.get("name", "tool")
                    args = item.get("arguments", {})
                    chunks.append(f"{name}({json.dumps(args, ensure_ascii=False)[:300]})")
            else:
                chunks.append(str(item))
        return "\n".join(chunk for chunk in chunks if chunk)[:limit]
    return str(content)[:limit]


def _format_transcript_event(event: dict[str, Any]) -> tuple[str, str, str] | None:
    if event.get("type") != "message":
        return None
    msg = event.get("message", {})
    if not isinstance(msg, dict):
        return None
    role = msg.get("role")
    content = msg.get("content", [])
    if role == "assistant":
        tool_lines: list[str] = []
        text_lines: list[str] = []
        if isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "toolCall":
                    args = item.get("arguments", {})
                    tool_lines.append(
                        f"{item.get('name', 'tool')}({json.dumps(args, ensure_ascii=False)[:300]})"
                    )
                elif item.get("type") == "text":
                    text = str(item.get("text", "")).strip()
                    if text:
                        text_lines.append(text[:1000])
        text = "\n".join(text_lines or tool_lines).strip()
        if not text:
            return None
        return ("[assistant]", text, "green" if text_lines else "yellow")
    if role == "toolResult":
        text = _content_text(content, limit=600).strip()
        return ("[tool-result]", text, "blue") if text else None
    if role == "user":
        text = _content_text(content, limit=400).strip()
        return ("[user]", text, "magenta") if text else None
    return None


def _stream_new_transcript_lines(
    transcript_path: Path,
    state: dict[str, int],
) -> None:
    pos = state.get(str(transcript_path), 0)
    try:
        with transcript_path.open("r", encoding="utf-8") as handle:
            handle.seek(pos)
            lines = handle.readlines()
            state[str(transcript_path)] = handle.tell()
    except OSError:
        return
    for line in lines:
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        formatted = _format_transcript_event(event)
        if formatted is None:
            continue
        tag, text, color = formatted
        _emit(tag, text, color)


def _run_openclaw_streaming(
    *,
    command: list[str],
    cwd: Path,
    timeout_sec: int,
    agent_id: str,
    started_at: float,
) -> dict[str, Any]:
    output_queue: "queue.Queue[tuple[str, str]]" = queue.Queue()
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    threads = [
        threading.Thread(target=_stream_pipe, args=(process.stdout, "stdout", output_queue), daemon=True),
        threading.Thread(target=_stream_pipe, args=(process.stderr, "stderr", output_queue), daemon=True),
    ]
    for thread in threads:
        thread.start()

    timed_out = False
    transcript_state: dict[str, int] = {}
    last_heartbeat = time.time()
    while True:
        while True:
            try:
                stream_name, line = output_queue.get_nowait()
            except queue.Empty:
                break
            if stream_name == "stdout":
                stdout_chunks.append(line + "\n")
                _emit("[openclaw]", line, "cyan")
            else:
                stderr_chunks.append(line + "\n")
                _emit("[stderr]", line, "red")

        transcript_path = _recent_session_file(agent_id, started_at)
        if transcript_path is not None:
            _stream_new_transcript_lines(transcript_path, transcript_state)

        returncode = process.poll()
        if returncode is not None:
            break

        elapsed = time.time() - started_at
        if elapsed > timeout_sec:
            timed_out = True
            _emit("[timeout]", f"rollout exceeded {timeout_sec}s; terminating OpenClaw", "red")
            process.kill()
            returncode = process.wait()
            break

        if time.time() - last_heartbeat >= 15:
            _emit("[progress]", f"rollout still running ({elapsed:.0f}s elapsed)", "gray")
            last_heartbeat = time.time()
        time.sleep(0.25)

    for thread in threads:
        thread.join(timeout=2)
    while True:
        try:
            stream_name, line = output_queue.get_nowait()
        except queue.Empty:
            break
        if stream_name == "stdout":
            stdout_chunks.append(line + "\n")
            _emit("[openclaw]", line, "cyan")
        else:
            stderr_chunks.append(line + "\n")
            _emit("[stderr]", line, "red")
    transcript_path = _recent_session_file(agent_id, started_at)
    if transcript_path is not None:
        _stream_new_transcript_lines(transcript_path, transcript_state)

    return {
        "returncode": returncode,
        "stdout": "".join(stdout_chunks),
        "stderr": "".join(stderr_chunks),
        "timed_out": timed_out,
    }


def run_agent_once(
    *,
    model: str,
    agent_prefix: str,
    workspace: Path,
    prompt: str,
    timeout_sec: int,
    stream_log: bool = True,
) -> dict[str, Any]:
    workspace_tag = hashlib.sha1(str(workspace.resolve()).encode("utf-8")).hexdigest()[:8]
    agent_id = f"{agent_prefix}-{model_slug(model)}-{workspace_tag}"
    recreate_agent(agent_id, model, workspace)
    started_at = time.time()
    session_id = f"internal-{int(started_at * 1000)}"
    command = [
        _openclaw_binary(),
        "agent",
        "--local",
        "--agent",
        agent_id,
        "--session-id",
        session_id,
        "--timeout",
        str(timeout_sec),
        "--message",
        prompt,
    ]
    _emit("[rollout]", f"agent={agent_id} workspace={workspace}", "bold")
    if stream_log:
        completed = _run_openclaw_streaming(
            command=command,
            cwd=workspace,
            timeout_sec=timeout_sec,
            agent_id=agent_id,
            started_at=started_at,
        )
    else:
        try:
            result = subprocess.run(
                command,
                cwd=str(workspace),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            completed = {
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "timed_out": False,
            }
        except subprocess.TimeoutExpired as exc:
            completed = {
                "returncode": None,
                "stdout": exc.stdout if isinstance(exc.stdout, str) else "",
                "stderr": exc.stderr if isinstance(exc.stderr, str) else "",
                "timed_out": True,
            }

    transcript = _latest_session_file(agent_id, started_at)
    timed_out = bool(completed["timed_out"])
    return {
        "agent_id": agent_id,
        "session_id": session_id,
        "agent_state_policy": "agent deleted and local agent store purged before rollout",
        "status": "timeout" if timed_out else ("ok" if completed["returncode"] in (0, -1) else "error"),
        "returncode": completed["returncode"],
        "stdout": completed["stdout"],
        "stderr": completed["stderr"],
        "timed_out": timed_out,
        "trajectory_path": str(transcript) if transcript else None,
    }


def copy_trajectory(run_result: dict[str, Any], destination: Path) -> None:
    source = run_result.get("trajectory_path")
    if not isinstance(source, str) or not source:
        destination.write_text("", encoding="utf-8")
        return
    source_path = Path(source)
    if source_path.exists():
        shutil.copy2(source_path, destination)
    else:
        destination.write_text("", encoding="utf-8")
