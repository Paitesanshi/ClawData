#!/usr/bin/env python3
"""Convert OpenClaw rollout trajectories into ChatML-style JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            value = json.loads(line)
            if isinstance(value, dict):
                events.append(value)
    return events


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def content_to_text_and_calls(content: Any) -> tuple[str, list[dict[str, Any]]]:
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        return as_text(content), []

    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for index, item in enumerate(content):
        if not isinstance(item, dict):
            text_parts.append(as_text(item))
            continue
        item_type = item.get("type")
        if item_type == "text":
            text_parts.append(as_text(item.get("text")))
        elif item_type == "toolCall":
            name = as_text(item.get("name") or "tool")
            arguments = item.get("arguments")
            if isinstance(arguments, str):
                arg_text = arguments
            else:
                arg_text = json.dumps(arguments or {}, ensure_ascii=False, sort_keys=True)
            tool_calls.append(
                {
                    "id": as_text(item.get("id") or f"call_{index}"),
                    "type": "function",
                    "function": {"name": name, "arguments": arg_text},
                }
            )
        else:
            text_parts.append(as_text(item))
    return "\n".join(part for part in text_parts if part), tool_calls


def normalize_snapshot_message(message: dict[str, Any]) -> dict[str, Any] | None:
    raw_role = as_text(message.get("role"))
    role_map = {
        "assistant": "assistant",
        "user": "user",
        "system": "system",
        "tool": "tool",
        "toolResult": "tool",
    }
    role = role_map.get(raw_role)
    if not role:
        return None

    text, tool_calls = content_to_text_and_calls(message.get("content"))
    result: dict[str, Any] = {"role": role, "content": text}
    if tool_calls:
        result["tool_calls"] = tool_calls
    tool_call_id = message.get("tool_call_id") or message.get("toolCallId") or message.get("id")
    if role == "tool" and tool_call_id:
        result["tool_call_id"] = as_text(tool_call_id)
    return result


def messages_from_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    snapshot: list[dict[str, Any]] | None = None
    for event in events:
        data = event.get("data")
        if not isinstance(data, dict):
            continue
        candidate = data.get("messagesSnapshot")
        if isinstance(candidate, list) and candidate:
            snapshot = [item for item in candidate if isinstance(item, dict)]

    if snapshot:
        messages = [
            normalized
            for item in snapshot
            if (normalized := normalize_snapshot_message(item)) is not None
        ]
        if messages:
            return messages

    messages: list[dict[str, Any]] = []
    prompt_submitted = next((event for event in events if event.get("type") == "prompt.submitted"), None)
    if isinstance(prompt_submitted, dict):
        data = prompt_submitted.get("data")
        if isinstance(data, dict):
            system_prompt = data.get("systemPrompt")
            if system_prompt:
                messages.append({"role": "system", "content": as_text(system_prompt)})
            prompt = data.get("prompt")
            if prompt:
                messages.append({"role": "user", "content": as_text(prompt)})

    for event in events:
        if event.get("type") != "model.completed":
            continue
        data = event.get("data")
        if not isinstance(data, dict):
            continue
        assistant_texts = data.get("assistantTexts")
        if isinstance(assistant_texts, list):
            for text in assistant_texts:
                if text:
                    messages.append({"role": "assistant", "content": as_text(text)})
    return messages


def metadata_from_events(events: list[dict[str, Any]], source: Path) -> dict[str, Any]:
    first = events[0] if events else {}
    last = events[-1] if events else {}
    return {
        "source_trajectory": str(source),
        "events_count": len(events),
        "event_types": [event.get("type") for event in events],
        "trace_id": first.get("traceId"),
        "session_id": first.get("sessionId"),
        "session_key": first.get("sessionKey"),
        "run_id": first.get("runId"),
        "workspace_dir": first.get("workspaceDir"),
        "provider": first.get("provider"),
        "model_id": first.get("modelId"),
        "started_at": first.get("ts"),
        "ended_at": last.get("ts"),
        "final_status": (last.get("data") or {}).get("status") if isinstance(last.get("data"), dict) else None,
    }


def convert_one(path: Path, include_events: bool) -> dict[str, Any]:
    events = load_events(path)
    record = {
        "messages": messages_from_events(events),
        "metadata": metadata_from_events(events, path),
    }
    if include_events:
        record["openclaw_trajectory"] = events
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--messages-only-output", type=Path, default=None)
    parser.add_argument("--no-events", action="store_true")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    output = args.output or (run_dir / "chatml_full.jsonl")
    messages_only_output = args.messages_only_output or (run_dir / "chatml_messages_only.jsonl")

    trajectory_paths = sorted(run_dir.rglob("trajectory.jsonl"))
    if not trajectory_paths:
        raise SystemExit(f"no trajectory.jsonl files found under {run_dir}")

    output.parent.mkdir(parents=True, exist_ok=True)
    messages_only_output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as full_handle, messages_only_output.open(
        "w", encoding="utf-8"
    ) as messages_handle:
        for path in trajectory_paths:
            full_record = convert_one(path, include_events=not args.no_events)
            full_handle.write(json.dumps(full_record, ensure_ascii=False) + "\n")
            messages_handle.write(
                json.dumps(
                    {
                        "messages": full_record["messages"],
                        "metadata": full_record["metadata"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            per_attempt = path.with_name("trajectory.chatml.json")
            per_attempt.write_text(json.dumps(full_record, ensure_ascii=False, indent=2), encoding="utf-8")

    print(output)
    print(messages_only_output)


if __name__ == "__main__":
    main()
