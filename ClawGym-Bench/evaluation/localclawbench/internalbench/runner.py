from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .common import append_jsonl, now_utc, short_hash, write_json
from .dataset import PayloadRecord
from .judge import build_rubric_prompt, call_openai_compatible_judge
from .openclaw_local import copy_trajectory, run_agent_once
from .reward import run_reward_script
from .workspace import read_target_files, reset_dir, snapshot_files, stage_payload_files, stage_reward_file


@dataclass(frozen=True)
class JudgeConfig:
    base_url: str
    api_key: str
    model: str
    timeout_sec: int


def _colors_enabled() -> bool:
    return sys.stderr.isatty() and not os.environ.get("NO_COLOR")


def _paint(text: str, color: str) -> str:
    if not _colors_enabled():
        return text
    palette = {
        "red": "31",
        "green": "32",
        "yellow": "33",
        "blue": "34",
        "magenta": "35",
        "cyan": "36",
        "gray": "90",
        "bold": "1",
        "white_bold": "1;37",
    }
    return f"\033[{palette[color]}m{text}\033[0m"


def _log_line(tag: str, message: str, color: str = "gray") -> None:
    for line in str(message).splitlines() or [""]:
        print(f"{_paint(tag, color)} {line}", file=sys.stderr, flush=True)


def _fmt_score(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.4f}"
    return "N/A"


def _print_attempt_banner(record: PayloadRecord, rollout_index: int, folder: Path) -> None:
    width = 100
    title = (
        f" Payload {record.ordinal} | Line {record.line_number} | "
        f"Rollout {rollout_index} | {payload_hash(record)} "
    )
    left = max(0, (width - len(title)) // 2)
    right = max(0, width - len(title) - left)
    print("", file=sys.stderr, flush=True)
    print(_paint("=" * width, "cyan"), file=sys.stderr, flush=True)
    print(_paint("=" * left + title + "=" * right, "white_bold"), file=sys.stderr, flush=True)
    print(_paint("=" * width, "cyan"), file=sys.stderr, flush=True)
    prompt_preview = " ".join(record.prompt.split())[:260]
    _log_line("[task]", prompt_preview + ("..." if len(prompt_preview) >= 260 else ""), "magenta")
    _log_line("[workspace]", str(folder / "workspace"), "blue")
    _log_line(
        "[reward-keys]",
        f"hook_code={record.has_reward_code} rules={record.has_rules} targets={record.target_files}",
        "yellow",
    )


def _iter_score_items(scores: Any) -> list[tuple[str, Any]]:
    if not isinstance(scores, dict):
        return []
    result: list[tuple[str, Any]] = []
    for key, value in scores.items():
        if isinstance(value, dict) and "score" in value:
            result.append((str(key), value.get("score")))
        else:
            result.append((str(key), value))
    return result


def _reward_warnings_from_score(score: dict[str, Any]) -> list[dict[str, Any]]:
    warnings = score.get("reward_warnings")
    if isinstance(warnings, list):
        return [item for item in warnings if isinstance(item, dict)]
    return []


def _print_reward_summary(score: dict[str, Any]) -> None:
    width = 100
    print(_paint("-" * width, "yellow"), file=sys.stderr, flush=True)
    _log_line("[reward]", "Reward Summary", "white_bold")
    _log_line(
        "[mode]",
        f"requested={score.get('requested_score_mode')} effective={score.get('effective_score_mode')}",
        "cyan",
    )
    weights = score.get("score_weights") if isinstance(score.get("score_weights"), dict) else {}
    code_reward = score.get("code_reward") if isinstance(score.get("code_reward"), dict) else {}
    rubric_reward = score.get("rubric_reward") if isinstance(score.get("rubric_reward"), dict) else {}
    _log_line(
        "[weights]",
        f"code={weights.get('code', 0)} rubric={weights.get('rubric', 0)}",
        "cyan",
    )
    _log_line(
        "[overall score]",
        (
            f"code-score={_fmt_score(code_reward.get('score'))} "
            f"rubrics-score={_fmt_score(rubric_reward.get('score'))} "
            f"ratio=code:{weights.get('code', 0)} rubrics:{weights.get('rubric', 0)} "
            f"total={_fmt_score(score.get('final_score'))}"
        ),
        "green" if isinstance(score.get("final_score"), (int, float)) else "yellow",
    )
    for warning in _reward_warnings_from_score(score):
        component = warning.get("component", "reward")
        message = warning.get("message", "reward component did not produce a score")
        detail = warning.get("detail")
        _log_line("[reward-warning]", f"{component}: {message}", "red")
        if detail:
            _log_line("[reward-warning]", f"detail={detail}", "red")

    _log_line(
        "[code]",
        f"score={_fmt_score(code_reward.get('score'))} available={code_reward.get('available')} method={code_reward.get('method')}",
        "green" if isinstance(code_reward.get("score"), (int, float)) else "gray",
    )
    if code_reward.get("reason"):
        _log_line("[code]", f"reason={code_reward.get('reason')}", "gray")
    if code_reward.get("error"):
        _log_line("[code-error]", code_reward.get("error"), "red")
    for key, value in _iter_score_items(code_reward.get("metrics")):
        _log_line("[code-metric]", f"{key}: {_fmt_score(value)}", "green")

    _log_line(
        "[rubric]",
        f"score={_fmt_score(rubric_reward.get('score'))} available={rubric_reward.get('available')}",
        "magenta" if isinstance(rubric_reward.get("score"), (int, float)) else "gray",
    )
    if rubric_reward.get("reason"):
        _log_line("[rubric]", f"reason={rubric_reward.get('reason')}", "gray")
    if rubric_reward.get("error"):
        _log_line("[rubric-error]", rubric_reward.get("error"), "red")
    parsed = rubric_reward.get("parsed") if isinstance(rubric_reward.get("parsed"), dict) else {}
    for key, value in _iter_score_items(parsed.get("scores")):
        _log_line("[rubric-score]", f"{key}: {_fmt_score(value)}", "magenta")
    if parsed.get("notes"):
        _log_line("[rubric-notes]", str(parsed.get("notes"))[:1200], "yellow")
    target_files = rubric_reward.get("target_files")
    if isinstance(target_files, dict):
        excluded_targets = [
            path
            for path, info in target_files.items()
            if isinstance(info, dict) and info.get("excluded")
        ]
        if excluded_targets:
            _log_line(
                "[rubric-warning]",
                (
                    f"{len(excluded_targets)} rubric target file(s) were unchanged preloaded input files. "
                    "This usually means the rule is checking a source/material file instead of an agent output."
                ),
                "red",
            )
            for path in excluded_targets:
                _log_line("[rubric-warning]", f"invalid target candidate: {path}", "red")
        for path, info in target_files.items():
            if not isinstance(info, dict):
                continue
            if info.get("excluded"):
                status = f"{path}: excluded ({info.get('reason')})"
            elif info.get("exists"):
                status = f"{path}: included chars={len(str(info.get('content') or ''))}"
            else:
                status = f"{path}: missing"
            _log_line("[rubric-file]", status, "blue")
    print(_paint("-" * width, "yellow"), file=sys.stderr, flush=True)


def format_compact_reward_line(score: dict[str, Any]) -> str:
    weights = score.get("score_weights") if isinstance(score.get("score_weights"), dict) else {}
    code_reward = score.get("code_reward") if isinstance(score.get("code_reward"), dict) else {}
    rubric_reward = score.get("rubric_reward") if isinstance(score.get("rubric_reward"), dict) else {}
    warning_text = ""
    warnings = _reward_warnings_from_score(score)
    if warnings:
        warning_text = " warnings=" + ";".join(
            f"{item.get('component', 'reward')}:{item.get('message', 'no score')}"
            for item in warnings
        )
    return (
        f"mode={score.get('effective_score_mode') or score.get('requested_score_mode')} "
        f"code={_fmt_score(code_reward.get('score'))} "
        f"rubric={_fmt_score(rubric_reward.get('score'))} "
        f"ratio=code:{weights.get('code', 0)} rubric:{weights.get('rubric', 0)} "
        f"overall={_fmt_score(score.get('final_score'))}"
        f"{warning_text}"
    )


def combine_scores(
    code_score: float | None,
    rubric_score: float | None,
    mode: str,
    *,
    code_weight: float = 0.5,
    rubric_weight: float = 0.5,
) -> float | None:
    if mode == "code":
        return code_score
    if mode == "rubric":
        return rubric_score
    weighted_values: list[tuple[float, float]] = []
    if isinstance(code_score, (int, float)):
        weighted_values.append((float(code_score), code_weight))
    if isinstance(rubric_score, (int, float)):
        weighted_values.append((float(rubric_score), rubric_weight))
    total_weight = sum(weight for _, weight in weighted_values)
    if not weighted_values or total_weight <= 0:
        return None
    return sum(value * weight for value, weight in weighted_values) / total_weight


def _effective_score_mode(
    requested_mode: str,
    code_score: Any,
    rubric_score: Any,
) -> str | None:
    code_available = isinstance(code_score, (int, float))
    rubric_available = isinstance(rubric_score, (int, float))
    if requested_mode == "code":
        return "code" if code_available else None
    if requested_mode == "rubric":
        return "rubric" if rubric_available else None
    if code_available and rubric_available:
        return "hybrid"
    if code_available:
        return "code"
    if rubric_available:
        return "rubric"
    return None


def _normalize_pair(code_weight: float, rubric_weight: float) -> dict[str, float]:
    code = max(float(code_weight), 0.0)
    rubric = max(float(rubric_weight), 0.0)
    total = code + rubric
    if total <= 0:
        return {"code": 0.0, "rubric": 0.0}
    return {"code": code / total, "rubric": rubric / total}


def _task_score_weights(
    record: PayloadRecord,
    score_mode: str,
    *,
    code_weight: float,
    rubric_weight: float,
) -> dict[str, float]:
    code_requested = score_mode in {"code", "hybrid"} and record.has_reward_code
    rubric_requested = score_mode in {"rubric", "hybrid"} and record.has_rules
    if code_requested and rubric_requested:
        return _normalize_pair(code_weight, rubric_weight)
    if code_requested:
        return {"code": 1.0, "rubric": 0.0}
    if rubric_requested:
        return {"code": 0.0, "rubric": 1.0}
    return {"code": 0.0, "rubric": 0.0}


def _effective_scored_weights(
    task_weights: dict[str, float],
    code_score: Any,
    rubric_score: Any,
) -> dict[str, float]:
    code_weight = task_weights.get("code", 0.0) if isinstance(code_score, (int, float)) else 0.0
    rubric_weight = task_weights.get("rubric", 0.0) if isinstance(rubric_score, (int, float)) else 0.0
    return _normalize_pair(code_weight, rubric_weight)


def _reward_failure_detail(reward: dict[str, Any]) -> str | None:
    for key in ("error", "reason"):
        value = reward.get(key)
        if value:
            return str(value)
    if reward.get("timed_out"):
        return "reward timed out"
    if reward.get("returncode") not in (None, 0):
        return f"returncode={reward.get('returncode')}"
    return None


def _collect_reward_warnings(
    *,
    score_mode: str,
    record: PayloadRecord,
    code_reward: dict[str, Any],
    rubric_reward: dict[str, Any],
    judge: JudgeConfig | None,
    reward_file: str | None,
) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []
    if (
        score_mode in {"code", "hybrid"}
        and record.has_reward_code
        and not isinstance(code_reward.get("score"), (int, float))
    ):
        detail = _reward_failure_detail(code_reward)
        if reward_file is None:
            detail = (
                f"{detail}; no recognized reward file was staged after rollout"
                if detail
                else "no recognized reward file was staged after rollout"
            )
        warnings.append(
            {
                "component": "code",
                "type": "requested_code_reward_missing_score",
                "message": "code reward was requested by hook_code but did not produce a numeric score",
                "detail": detail,
                "hook_code": record.raw.get("hook_code"),
                "reward_file": reward_file,
            }
        )
    if (
        score_mode in {"rubric", "hybrid"}
        and record.has_rules
        and not isinstance(rubric_reward.get("score"), (int, float))
    ):
        detail = _reward_failure_detail(rubric_reward)
        if judge is None:
            detail = detail or "judge is not configured"
        warnings.append(
            {
                "component": "rubric",
                "type": "requested_rubric_reward_missing_score",
                "message": "rubric reward was requested by rules but did not produce a numeric score",
                "detail": detail,
                "judge_model": judge.model if judge else None,
                "judge_base_url": judge.base_url if judge else None,
            }
        )
    return warnings


def payload_hash(record: PayloadRecord) -> str:
    return short_hash(record.raw, 10)


def _reward_expectations(record: PayloadRecord, score_mode: str) -> dict[str, Any]:
    return {
        "task_has_code": record.has_reward_code,
        "task_has_rubric": record.has_rules,
        "requested_code": score_mode in {"code", "hybrid"} and record.has_reward_code,
        "requested_rubric": score_mode in {"rubric", "hybrid"} and record.has_rules,
    }


def payload_folder(output_folder: Path, record: PayloadRecord) -> Path:
    return output_folder / f"payload_{record.ordinal:06d}_{payload_hash(record)}"


def create_attempt_folder(output_folder: Path, record: PayloadRecord, rollout_index: int) -> Path:
    base = payload_folder(output_folder, record)
    base.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    attempt_hash = short_hash(
        {
            "payload": record.raw,
            "rollout_index": rollout_index,
            "created_at": timestamp,
        },
        8,
    )
    folder = base / f"rollout_{rollout_index:02d}_{attempt_hash}"
    suffix = 1
    while folder.exists():
        suffix += 1
        folder = base / f"rollout_{rollout_index:02d}_{attempt_hash}_{suffix}"
    folder.mkdir(parents=True)
    return folder


def score_with_optional_judge(
    *,
    record: PayloadRecord,
    workspace: Path,
    code_reward: dict[str, Any],
    judge: JudgeConfig | None,
    score_mode: str,
    max_chars_per_file: int,
    initial_snapshot: dict[str, Any],
    code_weight: float,
    rubric_weight: float,
) -> dict[str, Any]:
    rubric_reward: dict[str, Any] = {
        "available": False,
        "score": None,
        "reason": "not requested",
        "rules": record.rules,
    }
    judge_io: dict[str, Any] = {
        "available": False,
        "reason": "not requested",
        "rules": record.rules,
    }
    if score_mode in {"rubric", "hybrid"} and not record.has_rules:
        rubric_reward["reason"] = "record has no rules"
        judge_io["reason"] = "record has no rules"
    elif score_mode in {"rubric", "hybrid"} and judge is None:
        rubric_reward["reason"] = "judge not configured"
        judge_io["reason"] = "judge not configured"
    elif judge and score_mode in {"rubric", "hybrid"}:
        target_files = read_target_files(
            workspace,
            record.target_files,
            max_chars_per_file,
            initial_snapshot=initial_snapshot,
            exclude_unchanged_initial=True,
        )
        prompt = build_rubric_prompt(record, target_files)
        rubric_reward = call_openai_compatible_judge(
            base_url=judge.base_url,
            api_key=judge.api_key,
            model=judge.model,
            prompt=prompt,
            timeout_sec=judge.timeout_sec,
            rules=record.rules,
        )
        judge_io = rubric_reward.pop("judge_io", None) or {}
        if isinstance(judge_io, dict):
            judge_io["available"] = True
            judge_io["rules"] = record.rules
            judge_io["target_files"] = target_files
        else:
            judge_io = {"available": True, "rules": record.rules, "target_files": target_files}
        rubric_reward["rules"] = record.rules
        rubric_reward["target_files"] = target_files
        excluded_targets = [
            path
            for path, info in target_files.items()
            if isinstance(info, dict) and info.get("excluded")
        ]
        rubric_reward["excluded_preloaded_targets"] = excluded_targets
        rubric_reward["target_file_warnings"] = [
            {
                "type": "unchanged_preloaded_input_target",
                "file_path": path,
                "message": (
                    "Rubric target file was present before rollout and was not modified; "
                    "the rule may be checking source/material input instead of agent output."
                ),
            }
            for path in excluded_targets
        ]
    effective_mode = _effective_score_mode(
        score_mode,
        code_reward.get("score"),
        rubric_reward.get("score"),
    )
    task_weights = _task_score_weights(
        record,
        score_mode,
        code_weight=code_weight,
        rubric_weight=rubric_weight,
    )
    effective_scored_weights = _effective_scored_weights(
        task_weights,
        code_reward.get("score"),
        rubric_reward.get("score"),
    )
    final_score = combine_scores(
        code_reward.get("score"),
        rubric_reward.get("score"),
        effective_mode or score_mode,
        code_weight=task_weights["code"],
        rubric_weight=task_weights["rubric"],
    )
    return {
        "requested_score_mode": score_mode,
        "effective_score_mode": effective_mode,
        "raw_requested_score_weights": {
            "code": code_weight,
            "rubric": rubric_weight,
        },
        "requested_score_weights": {
            "code": task_weights["code"],
            "rubric": task_weights["rubric"],
        },
        "score_weights": task_weights,
        "effective_scored_weights": effective_scored_weights,
        "missing_component_policy": "auto/hybrid use all available scored components; if one side is absent, the other side is used alone",
        "final_score": final_score,
        "code_reward": code_reward,
        "rubric_reward": rubric_reward,
        "judge_io": judge_io,
    }


def run_local_attempt(
    *,
    record: PayloadRecord,
    rollout_index: int,
    output_folder: Path,
    model: str,
    agent_prefix: str,
    timeout_sec: int,
    reward_timeout_sec: int,
    judge: JudgeConfig | None,
    score_mode: str,
    max_chars_per_file: int,
    code_weight: float,
    rubric_weight: float,
    stream_log: bool,
    log_style: str = "detailed",
) -> dict[str, Any]:
    folder = create_attempt_folder(output_folder, record, rollout_index)
    if log_style == "detailed":
        _print_attempt_banner(record, rollout_index, folder)
    workspace = folder / "workspace"
    reset_dir(workspace)
    staged_files = stage_payload_files(record, workspace, include_reward=False)
    initial_snapshot = snapshot_files(workspace, staged_files)

    started_at = now_utc()
    t0 = time.time()
    rollout = run_agent_once(
        model=model,
        agent_prefix=agent_prefix,
        workspace=workspace,
        prompt=record.prompt,
        timeout_sec=timeout_sec,
        stream_log=stream_log,
    )
    duration = time.time() - t0
    trajectory_path = folder / "trajectory.jsonl"
    copy_trajectory(rollout, trajectory_path)

    reward_file = None
    if score_mode in {"code", "hybrid"} and record.has_reward_code:
        reward_file = stage_reward_file(record, workspace)
        code_reward = run_reward_script(
            workspace,
            reward_timeout_sec,
        )
        code_reward["hook_code"] = record.raw.get("hook_code")
        code_reward["reward_file"] = reward_file
    else:
        code_reward = {
            "available": False,
            "method": None,
            "score": None,
            "metrics": None,
            "reason": "not requested" if score_mode == "rubric" else "record has no hook_code",
        }
    score = score_with_optional_judge(
        record=record,
        workspace=workspace,
        code_reward=code_reward,
        judge=judge,
        score_mode=score_mode,
        max_chars_per_file=max_chars_per_file,
        initial_snapshot=initial_snapshot,
        code_weight=code_weight,
        rubric_weight=rubric_weight,
    )
    score["reward_warnings"] = _collect_reward_warnings(
        score_mode=score_mode,
        record=record,
        code_reward=code_reward,
        rubric_reward=score.get("rubric_reward") if isinstance(score.get("rubric_reward"), dict) else {},
        judge=judge,
        reward_file=reward_file,
    )
    judge_io = score.pop(
        "judge_io",
        {
            "available": False,
            "reason": "rubric judge did not run",
            "rules": record.rules,
        },
    )
    expectations = _reward_expectations(record, score_mode)
    response = {
        "mode": "local",
        "record": {"ordinal": record.ordinal, "line_number": record.line_number},
        "rollout_index": rollout_index,
        "payload_hash": payload_hash(record),
        "attempt_folder": str(folder),
        "started_at": started_at,
        "finished_at": now_utc(),
        "duration_sec": duration,
        "staged_files": staged_files,
        "workspace_state_policy": "workspace directory reset before staging input files",
        "initial_workspace_snapshot": initial_snapshot,
        "reward_file": reward_file,
        "reward_expectations": expectations,
        "workspace": str(workspace),
        "rollout": rollout,
        "score": score,
    }
    write_json(folder / "metadata.json", response)
    write_json(folder / "response.json", rollout)
    write_json(folder / "reward.json", score)
    write_json(folder / "judge.json", judge_io)
    if log_style == "detailed":
        _print_reward_summary(score)
    return response


def save_run_summary(output_folder: Path, entries: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [
        entry.get("score", {}).get("final_score")
        for entry in entries
        if isinstance(entry.get("score", {}).get("final_score"), (int, float))
    ]
    summary = {
        "created_at": now_utc(),
        "attempts": len(entries),
        "scored_attempts": len(scores),
        "mean_score": (sum(scores) / len(scores)) if scores else None,
        "entries": [
            {
                "record": entry.get("record"),
                "rollout_index": entry.get("rollout_index"),
                "payload_hash": entry.get("payload_hash"),
                "score": entry.get("score", {}).get("final_score"),
                "overall_score": entry.get("score", {}).get("final_score"),
                "code_score": entry.get("score", {}).get("code_reward", {}).get("score"),
                "rubric_score": entry.get("score", {}).get("rubric_reward", {}).get("score"),
                "requested_score_mode": entry.get("score", {}).get("requested_score_mode"),
                "effective_score_mode": entry.get("score", {}).get("effective_score_mode"),
                "raw_requested_score_weights": entry.get("score", {}).get("raw_requested_score_weights"),
                "requested_score_weights": entry.get("score", {}).get("requested_score_weights"),
                "score_weights": entry.get("score", {}).get("score_weights"),
                "effective_scored_weights": entry.get("score", {}).get("effective_scored_weights"),
                "reward_expectations": entry.get("reward_expectations"),
                "task_should_compute_code": (
                    entry.get("reward_expectations", {}).get("requested_code")
                    if isinstance(entry.get("reward_expectations"), dict)
                    else None
                ),
                "task_should_compute_rubric": (
                    entry.get("reward_expectations", {}).get("requested_rubric")
                    if isinstance(entry.get("reward_expectations"), dict)
                    else None
                ),
                "mode": entry.get("mode"),
                "attempt_folder": entry.get("attempt_folder"),
                "workspace": entry.get("workspace"),
            }
            for entry in entries
        ],
    }
    write_json(output_folder / "summary.json", summary)
    return summary


def append_attempt_summary(output_folder: Path, entry: dict[str, Any]) -> None:
    record_info = entry.get("record", {})
    append_jsonl(
        output_folder / "attempts.jsonl",
        {
            "record": record_info,
            "rollout_index": entry.get("rollout_index"),
            "payload_hash": entry.get("payload_hash"),
            "mode": entry.get("mode"),
            "score": entry.get("score", {}).get("final_score"),
            "overall_score": entry.get("score", {}).get("final_score"),
            "code_score": entry.get("score", {}).get("code_reward", {}).get("score"),
            "rubric_score": entry.get("score", {}).get("rubric_reward", {}).get("score"),
            "requested_score_mode": entry.get("score", {}).get("requested_score_mode"),
            "effective_score_mode": entry.get("score", {}).get("effective_score_mode"),
            "raw_requested_score_weights": entry.get("score", {}).get("raw_requested_score_weights"),
            "requested_score_weights": entry.get("score", {}).get("requested_score_weights"),
            "score_weights": entry.get("score", {}).get("score_weights"),
            "effective_scored_weights": entry.get("score", {}).get("effective_scored_weights"),
            "reward_expectations": entry.get("reward_expectations"),
            "duration_sec": entry.get("duration_sec"),
            "attempt_folder": entry.get("attempt_folder"),
            "workspace": entry.get("workspace"),
        },
    )
