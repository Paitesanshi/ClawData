#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


DEFAULT_WORKSPACE_ROOT = Path(
    # "/volume/posttrain/users/lyang/localclawbench-workspace/bf_52_hybrid-4b-inst"
    # "/volume/posttrain/users/lyang/localclawbench-workspace/bf_52_only-code-4b-inst"
    # "/volume/posttrain/users/lyang/localclawbench-workspace/run_bf_200_hybrid-4b-0418-sft-real"
    # "/volume/posttrain/users/lyang/localclawbench-workspace/run_bf_200_hybrid_real_0_09_06"
    # '/volume/posttrain/users/lyang/localclawbench-workspace/run_bf_200_hybrid-4b-0418-sft-real'
    # "/volume/posttrain/users/lyang/localclawbench-workspace/run_bf_200_hybrid_real_30a3_inst_sft_m25_23k_e3"
    "/volume/posttrain/users/lyang/localclawbench-workspace/0424-qwen30a3-inst-glm10k-minimax15k-reward05-e3-64k-full-s224-final" #  code reward:    0.538271
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize reward.json files under an InternalBench workspace root."
    )
    parser.add_argument(
        "workspace_root",
        nargs="?",
        type=Path,
        default=DEFAULT_WORKSPACE_ROOT,
        help="Root folder that contains payload_*/rollout_*/reward.json.",
    )
    parser.add_argument(
        "--show-tasks",
        action="store_true",
        help="Print one summary row per payload.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit a machine-readable JSON summary after the text summary.",
    )
    return parser


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return value if isinstance(value, dict) else None


def _num(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _fmt(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.6f}"


def _avg(values: list[float | None]) -> float | None:
    nums = [value for value in values if value is not None]
    return mean(nums) if nums else None


def _score_values(reward: dict[str, Any]) -> dict[str, float | None]:
    code_reward = reward.get("code_reward") if isinstance(reward.get("code_reward"), dict) else {}
    rubric_reward = reward.get("rubric_reward") if isinstance(reward.get("rubric_reward"), dict) else {}
    return {
        "overall": _num(reward.get("final_score")),
        "code": _num(code_reward.get("score")),
        "rubric": _num(rubric_reward.get("score")),
    }


def _weights(reward: dict[str, Any]) -> tuple[float | None, float | None]:
    weights = reward.get("score_weights")
    if not isinstance(weights, dict):
        return None, None
    return _num(weights.get("code")), _num(weights.get("rubric"))


def _read_run_config(root: Path) -> dict[str, Any]:
    config_path = root / "run_config.json"
    if not config_path.exists():
        return {}
    return _load_json(config_path) or {}


def _find_reward_files(root: Path) -> list[Path]:
    return sorted(root.glob("payload_*/rollout_*/reward.json"))


def _task_name(path: Path) -> str:
    # .../payload_xxx/rollout_xxx/reward.json
    return path.parent.parent.name


def _rollout_name(path: Path) -> str:
    return path.parent.name


def summarize(root: Path) -> dict[str, Any]:
    reward_files = _find_reward_files(root)
    config = _read_run_config(root)
    attempts: list[dict[str, Any]] = []
    invalid_files: list[str] = []

    for path in reward_files:
        reward = _load_json(path)
        if reward is None:
            invalid_files.append(str(path))
            continue
        scores = _score_values(reward)
        code_weight, rubric_weight = _weights(reward)
        attempts.append(
            {
                "task": _task_name(path),
                "rollout": _rollout_name(path),
                "path": str(path),
                "requested_mode": reward.get("requested_score_mode"),
                "effective_mode": reward.get("effective_score_mode"),
                "code_weight": code_weight,
                "rubric_weight": rubric_weight,
                **scores,
            }
        )

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for attempt in attempts:
        by_task[attempt["task"]].append(attempt)

    task_rows: list[dict[str, Any]] = []
    for task, rows in sorted(by_task.items()):
        task_rows.append(
            {
                "task": task,
                "rollouts": len(rows),
                "overall": _avg([row["overall"] for row in rows]),
                "code": _avg([row["code"] for row in rows]),
                "rubric": _avg([row["rubric"] for row in rows]),
                "effective_modes": dict(Counter(str(row["effective_mode"]) for row in rows)),
            }
        )

    task_mean = {
        "overall": _avg([row["overall"] for row in task_rows]),
        "code": _avg([row["code"] for row in task_rows]),
        "rubric": _avg([row["rubric"] for row in task_rows]),
    }
    attempt_mean = {
        "overall": _avg([row["overall"] for row in attempts]),
        "code": _avg([row["code"] for row in attempts]),
        "rubric": _avg([row["rubric"] for row in attempts]),
    }

    effective_weight_counter = Counter(
        (
            f"code:{row['code_weight'] if row['code_weight'] is not None else 'N/A'} "
            f"rubric:{row['rubric_weight'] if row['rubric_weight'] is not None else 'N/A'}"
        )
        for row in attempts
    )
    mode_counter = Counter(str(row["effective_mode"]) for row in attempts)

    return {
        "workspace_root": str(root),
        "run_config": config,
        "reward_files": len(reward_files),
        "valid_attempts": len(attempts),
        "invalid_reward_files": invalid_files,
        "tasks": len(task_rows),
        "configured_weights": config.get("score_weights") if isinstance(config.get("score_weights"), dict) else None,
        "effective_weight_distribution": dict(effective_weight_counter),
        "effective_mode_distribution": dict(mode_counter),
        "attempt_mean": attempt_mean,
        "task_mean": task_mean,
        "task_rows": task_rows,
        "attempts": attempts,
    }


def print_summary(summary: dict[str, Any], *, show_tasks: bool) -> None:
    print(f"Workspace: {summary['workspace_root']}")
    print(f"Reward files: {summary['reward_files']} | valid attempts: {summary['valid_attempts']} | tasks: {summary['tasks']}")

    configured = summary.get("configured_weights")
    if configured:
        print(
            "Configured weight ratio: "
            f"code={configured.get('code', 'N/A')} rubric={configured.get('rubric', 'N/A')}"
        )
    else:
        print("Configured weight ratio: N/A")

    print("Effective weight ratio distribution:")
    distribution = summary.get("effective_weight_distribution") or {}
    if distribution:
        for ratio, count in sorted(distribution.items()):
            print(f"  {ratio}: {count}")
    else:
        print("  N/A")

    print("Effective mode distribution:")
    modes = summary.get("effective_mode_distribution") or {}
    if modes:
        for mode, count in sorted(modes.items()):
            print(f"  {mode}: {count}")
    else:
        print("  N/A")

    task_mean = summary["task_mean"]
    print("\nAverage by task (each payload has equal weight):")
    print(f"  overall reward: {_fmt(task_mean['overall'])}")
    print(f"  code reward:    {_fmt(task_mean['code'])}")
    print(f"  rubric reward:  {_fmt(task_mean['rubric'])}")

    attempt_mean = summary["attempt_mean"]
    print("\nAverage by attempt (each rollout has equal weight):")
    print(f"  overall reward: {_fmt(attempt_mean['overall'])}")
    print(f"  code reward:    {_fmt(attempt_mean['code'])}")
    print(f"  rubric reward:  {_fmt(attempt_mean['rubric'])}")

    invalid = summary.get("invalid_reward_files") or []
    if invalid:
        print("\nInvalid reward files:")
        for path in invalid:
            print(f"  {path}")

    if show_tasks:
        print("\nPer-task summary:")
        print("task rollouts overall code rubric modes")
        for row in summary["task_rows"]:
            print(
                f"{row['task']} {row['rollouts']} "
                f"{_fmt(row['overall'])} {_fmt(row['code'])} {_fmt(row['rubric'])} "
                f"{row['effective_modes']}"
            )


def main() -> int:
    args = _parser().parse_args()
    root = args.workspace_root.expanduser().resolve()
    if not root.exists():
        raise SystemExit(f"workspace root does not exist: {root}")
    summary = summarize(root)
    print_summary(summary, show_tasks=args.show_tasks)
    if args.json:
        print("\nJSON summary:")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
