#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_WORKSPACE_ROOT = Path(
    # "/Users/lyang03/Desktop/pinchbench-skill-internal-workspace/bf_52_hybrid-4b-inst"
    "/volume/posttrain/users/lyang/localclawbench-workspace/bf_52_hybrid-4b-inst"
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Scan InternalBench workspace rewards and report attempts where a requested "
            "code/rubric component did not produce a score."
        )
    )
    parser.add_argument(
        "workspace_root",
        nargs="?",
        type=Path,
        default=DEFAULT_WORKSPACE_ROOT,
        help="Root folder that contains payload_*/rollout_*/reward.json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable issue details.",
    )
    return parser


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return value if isinstance(value, dict) else None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _find_reward_files(root: Path) -> list[Path]:
    return sorted(root.glob("payload_*/rollout_*/reward.json"))


def _attempt_folder(reward_path: Path) -> Path:
    return reward_path.parent


def _component_detail(reward: dict[str, Any]) -> str | None:
    for key in ("error", "reason"):
        value = reward.get(key)
        if value:
            return str(value)
    if reward.get("timed_out"):
        return "timed out"
    returncode = reward.get("returncode")
    if returncode not in (None, 0):
        return f"returncode={returncode}"
    stdout = reward.get("stdout")
    stderr = reward.get("stderr")
    if isinstance(stderr, str) and stderr.strip():
        return f"stderr={stderr.strip()[:300]}"
    if isinstance(stdout, str) and stdout.strip():
        return f"stdout={stdout.strip()[:300]}"
    return None


def _metadata(path: Path) -> dict[str, Any]:
    metadata_path = _attempt_folder(path) / "metadata.json"
    metadata = _load_json(metadata_path)
    return metadata if metadata is not None else {}


def _record_label(metadata: dict[str, Any]) -> str:
    record = metadata.get("record") if isinstance(metadata.get("record"), dict) else {}
    ordinal = record.get("ordinal")
    line_number = record.get("line_number")
    if ordinal is None and line_number is None:
        return "record=N/A"
    return f"record={ordinal} line={line_number}"


def _expected_components(reward: dict[str, Any]) -> set[str]:
    requested = reward.get("requested_score_mode")
    expected: set[str] = set()
    if requested in {"code", "hybrid"}:
        expected.add("code")
    if requested in {"rubric", "hybrid"}:
        expected.add("rubric")
    return expected


def scan(root: Path) -> dict[str, Any]:
    reward_files = _find_reward_files(root)
    issues: list[dict[str, Any]] = []
    invalid_reward_files: list[str] = []
    component_counts = Counter()
    mode_counts = Counter()

    for reward_path in reward_files:
        reward = _load_json(reward_path)
        if reward is None:
            invalid_reward_files.append(str(reward_path))
            continue
        metadata = _metadata(reward_path)
        requested_mode = reward.get("requested_score_mode")
        effective_mode = reward.get("effective_score_mode")
        mode_counts[f"requested={requested_mode} effective={effective_mode}"] += 1
        expected = _expected_components(reward)

        code_reward = reward.get("code_reward") if isinstance(reward.get("code_reward"), dict) else {}
        rubric_reward = reward.get("rubric_reward") if isinstance(reward.get("rubric_reward"), dict) else {}
        components = {
            "code": code_reward,
            "rubric": rubric_reward,
        }

        for component, component_reward in components.items():
            if component not in expected:
                continue
            if _is_number(component_reward.get("score")):
                continue
            component_counts[component] += 1
            issue = {
                "component": component,
                "reward_json": str(reward_path),
                "attempt_folder": str(_attempt_folder(reward_path)),
                "workspace": metadata.get("workspace"),
                "record": metadata.get("record"),
                "rollout_index": metadata.get("rollout_index"),
                "requested_mode": requested_mode,
                "effective_mode": effective_mode,
                "available": component_reward.get("available"),
                "method": component_reward.get("method"),
                "score": component_reward.get("score"),
                "detail": _component_detail(component_reward),
            }
            if component == "code":
                issue["hook_code"] = component_reward.get("hook_code")
                issue["reward_file"] = component_reward.get("reward_file") or metadata.get("reward_file")
            else:
                issue["target_files"] = component_reward.get("target_files")
            issues.append(issue)

    return {
        "workspace_root": str(root),
        "reward_files": len(reward_files),
        "valid_reward_files": len(reward_files) - len(invalid_reward_files),
        "invalid_reward_files": invalid_reward_files,
        "issue_count": len(issues),
        "missing_by_component": dict(component_counts),
        "mode_distribution": dict(mode_counts),
        "issues": issues,
    }


def print_report(summary: dict[str, Any]) -> None:
    print(f"Workspace: {summary['workspace_root']}")
    print(
        f"Reward files: {summary['reward_files']} | "
        f"valid: {summary['valid_reward_files']} | issues: {summary['issue_count']}"
    )

    print("Mode distribution:")
    modes = summary.get("mode_distribution") or {}
    if modes:
        for mode, count in sorted(modes.items()):
            print(f"  {mode}: {count}")
    else:
        print("  N/A")

    print("Missing score by component:")
    missing = summary.get("missing_by_component") or {}
    if missing:
        for component, count in sorted(missing.items()):
            print(f"  {component}: {count}")
    else:
        print("  none")

    invalid = summary.get("invalid_reward_files") or []
    if invalid:
        print("\nInvalid reward.json files:")
        for path in invalid:
            print(f"  {path}")

    issues = summary.get("issues") or []
    if issues:
        print("\nIssues:")
        for index, issue in enumerate(issues, 1):
            print(
                f"{index}. [{issue['component']}] "
                f"{_record_label({'record': issue.get('record')})} "
                f"rollout={issue.get('rollout_index')} "
                f"requested={issue.get('requested_mode')} effective={issue.get('effective_mode')}"
            )
            print(f"   reward_json: {issue['reward_json']}")
            if issue.get("workspace"):
                print(f"   workspace:   {issue['workspace']}")
            if issue.get("detail"):
                print(f"   detail:      {issue['detail']}")
            if issue["component"] == "code":
                print(f"   hook_code:   {issue.get('hook_code')}")
                print(f"   reward_file: {issue.get('reward_file')}")
            else:
                targets = issue.get("target_files")
                if isinstance(targets, dict):
                    print(f"   targets:     {', '.join(targets.keys())}")


def main() -> int:
    args = _parser().parse_args()
    root = args.workspace_root.expanduser().resolve()
    if not root.exists():
        raise SystemExit(f"workspace root does not exist: {root}")
    summary = scan(root)
    print_report(summary)
    if args.json:
        print("\nJSON details:")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
