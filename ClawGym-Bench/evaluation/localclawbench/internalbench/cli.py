from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .common import DEFAULT_DATASET, write_json
from .dataset import PayloadRecord, parse_indices, read_payload_jsonl, select_records
from .runner import (
    JudgeConfig,
    append_attempt_summary,
    run_local_attempt,
    save_run_summary,
)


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


def _fmt_score(value: object) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):.4f}"
    return "N/A"


def _compact_start_line(
    *,
    attempt_number: int,
    total_attempts: int,
    record: PayloadRecord,
    rollout_index: int,
    total_rollouts: int,
) -> str:
    return " ".join(
        [
            _paint(f"[task {attempt_number}/{total_attempts}]", "white_bold"),
            _paint("RUNNING", "yellow"),
            _paint(f"payload={record.ordinal}", "cyan"),
            _paint(f"line={record.line_number}", "gray"),
            _paint(f"rollout={rollout_index}/{total_rollouts}", "magenta"),
        ]
    )


def _compact_done_line(
    *,
    attempt_number: int,
    total_attempts: int,
    record: PayloadRecord,
    rollout_index: int,
    total_rollouts: int,
    entry: dict,
) -> str:
    score = entry.get("score", {}) if isinstance(entry.get("score"), dict) else {}
    code_reward = score.get("code_reward") if isinstance(score.get("code_reward"), dict) else {}
    rubric_reward = score.get("rubric_reward") if isinstance(score.get("rubric_reward"), dict) else {}
    weights = score.get("score_weights") if isinstance(score.get("score_weights"), dict) else {}
    warnings = score.get("reward_warnings") if isinstance(score.get("reward_warnings"), list) else []
    final_score = score.get("final_score")
    final_color = "green" if isinstance(final_score, (int, float)) and not isinstance(final_score, bool) else "yellow"
    parts = [
        _paint(f"[task {attempt_number}/{total_attempts}]", "white_bold"),
        _paint("DONE", "green"),
        _paint(f"payload={record.ordinal}", "cyan"),
        _paint(f"rollout={rollout_index}/{total_rollouts}", "magenta"),
        _paint(f"mode={score.get('effective_score_mode') or score.get('requested_score_mode')}", "blue"),
        _paint(f"code={_fmt_score(code_reward.get('score'))}", "green"),
        _paint(f"rubric={_fmt_score(rubric_reward.get('score'))}", "magenta"),
        _paint(f"ratio=c:{weights.get('code', 0)} r:{weights.get('rubric', 0)}", "cyan"),
        _paint(f"overall={_fmt_score(final_score)}", final_color),
    ]
    if warnings:
        warning_bits = []
        for item in warnings:
            if isinstance(item, dict):
                warning_bits.append(f"{item.get('component', 'reward')}:{item.get('message', 'no score')}")
        if warning_bits:
            parts.append(_paint("warning=" + ";".join(warning_bits), "red"))
    workspace = entry.get("workspace")
    if workspace:
        parts.append(_paint(f"workspace={workspace}", "gray"))
    return " ".join(parts)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run baifei JSONL OpenClaw evaluations.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--rollouts", type=int, default=1)
    parser.add_argument("--indices", default=None, help="Comma-separated 1-based payload ordinals")
    parser.add_argument("--start", type=int, default=None, help="Inclusive 1-based payload ordinal")
    parser.add_argument("--end", type=int, default=None, help="Inclusive 1-based payload ordinal")
    parser.add_argument("--limit", type=int, default=None)

    parser.add_argument("--model", default="sglang/openclaw-qwen", help="Local mode OpenClaw model")
    parser.add_argument("--agent-prefix", default="internalbench")
    parser.add_argument("--timeout-sec", type=int, default=660)
    parser.add_argument("--reward-timeout-sec", type=int, default=120)
    parser.add_argument("--no-stream-log", action="store_true", help="Disable live rollout logs.")
    parser.add_argument(
        "--log-style",
        choices=["detailed", "compact"],
        default="detailed",
        help="detailed prints rollout streams and detailed reward blocks; compact prints only task progress and one-line rewards.",
    )

    parser.add_argument("--score-mode", choices=["hybrid", "code", "rule", "rubric"], default="hybrid")
    parser.add_argument(
        "--score-full-set",
        action="store_true",
        help=(
            "Only used with --score-mode code/rule. If set, run every selected payload "
            "that has that reward key. If unset, run only payloads that have only that reward type."
        ),
    )
    parser.add_argument("--code-weight", type=float, default=0.5)
    parser.add_argument("--rubric-weight", type=float, default=0.5)
    parser.add_argument("--judge-base-url", default=None)
    parser.add_argument("--judge-api-key", default=None)
    parser.add_argument("--judge-model", default="MiniMaxAI/MiniMax-M2.5")
    parser.add_argument("--judge-timeout-sec", type=int, default=180)
    parser.add_argument("--max-chars-per-file", type=int, default=4000)
    return parser


def _judge_config(args: argparse.Namespace) -> JudgeConfig | None:
    if args.score_mode == "code":
        return None
    if not args.judge_base_url or not args.judge_api_key:
        raise ValueError("--score-mode rule/rubric/hybrid requires --judge-base-url and --judge-api-key")
    return JudgeConfig(
        base_url=args.judge_base_url,
        api_key=args.judge_api_key,
        model=args.judge_model,
        timeout_sec=args.judge_timeout_sec,
    )


def _normalize_score_mode(raw_mode: str) -> str:
    return "rubric" if raw_mode == "rule" else raw_mode


def _filter_records_for_score_mode(
    records: list[PayloadRecord],
    *,
    score_mode: str,
    score_full_set: bool,
) -> list[PayloadRecord]:
    if score_mode == "hybrid":
        return [record for record in records if record.has_reward_code or record.has_rules]
    if score_mode == "code":
        if score_full_set:
            return [record for record in records if record.has_reward_code]
        return [record for record in records if record.has_reward_code and not record.has_rules]
    if score_mode == "rubric":
        if score_full_set:
            return [record for record in records if record.has_rules]
        return [record for record in records if record.has_rules and not record.has_reward_code]
    raise ValueError(f"unknown score mode: {score_mode}")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(sys.argv[1:] if argv is None else argv)
    score_mode = _normalize_score_mode(args.score_mode)
    if args.rollouts <= 0:
        raise ValueError("--rollouts must be >= 1")
    if args.code_weight < 0 or args.rubric_weight < 0:
        raise ValueError("--code-weight and --rubric-weight must be non-negative")
    if score_mode == "hybrid" and args.code_weight + args.rubric_weight <= 0:
        raise ValueError("hybrid scoring requires a positive total weight")
    args.output_folder.mkdir(parents=True, exist_ok=True)

    selected_records = select_records(
        read_payload_jsonl(args.dataset),
        start=args.start,
        end=args.end,
        limit=args.limit,
        indices=parse_indices(args.indices),
    )
    records = _filter_records_for_score_mode(
        selected_records,
        score_mode=score_mode,
        score_full_set=args.score_full_set,
    )
    if not records:
        raise ValueError(
            f"no selected records match --score-mode {args.score_mode} "
            f"with score_full_set={args.score_full_set}"
        )
    judge = _judge_config(args) if any(record.has_rules and score_mode in {"rubric", "hybrid"} for record in records) else None
    write_json(
        args.output_folder / "run_config.json",
        {
            "dataset": str(args.dataset),
            "mode": "local_openclaw_cli",
            "rollouts": args.rollouts,
            "requested_score_mode": args.score_mode,
            "score_mode": score_mode,
            "score_full_set": args.score_full_set,
            "score_weights": {"code": args.code_weight, "rubric": args.rubric_weight},
            "log_style": args.log_style,
            "pre_filter_selected_ordinals": [record.ordinal for record in selected_records],
            "selected_ordinals": [record.ordinal for record in records],
        },
    )

    entries: list[dict] = []
    total_attempts = len(records) * args.rollouts
    attempt_number = 0

    for record in records:
        for rollout_index in range(1, args.rollouts + 1):
            attempt_number += 1
            if args.log_style == "compact":
                print(
                    _compact_start_line(
                        attempt_number=attempt_number,
                        total_attempts=total_attempts,
                        record=record,
                        rollout_index=rollout_index,
                        total_rollouts=args.rollouts,
                    ),
                    file=sys.stderr,
                    flush=True,
                )
            else:
                print(
                    f"[internalbench] payload={record.ordinal} rollout={rollout_index}/{args.rollouts}",
                    file=sys.stderr,
                    flush=True,
                )
            entry = run_local_attempt(
                record=record,
                rollout_index=rollout_index,
                output_folder=args.output_folder,
                model=args.model,
                agent_prefix=args.agent_prefix,
                timeout_sec=args.timeout_sec,
                reward_timeout_sec=args.reward_timeout_sec,
                judge=judge,
                score_mode=score_mode,
                max_chars_per_file=args.max_chars_per_file,
                code_weight=args.code_weight,
                rubric_weight=args.rubric_weight,
                stream_log=(not args.no_stream_log and args.log_style == "detailed"),
                log_style=args.log_style,
            )
            entries.append(entry)
            append_attempt_summary(args.output_folder, entry)
            if args.log_style == "compact":
                print(
                    _compact_done_line(
                        attempt_number=attempt_number,
                        total_attempts=total_attempts,
                        record=record,
                        rollout_index=rollout_index,
                        total_rollouts=args.rollouts,
                        entry=entry,
                    ),
                    file=sys.stderr,
                    flush=True,
                )

    summary = save_run_summary(args.output_folder, entries)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
