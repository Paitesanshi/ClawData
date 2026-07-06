from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from .common import iter_json_objects
from .dataset import PayloadRecord


JUDGE_SYSTEM_PROMPT = (
    "You are a strict grader. Do not call tools or request external files. "
    "Use only the prompt contents. You may provide concise analysis, but your "
    "response must end with the requested JSON scores object."
)


def build_judge_messages(prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


def build_rubric_prompt(
    record: PayloadRecord,
    target_files: dict[str, Any],
) -> str:
    file_blocks: list[str] = []
    for path, info in target_files.items():
        if info.get("excluded"):
            file_blocks.append(
                f"### Excluded Preloaded File: {path}\n"
                f"Reason: {info.get('reason', 'unchanged input file')}\n"
            )
            continue
        if not info.get("exists"):
            file_blocks.append(f"### Missing File: {path}\n")
            continue
        content = str(info.get("content") or "")
        file_blocks.append(f"### File: {path}\n{content}")

    rules: list[str] = []
    for index, rule in enumerate(record.rules, 1):
        name = str(rule.get("name") or f"criterion_{index}")
        file_path = str(rule.get("file_path") or "")
        rule_id = f"criterion_{index}"
        rules.append(f"{index}. id={rule_id} name={name} file={file_path}")
        scores = rule.get("scores") or {}
        for key in sorted(scores, key=_score_anchor_sort_key):
            rules.append(f"   - {key}: {scores[key]}")

    return (
        '''You are grading an OpenClaw agent result.

You must not call, request, or simulate any tools. Do not browse, list directories, open files, inspect the workspace, or ask for more context. Grade only from the task, final output files, and rubrics included in this prompt.

Before giving the final judgement, you should provide a detailed analysis explaining how the final outputs satisfy or fail each rubric criterion.

Your final judgement must end with exactly one standalone JSON object and nothing else after it. The final JSON object must contain exactly two keys: `scores` and `notes`.

- `scores` must map every rubric id (`criterion_1`, `criterion_2`, ...) to one numeric score chosen from that rubric's allowed score anchors.
- `notes` must be a concise string summarizing the main reasons for the assigned scores.

Do not include any overall score in the final JSON. Do not compute or report the final aggregated score. Score aggregation will be handled separately by post-processing.

Grade the final outputs and transcript-derived evidence only.'''
        f"## User Task\n{record.prompt}\n\n"
        "## Final Output Files\n"
        f"{chr(10).join(file_blocks)}\n\n"
        "## Rubric\n"
        f"{chr(10).join(rules)}\n"
    )


def _score_anchor_sort_key(value: Any) -> tuple[int, float | str]:
    try:
        return (0, float(value))
    except (TypeError, ValueError):
        return (1, str(value))


def _parse_judge_text(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped:
        try:
            value = json.loads(stripped)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
    for value in reversed(iter_json_objects(text)):
        if isinstance(value, dict):
            return value
    return {}


def _numeric(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _rule_max_score(rule: dict[str, Any]) -> float:
    scores = rule.get("scores")
    if isinstance(scores, dict):
        values = [_numeric(key) for key in scores.keys()]
        numeric_values = [value for value in values if value is not None]
        if numeric_values:
            return max(numeric_values)
    return 1.0


def _rule_score_keys(rule: dict[str, Any], index: int) -> list[str]:
    keys = [f"criterion_{index}", str(index)]
    name = rule.get("name")
    if name:
        keys.append(str(name))
    file_path = rule.get("file_path")
    if file_path:
        keys.append(str(file_path))
    return keys


def score_judge_scores(parsed: dict[str, Any], rules: list[dict[str, Any]]) -> tuple[float | None, dict[str, Any]]:
    raw_scores = parsed.get("scores") if isinstance(parsed.get("scores"), dict) else parsed
    if not isinstance(raw_scores, dict) or not rules:
        return None, {
            "raw_scores": raw_scores if isinstance(raw_scores, dict) else None,
            "normalized_scores": {},
            "missing": [f"criterion_{index}" for index in range(1, len(rules) + 1)],
            "sum_score": 0.0,
            "sum_max_score": sum(_rule_max_score(rule) for rule in rules),
            "method": "sum_scores_divided_by_sum_max_score",
        }

    normalized_scores: dict[str, float] = {}
    matched_scores: dict[str, float] = {}
    missing: list[str] = []
    sum_score = 0.0
    sum_max_score = 0.0
    for index, rule in enumerate(rules, 1):
        rule_id = f"criterion_{index}"
        max_score = _rule_max_score(rule)
        sum_max_score += max_score
        value = None
        for key in _rule_score_keys(rule, index):
            if key in raw_scores:
                value = _numeric(raw_scores.get(key))
                break
        if value is None:
            missing.append(rule_id)
            value = 0.0
        value = max(0.0, min(value, max_score))
        matched_scores[rule_id] = value
        normalized_scores[rule_id] = value / max_score if max_score > 0 else 0.0
        sum_score += value

    if sum_max_score <= 0:
        score = None
    else:
        score = sum_score / sum_max_score
    return score, {
        "raw_scores": raw_scores,
        "matched_scores": matched_scores,
        "normalized_scores": normalized_scores,
        "missing": missing,
        "sum_score": sum_score,
        "sum_max_score": sum_max_score,
        "method": "sum_scores_divided_by_sum_max_score",
    }


def call_openai_compatible_judge(
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    timeout_sec: int,
    rules: list[dict[str, Any]],
) -> dict[str, Any]:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    messages = build_judge_messages(prompt)
    request_payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.6,
        "max_tokens": 8192,
    }
    payload = json.dumps(
        request_payload
    ).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            response_body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return {
            "available": True,
            "score": None,
            "error": f"HTTP {exc.code}: {body[:500]}",
            "judge_io": {
                "endpoint": endpoint,
                "request": request_payload,
                "response": {
                    "error": f"HTTP {exc.code}",
                    "body": body,
                },
            },
        }
    except Exception as exc:
        return {
            "available": True,
            "score": None,
            "error": f"{type(exc).__name__}: {exc}",
            "judge_io": {
                "endpoint": endpoint,
                "request": request_payload,
                "response": {
                    "error": f"{type(exc).__name__}: {exc}",
                },
            },
        }

    choices = response_body.get("choices") if isinstance(response_body, dict) else None
    if not choices:
        return {
            "available": True,
            "score": None,
            "raw": response_body,
            "error": "missing choices",
            "judge_io": {
                "endpoint": endpoint,
                "request": request_payload,
                "response": {
                    "raw": response_body,
                },
            },
        }
    text = choices[0].get("message", {}).get("content", "")
    parsed = _parse_judge_text(text)
    score, normalization = score_judge_scores(parsed, rules)
    return {
        "available": True,
        "score": score,
        "parsed": parsed,
        "score_normalization": normalization,
        "text": text,
        "judge_io": {
            "endpoint": endpoint,
            "request": request_payload,
            "response": {
                "text": text,
                "parsed": parsed,
                "raw": response_body,
            },
        },
    }
