#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pvkt import rft_verifier as reward_utils  # noqa: E402


REWARD_VARIANTS = ("R0", "R1", "R2", "R3", "R5")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze PVKT pass@K rollouts and build RFT/DPO diagnostic artifacts. "
            "The candidates input can be either grouped rows with a `candidates` list "
            "or flat prediction rows containing `raw_generation`/`completion`/`text`."
        )
    )
    parser.add_argument("--source-jsonl", type=Path, required=True)
    parser.add_argument("--candidates-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reward-variant", choices=REWARD_VARIANTS, default="R1")
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--positive-min-reward", type=float, default=None)
    parser.add_argument("--dpo-min-margin", type=float, default=0.5)
    parser.add_argument("--valid-positive-per-label", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-groups", type=int, default=None)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def sample_id(row: dict[str, Any]) -> str:
    return str(row.get("id") or row.get("interaction_id") or row.get("sample_id") or "")


def label_int_to_text(value: int | None) -> str | None:
    if value == 1:
        return "correct"
    if value == 0:
        return "incorrect"
    return None


def gold_label_value(row: dict[str, Any]) -> int | None:
    solution_label = reward_utils._extract_answer(row.get("solution"))
    if solution_label == "correct":
        return 1
    if solution_label == "incorrect":
        return 0
    for key in ("gold", "label", "is_correct"):
        if row.get(key) is not None:
            return int(row[key])
    metadata = row.get("metadata") or {}
    if metadata.get("is_correct") is not None:
        return int(metadata["is_correct"])
    return None


def reference_answer(row: dict[str, Any]) -> str | None:
    solution_ref = reward_utils._extract_gold_answer_raw(row.get("solution"))
    if solution_ref:
        return solution_ref
    metadata = row.get("metadata") or {}
    value = metadata.get("gold_answer_text") or row.get("reference_answer") or row.get("gold_answer_text")
    return str(value).strip() if value else None


def actual_student_candidates(row: dict[str, Any]) -> list[str]:
    candidates = reward_utils._student_answer_candidates(row.get("solution"))
    metadata = row.get("metadata") or {}
    for value in (
        metadata.get("student_answer_text"),
        row.get("student_answer_text"),
        row.get("gold_student_answer_text"),
    ):
        if value:
            key = reward_utils._normalize_student_answer(value)
            if key and all(reward_utils._normalize_student_answer(x) != key for x in candidates):
                candidates.append(str(value))
    return candidates


def answer_equiv(answer: Any, candidates: list[str]) -> bool:
    return bool(answer and candidates and any(reward_utils._answer_equivalent(answer, cand) for cand in candidates))


def completion_from_flat_row(row: dict[str, Any]) -> str:
    for key in (
        "raw_generation",
        "completion",
        "text",
        "response",
        "output",
        "generation",
        "model_output",
    ):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    if row.get("answer_text") in {"correct", "incorrect"}:
        student = row.get("student_answer_text") or ""
        return f"<student_answer>\n{student}\n</student_answer>\n<answer>\n{row['answer_text']}\n</answer>"
    return ""


def iter_candidate_records(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    flat_counters: Counter[str] = Counter()
    for row in rows:
        sid = sample_id(row)
        if not sid:
            continue
        if isinstance(row.get("candidates"), list):
            rewards = row.get("rewards") or []
            for idx, item in enumerate(row["candidates"]):
                if isinstance(item, str):
                    completion = item
                    item_meta: dict[str, Any] = {}
                elif isinstance(item, dict):
                    completion = completion_from_flat_row(item)
                    item_meta = item
                else:
                    continue
                groups[sid].append(
                    {
                        "sample_id": sid,
                        "candidate_index": idx,
                        "completion": completion,
                        "source_reward": rewards[idx] if idx < len(rewards) else None,
                        "source": item_meta,
                    }
                )
            continue

        idx = row.get("candidate_index")
        if idx is None:
            idx = row.get("rollout_id")
        if idx is None:
            idx = row.get("index")
        if idx is None:
            idx = flat_counters[sid]
            flat_counters[sid] += 1
        groups[sid].append(
            {
                "sample_id": sid,
                "candidate_index": int(idx),
                "completion": completion_from_flat_row(row),
                "source_reward": row.get("reward"),
                "source": row,
            }
        )
    for candidates in groups.values():
        candidates.sort(key=lambda item: item["candidate_index"])
    return groups


def pred_label_from_record(completion: str, source: dict[str, Any]) -> tuple[str | None, int | None]:
    label = reward_utils._extract_answer(completion)
    if label is None:
        answer_text = source.get("answer_text")
        if answer_text in {"correct", "incorrect"}:
            label = answer_text
    if label is None and source.get("pred_correct") is not None:
        value = int(source["pred_correct"])
        return label_int_to_text(value), value
    if label == "correct":
        return label, 1
    if label == "incorrect":
        return label, 0
    return None, None


def student_answer_from_record(completion: str, source: dict[str, Any]) -> str | None:
    raw = reward_utils._extract_student_answer_raw(completion)
    if raw:
        return raw
    value = source.get("student_answer_text") or source.get("pred_student_answer")
    return str(value).strip() if value else None


def think_text_from_record(completion: str, source: dict[str, Any]) -> str:
    think = reward_utils._extract_think(completion)
    if think:
        return think
    value = source.get("think_text")
    if value:
        return str(value)
    if "</think>" in completion:
        return completion.split("</think>", 1)[0].strip()
    return ""


_GROUNDING_CUES_RE = re.compile(
    r"(草稿|手写|涂改|划掉|算式|计算|步骤|可见|图中|写出|写的是|推算|代入|化简|面积|体积|方程|公式|"
    r"sketch|scratch|visible|derivation|step|calculat|formula|writ|handwrit|diagram|=|\+|\-|\*|/|×|÷|√|\\frac|\\sqrt|\d)",
    re.IGNORECASE,
)
_PRIVATE_LEAK_RE = re.compile(
    r"(hidden\s+label|private\s+metadata|ground\s*truth\s*label|is_correct\s*=)",
    re.IGNORECASE,
)


def _has_unique_pvkt_tags(text: str) -> bool:
    """Reject duplicate or nested XML schema tags so Criterion I admits only clean single-field outputs."""
    if text.count("</think>") != 1 or text.count("<think>") > 1:
        return False
    if text.count("<student_answer>") != 1 or text.count("</student_answer>") != 1:
        return False
    if text.count("<answer>") != 1 or text.count("</answer>") != 1:
        return False
    return True


def strict_format_ok(completion: str, parsed_answer: bool, parsed_student: bool) -> bool:
    """Criterion I: require complete, unique <think>...</think><student_answer>...</student_answer><answer>...</answer> schema."""
    text = completion or ""
    if not (parsed_answer and parsed_student):
        return False
    if not _has_unique_pvkt_tags(text):
        return False
    if reward_utils.STRICT_FORMAT_RE.match(text):
        return True
    return bool(
        re.fullmatch(
            r"\s*<think>\s*[\s\S]+?\s*</think>\s*<student_answer>\s*[\s\S]+?\s*</student_answer>\s*"
            r"<answer>\s*(?:correct|incorrect)\s*</answer>\s*(?:<\|im_end\|>)?\s*",
            text,
            flags=re.S,
        )
    )


def sketch_grounding_ok(
    think_text: str,
    student_answer: str | None,
    source_row: dict[str, Any],
    candidate_source: dict[str, Any] | None = None,
    min_think_chars: int = 20,
) -> bool:
    """Criterion IV: verify reasoning trace is non-empty, grounded in visible sketch evidence, and leak-free."""
    cleaned = (think_text or "").strip()
    if len(cleaned) < min_think_chars:
        return False
    if _PRIVATE_LEAK_RE.search(cleaned):
        return False
    if not _GROUNDING_CUES_RE.search(cleaned):
        return False
    cand_src = candidate_source if isinstance(candidate_source, dict) else {}
    for flag_key in ("visual_grounding_ok", "vlm_grounding_pass"):
        if cand_src.get(flag_key) is False:
            return False
    # Reject purely weak/hedging responses lacking concrete mathematical or visual observations
    has_weak = any(term in cleaned for term in reward_utils.PROCESS_WEAK_TERMS)
    has_concrete_obs = any(term in cleaned for term in reward_utils.PROCESS_OBSERVATION_TERMS) or bool(
        re.search(r"(=|\+|\*|×|÷|\\frac|\\sqrt|\d+\s*[+\-*/=])", cleaned)
    )
    if has_weak and not has_concrete_obs:
        return False
    # If OCR / visible sketch tokens are supplied in metadata, check overlap with visible sketch tokens.
    meta = source_row.get("metadata") if isinstance(source_row.get("metadata"), dict) else {}
    ocr_text = str(meta.get("ocr_text") or source_row.get("ocr_text") or "").strip()
    if ocr_text:
        ocr_nums = set(re.findall(r"\d+(?:\.\d+)?", ocr_text))
        if ocr_nums:
            think_nums = set(re.findall(r"\d+(?:\.\d+)?", cleaned))
            if student_answer:
                think_nums |= set(re.findall(r"\d+(?:\.\d+)?", str(student_answer)))
            if not (ocr_nums & think_nums):
                return False
    return True


def answer_consistent_with_think(student_answer: str | None, think_text: str) -> bool:
    """Check whether the recovered student answer is grounded in the reasoning trace without spurious substring collisions."""
    if not student_answer or not think_text:
        return False
    norm_student = reward_utils._normalize_student_answer(student_answer)
    norm_think = reward_utils._normalize_student_answer(think_text)
    if not norm_student or not norm_think:
        return False
    # For purely numeric answers, require exact standalone numeric token match (so '7' does not match '17').
    if re.fullmatch(r"-?\d+(?:\.\d+)?", norm_student):
        think_num_tokens = set(re.findall(r"(?<![\d.])(-?\d+(?:\.\d+)?)(?![\d.])", think_text))
        return norm_student in think_num_tokens
    if re.fullmatch(r"[a-z]", norm_student):
        return bool(re.search(rf"(?<![a-zA-Z]){re.escape(norm_student)}(?![a-zA-Z])", think_text, flags=re.IGNORECASE))
    if norm_student in norm_think:
        return True
    student_nums = set(re.findall(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])", str(student_answer)))
    think_nums = set(re.findall(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])", think_text))
    if student_nums and (student_nums <= think_nums):
        return True
    return False


def score_candidate(
    source_row: dict[str, Any],
    candidate: dict[str, Any],
    max_chars: int,
) -> dict[str, Any]:
    completion = candidate["completion"] or ""
    source = candidate.get("source") or {}
    gold = gold_label_value(source_row)
    gold_text = label_int_to_text(gold)
    pred_text, pred_value = pred_label_from_record(completion, source)
    student = student_answer_from_record(completion, source)
    think_text = think_text_from_record(completion, source)
    reference = reference_answer(source_row)
    reference_candidates = [reference] if reference else []
    actual_candidates = actual_student_candidates(source_row)

    parsed_answer = pred_value is not None
    parsed_student = bool(student)
    format_ok = strict_format_ok(completion, parsed_answer, parsed_student)
    parsed = parsed_answer and parsed_student and format_ok
    eq_ref = answer_equiv(student, reference_candidates)
    eq_actual = answer_equiv(student, actual_candidates)
    label_ok = bool(gold is not None and pred_value is not None and pred_value == gold)

    answer_think_ok = answer_consistent_with_think(student, think_text) or eq_actual
    logic_ok = False
    if parsed and reference:
        logic_ok = ((pred_value == 1) == eq_ref) and answer_think_ok
    elif parsed and gold is not None and eq_actual:
        logic_ok = (pred_value == gold) and answer_think_ok
    elif parsed and not reference and pred_value is not None:
        # Reference-free consistency: recovered student answer aligns with reasoning trace
        logic_ok = answer_think_ok

    grounding_ok = sketch_grounding_ok(think_text, student, source_row, candidate_source=source)
    no_ref_copy_ok = True if gold != 0 else (not eq_ref)
    criteria = {
        "I_format": bool(format_ok),
        "II_verdict": bool(label_ok),
        "III_consistency": bool(logic_ok),
        "IV_grounding": bool(grounding_ok),
        "V_no_ref_copy": bool(no_ref_copy_ok),
    }
    rubric_pass = all(criteria.values())

    if not parsed_student:
        soft_answer = -1.0
    elif gold == 1:
        soft_answer = 1.0 if (eq_ref or eq_actual) else -1.0
    elif gold == 0:
        if eq_actual:
            soft_answer = 1.0
        elif eq_ref:
            soft_answer = -1.0
        else:
            soft_answer = 0.5
    else:
        soft_answer = 0.0

    format_value = 1.0 if format_ok else 0.0
    overlong = len(completion) > max_chars
    label_value = 1.0 if label_ok else 0.0
    logic_value = 1.0 if logic_ok else 0.0
    overlong_value = 1.0 if overlong else 0.0
    incorrect_nonref_value = 1.0 if (gold == 0 and pred_text == "incorrect" and rubric_pass and not eq_ref) else 0.0
    incorrect_refcopy_value = 1.0 if (gold == 0 and parsed_student and eq_ref) else 0.0
    rewards = {
        "R0": 2.0 * label_value + 0.3 * format_value - 0.2 * overlong_value,
        "R1": 2.0 * label_value + 0.5 * logic_value + 0.3 * format_value - 0.2 * overlong_value,
        "R2": 2.0 * label_value + 0.5 * soft_answer + 0.3 * format_value - 0.2 * overlong_value,
        "R3": 2.0 * label_value + 0.5 * logic_value + 0.5 * soft_answer + 0.3 * format_value - 0.2 * overlong_value,
        "R5": (
            2.0 * label_value
            + 0.5 * logic_value
            + 0.5 * soft_answer
            + 0.5 * incorrect_nonref_value
            - 0.8 * incorrect_refcopy_value
            + 0.3 * format_value
            - 0.2 * overlong_value
        ),
    }

    return {
        "sample_id": candidate["sample_id"],
        "candidate_index": candidate["candidate_index"],
        "gold": gold,
        "gold_label": gold_text,
        "pred": pred_value,
        "pred_label": pred_text,
        "parsed_answer_ok": parsed_answer,
        "parsed_student_answer_ok": parsed_student,
        "parse_ok": parsed,
        "format_ok": bool(format_value),
        "label_ok": label_ok,
        "logic_ok": logic_ok,
        "grounding_ok": grounding_ok,
        "no_ref_copy_ok": no_ref_copy_ok,
        "criteria": criteria,
        "rubric_pass": rubric_pass,
        "student_eq_reference": eq_ref,
        "student_eq_actual": eq_actual,
        "soft_answer": soft_answer,
        "incorrect_nonref": bool(incorrect_nonref_value),
        "incorrect_refcopy": bool(incorrect_refcopy_value),
        "overlong": overlong,
        "completion_chars": len(completion),
        "think_chars": len(think_text),
        "student_answer_text": student,
        "reference_answer": reference,
        "actual_student_candidates": actual_candidates,
        "rewards": rewards,
        "source_reward": candidate.get("source_reward"),
        "completion": completion,
    }


def mean(values: list[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def rate(values: list[bool]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def metric_from_pairs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Fixed-denominator verdict metrics counting unparseable verdicts as errors (Paper Section 5.1)."""
    gold_rows = [row for row in rows if row.get("gold") is not None]
    if not gold_rows:
        return {"scored": 0, "unparseable": 0}
    tp = tn = fp = fn = unparseable = 0
    pred_pos = 0
    for row in gold_rows:
        gold = int(row["gold"])
        raw_pred = row.get("pred")
        if raw_pred is None:
            unparseable += 1
            pred = 1 - gold
        else:
            pred = int(raw_pred)
            if pred == 1:
                pred_pos += 1
        if gold == 1 and pred == 1:
            tp += 1
        elif gold == 0 and pred == 0:
            tn += 1
        elif gold == 0 and pred == 1:
            fp += 1
        elif gold == 1 and pred == 0:
            fn += 1
    total = len(gold_rows)
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    return {
        "scored": total,
        "parsed": total - unparseable,
        "unparseable": unparseable,
        "accuracy": (tp + tn) / total,
        "balanced_accuracy": (tpr + tnr) / 2.0,
        "correct_acc": tpr,
        "incorrect_acc": tnr,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "pred_correct_rate": pred_pos / total,
    }


def summarize_groups(
    scored_by_id: dict[str, list[dict[str, Any]]],
    reward_variant: str,
) -> dict[str, Any]:
    group_rows = list(scored_by_id.values())
    if not group_rows:
        return {}
    first_rows = [rows[0] for rows in group_rows if rows]
    best_rows = [max(rows, key=lambda row: (row["rewards"][reward_variant], -row["candidate_index"])) for rows in group_rows if rows]

    group_summaries: list[dict[str, Any]] = []
    for rows in group_rows:
        rewards = [float(row["rewards"][reward_variant]) for row in rows]
        label_values = [bool(row["label_ok"]) for row in rows]
        gold = rows[0].get("gold")
        group_summaries.append(
            {
                "sample_id": rows[0]["sample_id"],
                "gold": gold,
                "k": len(rows),
                "pass_label": any(label_values),
                "pass_parse": any(row["parse_ok"] for row in rows),
                "pass_logic": any(row["logic_ok"] for row in rows),
                "pass_answer": any(row["student_eq_actual"] for row in rows),
                "all_correct": all(label_values),
                "all_wrong": not any(label_values),
                "reward_std": statistics.pstdev(rewards) if len(rewards) > 1 else 0.0,
                "reward_min": min(rewards),
                "reward_max": max(rewards),
                "reward_mean": statistics.mean(rewards),
            }
        )

    by_gold: dict[str, dict[str, Any]] = {}
    for label_value, label_name in ((1, "correct"), (0, "incorrect")):
        subset = [row for row in group_summaries if row.get("gold") == label_value]
        if not subset:
            continue
        by_gold[label_name] = {
            "groups": len(subset),
            "pass_at_k_label": rate([row["pass_label"] for row in subset]),
            "parse_at_k": rate([row["pass_parse"] for row in subset]),
            "logic_at_k": rate([row["pass_logic"] for row in subset]),
            "answer_at_k": rate([row["pass_answer"] for row in subset]),
            "all_correct_ratio": rate([row["all_correct"] for row in subset]),
            "all_wrong_ratio": rate([row["all_wrong"] for row in subset]),
            "reward_variance_ratio": rate([row["reward_std"] > 1e-8 for row in subset]),
            "mean_reward_std": mean([row["reward_std"] for row in subset]),
        }

    return {
        "groups": len(group_summaries),
        "candidates": sum(row["k"] for row in group_summaries),
        "mean_k": mean([float(row["k"]) for row in group_summaries]),
        "min_k": min(row["k"] for row in group_summaries),
        "max_k": max(row["k"] for row in group_summaries),
        "reward_variant": reward_variant,
        "pass_at_1_label": rate([row["label_ok"] for row in first_rows]),
        "pass_at_k_label": rate([row["pass_label"] for row in group_summaries]),
        "parse_at_k": rate([row["pass_parse"] for row in group_summaries]),
        "logic_at_k": rate([row["pass_logic"] for row in group_summaries]),
        "answer_at_k": rate([row["pass_answer"] for row in group_summaries]),
        "all_correct_ratio": rate([row["all_correct"] for row in group_summaries]),
        "all_wrong_ratio": rate([row["all_wrong"] for row in group_summaries]),
        "reward_variance_ratio": rate([row["reward_std"] > 1e-8 for row in group_summaries]),
        "mean_reward_std": mean([row["reward_std"] for row in group_summaries]),
        "mean_reward_mean": mean([row["reward_mean"] for row in group_summaries]),
        "first_candidate_metrics": metric_from_pairs(first_rows),
        "best_reward_candidate_metrics": metric_from_pairs(best_rows),
        "by_gold": by_gold,
    }


def build_positive_rows(
    source_by_id: dict[str, dict[str, Any]],
    scored_by_id: dict[str, list[dict[str, Any]]],
    reward_variant: str,
    min_reward: float | None,
) -> list[dict[str, Any]]:
    if min_reward is None:
        min_reward = 2.5 if reward_variant in {"R1", "R3"} else 2.2
    positives: list[dict[str, Any]] = []
    for sid, rows in scored_by_id.items():
        best = max(rows, key=lambda row: (row["rewards"][reward_variant], -row["candidate_index"]))
        if best["rewards"][reward_variant] < min_reward:
            continue
        if not (best["parse_ok"] and best["label_ok"]):
            continue
        source = source_by_id.get(sid)
        if source is None:
            continue
        metadata = dict(source.get("metadata") or {})
        metadata.update(
            {
                "task": "pvkt_rft_passk_rule_positive",
                "rft_reward_variant": reward_variant,
                "rft_reward": best["rewards"][reward_variant],
                "rft_candidate_index": best["candidate_index"],
                "rft_label_ok": best["label_ok"],
                "rft_logic_ok": best["logic_ok"],
                "rft_soft_answer": best["soft_answer"],
            }
        )
        positives.append(
            {
                "id": sid,
                "messages": [source["messages"][0], {"role": "assistant", "content": best["completion"]}],
                "images": source.get("images") or [],
                "metadata": metadata,
            }
        )
    return positives


def split_positive_rows(
    positives: list[dict[str, Any]],
    valid_per_label: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if valid_per_label <= 0:
        return positives, []
    rng = random.Random(seed)
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in positives:
        value = row.get("metadata", {}).get("is_correct")
        label = "correct" if int(value) == 1 else "incorrect" if value is not None else "unknown"
        by_label[label].append(row)
    train: list[dict[str, Any]] = []
    valid: list[dict[str, Any]] = []
    for rows in by_label.values():
        rng.shuffle(rows)
        take = min(valid_per_label, len(rows))
        valid.extend(rows[:take])
        train.extend(rows[take:])
    rng.shuffle(train)
    rng.shuffle(valid)
    return train, valid


def build_dpo_rows(
    source_by_id: dict[str, dict[str, Any]],
    scored_by_id: dict[str, list[dict[str, Any]]],
    reward_variant: str,
    min_margin: float,
) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for sid, rows in scored_by_id.items():
        if len(rows) < 2:
            continue
        chosen = max(rows, key=lambda row: (row["rewards"][reward_variant], -row["candidate_index"]))
        rejected = min(rows, key=lambda row: (row["rewards"][reward_variant], row["candidate_index"]))
        margin = float(chosen["rewards"][reward_variant] - rejected["rewards"][reward_variant])
        if margin < min_margin or chosen["completion"] == rejected["completion"]:
            continue
        source = source_by_id.get(sid)
        if source is None:
            continue
        metadata = dict(source.get("metadata") or {})
        metadata.update(
            {
                "task": "pvkt_dpo_passk_rule_pair",
                "dpo_reward_variant": reward_variant,
                "dpo_chosen_reward": chosen["rewards"][reward_variant],
                "dpo_rejected_reward": rejected["rewards"][reward_variant],
                "dpo_reward_margin": margin,
                "dpo_chosen_index": chosen["candidate_index"],
                "dpo_rejected_index": rejected["candidate_index"],
                "dpo_chosen_label_ok": chosen["label_ok"],
                "dpo_rejected_label_ok": rejected["label_ok"],
            }
        )
        pairs.append(
            {
                "id": sid,
                "messages": [source["messages"][0], {"role": "assistant", "content": chosen["completion"]}],
                "rejected_response": rejected["completion"],
                "images": source.get("images") or [],
                "metadata": metadata,
            }
        )
    return pairs


def pct(value: Any) -> str:
    return "-" if value is None else f"{float(value) * 100:.2f}"


def num(value: Any, digits: int = 4) -> str:
    return "-" if value is None else f"{float(value):.{digits}f}"


def build_report(summary: dict[str, Any], paths: dict[str, Path]) -> str:
    lines = [
        "# PVKT pass@K / RFT Diagnostic",
        "",
        f"- Source: `{summary['source_jsonl']}`",
        f"- Candidates: `{summary['candidates_jsonl']}`",
        f"- Reward variant: `{summary['reward_variant']}`",
        f"- Groups: `{summary.get('groups', 0)}`; candidates: `{summary.get('candidates', 0)}`; mean K: `{num(summary.get('mean_k'), 2)}`.",
        "",
        "## Pass@K",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| pass@1 label | {pct(summary.get('pass_at_1_label'))} |",
        f"| pass@K label | {pct(summary.get('pass_at_k_label'))} |",
        f"| parse@K | {pct(summary.get('parse_at_k'))} |",
        f"| logic@K | {pct(summary.get('logic_at_k'))} |",
        f"| answer@K | {pct(summary.get('answer_at_k'))} |",
        f"| reward variance ratio | {pct(summary.get('reward_variance_ratio'))} |",
        f"| all-correct ratio | {pct(summary.get('all_correct_ratio'))} |",
        f"| all-wrong ratio | {pct(summary.get('all_wrong_ratio'))} |",
        f"| mean reward std | {num(summary.get('mean_reward_std'))} |",
        "",
        "## By Gold Label",
        "",
        "| Gold | Groups | pass@K label | parse@K | logic@K | answer@K | all wrong | reward variance |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ("correct", "incorrect"):
        row = (summary.get("by_gold") or {}).get(label)
        if not row:
            continue
        lines.append(
            f"| {label} | {row['groups']} | {pct(row.get('pass_at_k_label'))} | "
            f"{pct(row.get('parse_at_k'))} | {pct(row.get('logic_at_k'))} | "
            f"{pct(row.get('answer_at_k'))} | {pct(row.get('all_wrong_ratio'))} | "
            f"{pct(row.get('reward_variance_ratio'))} |"
        )
    first = summary.get("first_candidate_metrics") or {}
    best = summary.get("best_reward_candidate_metrics") or {}
    lines.extend(
        [
            "",
            "## First vs Best-Reward Candidate",
            "",
            "| Selection | BACC | Acc | Correct acc | Incorrect acc | Pred correct | TP | TN | FP | FN |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            "| first | {bacc} | {acc} | {cacc} | {iacc} | {pred} | {tp} | {tn} | {fp} | {fn} |".format(
                bacc=pct(first.get("balanced_accuracy")),
                acc=pct(first.get("accuracy")),
                cacc=pct(first.get("correct_acc")),
                iacc=pct(first.get("incorrect_acc")),
                pred=pct(first.get("pred_correct_rate")),
                tp=first.get("tp", "-"),
                tn=first.get("tn", "-"),
                fp=first.get("fp", "-"),
                fn=first.get("fn", "-"),
            ),
            "| best reward | {bacc} | {acc} | {cacc} | {iacc} | {pred} | {tp} | {tn} | {fp} | {fn} |".format(
                bacc=pct(best.get("balanced_accuracy")),
                acc=pct(best.get("accuracy")),
                cacc=pct(best.get("correct_acc")),
                iacc=pct(best.get("incorrect_acc")),
                pred=pct(best.get("pred_correct_rate")),
                tp=best.get("tp", "-"),
                tn=best.get("tn", "-"),
                fp=best.get("fp", "-"),
                fn=best.get("fn", "-"),
            ),
            "",
            "## Artifacts",
            "",
        ]
    )
    for name, path in paths.items():
        lines.append(f"- {name}: `{path.relative_to(ROOT).as_posix() if path.is_absolute() and ROOT in path.parents else path}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    source_rows_all = read_jsonl(args.source_jsonl)
    source_by_id = {sample_id(row): row for row in source_rows_all if sample_id(row)}
    candidate_groups = iter_candidate_records(read_jsonl(args.candidates_jsonl))
    selected_ids = [sid for sid in candidate_groups if sid in source_by_id]
    if args.limit_groups is not None:
        selected_ids = selected_ids[: args.limit_groups]
    if not selected_ids:
        raise RuntimeError("No overlapping sample ids between source and candidates.")

    scored_by_id: dict[str, list[dict[str, Any]]] = {}
    scored_rows: list[dict[str, Any]] = []
    for sid in selected_ids:
        source = source_by_id[sid]
        scored = [score_candidate(source, candidate, args.max_chars) for candidate in candidate_groups[sid]]
        if scored:
            scored_by_id[sid] = scored
            scored_rows.extend(scored)

    summary = summarize_groups(scored_by_id, args.reward_variant)
    summary.update(
        {
            "source_jsonl": str(args.source_jsonl),
            "candidates_jsonl": str(args.candidates_jsonl),
            "reward_variant": args.reward_variant,
            "max_chars": args.max_chars,
            "positive_min_reward": args.positive_min_reward,
            "dpo_min_margin": args.dpo_min_margin,
        }
    )

    positives = build_positive_rows(source_by_id, scored_by_id, args.reward_variant, args.positive_min_reward)
    train_positives, valid_positives = split_positive_rows(positives, args.valid_positive_per_label, args.seed)
    dpo_pairs = build_dpo_rows(source_by_id, scored_by_id, args.reward_variant, args.dpo_min_margin)

    scored_path = args.output_dir / "scored_candidates.jsonl"
    summary_path = args.output_dir / "passk_summary.json"
    report_path = args.output_dir / "passk_report.md"
    positive_train_path = args.output_dir / "rft_positive_train.jsonl"
    positive_valid_path = args.output_dir / "rft_positive_valid.jsonl"
    dpo_path = args.output_dir / "dpo_pairs.jsonl"

    write_jsonl(scored_path, scored_rows)
    write_jsonl(positive_train_path, train_positives)
    write_jsonl(positive_valid_path, valid_positives)
    write_jsonl(dpo_path, dpo_pairs)

    summary.update(
        {
            "scored_candidates_jsonl": str(scored_path),
            "rft_positive_train_jsonl": str(positive_train_path),
            "rft_positive_valid_jsonl": str(positive_valid_path),
            "dpo_pairs_jsonl": str(dpo_path),
            "rft_positive_train_rows": len(train_positives),
            "rft_positive_valid_rows": len(valid_positives),
            "dpo_pair_rows": len(dpo_pairs),
        }
    )
    write_json(summary_path, summary)
    report = build_report(
        summary,
        {
            "scored candidates": scored_path,
            "summary json": summary_path,
            "RFT positive train": positive_train_path,
            "RFT positive valid": positive_valid_path,
            "DPO pairs": dpo_path,
        },
    )
    report_path.write_text(report, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
