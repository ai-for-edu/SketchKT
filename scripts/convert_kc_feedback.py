#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


ERROR_MAP = {
    "conceptual": "conceptual_or_setup",
    "calculation": "calculation_or_algebra",
    "missing_step": "missing_or_incomplete_step",
    "misread_question": "misread_question_or_format",
    "format": "misread_question_or_format",
    "unreadable": "unreadable_or_insufficient",
    "unknown": "unknown",
    "no_error_detected": "no_error_detected",
}

SIGNAL_MAP = {
    "strong": "positive",
    "partial": "partial",
    "weak": "negative",
    "unknown": "unknown",
}

EVIDENCE_MAP = {
    "setup": "setup",
    "formula": "formula",
    "calculation": "calculation",
    "transformation": "transformation",
    "diagram": "diagram",
    "final_answer": "final_answer",
    "none": "missing",
}


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def mean(values: list[float], default: float = 0.0) -> float:
    if not values:
        return default
    return float(statistics.fmean(values))


def risk_score(risk_flags: dict[str, Any]) -> float:
    score = 0.0
    if risk_flags.get("answer_region_leakage_risk") or risk_flags.get("reference_dependency"):
        score = max(score, 1.0)
    if risk_flags.get("overconfident_without_evidence"):
        score = max(score, 0.8)
    if risk_flags.get("low_sketch_evidence"):
        score = max(score, 0.5)
    if risk_flags.get("ambiguous_kc_mapping"):
        score = max(score, 0.4)
    return score


def update_hint(value: float) -> str:
    if value >= 0.6:
        return "strong_positive"
    if value > 0.1:
        return "weak_positive"
    if value <= -0.6:
        return "strong_negative"
    if value < -0.1:
        return "weak_negative"
    return "neutral"


def convert_row(row: dict[str, Any]) -> dict[str, Any] | None:
    if row.get("status") != "success":
        return None
    parsed = row.get("parsed") or {}
    interaction_id = str(row.get("interaction_id") or row.get("id") or "").strip()
    if not interaction_id or not isinstance(parsed, dict):
        return None

    feedback_items = []
    evidence_values: list[float] = []
    for item in parsed.get("kc_states") or []:
        kc = str(item.get("kc") or "").strip()
        if not kc:
            continue
        evidence_strength = as_float(item.get("evidence_strength"))
        state_update_value = as_float(item.get("state_update_value"))
        signal = SIGNAL_MAP.get(str(item.get("mastery_signal") or "unknown"), "unknown")
        evidence_values.append(evidence_strength)
        feedback_items.append(
            {
                "kc": kc,
                "mastery_signal": signal,
                "partial_subtype": "unclear_partial" if signal == "partial" else "not_partial",
                "temporal_update_hint": update_hint(state_update_value),
                "confidence": evidence_strength,
                "mastery_level": as_float(item.get("mastery_level")),
                "evidence_strength": evidence_strength,
                "evidence_type": EVIDENCE_MAP.get(str(item.get("evidence_type") or "none"), "missing"),
                "brief_reason": item.get("brief_reason"),
                "state_update_strength": state_update_value,
                "should_update_long_term_state": bool(item.get("should_update_kc_state")),
                "llm_source": item.get("source"),
                "llm_update_direction": item.get("update_direction"),
            }
        )

    risk_flags = parsed.get("risk_flags") or {}
    guess_risk = risk_score(risk_flags)
    confidence = as_float(parsed.get("pred_correct_confidence"))
    evidence_mean = mean(evidence_values, as_float(parsed.get("overall_evidence_strength")))
    teacher_weight = max(0.0, min(1.0, confidence * (1.0 - guess_risk)))
    return {
        "id": interaction_id,
        "interaction_id": interaction_id,
        "question_id": row.get("question_id"),
        "source": "pvkt_think_kc_state_llm_v2",
        "pred_correct": int(bool(parsed.get("pred_correct_from_pvkt"))),
        "answer_equiv_to_reference": None,
        "confidence": confidence,
        "pvkt_teacher_weight": teacher_weight,
        "process_quality": as_float(parsed.get("process_quality")),
        "pvkt_evidence_strength": evidence_mean,
        "pvkt_guess_risk_score": guess_risk,
        "copied_reference_risk": False,
        "reference_dependency": bool(risk_flags.get("reference_dependency")),
        "answer_region_leakage_risk": bool(risk_flags.get("answer_region_leakage_risk")),
        "low_sketch_evidence": bool(risk_flags.get("low_sketch_evidence")),
        "ambiguous_kc_mapping": bool(risk_flags.get("ambiguous_kc_mapping")),
        "overconfident_without_evidence": bool(risk_flags.get("overconfident_without_evidence")),
        "error_type": ERROR_MAP.get(str(parsed.get("error_type") or "unknown"), "unknown"),
        "llm_error_type": parsed.get("error_type"),
        "kc_feedback": feedback_items,
        "metadata": {
            "question_type": row.get("question_type"),
            "knowledge_texts": row.get("known_kcs") or [],
            "model_path": row.get("model_path"),
        },
        "llm_kc_state": parsed,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert PVKT-thinking KC-state LLM labels into Temporal KT feedback.")
    parser.add_argument("--generation-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    converted = 0
    skipped = 0
    status_counts: Counter[str] = Counter()
    signal_counts: Counter[str] = Counter()
    error_counts: Counter[str] = Counter()
    risk_counts: Counter[str] = Counter()
    kc_counter: Counter[str] = Counter()

    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for row in iter_jsonl(args.generation_jsonl):
            total += 1
            status_counts[str(row.get("status") or "unknown")] += 1
            converted_row = convert_row(row)
            if converted_row is None:
                skipped += 1
                continue
            f.write(json.dumps(converted_row, ensure_ascii=False) + "\n")
            converted += 1
            error_counts[str(converted_row.get("error_type") or "unknown")] += 1
            for flag in (
                "reference_dependency",
                "answer_region_leakage_risk",
                "low_sketch_evidence",
                "ambiguous_kc_mapping",
                "overconfident_without_evidence",
            ):
                if converted_row.get(flag):
                    risk_counts[flag] += 1
            for item in converted_row.get("kc_feedback") or []:
                signal_counts[str(item.get("mastery_signal") or "unknown")] += 1
                kc_counter[str(item.get("kc") or "")] += 1

    write_json(
        args.summary_json,
        {
            "generation_jsonl": args.generation_jsonl.as_posix(),
            "output_jsonl": args.output_jsonl.as_posix(),
            "total_rows": total,
            "converted_rows": converted,
            "skipped_rows": skipped,
            "status_counts": dict(status_counts),
            "error_counts": dict(error_counts),
            "signal_counts": dict(signal_counts),
            "risk_counts": dict(risk_counts),
            "unique_kc_count": len(kc_counter),
            "top_kcs": kc_counter.most_common(50),
        },
    )
    print(json.dumps({"converted_rows": converted, "skipped_rows": skipped}, ensure_ascii=False))


if __name__ == "__main__":
    main()
