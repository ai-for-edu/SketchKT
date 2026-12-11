#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]

_STRICT_SCHEMA_RE = re.compile(
    r"\s*(?:<think>\s*)?([\s\S]+?)\s*</think>\s*<student_answer>\s*([\s\S]+?)\s*</student_answer>\s*"
    r"<answer>\s*(correct|incorrect)\s*</answer>\s*(?:<\|im_end\|>)?\s*",
    re.S,
)
_GROUNDING_CUES_RE = re.compile(
    r"(草稿|手写|涂改|划掉|算式|计算|步骤|可见|图中|写出|写的是|推算|代入|化简|面积|体积|方程|公式|"
    r"sketch|scratch|visible|derivation|step|calculat|formula|writ|handwrit|diagram|=|\+|\-|\*|/|×|÷|√|\\frac|\\sqrt|\d)",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build PVKT evidence-aware RFT corpus enforcing Criteria I-VI with SFT replay."
    )
    parser.add_argument("--source-jsonl", type=Path, required=True)
    parser.add_argument("--scored-candidates-jsonl", type=Path, required=True)
    parser.add_argument("--sft-replay-jsonl", type=Path, default=None)
    parser.add_argument(
        "--sft-replay-valid-jsonl",
        type=Path,
        default=None,
        help="Optional held-out SFT validation file for replay validation (never mixes training replay into validation).",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=703)
    parser.add_argument("--valid-per-pair-type", type=int, default=16)
    parser.add_argument("--valid-per-rft-type", type=int, default=16)
    parser.add_argument("--max-dpo-pairs-per-type", type=int, default=0)
    parser.add_argument("--max-rft-positives-per-type", type=int, default=0)
    parser.add_argument(
        "--max-per-kc",
        type=int,
        default=8,
        help="Criterion VI (Select_KC): maximum accepted RFT trajectories per knowledge concept (0 disables).",
    )
    parser.add_argument("--min-think-chars", type=int, default=20)
    parser.add_argument("--sft-replay-train-count", type=int, default=400)
    parser.add_argument("--sft-replay-valid-count", type=int, default=64)
    parser.add_argument("--high-selection-quantile", type=float, default=0.75)
    parser.add_argument("--hard-qacc-threshold", type=float, default=0.667)
    parser.add_argument("--copy-scored-candidates", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path | None, *, required: bool = False) -> list[dict[str, Any]]:
    if path is None:
        return []
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required input JSONL not found: {path}")
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def sample_id(row: dict[str, Any]) -> str:
    return str(row.get("id") or row.get("sample_id") or row.get("interaction_id") or "")


def metadata(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("metadata")
    return value if isinstance(value, dict) else {}


def assistant_content(row: dict[str, Any]) -> str:
    messages = row.get("messages") or []
    if isinstance(messages, list):
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                value = msg.get("content")
                return value if isinstance(value, str) else ""
    return ""


def knowledge_concept(row: dict[str, Any]) -> str:
    content = ""
    messages = row.get("messages") or []
    if messages and isinstance(messages[0], dict):
        content = str(messages[0].get("content") or "")
    for raw_line in content.splitlines():
        line = raw_line.strip()
        for marker in ("知识点：", "知识点:"):
            if line.startswith(marker):
                return line[len(marker) :].strip() or "unknown"
    return str(metadata(row).get("knowledge_concept") or "unknown")


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def source_gold(row: dict[str, Any]) -> int | None:
    value = metadata(row).get("is_correct")
    return int(value) if value is not None else None


def selection_score(row: dict[str, Any]) -> float | None:
    value = metadata(row).get("selection_score")
    return float(value) if value is not None else None


def question_accuracy(row: dict[str, Any]) -> float | None:
    value = metadata(row).get("question_accuracy")
    return float(value) if value is not None else None


def reward_value(row: dict[str, Any], variant: str = "R3") -> float:
    rewards = row.get("rewards") or {}
    value = rewards.get(variant)
    if value is None:
        value = row.get("source_reward")
    return float(value) if value is not None else 0.0


def completion_text(row: dict[str, Any]) -> str:
    return str(row.get("completion") or "")


def passes_rubric_gate(row: dict[str, Any], *, min_think_chars: int = 20) -> bool:
    """Enforce Criteria I-V acceptance gate r(x, o) = prod_{l=1}^5 c_l(x, o) (Paper Eq. 6, Table 3)."""
    if "rubric_pass" in row and row.get("rubric_pass") is not True:
        return False
    criteria = row.get("criteria")
    if isinstance(criteria, dict) and not all(bool(v) for v in criteria.values()):
        return False
    if row.get("label_ok") is not True and "label_ok" in row:
        return False
    if row.get("no_ref_copy_ok") is False:
        return False
    if row.get("gold") is not None and row.get("pred") != row.get("gold"):
        return False
    text = completion_text(row)
    if (
        text.count("</think>") != 1
        or text.count("<think>") > 1
        or text.count("<student_answer>") != 1
        or text.count("</student_answer>") != 1
        or text.count("<answer>") != 1
        or text.count("</answer>") != 1
    ):
        return False
    match = _STRICT_SCHEMA_RE.fullmatch(text)
    if not match:
        return False
    think_body = match.group(1).strip()
    if len(think_body) < min_think_chars or not _GROUNDING_CUES_RE.search(think_body):
        return False
    if row.get("grounding_ok") is False:
        return False
    if row.get("logic_ok") is False:
        return False
    return bool(row.get("parse_ok"))


def is_incorrect_positive(row: dict[str, Any], *, min_think_chars: int = 20) -> bool:
    return bool(
        passes_rubric_gate(row, min_think_chars=min_think_chars)
        and row.get("pred") == 0
        and not row.get("student_eq_reference")
    )


def is_actual_wrong_positive(row: dict[str, Any], *, min_think_chars: int = 20) -> bool:
    return bool(is_incorrect_positive(row, min_think_chars=min_think_chars) and row.get("student_eq_actual"))


def is_refcopy_negative(row: dict[str, Any]) -> bool:
    return bool(row.get("pred") == 1 and row.get("student_eq_reference"))


def is_incorrect_negative(row: dict[str, Any]) -> bool:
    return bool(row.get("pred") == 1 or row.get("student_eq_reference"))


def is_correct_positive(row: dict[str, Any], *, min_think_chars: int = 20) -> bool:
    return bool(
        passes_rubric_gate(row, min_think_chars=min_think_chars)
        and row.get("pred") == 1
        and (row.get("student_eq_reference") or row.get("student_eq_actual"))
    )


def is_correct_negative(row: dict[str, Any]) -> bool:
    return bool(row.get("pred") == 0 or not row.get("student_eq_reference"))


def best_incorrect_positive(rows: list[dict[str, Any]], *, min_think_chars: int = 20) -> dict[str, Any] | None:
    pool = [row for row in rows if is_incorrect_positive(row, min_think_chars=min_think_chars)]
    if not pool:
        return None
    return max(
        pool,
        key=lambda row: (
            bool(row.get("student_eq_actual")),
            bool(row.get("logic_ok")),
            reward_value(row),
            -int(row.get("completion_chars") or len(completion_text(row))),
            -int(row.get("candidate_index") or 0),
        ),
    )


def best_actual_wrong_positive(rows: list[dict[str, Any]], *, min_think_chars: int = 20) -> dict[str, Any] | None:
    pool = [row for row in rows if is_actual_wrong_positive(row, min_think_chars=min_think_chars)]
    if not pool:
        return None
    return max(
        pool,
        key=lambda row: (
            bool(row.get("logic_ok")),
            reward_value(row),
            -int(row.get("completion_chars") or len(completion_text(row))),
            -int(row.get("candidate_index") or 0),
        ),
    )


def hardest_incorrect_negative(rows: list[dict[str, Any]], require_not_actual: bool = False) -> dict[str, Any] | None:
    pool = [row for row in rows if is_incorrect_negative(row)]
    if require_not_actual:
        pool = [row for row in pool if not row.get("student_eq_actual")]
    if not pool:
        return None
    return max(
        pool,
        key=lambda row: (
            is_refcopy_negative(row),
            bool(row.get("student_eq_reference")),
            bool(row.get("parse_ok")),
            reward_value(row),
            -int(row.get("candidate_index") or 0),
        ),
    )


def best_correct_positive(rows: list[dict[str, Any]], *, min_think_chars: int = 20) -> dict[str, Any] | None:
    pool = [row for row in rows if is_correct_positive(row, min_think_chars=min_think_chars)]
    if not pool:
        return None
    return max(
        pool,
        key=lambda row: (
            bool(row.get("student_eq_actual")),
            bool(row.get("logic_ok")),
            reward_value(row),
            -int(row.get("completion_chars") or len(completion_text(row))),
            -int(row.get("candidate_index") or 0),
        ),
    )


def hardest_correct_negative(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    pool = [row for row in rows if is_correct_negative(row)]
    if not pool:
        return None
    return max(
        pool,
        key=lambda row: (
            bool(row.get("parse_ok")),
            reward_value(row),
            not bool(row.get("student_eq_reference")),
            -int(row.get("candidate_index") or 0),
        ),
    )


def base_metadata(source: dict[str, Any]) -> dict[str, Any]:
    meta = dict(metadata(source))
    meta.update(
        {
            "knowledge_concept": knowledge_concept(source),
            "source_dataset_id": sample_id(source),
        }
    )
    return meta


def make_dpo_row(
    source: dict[str, Any],
    chosen: dict[str, Any],
    rejected: dict[str, Any],
    pair_type: str,
    priority: int,
) -> dict[str, Any] | None:
    chosen_text = completion_text(chosen)
    rejected_text = completion_text(rejected)
    if not chosen_text.strip() or not rejected_text.strip() or chosen_text == rejected_text:
        return None
    chosen_reward = reward_value(chosen)
    rejected_reward = reward_value(rejected)
    meta = base_metadata(source)
    meta.update(
        {
            "task": "pvkt_targeted_dpo_v2_pair",
            "targeted_pair_type": pair_type,
            "targeted_priority": priority,
            "dpo_chosen_index": chosen.get("candidate_index"),
            "dpo_rejected_index": rejected.get("candidate_index"),
            "dpo_chosen_reward": chosen_reward,
            "dpo_rejected_reward": rejected_reward,
            "dpo_reward_margin": chosen_reward - rejected_reward,
            "dpo_chosen_label_ok": chosen.get("label_ok"),
            "dpo_rejected_label_ok": rejected.get("label_ok"),
            "dpo_chosen_student_eq_reference": chosen.get("student_eq_reference"),
            "dpo_rejected_student_eq_reference": rejected.get("student_eq_reference"),
            "dpo_chosen_student_eq_actual": chosen.get("student_eq_actual"),
            "dpo_rejected_student_eq_actual": rejected.get("student_eq_actual"),
            "dpo_chosen_pred": chosen.get("pred"),
            "dpo_rejected_pred": rejected.get("pred"),
        }
    )
    return {
        "id": sample_id(source),
        "messages": [source["messages"][0], {"role": "assistant", "content": chosen_text}],
        "rejected_response": rejected_text,
        "images": source.get("images") or [],
        "metadata": meta,
    }


def make_rft_row(source: dict[str, Any], chosen: dict[str, Any], pool_type: str, priority: int) -> dict[str, Any] | None:
    chosen_text = completion_text(chosen)
    if not chosen_text.strip():
        return None
    meta = base_metadata(source)
    meta.update(
        {
            "task": "pvkt_targeted_rft_v2_positive",
            "targeted_pool_type": pool_type,
            "targeted_priority": priority,
            "rft_candidate_index": chosen.get("candidate_index"),
            "rft_reward": reward_value(chosen),
            "rft_label_ok": chosen.get("label_ok"),
            "rft_logic_ok": chosen.get("logic_ok"),
            "rft_student_eq_reference": chosen.get("student_eq_reference"),
            "rft_student_eq_actual": chosen.get("student_eq_actual"),
            "rft_pred": chosen.get("pred"),
        }
    )
    return {
        "id": sample_id(source),
        "messages": [source["messages"][0], {"role": "assistant", "content": chosen_text}],
        "images": source.get("images") or [],
        "metadata": meta,
    }


def compact_candidate(source: dict[str, Any], row: dict[str, Any], pool_type: str) -> dict[str, Any]:
    return {
        "id": sample_id(source),
        "pool_type": pool_type,
        "candidate_index": row.get("candidate_index"),
        "gold": row.get("gold"),
        "pred": row.get("pred"),
        "parse_ok": row.get("parse_ok"),
        "label_ok": row.get("label_ok"),
        "logic_ok": row.get("logic_ok"),
        "student_eq_reference": row.get("student_eq_reference"),
        "student_eq_actual": row.get("student_eq_actual"),
        "student_answer_text": row.get("student_answer_text"),
        "reference_answer": row.get("reference_answer"),
        "selection_score": selection_score(source),
        "question_accuracy": question_accuracy(source),
        "completion_chars": row.get("completion_chars"),
        "reward_R3": reward_value(row),
        "completion": completion_text(row),
    }


def stratified_split(
    rows: list[dict[str, Any]],
    type_key: str,
    valid_per_type: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    train: list[dict[str, Any]] = []
    valid: list[dict[str, Any]] = []
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_type[str(metadata(row).get(type_key) or "unknown")].append(row)
    for group_rows in by_type.values():
        rng.shuffle(group_rows)
        take = min(valid_per_type, max(0, len(group_rows) // 5), len(group_rows))
        valid.extend(group_rows[:take])
        train.extend(group_rows[take:])
    rng.shuffle(train)
    rng.shuffle(valid)
    return train, valid


def select_kc_balanced(
    rows: list[dict[str, Any]],
    *,
    max_per_kc: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Criterion VI (Paper Eq. 8): concept-balanced selection Select_KC(D_pass)."""
    if max_per_kc <= 0:
        return rows
    by_kc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        kc = str(metadata(row).get("knowledge_concept") or "unknown")
        by_kc[kc].append(row)
    selected: list[dict[str, Any]] = []
    for kc in sorted(by_kc):
        group = sorted(
            by_kc[kc],
            key=lambda r: (
                bool(metadata(r).get("rft_student_eq_actual")),
                int(metadata(r).get("targeted_priority") or 0),
                float(metadata(r).get("rft_reward") or 0.0),
                str(r.get("id") or ""),
            ),
            reverse=True,
        )
        selected.extend(group[:max_per_kc])
    rng = random.Random(seed)
    rng.shuffle(selected)
    return selected


def limit_per_type(rows: list[dict[str, Any]], type_key: str, max_per_type: int, seed: int) -> list[dict[str, Any]]:
    if max_per_type <= 0:
        return rows
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_type[str(metadata(row).get(type_key) or "unknown")].append(row)
    for group_rows in by_type.values():
        rng.shuffle(group_rows)
        out.extend(group_rows[:max_per_type])
    rng.shuffle(out)
    return out


def label_name(value: Any) -> str:
    if value in (1, "1", True, "correct"):
        return "correct"
    if value in (0, "0", False, "incorrect"):
        return "incorrect"
    return "unknown"


def eligible_sft_replay_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        if not assistant_content(row).strip():
            continue
        text = assistant_content(row)
        if "<gold_answer>" in text:
            continue
        meta = dict(metadata(row))
        meta.update({"task": "pvkt_targeted_v2_sft_replay"})
        replay = dict(row)
        replay["metadata"] = meta
        out.append(replay)
    return out


def summarize_rows(rows: list[dict[str, Any]], type_key: str | None = None) -> dict[str, Any]:
    labels = Counter(label_name(metadata(row).get("is_correct")) for row in rows)
    type_counts = Counter(str(metadata(row).get(type_key) or "unknown") for row in rows) if type_key else Counter()
    lengths = [len(assistant_content(row)) for row in rows]
    kcs = Counter(str(metadata(row).get("knowledge_concept") or "unknown") for row in rows)
    return {
        "rows": len(rows),
        "label_counts": dict(labels),
        "type_counts": dict(type_counts),
        "mean_chars": float(statistics.mean(lengths)) if lengths else None,
        "p90_chars": float(quantile([float(v) for v in lengths], 0.9)) if lengths else None,
        "kc_unique": len(kcs),
        "kc_top10": [{"value": key, "count": value} for key, value in kcs.most_common(10)],
    }


def build_report(summary: dict[str, Any]) -> str:
    lines = [
        "# PVKT Evidence-Aware RFT Selection Summary",
        "",
        f"- Source: `{summary['source_jsonl']}`",
        f"- Scored candidates: `{summary['scored_candidates_jsonl']}`",
        f"- High selection threshold: `{summary['thresholds']['high_selection']:.6f}`",
        f"- Hard qacc threshold: `{summary['thresholds']['hard_qacc']:.3f}`",
        "",
        "## Pools",
        "",
        "| Pool | Rows |",
        "|---|---:|",
    ]
    for name, count in summary["pool_counts"].items():
        lines.append(f"| {name} | {count} |")
    lines.extend(
        [
            "",
            "## DPO",
            "",
            "| Split | Rows | Correct | Incorrect | Pair types |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for split in ("all", "train", "valid"):
        item = summary["dpo"][split]
        lines.append(
            f"| {split} | {item['rows']} | {item['label_counts'].get('correct', 0)} | "
            f"{item['label_counts'].get('incorrect', 0)} | `{json.dumps(item['type_counts'], ensure_ascii=False)}` |"
        )
    lines.extend(
        [
            "",
            "## RFT",
            "",
            "| Split | Rows | Correct | Incorrect | Pool types |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for split in ("targeted_all", "targeted_train", "targeted_valid", "mixed_train", "mixed_valid"):
        item = summary["rft"][split]
        lines.append(
            f"| {split} | {item['rows']} | {item['label_counts'].get('correct', 0)} | "
            f"{item['label_counts'].get('incorrect', 0)} | `{json.dumps(item['type_counts'], ensure_ascii=False)}` |"
        )
    lines.extend(["", "## Notes", ""])
    lines.append("- DPO data is targeted only; SFT replay is emitted separately and mixed into RFT train/valid files.")
    lines.append("- `rft_positive_train/valid.jsonl` are targeted-only for compatibility with the existing audit script.")
    lines.append("- `rft_mixed_train/valid.jsonl` include SFT replay rows and are the intended RFT-v2 SFT-style training inputs.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pools_dir = args.output_dir / "pools"
    source_rows = read_jsonl(args.source_jsonl, required=True)
    source_by_id = {sample_id(row): row for row in source_rows}
    scored_rows = read_jsonl(args.scored_candidates_jsonl, required=True)
    scored_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored_rows:
        scored_by_id[str(row.get("sample_id") or "")].append(row)
    for rows in scored_by_id.values():
        rows.sort(key=lambda row: int(row.get("candidate_index") or 0))

    selection_values = [value for row in source_rows if (value := selection_score(row)) is not None]
    high_selection = quantile(selection_values, args.high_selection_quantile)
    if high_selection is None:
        high_selection = 1.0

    pool_a: list[dict[str, Any]] = []
    pool_b: list[dict[str, Any]] = []
    pool_c: list[dict[str, Any]] = []
    pool_d: list[dict[str, Any]] = []
    pool_e: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    rft_rows: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, int, int]] = set()
    seen_rft: set[str] = set()

    def add_pair(source: dict[str, Any], chosen: dict[str, Any] | None, rejected: dict[str, Any] | None, pair_type: str, priority: int) -> None:
        if chosen is None or rejected is None:
            return
        key = (sample_id(source), pair_type, int(chosen.get("candidate_index") or -1), int(rejected.get("candidate_index") or -1))
        if key in seen_pairs:
            return
        row = make_dpo_row(source, chosen, rejected, pair_type, priority)
        if row is not None:
            seen_pairs.add(key)
            dpo_rows.append(row)

    def add_rft(source: dict[str, Any], chosen: dict[str, Any] | None, pool_type: str, priority: int) -> None:
        if chosen is None:
            return
        key = sample_id(source)
        if key in seen_rft:
            return
        row = make_rft_row(source, chosen, pool_type, priority)
        if row is not None:
            seen_rft.add(key)
            rft_rows.append(row)

    for sid, rows in scored_by_id.items():
        source = source_by_id.get(sid)
        if source is None:
            continue
        gold = source_gold(source)
        qacc = question_accuracy(source)
        sel = selection_score(source)
        if gold == 0:
            positives = [row for row in rows if is_incorrect_positive(row, min_think_chars=args.min_think_chars)]
            negatives = [row for row in rows if is_incorrect_negative(row)]
            refcopy_negatives = [row for row in rows if is_refcopy_negative(row)]
            actual_positive = best_actual_wrong_positive(rows, min_think_chars=args.min_think_chars)
            best_positive = best_incorrect_positive(rows, min_think_chars=args.min_think_chars)
            hard_negative = hardest_incorrect_negative(rows)
            nonactual_negative = hardest_incorrect_negative(rows, require_not_actual=True) or hard_negative
            for row in refcopy_negatives:
                pool_a.append(compact_candidate(source, row, "A_incorrect_refcopy_negative"))
            for row in positives:
                pool_b.append(compact_candidate(source, row, "B_incorrect_nonref_positive"))
            if qacc is not None and qacc >= args.hard_qacc_threshold:
                for row in rows:
                    pool_c.append(compact_candidate(source, row, "C_incorrect_hard"))
            add_pair(source, best_positive, hard_negative, "refcopy_suppression", 10)
            add_pair(source, actual_positive, nonactual_negative, "actual_wrong_preference", 20)
            if qacc is not None and qacc >= args.hard_qacc_threshold:
                add_pair(source, best_positive, hard_negative, "incorrect_hard_refcopy", 30)
                add_rft(source, actual_positive or best_positive, "incorrect_hard_positive", 30)
            add_rft(
                source,
                actual_positive or best_positive,
                "actual_wrong_hit_positive" if actual_positive is not None else "incorrect_nonref_positive",
                10,
            )
            if not positives and negatives:
                # Keep the pool counts honest even when no trainable positive exists.
                pass
        elif gold == 1:
            positive = best_correct_positive(rows, min_think_chars=args.min_think_chars)
            negative = hardest_correct_negative(rows)
            if positive is not None:
                pool_e.append(compact_candidate(source, positive, "E_correct_preservation"))
            if sel is not None and sel >= high_selection and positive is not None:
                pool_d.append(compact_candidate(source, positive, "D_high_quality_preservation"))
                add_rft(source, positive, "high_quality_preservation_positive", 50)
            if positive is not None:
                add_rft(source, positive, "correct_preservation_positive", 40)
            add_pair(source, positive, negative, "correct_preservation", 40)
            if sel is not None and sel >= high_selection:
                add_pair(source, positive, negative, "high_quality_preservation", 50)

    dpo_rows = limit_per_type(dpo_rows, "targeted_pair_type", args.max_dpo_pairs_per_type, args.seed)
    rft_rows_before_kc = len(rft_rows)
    rft_rows = select_kc_balanced(rft_rows, max_per_kc=args.max_per_kc, seed=args.seed)
    rft_rows = limit_per_type(rft_rows, "targeted_pool_type", args.max_rft_positives_per_type, args.seed)
    dpo_train, dpo_valid = stratified_split(dpo_rows, "targeted_pair_type", args.valid_per_pair_type, args.seed)
    rft_train, rft_valid = stratified_split(rft_rows, "targeted_pool_type", args.valid_per_rft_type, args.seed)

    # Keep validation strictly independent of Stage-1 training replay rows and deduplicate IDs.
    rft_train_ids = {sample_id(r) for r in rft_train if sample_id(r)}
    rft_valid_ids = {sample_id(r) for r in rft_valid if sample_id(r)}
    excluded_train_replay_ids = rft_train_ids | rft_valid_ids

    replay_train_pool = [
        r for r in eligible_sft_replay_rows(read_jsonl(args.sft_replay_jsonl))
        if sample_id(r) not in excluded_train_replay_ids
    ]
    replay_valid_pool = [
        r for r in eligible_sft_replay_rows(read_jsonl(args.sft_replay_valid_jsonl))
        if sample_id(r) not in rft_valid_ids
    ]
    rng = random.Random(args.seed)
    rng.shuffle(replay_train_pool)
    rng.shuffle(replay_valid_pool)
    replay_train = replay_train_pool[: args.sft_replay_train_count]
    replay_valid = replay_valid_pool[: args.sft_replay_valid_count]
    rft_mixed_train = list(rft_train) + replay_train
    rft_mixed_valid = list(rft_valid) + replay_valid
    rng.shuffle(rft_mixed_train)
    rng.shuffle(rft_mixed_valid)

    write_jsonl(pools_dir / "pool_a_incorrect_refcopy_negative.jsonl", pool_a)
    write_jsonl(pools_dir / "pool_b_incorrect_nonref_positive.jsonl", pool_b)
    write_jsonl(pools_dir / "pool_c_incorrect_hard.jsonl", pool_c)
    write_jsonl(pools_dir / "pool_d_high_quality_preservation.jsonl", pool_d)
    write_jsonl(pools_dir / "pool_e_correct_preservation.jsonl", pool_e)
    write_jsonl(args.output_dir / "dpo_pairs.jsonl", dpo_rows)
    write_jsonl(args.output_dir / "train_dpo_pairs.jsonl", dpo_train)
    write_jsonl(args.output_dir / "valid_dpo_pairs.jsonl", dpo_valid)
    write_jsonl(args.output_dir / "rft_positive_train.jsonl", rft_train)
    write_jsonl(args.output_dir / "rft_positive_valid.jsonl", rft_valid)
    write_jsonl(args.output_dir / "rft_targeted_all.jsonl", rft_rows)
    write_jsonl(args.output_dir / "sft_replay_train.jsonl", replay_train)
    write_jsonl(args.output_dir / "sft_replay_valid.jsonl", replay_valid)
    write_jsonl(args.output_dir / "rft_mixed_train.jsonl", rft_mixed_train)
    write_jsonl(args.output_dir / "rft_mixed_valid.jsonl", rft_mixed_valid)
    write_jsonl(args.output_dir / "smoke_train_dpo_pairs.jsonl", dpo_train[: min(32, len(dpo_train))])
    write_jsonl(args.output_dir / "smoke_valid_dpo_pairs.jsonl", dpo_valid[: min(32, len(dpo_valid))])
    write_jsonl(args.output_dir / "smoke_rft_mixed_train.jsonl", rft_mixed_train[: min(32, len(rft_mixed_train))])
    write_jsonl(args.output_dir / "smoke_rft_mixed_valid.jsonl", rft_mixed_valid[: min(32, len(rft_mixed_valid))])

    scored_out = args.output_dir / "scored_candidates.jsonl"
    if args.copy_scored_candidates:
        shutil.copyfile(args.scored_candidates_jsonl, scored_out)
    elif not scored_out.exists():
        try:
            scored_out.symlink_to(args.scored_candidates_jsonl.resolve())
        except OSError:
            shutil.copyfile(args.scored_candidates_jsonl, scored_out)

    summary = {
        "source_jsonl": str(args.source_jsonl),
        "scored_candidates_jsonl": str(args.scored_candidates_jsonl),
        "sft_replay_jsonl": str(args.sft_replay_jsonl) if args.sft_replay_jsonl else None,
        "output_dir": str(args.output_dir),
        "thresholds": {
            "high_selection": high_selection,
            "hard_qacc": args.hard_qacc_threshold,
            "max_per_kc": args.max_per_kc,
            "min_think_chars": args.min_think_chars,
        },
        "kc_balance": {
            "max_per_kc": args.max_per_kc,
            "before_select_kc": rft_rows_before_kc,
            "after_select_kc": len(rft_rows),
        },
        "source_rows": len(source_rows),
        "scored_rows": len(scored_rows),
        "scored_groups": len(scored_by_id),
        "pool_counts": {
            "A_incorrect_refcopy_negative": len(pool_a),
            "B_incorrect_nonref_positive": len(pool_b),
            "C_incorrect_hard_candidates": len(pool_c),
            "D_high_quality_preservation": len(pool_d),
            "E_correct_preservation": len(pool_e),
        },
        "dpo": {
            "all": summarize_rows(dpo_rows, "targeted_pair_type"),
            "train": summarize_rows(dpo_train, "targeted_pair_type"),
            "valid": summarize_rows(dpo_valid, "targeted_pair_type"),
        },
        "rft": {
            "targeted_all": summarize_rows(rft_rows, "targeted_pool_type"),
            "targeted_train": summarize_rows(rft_train, "targeted_pool_type"),
            "targeted_valid": summarize_rows(rft_valid, "targeted_pool_type"),
            "sft_replay_train": summarize_rows(replay_train, None),
            "sft_replay_valid": summarize_rows(replay_valid, None),
            "mixed_train": summarize_rows(rft_mixed_train, "targeted_pool_type"),
            "mixed_valid": summarize_rows(rft_mixed_valid, "targeted_pool_type"),
        },
        "intended_training_files": {
            "dpo_train": str(args.output_dir / "train_dpo_pairs.jsonl"),
            "dpo_valid": str(args.output_dir / "valid_dpo_pairs.jsonl"),
            "rft_train": str(args.output_dir / "rft_mixed_train.jsonl"),
            "rft_valid": str(args.output_dir / "rft_mixed_valid.jsonl"),
        },
    }
    write_json(args.output_dir / "targeted_v2_summary.json", summary)
    (args.output_dir / "targeted_v2_summary.md").write_text(build_report(summary), encoding="utf-8")
    print(json.dumps(summary["pool_counts"], ensure_ascii=False))
    print(json.dumps({"dpo": summary["dpo"]["all"], "rft_targeted": summary["rft"]["targeted_all"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
