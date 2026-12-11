#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable

from tqdm import tqdm


MASTERY_SIGNAL = ["strong", "partial", "weak", "unknown"]
EVIDENCE_TYPES = ["setup", "formula", "calculation", "transformation", "diagram", "final_answer", "none"]
KC_SOURCE = ["given_kc", "pvkt_inferred_kc", "new_kc"]
UPDATE_DIRECTION = ["increase", "slight_increase", "neutral", "slight_decrease", "decrease", "unknown"]
ERROR_TYPES = [
    "conceptual",
    "calculation",
    "missing_step",
    "misread_question",
    "format",
    "unreadable",
    "unknown",
    "no_error_detected",
]


KC_STATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "pred_correct_from_pvkt": {"type": "boolean"},
        "pred_correct_confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "process_quality": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "overall_evidence_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "error_type": {"type": "string", "enum": ERROR_TYPES},
        "kc_states": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kc": {"type": "string"},
                    "source": {"type": "string", "enum": KC_SOURCE},
                    "mastery_signal": {"type": "string", "enum": MASTERY_SIGNAL},
                    "mastery_level": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "evidence_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "evidence_type": {"type": "string", "enum": EVIDENCE_TYPES},
                    "update_direction": {"type": "string", "enum": UPDATE_DIRECTION},
                    "state_update_value": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                    "should_update_kc_state": {"type": "boolean"},
                    "brief_reason": {"type": "string", "maxLength": 80},
                },
                "required": [
                    "kc",
                    "source",
                    "mastery_signal",
                    "mastery_level",
                    "evidence_strength",
                    "evidence_type",
                    "update_direction",
                    "state_update_value",
                    "should_update_kc_state",
                    "brief_reason",
                ],
                "additionalProperties": False,
            },
            "minItems": 1,
            "maxItems": 3,
        },
        "risk_flags": {
            "type": "object",
            "properties": {
                "low_sketch_evidence": {"type": "boolean"},
                "ambiguous_kc_mapping": {"type": "boolean"},
                "overconfident_without_evidence": {"type": "boolean"},
                "reference_dependency": {"type": "boolean"},
                "answer_region_leakage_risk": {"type": "boolean"},
            },
            "required": [
                "low_sketch_evidence",
                "ambiguous_kc_mapping",
                "overconfident_without_evidence",
                "reference_dependency",
                "answer_region_leakage_risk",
            ],
            "additionalProperties": False,
        },
        "brief_reason": {"type": "string", "maxLength": 120},
    },
    "required": [
        "pred_correct_from_pvkt",
        "pred_correct_confidence",
        "process_quality",
        "overall_evidence_strength",
        "error_type",
        "kc_states",
        "risk_flags",
        "brief_reason",
    ],
    "additionalProperties": False,
}


SYSTEM_PROMPT = """你是一个负责把 PVKT 教师轨迹转成 Knowledge Tracing 特征的标注器。
你的任务不是重新解题，也不是使用真实学生标签，而是阅读 PVKT 的思考过程，判断它从草稿中观察到的证据能怎样更新学生在各个 Knowledge Concept 上的状态。
请只输出一行紧凑 JSON，不要输出 markdown、解释或多余文字。"""


USER_PROMPT_TEMPLATE = """请把下面这个 interaction 的 PVKT 输出标注成 KC state。

标注口径：
1. 主要依据 PVKT thinking 中对草稿过程的观察、公式、计算、中间步骤、错误和不确定性的描述。
2. 已有 KC 可以优先复用；如果 PVKT thinking 明确暴露了更具体或额外的 KC，可以新增。
3. mastery_level 表示本次草稿证据反映的局部掌握程度：0 表示完全不会，0.5 表示部分掌握，1 表示掌握很好。
4. state_update_value 表示这次 interaction 对长期 KC state 的更新方向，范围 [-1, 1]。
5. 如果证据主要来自参考答案或题目先验，而不是草稿过程，请降低 evidence_strength，并设置对应 risk flag。
6. 不要使用 gold label 或隐藏学生答案；这里不会提供真实 label。
7. JSON 字段必须是：
pred_correct_from_pvkt, pred_correct_confidence, process_quality, overall_evidence_strength, error_type,
kc_states, risk_flags, brief_reason。
8. kc_states 中每项字段必须是：
kc, source, mastery_signal, mastery_level, evidence_strength, evidence_type, update_direction,
state_update_value, should_update_kc_state, brief_reason。
9. 枚举值只能使用：
mastery_signal={{strong,partial,weak,unknown}};
source={{given_kc,pvkt_inferred_kc,new_kc}};
evidence_type={{setup,formula,calculation,transformation,diagram,final_answer,none}};
update_direction={{increase,slight_increase,neutral,slight_decrease,decrease,unknown}}。
10. brief_reason 尽量短，每个 KC 最多 40 个中文字符；通常输出 1-3 个 KC 即可。

题目上下文：
{problem_context}

已有 KC：
{known_kcs}

PVKT 预测：
- predicted_student_answer: {pred_student_answer}
- pred_correct_from_pvkt: {pred_correct}

PVKT thinking：
{think_text}
"""


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def save_line(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_done(path: Path, skip_existing: bool) -> set[str]:
    if not skip_existing or not path.exists():
        return set()
    done: set[str] = set()
    for row in iter_jsonl(path):
        if row.get("status") == "success" and row.get("interaction_id"):
            done.add(str(row["interaction_id"]))
    return done


def load_id_filter(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    ids: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
                if isinstance(row, dict):
                    interaction_id = str(row.get("interaction_id") or row.get("id") or "").strip()
                    if interaction_id:
                        ids.add(interaction_id)
                        continue
                elif isinstance(row, (str, int)):
                    ids.add(str(row).strip())
                    continue
            except json.JSONDecodeError:
                pass
            ids.add(text)
    return ids


def trim_text(text: str, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half].rstrip() + " ... " + text[-half:].lstrip()


def extract_problem_context(public_row: dict[str, Any], max_chars: int) -> str:
    pieces: list[str] = []
    for msg in public_row.get("messages") or []:
        if msg.get("role") != "user":
            continue
        content = str(msg.get("content") or "")
        marker = "题型："
        if marker in content:
            content = content[content.index(marker) :]
        pieces.append(content)
        break
    if not pieces:
        metadata = public_row.get("metadata") or {}
        pieces.append(
            "\n".join(
                [
                    f"题型：{metadata.get('question_type', 'unknown')}",
                    f"知识点：{'；'.join(metadata.get('knowledge_texts') or [])}",
                    f"参考答案：{public_row.get('reference_answer', '')}",
                ]
            )
        )
    return trim_text("\n".join(pieces), max_chars)


def load_public_context(path: Path, max_chars: int) -> dict[str, dict[str, Any]]:
    contexts: dict[str, dict[str, Any]] = {}
    for row in tqdm(iter_jsonl(path), desc="load_public_context"):
        interaction_id = str(row.get("id") or row.get("metadata", {}).get("interaction_id") or "")
        if not interaction_id:
            continue
        metadata = row.get("metadata") or {}
        contexts[interaction_id] = {
            "problem_context": extract_problem_context(row, max_chars),
            "metadata": metadata,
            "known_kcs": metadata.get("knowledge_texts") or [],
            "question_id": metadata.get("question_id"),
            "question_type": metadata.get("question_type"),
        }
    return contexts


def make_messages(pred_row: dict[str, Any], public_context: dict[str, Any], args: argparse.Namespace) -> list[dict[str, str]]:
    known_kcs = public_context.get("known_kcs") or []
    think_text = trim_text(str(pred_row.get(args.think_field) or pred_row.get("raw_generation") or ""), args.max_think_chars)
    user_prompt = USER_PROMPT_TEMPLATE.format(
        problem_context=public_context.get("problem_context") or "",
        known_kcs="；".join(str(kc) for kc in known_kcs) if known_kcs else "unknown",
        pred_student_answer=trim_text(str(pred_row.get("student_answer_text") or ""), 240),
        pred_correct=bool(int(pred_row.get("pred_correct") or 0)),
        think_text=think_text,
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]


def apply_chat_template(tokenizer: Any, messages: list[dict[str, str]], enable_thinking: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def iter_pending_rows(
    args: argparse.Namespace,
    public_context: dict[str, dict[str, Any]],
    done: set[str],
    include_ids: set[str] | None,
) -> Iterable[dict[str, Any]]:
    yielded = 0
    for raw_index, pred_row in enumerate(iter_jsonl(args.pvkt_predictions_jsonl)):
        interaction_id = str(pred_row.get("id") or pred_row.get("interaction_id") or "")
        if not interaction_id or interaction_id in done:
            continue
        if include_ids is not None and interaction_id not in include_ids:
            continue
        if raw_index % args.num_shards != args.shard_index:
            continue
        context = public_context.get(interaction_id)
        if context is None:
            continue
        yield {
            "interaction_id": interaction_id,
            "pred_row": pred_row,
            "public_context": context,
            "messages": make_messages(pred_row, context, args),
        }
        yielded += 1
        if args.max_items is not None and yielded >= args.max_items:
            break


def parse_json_payload(text: str) -> Any:
    text = str(text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label PVKT thinking text into KC-state annotations with vLLM.")
    parser.add_argument(
        "--pvkt-predictions-jsonl",
        type=Path,
        default=Path("outputs/pvkt_predictions.jsonl"),
    )
    parser.add_argument(
        "--public-inputs-jsonl",
        type=Path,
        default=Path("data/temporal_pvkt_inputs.jsonl"),
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path("outputs/pvkt_kc_state_labels.jsonl"),
    )
    parser.add_argument("--model-path", type=str, default="Qwen/Qwen3.6-35B-A3B")
    parser.add_argument("--tensor-parallel-size", type=int, default=8)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--think-field", type=str, default="think_text")
    parser.add_argument("--max-think-chars", type=int, default=3600)
    parser.add_argument("--max-context-chars", type=int, default=2200)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument(
        "--include-interaction-id-file",
        type=Path,
        default=None,
        help="Optional text/JSONL file of interaction ids to annotate; omitted means all PVKT predictions.",
    )
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--save-raw-generation", action="store_true")
    parser.add_argument("--save-prompt", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument(
        "--structured-output",
        choices=["schema", "none"],
        default="schema",
        help="Use vLLM JSON-schema constrained decoding, or ask the model to emit plain JSON.",
    )
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--dry-run-prompts",
        action="store_true",
        help="Build and print/write prompts without loading vLLM.",
    )
    parser.add_argument("--dry-run-items", type=int, default=3)
    parser.add_argument("--dry-run-output-jsonl", type=Path, default=None)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must be in [0, num_shards)")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")


def main() -> None:
    args = parse_args()
    validate_args(args)

    done = load_done(args.output_jsonl, args.skip_existing)
    include_ids = load_id_filter(args.include_interaction_id_file)
    public_context = load_public_context(args.public_inputs_jsonl, args.max_context_chars)

    if args.dry_run_prompts:
        preview_count = 0
        for row in iter_pending_rows(args, public_context, done, include_ids):
            preview = {
                "interaction_id": row["interaction_id"],
                "question_id": row["public_context"].get("question_id"),
                "known_kcs": row["public_context"].get("known_kcs"),
                "messages": row["messages"],
            }
            if args.dry_run_output_jsonl is not None:
                save_line(args.dry_run_output_jsonl, preview)
            else:
                print(json.dumps(preview, ensure_ascii=False, indent=2))
            preview_count += 1
            if preview_count >= args.dry_run_items:
                break
        print(json.dumps({"dry_run_prompts": preview_count}, ensure_ascii=False))
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=True,
        enforce_eager=args.enforce_eager,
    )
    sampling_kwargs: dict[str, Any] = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
    }
    if args.structured_output == "schema":
        sampling_kwargs["structured_outputs"] = StructuredOutputsParams(
            json=KC_STATE_SCHEMA,
            disable_additional_properties=True,
        )
    sampling_params = SamplingParams(**sampling_kwargs)

    print(
        json.dumps(
            {
                "pvkt_predictions_jsonl": args.pvkt_predictions_jsonl.as_posix(),
                "public_inputs_jsonl": args.public_inputs_jsonl.as_posix(),
                "output_jsonl": args.output_jsonl.as_posix(),
                "model_path": args.model_path,
                "batch_size": args.batch_size,
                "num_shards": args.num_shards,
                "shard_index": args.shard_index,
                "include_interaction_id_file": args.include_interaction_id_file.as_posix()
                if args.include_interaction_id_file
                else None,
                "include_interaction_ids": len(include_ids) if include_ids is not None else None,
                "done": len(done),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    success = 0
    error = 0
    batch: list[dict[str, Any]] = []

    def flush_batch(rows: list[dict[str, Any]]) -> None:
        nonlocal success, error
        if not rows:
            return
        prompts = [apply_chat_template(tokenizer, row["messages"], args.enable_thinking) for row in rows]
        try:
            outputs = llm.generate(prompts, sampling_params=sampling_params, use_tqdm=False)
        except Exception as exc:  # noqa: BLE001
            for row in rows:
                save_line(
                    args.output_jsonl,
                    {
                        "interaction_id": row["interaction_id"],
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "error_message": str(exc)[:500],
                    },
                )
                error += 1
            return
        for row, output in zip(rows, outputs):
            first_output = output.outputs[0] if output.outputs else None
            text = first_output.text if first_output else ""
            finish_reason = getattr(first_output, "finish_reason", None) if first_output else None
            pred_row = row["pred_row"]
            context = row["public_context"]
            try:
                parsed = parse_json_payload(text)
                save_line(
                    args.output_jsonl,
                    {
                        "interaction_id": row["interaction_id"],
                        "question_id": context.get("question_id"),
                        "question_type": context.get("question_type"),
                        "known_kcs": context.get("known_kcs"),
                        "status": "success",
                        "model_path": args.model_path,
                        "finish_reason": finish_reason,
                        "pvkt_pred_correct": pred_row.get("pred_correct"),
                        "pvkt_pred_student_answer": pred_row.get("student_answer_text"),
                        "parsed": parsed,
                        **({"raw_generation": text} if args.save_raw_generation else {}),
                        **({"prompt_messages": row["messages"]} if args.save_prompt else {}),
                    },
                )
                success += 1
            except Exception as exc:  # noqa: BLE001
                save_line(
                    args.output_jsonl,
                    {
                        "interaction_id": row["interaction_id"],
                        "question_id": context.get("question_id"),
                        "status": "error",
                        "model_path": args.model_path,
                        "finish_reason": finish_reason,
                        "raw_generation": text,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc)[:500],
                    },
                )
                error += 1

    for row in tqdm(iter_pending_rows(args, public_context, done, include_ids), desc="pvkt_think_kc_state_labeling"):
        batch.append(row)
        if len(batch) >= args.batch_size:
            flush_batch(batch)
            batch = []
    flush_batch(batch)

    summary = {
        "pvkt_predictions_jsonl": args.pvkt_predictions_jsonl.as_posix(),
        "public_inputs_jsonl": args.public_inputs_jsonl.as_posix(),
        "output_jsonl": args.output_jsonl.as_posix(),
        "model_path": args.model_path,
        "success": success,
        "error": error,
        "processed": success + error,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "include_interaction_id_file": args.include_interaction_id_file.as_posix()
        if args.include_interaction_id_file
        else None,
        "include_interaction_ids": len(include_ids) if include_ids is not None else None,
    }
    write_json(args.output_jsonl.with_suffix(".summary.json"), summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
