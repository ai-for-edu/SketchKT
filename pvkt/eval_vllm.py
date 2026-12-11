#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
# Isolate compiled-kernel cache from other concurrent experiments.
os.environ.setdefault("TRITON_CACHE_DIR",str(Path(__file__).resolve().parent/"triton_eval_cache"/os.environ.get("CUDA_VISIBLE_DEVICES","unset")))
import json
import re
import time
import math
from typing import Any

from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from vllm.sampling_params import StructuredOutputsParams


ROOT = Path(__file__).resolve().parents[1]

ONE_SHOT_EXAMPLE_USER = """你正在做 PVKT 判题。图片中最终答案区域被遮挡，不能把遮挡框边缘残留当作最终答案。
示例题目：计算 1+1=___。
示例图片可见草稿（文字模拟）：学生先写了“1+1=3”并划掉，随后在旁边重新写“1+1=2”；最终答案框被遮挡。
示例判题顺序：先独立解题得到 2；再读取可见草稿，确认学生修正后的可见结果是 2；最后比较学生可见草稿和正确结果。
请严格只输出三个 XML 标签：<think>...</think>、<student_answer>...</student_answer>、<answer>correct 或 incorrect</answer>。"""

ONE_SHOT_EXAMPLE_ASSISTANT = """<think>独立解题：1+1=2。草稿识别：学生写的是2。比较：学生答案与正确答案一致。</think>
<student_answer>2</student_answer>
<answer>correct</answer>"""

ONE_SHOT_SYSTEM_PROMPT = """你是一个严格的 PVKT 判题器。你必须先依据题目独立求解，再观察图片中的可见草稿、公式、数字、擦改和遮挡位置，然后从草稿过程推断学生答案，最后判断对错。不要只 OCR 最靠近遮挡框的残留笔画；遮挡区域内或边缘残留不能直接当作最终答案。证据不足时要保守。只输出规定 XML 标签；不要输出 Markdown、标题、列表或额外解释；在 </answer> 后立即停止。"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PVKT Qwen3.5-VL checkpoints with vLLM.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-9B")
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--dataset-path", type=Path, default=ROOT / "data/pvkt/test.jsonl")
    parser.add_argument(
        "--reference-mode",
        choices=("trueref", "noref"),
        default="trueref",
        help="Prompt template used when loading flat Hugging Face test.jsonl rows.",
    )
    parser.add_argument("--private-labels-jsonl", type=Path, default=None)
    parser.add_argument("--output-jsonl", type=Path, default=ROOT / "outputs/pvkt_predictions.jsonl")
    parser.add_argument("--metrics-json", type=Path, default=ROOT / "outputs/pvkt_metrics.json")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-pixels", type=int, default=262144)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--disable-lora", action="store_true")
    parser.add_argument("--disable-tower-connector-lora", action="store_true")
    parser.add_argument("--one-shot-format-example", action="store_true")
    parser.add_argument("--structured-xml-regex", action="store_true")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Write an error record for rows that fail request construction/generation instead of aborting.",
    )
    parser.add_argument(
        "--output-index-offset",
        type=int,
        default=0,
        help="Add this offset to the per-output index field; useful for resumed range outputs.",
    )
    return parser.parse_args()


TRUEREF_HEADER = """<image>
You are performing Progressive Verified Knowledge Tracing (PVKT).
The suspected final-answer region in the scratch-work image has been masked.
Based only on the problem, reference answer, knowledge point, and masked scratch-work image, infer the student's final answer and judge whether the student is correct.
Requirements:
1. Use the reference answer as the grading criterion; do not use any hidden student answer or label.
2. Identify the required answer form before judging: fill-in value, multiple blanks, option, expression, interval, unit, or equivalent form.
3. Then OCR the scratch-work image and identify visible formulas, numbers, intermediate results, edits, and likely mistakes.
4. Infer the student final answer from the visible scratch process, then compare it with the reference answer.
5. Do not assume you already know the student actual answer, reference answer, or correctness label.
6. Do not mention hidden labels, hidden student answers, or private metadata.
7. Output exactly three XML tags: <think>...</think>, <student_answer>...</student_answer>, and <answer>...</answer>.
8. <student_answer> should contain only the predicted student final answer, with no explanation.
9. <answer> must contain only correct or incorrect."""

NOREF_HEADER = """<image>
You are performing Progressive Verified Knowledge Tracing (PVKT).
The suspected final-answer region in the scratch-work image has been masked.
Based only on the problem, knowledge point, and masked scratch-work image, infer the student's final answer and judge whether the student is correct.
Requirements:
1. Solve the problem independently to establish the grading criterion; do not use any hidden student answer or label.
2. Identify the required answer form before judging: fill-in value, multiple blanks, option, expression, interval, unit, or equivalent form.
3. Then OCR the scratch-work image and identify visible formulas, numbers, intermediate results, edits, and likely mistakes.
4. Infer the student final answer from the visible scratch process, then compare it with the independent solution.
5. Do not assume you already know the student actual answer, reference answer, or correctness label.
6. Do not mention hidden labels, hidden student answers, or private metadata.
7. Output exactly three XML tags: <think>...</think>, <student_answer>...</student_answer>, and <answer>...</answer>.
8. <student_answer> should contain only the predicted student final answer, with no explanation.
9. <answer> must contain only correct or incorrect."""


def _resolve_hf_image(raw_path: str, dataset_dir: Path) -> str:
    p = Path(raw_path)
    if p.is_absolute():
        return str(p)
    for base in (dataset_dir, dataset_dir.parent, dataset_dir.parent.parent, ROOT):
        cand = (base / p).resolve()
        if cand.exists():
            return str(cand)
    return str((dataset_dir / p).resolve())


def normalize_hf_row(
    row: dict[str, Any],
    dataset_dir: Path,
    idx: int,
    reference_mode: str = "trueref",
) -> dict[str, Any]:
    if "messages" in row:
        return row
    header = TRUEREF_HEADER if reference_mode == "trueref" else NOREF_HEADER
    lines = [header]
    if row.get("question_type"):
        lines.append(f"题型：{row['question_type']}")
    if row.get("answer_type"):
        lines.append(f"答案类型：{row['answer_type']}")
    if row.get("knowledge_concept") or row.get("knowledge_point"):
        lines.append(f"知识点：{row.get('knowledge_concept') or row.get('knowledge_point')}")
    lines.append(f"题目：{row.get('question_text', '')}")
    if reference_mode == "trueref" and row.get("reference_answer") is not None:
        lines.append(f"参考答案：{row['reference_answer']}")
    images = [_resolve_hf_image(str(row["scratch_image"]), dataset_dir)] if row.get("scratch_image") else []
    meta = dict(row.get("metadata") or {})
    if "is_correct" in row and "is_correct" not in meta:
        meta["is_correct"] = int(row["is_correct"])
    if "student_answer" in row and "student_answer_text" not in meta:
        meta["student_answer_text"] = str(row["student_answer"])
    return {
        "id": str(row.get("id") or row.get("interaction_id") or f"pvkt_{idx:04d}"),
        "messages": [{"role": "user", "content": "\n".join(lines)}],
        "images": images,
        "reference_answer": row.get("reference_answer"),
        "metadata": meta,
    }


def load_jsonl(path: Path, limit: int | None, reference_mode: str = "trueref") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    dataset_dir = path.resolve().parent
    with path.open("r", encoding="utf-8") as file:
        for idx, line in enumerate(file):
            if not line.strip():
                continue
            rows.append(normalize_hf_row(json.loads(line), dataset_dir, idx, reference_mode))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def load_private_labels(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            out[str(row.get("id") or row.get("interaction_id") or "")] = row
    return out


def slice_rows(rows: list[dict[str, Any]], start_index: int, end_index: int | None) -> list[dict[str, Any]]:
    safe_start = max(start_index, 0)
    safe_end = end_index if end_index is None or end_index >= safe_start else safe_start
    return rows[safe_start:safe_end]


def normalize_prompt_text(user_content: str) -> str:
    if user_content.startswith("<image>\n"):
        return user_content[len("<image>\n") :]
    return user_content


def build_prompt_text(user_content: str, one_shot_format_example: bool) -> str:
    prompt_text = normalize_prompt_text(user_content)
    if not one_shot_format_example:
        return prompt_text
    fields = {}
    for label in ["题型", "答案类型", "知识点", "题目"]:
        match = re.search(rf"{label}：([^\n]+)", prompt_text)
        if match:
            fields[label] = match.group(1).strip()
    if len(fields) < 4:
        current = prompt_text
    else:
        current = "\n".join(f"{label}：{fields[label]}" for label in ["题型", "答案类型", "知识点", "题目"])
    return (
        "你正在做 Progressive Verified Knowledge Tracing (PVKT)。图片中疑似最终答案区域已经被遮挡。\n"
        "必须按下面顺序判断：\n"
        "1. 先根据题目和知识点独立求解，得到正确结果或答案形式。\n"
        "2. 再仔细观察图片中的可见草稿：公式、数字、单位、多个空位、擦改、划掉内容和最后可见步骤。\n"
        "3. 从可见草稿过程推断学生最终答案；不要只 OCR 最靠近遮挡框的残留笔画。\n"
        "4. 遮挡框内部和边缘残留不能直接当作最终答案；如果可见草稿证据不足，要保守判断。\n"
        "5. 最后比较“可见草稿支持的学生答案”和你的独立解题结果，判断 correct 或 incorrect。\n"
        "不要假设你知道隐藏答案或真实标签；必须依据题目和图片草稿判断。\n"
        "严格只输出三个 XML 标签：<think>...</think>、<student_answer>...</student_answer>、"
        "<answer>correct 或 incorrect</answer>。\n\n"
        f"当前题目：\n{current}"
    )


def extract_answer_text(text: str) -> str | None:
    match = re.search(r"<answer>\s*(correct|incorrect)\s*</answer>", text, flags=re.S)
    return match.group(1) if match else None


def extract_student_answer_text(text: str) -> str | None:
    match = re.search(r"<student_answer>\s*([\s\S]*?)\s*</student_answer>", text, flags=re.S)
    if not match:
        return None
    value = match.group(1).strip()
    return value or None


def extract_think_text(text: str) -> str | None:
    match = re.search(r"<think>\s*([\s\S]*?)\s*</think>", text, flags=re.S)
    if match:
        return match.group(1).strip()
    prefix = text.split("</think>", 1)[0].strip()
    return prefix or None


def normalize_student_answer(text: str | None) -> str:
    value = str(text or "").strip().lower()
    value = re.sub(r"\s+", "", value)
    value = value.replace("，", ",").replace("；", ";").replace("：", ":")
    value = value.replace("（", "(").replace("）", ")")
    value = value.replace("。", "").replace("．", ".")
    return value


def normalize_pred(answer_text: str | None) -> int | None:
    if answer_text == "correct":
        return 1
    if answer_text == "incorrect":
        return 0
    return None


def parse_for_metrics(raw_generation: str) -> str:
    if "<answer>" in raw_generation and "</answer>" not in raw_generation:
        return raw_generation + "</answer>"
    return raw_generation


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float | int]:
    true_positive = sum(1 for gold, pred in zip(y_true, y_pred) if gold == 1 and pred == 1)
    true_negative = sum(1 for gold, pred in zip(y_true, y_pred) if gold == 0 and pred == 0)
    false_positive = sum(1 for gold, pred in zip(y_true, y_pred) if gold == 0 and pred == 1)
    false_negative = sum(1 for gold, pred in zip(y_true, y_pred) if gold == 1 and pred == 0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "tp": true_positive,
        "tn": true_negative,
        "fp": false_positive,
        "fn": false_negative,
        "positive_rate_true": float(sum(y_true) / max(len(y_true), 1)),
        "positive_rate_pred": float(sum(y_pred) / max(len(y_pred), 1)),
    }


def resize_image_for_max_pixels(image: Image.Image, max_pixels: int) -> Image.Image:
    width, height = image.size
    pixels = width * height
    if max_pixels <= 0 or pixels <= max_pixels:
        return image
    scale = math.sqrt(max_pixels / pixels)
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def make_request(
    row: dict[str, Any],
    processor: Any,
    max_pixels: int,
    one_shot_format_example: bool,
    disable_thinking: bool,
) -> dict[str, Any]:
    prompt_text = build_prompt_text(row["messages"][0]["content"], one_shot_format_example)
    if row.get("images"):
        raw_img = Path(row["images"][0])
        image_path = raw_img.resolve() if raw_img.is_absolute() else (ROOT / raw_img).resolve()
    else:
        image_path = None
    if one_shot_format_example and image_path is not None:
        messages = [
            {"role": "system", "content": ONE_SHOT_SYSTEM_PROMPT},
            {"role": "user", "content": ONE_SHOT_EXAMPLE_USER},
            {"role": "assistant", "content": ONE_SHOT_EXAMPLE_ASSISTANT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": f"file://{image_path}"},
                    {"type": "text", "text": prompt_text},
                ],
            },
        ]
    else:
        content = ([{"type": "image", "image": f"file://{image_path}"}] if image_path else [])
        content.append({"type": "text", "text": prompt_text})
        messages = [{"role": "user", "content": content}]
    rendered = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=not disable_thinking,
    )
    if image_path is None:
        return {"prompt": rendered}
    image = resize_image_for_max_pixels(Image.open(image_path).convert("RGB"), max_pixels)
    return {"prompt": rendered, "multi_modal_data": {"image": image}}


def main() -> None:
    args = parse_args()
    # Keep the dataset prompt unchanged across tuned and untuned models.
    if args.disable_lora and "35B" in str(args.base_model):
        args.batch_size = 1
    print(json.dumps({"event": "generation_protocol", "trained_adapter": not args.disable_lora, "one_shot_format_example": args.one_shot_format_example, "structured_xml_regex": args.structured_xml_regex, "batch_size": args.batch_size, "max_tokens": args.max_tokens}), flush=True)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_json.parent.mkdir(parents=True, exist_ok=True)

    rows = slice_rows(
        load_jsonl(args.dataset_path, args.limit, reference_mode=args.reference_mode),
        args.start_index,
        args.end_index,
    )
    private_by_id = load_private_labels(args.private_labels_jsonl)
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)

    llm_kwargs: dict[str, Any] = {
        "model": str(args.base_model),
        "trust_remote_code": True,
        "dtype": "bfloat16",
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "limit_mm_per_prompt": {"image": 1},
        "mm_processor_kwargs": {"max_pixels": args.max_pixels},
        "enable_prefix_caching": True,
        "enforce_eager": args.enforce_eager,
    }
    lora_request = None
    if not args.disable_lora and args.adapter_path:
        llm_kwargs.update(
            {
                "enable_lora": True,
                "max_lora_rank": 16,
                "enable_tower_connector_lora": not args.disable_tower_connector_lora,
            }
        )
        lora_request = LoRARequest("pvkt", 1, str(args.adapter_path))

    llm = LLM(**llm_kwargs)
    structured_outputs = None
    if args.structured_xml_regex:
        regex = (
            r"<student_answer>[^<]{0,160}</student_answer>\n<answer>(correct|incorrect)</answer>"
            if args.disable_thinking
            else r"<think>[^<]{1,700}</think>\n<student_answer>[^<]{0,160}</student_answer>\n<answer>(correct|incorrect)</answer>"
        )
        structured_outputs = StructuredOutputsParams(
            regex=regex
        )

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
        stop=["</answer>"],
        include_stop_str_in_output=True,
        structured_outputs=structured_outputs,
    )

    parsed_answer_ok = 0
    unparseable_verdicts = 0
    parsed_student_answer_ok = 0
    student_answer_exact_ok = 0
    student_answer_gold_count = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    started_at = time.time()

    with args.output_jsonl.open("w", encoding="utf-8") as output_file:
        for batch_start in range(0, len(rows), args.batch_size):
            batch_rows = rows[batch_start : batch_start + args.batch_size]
            request_items: list[tuple[int, dict[str, Any]]] = []
            error_by_offset: dict[int, Exception] = {}
            for offset, row in enumerate(batch_rows):
                try:
                    request_items.append(
                        (
                            offset,
                            make_request(
                                row,
                                processor,
                                args.max_pixels,
                                args.one_shot_format_example,
                                args.disable_thinking,
                            ),
                        )
                    )
                except Exception as exc:
                    if not args.continue_on_error:
                        raise
                    error_by_offset[offset] = exc

            outputs_by_offset: dict[int, Any] = {}
            if request_items:
                request_offsets = [offset for offset, _ in request_items]
                requests = [request for _, request in request_items]
                try:
                    outputs = llm.generate(
                        requests,
                        sampling_params=sampling_params,
                        lora_request=lora_request,
                        use_tqdm=False,
                    )
                    outputs_by_offset = dict(zip(request_offsets, outputs))
                except Exception as exc:
                    if not args.continue_on_error:
                        raise
                    print(
                        json.dumps(
                            {
                                "batch_start": batch_start,
                                "batch_size": len(batch_rows),
                                "error_type": type(exc).__name__,
                                "error_message": str(exc)[:1000],
                                "retry_individual": True,
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
                    for single_offset, request in request_items:
                        try:
                            single_outputs = llm.generate(
                                [request],
                                sampling_params=sampling_params,
                                lora_request=lora_request,
                                use_tqdm=False,
                            )
                            outputs_by_offset[single_offset] = single_outputs[0]
                        except Exception as single_exc:
                            error_by_offset[single_offset] = single_exc

            if batch_start == 0:
                nonempty = sum(bool(o.outputs[0].text) for o in outputs_by_offset.values())
                print(json.dumps({"event": "first_batch_interface_check", "requested": len(batch_rows), "returned": len(outputs_by_offset), "nonempty": nonempty, "inference_errors": len(error_by_offset)}), flush=True)
                if not nonempty and len(error_by_offset) == len(batch_rows):
                    raise RuntimeError("First batch failed entirely at the inference interface; abort rather than score infrastructure failures as model results")

            for offset, row in enumerate(batch_rows):
                index = args.output_index_offset + batch_start + offset
                output = outputs_by_offset.get(offset)
                error = error_by_offset.get(offset)
                raw_generation = output.outputs[0].text if output is not None else ""
                parsed_text = parse_for_metrics(raw_generation)
                answer_text = extract_answer_text(parsed_text)
                student_answer_text = extract_student_answer_text(parsed_text)
                pred = normalize_pred(answer_text)
                private = private_by_id.get(str(row.get("id") or ""))
                gold_value = row.get("metadata", {}).get("is_correct")
                if gold_value is None and private is not None:
                    gold_value = private.get("label")
                gold = int(gold_value) if gold_value is not None else None
                gold_student_answer = row.get("metadata", {}).get("student_answer_text")
                if gold_student_answer is None and private is not None:
                    gold_student_answer = private.get("student_answer_text")

                if answer_text is not None:
                    parsed_answer_ok += 1
                if student_answer_text is not None:
                    parsed_student_answer_ok += 1
                if gold_student_answer:
                    student_answer_gold_count += 1
                    if normalize_student_answer(student_answer_text) == normalize_student_answer(gold_student_answer):
                        student_answer_exact_ok += 1
                if gold is not None:
                    y_true.append(gold)
                    if pred is not None:
                        y_pred.append(pred)
                    else:
                        # Paper Section 5.1: count any unparseable verdict as an error
                        # under the fixed evaluation denominator.
                        unparseable_verdicts += 1
                        y_pred.append(1 - gold)

                record = {
                    "index": index,
                    "id": row["id"],
                    "gold": gold,
                    "pred_correct": pred,
                    "parsed_answer_ok": answer_text is not None,
                    "answer_text": answer_text,
                    "parsed_student_answer_ok": student_answer_text is not None,
                    "student_answer_text": student_answer_text,
                    "gold_student_answer_text": gold_student_answer,
                    "student_answer_exact": (
                        normalize_student_answer(student_answer_text) == normalize_student_answer(gold_student_answer)
                        if gold_student_answer
                        else None
                    ),
                    "think_text": extract_think_text(parsed_text),
                    "raw_generation": raw_generation,
                    "image_path": row["images"][0] if row.get("images") else None,
                }
                if error is not None:
                    record["inference_error"] = {
                        "type": type(error).__name__,
                        "message": str(error)[:1000],
                    }
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_file.flush()

            done = min(batch_start + len(batch_rows), len(rows))
            if done % args.progress_every == 0 or done == len(rows):
                print(
                    json.dumps(
                        {
                            "done": done,
                            "total": len(rows),
                            "parsed_answer_ok": parsed_answer_ok,
                            "parsed_student_answer_ok": parsed_student_answer_ok,
                            "scored": len(y_pred),
                            "elapsed_sec": round(time.time() - started_at, 2),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

    metrics: dict[str, Any] = {
        "dataset_path": str(args.dataset_path),
        "base_model": str(args.base_model),
        "adapter_path": None if args.disable_lora else str(args.adapter_path),
        "num_samples": len(rows),
        "parsed_answer_ok": parsed_answer_ok,
        "unparseable_verdicts": unparseable_verdicts,
        "parsed_answer_ok_rate": parsed_answer_ok / max(len(rows), 1),
        "parsed_student_answer_ok": parsed_student_answer_ok,
        "parsed_student_answer_ok_rate": parsed_student_answer_ok / max(len(rows), 1),
        "student_answer_gold_count": student_answer_gold_count,
        "student_answer_exact_ok": student_answer_exact_ok,
        "student_answer_exact_rate": student_answer_exact_ok / max(student_answer_gold_count, 1),
        "scored_samples": len(y_pred),
        "scored_rate": len(y_pred) / max(len(rows), 1),
        "elapsed_sec": round(time.time() - started_at, 2),
        "batch_size": args.batch_size,
        "max_tokens": args.max_tokens,
        "max_pixels": args.max_pixels,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "one_shot_format_example": args.one_shot_format_example,
        "structured_xml_regex": args.structured_xml_regex,
        "disable_thinking": args.disable_thinking,
    }
    if y_pred:
        metrics.update(compute_metrics(y_true, y_pred))

    args.metrics_json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
