#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pvkt.eval_vllm import ROOT, load_jsonl, make_request, slice_rows
from pvkt.rft_verifier import PVKTLogicCleanFinal


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample K PVKT trajectories per interaction for evidence-aware RFT."
    )
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-9B")
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--dataset-path", type=Path, default=ROOT / "data/pvkt/rft_pool.jsonl")
    parser.add_argument(
        "--reference-mode",
        choices=("trueref", "noref"),
        default="trueref",
        help="Prompt reference setting: include (trueref) or omit (noref) the reference answer.",
    )
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--candidates-jsonl", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-generations", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tensor-parallel-size", type=int, default=4)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.7)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-pixels", type=int, default=262144)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--min-reward", type=float, default=0.0)
    parser.add_argument("--disable-lora", action="store_true")
    parser.add_argument("--disable-tower-connector-lora", action="store_true")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--progress-every", type=int, default=100)
    return parser.parse_args()


def gold_label(row: dict[str, Any]) -> str:
    value = row.get("metadata", {}).get("is_correct")
    if value is None:
        return "unknown"
    return "correct" if int(value) == 1 else "incorrect"


def make_sft_row(row: dict[str, Any], completion: str, reward: float, candidate_index: int) -> dict[str, Any]:
    metadata = dict(row.get("metadata") or {})
    metadata.update(
        {
            "task": "pvkt_rft_rejection_sampling",
            "rft_reward": reward,
            "rft_candidate_index": candidate_index,
            "rft_source_dataset": "pvkt_rft_pool",
        }
    )
    return {
        "id": row["id"],
        "messages": [row["messages"][0], {"role": "assistant", "content": completion}],
        "images": row.get("images") or [],
        "metadata": metadata,
    }


def main() -> None:
    args = parse_args()
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.candidates_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)

    rows = slice_rows(
        load_jsonl(args.dataset_path, args.limit, reference_mode=args.reference_mode),
        args.start_index,
        args.end_index,
    )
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
    sampling_params = SamplingParams(
        n=args.num_generations,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
        stop=["</answer>"],
        include_stop_str_in_output=True,
    )
    reward_fn = PVKTLogicCleanFinal()

    total = 0
    selected = 0
    pass_at_any = 0
    selected_by_label = {"correct": 0, "incorrect": 0, "unknown": 0}
    total_by_label = {"correct": 0, "incorrect": 0, "unknown": 0}
    reward_means: list[float] = []
    reward_stds: list[float] = []
    started_at = time.time()

    with args.output_jsonl.open("w", encoding="utf-8") as selected_file, args.candidates_jsonl.open(
        "w", encoding="utf-8"
    ) as candidates_file:
        for batch_start in range(0, len(rows), args.batch_size):
            batch_rows = rows[batch_start : batch_start + args.batch_size]
            requests = [
                make_request(row, processor, args.max_pixels, False, args.disable_thinking)
                for row in batch_rows
            ]
            outputs = llm.generate(requests, sampling_params=sampling_params, lora_request=lora_request, use_tqdm=False)

            for row, output in zip(batch_rows, outputs):
                total += 1
                label = gold_label(row)
                total_by_label[label] += 1

                completions = [item.text for item in output.outputs]
                rewards = reward_fn(completions, [row.get("solution", "")] * len(completions))
                if rewards:
                    reward_means.append(float(statistics.mean(rewards)))
                    reward_stds.append(float(statistics.pstdev(rewards)))
                if rewards and max(rewards) > args.min_reward:
                    pass_at_any += 1
                    best_index = max(range(len(rewards)), key=lambda i: (rewards[i], -i))
                    best_reward = float(rewards[best_index])
                    selected += 1
                    selected_by_label[label] += 1
                    selected_file.write(
                        json.dumps(
                            make_sft_row(row, completions[best_index], best_reward, best_index),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                candidates_file.write(
                    json.dumps(
                        {
                            "id": row["id"],
                            "gold_label": label,
                            "rewards": rewards,
                            "best_reward": max(rewards) if rewards else None,
                            "selected": bool(rewards and max(rewards) > args.min_reward),
                            "candidates": completions,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            selected_file.flush()
            candidates_file.flush()
            done = min(batch_start + len(batch_rows), len(rows))
            if done % args.progress_every == 0 or done == len(rows):
                print(
                    json.dumps(
                        {
                            "done": done,
                            "total": len(rows),
                            "selected": selected,
                            "pass_at_any": pass_at_any,
                            "elapsed_sec": round(time.time() - started_at, 2),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

    summary = {
        "dataset_path": str(args.dataset_path),
        "base_model": str(args.base_model),
        "adapter_path": None if args.disable_lora else str(args.adapter_path),
        "output_jsonl": str(args.output_jsonl),
        "candidates_jsonl": str(args.candidates_jsonl),
        "num_rows": total,
        "num_generations": args.num_generations,
        "selected": selected,
        "selected_rate": selected / max(total, 1),
        "pass_at_any": pass_at_any,
        "pass_at_any_rate": pass_at_any / max(total, 1),
        "total_by_label": total_by_label,
        "selected_by_label": selected_by_label,
        "selected_rate_by_label": {
            key: selected_by_label[key] / max(total_by_label[key], 1) for key in total_by_label
        },
        "reward_mean_over_prompts": float(statistics.mean(reward_means)) if reward_means else None,
        "reward_std_over_prompts": float(statistics.mean(reward_stds)) if reward_stds else None,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "elapsed_sec": round(time.time() - started_at, 2),
    }
    args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
