#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tkt.export_baselines import (  # noqa: E402
    SPLITS,
    build_export_rows,
    load_selected_keys,
    primary_concept,
    selected_indices_for_sample,
    write_akt_pid,
    write_generic,
    write_jsonl,
    write_pykt,
)


DEFAULT_DATASET_DIR = Path("data/temporal")
DEFAULT_PVKT4_FEATURE_DIR = Path("outputs/pvkt4_temporal_features")
DEFAULT_PVKT9_FEATURE_DIR = Path("outputs/pvkt9_temporal_features")
DEFAULT_PVKT9_TEXT_JSONL = Path("outputs/pvkt9_predictions.jsonl")
DEFAULT_QUESTION_EMBED_CACHE = Path("data/cache/clip-vit-base-patch32/question_text_embeddings.pt")
DEFAULT_IMAGE_EMBED_CACHE = Path("data/cache/clip-vit-base-patch32/masked_scratch_image_embeddings.pt")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def step_image_key(step: dict[str, Any]) -> str:
    key = str(step.get("scratch_image_path") or step.get("scratch_local_path") or "").strip()
    if key.startswith("images/"):
        return f"dataset_combined/{key}"
    return key


def load_pvkt_text_map(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(path)
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row.get("id") or row.get("interaction_id") or "").strip()
            if key:
                out[key] = row
    return out


def build_feature_sidecar_rows(
    *,
    dataset_dir: Path,
    selected_root: Path,
    limit_per_split: int | None,
    splits: tuple[str, ...] = SPLITS,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    invalid_splits = set(splits) - set(SPLITS)
    if invalid_splits:
        raise ValueError(f"Unsupported splits: {sorted(invalid_splits)}")
    rows_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    global_question_ids: set[str] = set()
    global_image_keys: set[str] = set()
    global_think_ids: set[str] = set()
    state_keys_by_split: dict[str, set[tuple[str, int]]] = {split: set() for split in SPLITS}
    split_stats: dict[str, dict[str, Any]] = {}

    for split in splits:
        selected = load_selected_keys(selected_root / split / "selected_target_keys.jsonl")
        sequence_path = dataset_dir / f"{split}_sequences.jsonl"
        exported = 0
        split_question_ids: set[str] = set()
        split_image_keys: set[str] = set()
        split_think_ids: set[str] = set()

        with sequence_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                sample = json.loads(line)
                sequence_id = str(sample.get("sequence_id") or "")
                source_window_start = int(sample.get("window_start", 0) or 0)
                source_sequence = list(sample.get("sequence") or [])
                for source_target_index, history_start_index in selected_indices_for_sample(
                    sample=sample,
                    selected=selected,
                ):
                    seq = source_sequence[history_start_index : source_target_index + 1]
                    if len(seq) < 2:
                        continue
                    row_index = len(rows_by_split[split])
                    target_index = len(seq) - 1
                    window_start = source_window_start + history_start_index
                    step_question_ids = [str(step.get("question_id") or "") for step in seq]
                    step_interaction_ids = [str(step.get("interaction_id") or "") for step in seq]
                    step_question_types = [str(step.get("question_type") or "unknown") for step in seq]
                    step_primary_kcs = [primary_concept(step) for step in seq]
                    # Strictly exclude target-step sketch and sketch-derived features (i < t only)
                    # to guarantee zero target-side visual leakage (Paper Section 4.3.3).
                    step_image_keys = [step_image_key(step) for step in seq]
                    step_image_keys[target_index] = ""
                    step_think_interaction_ids = list(step_interaction_ids)
                    step_think_interaction_ids[target_index] = ""
                    step_global_indices = [window_start + idx for idx in range(len(seq))]
                    state_lookup_history_global_indices: list[int | None] = [None] + [
                        source_window_start + history_start_index + idx - 1 for idx in range(1, len(seq))
                    ]
                    state_lookup_history_indices: list[int | None] = [None] + [
                        history_start_index + idx - 1 for idx in range(1, len(seq))
                    ]
                    state_lookup_history_indices[target_index] = None
                    state_lookup_history_global_indices[target_index] = None
                    target = seq[target_index]
                    row = {
                        "split": split,
                        "row_index": row_index,
                        "uid": str(sample.get("user_id") or sample.get("sequence_id") or ""),
                        "sequence_id": sequence_id,
                        "window_start": window_start,
                        "source_window_start": source_window_start,
                        "history_start_index": history_start_index,
                        "source_target_index": source_target_index,
                        "target_index": target_index,
                        "target_global_index": source_window_start + source_target_index,
                        "target_interaction_id": str(target.get("interaction_id") or ""),
                        "target_question_id": str(target.get("question_id") or ""),
                        "selected_step_index": target_index,
                        "selected_prediction_index": target_index - 1,
                        "seq_len": len(seq),
                        "strict_target_scratch_missing": True,
                        "image_control_mode": "strict_target_scratch_missing",
                        "step_global_indices": step_global_indices,
                        "step_question_ids": step_question_ids,
                        "step_interaction_ids": step_interaction_ids,
                        "step_think_interaction_ids": step_think_interaction_ids,
                        "step_question_types": step_question_types,
                        "step_primary_kcs": step_primary_kcs,
                        "step_image_keys": step_image_keys,
                        "step_responses": [int(step.get("is_correct") or 0) for step in seq],
                        "state_lookup_history_indices": state_lookup_history_indices,
                        "state_lookup_history_global_indices": state_lookup_history_global_indices,
                    }
                    rows_by_split[split].append(row)
                    exported += 1

                    for qid in step_question_ids:
                        if qid:
                            global_question_ids.add(qid)
                            split_question_ids.add(qid)
                    for image_key in step_image_keys:
                        if image_key:
                            global_image_keys.add(image_key)
                            split_image_keys.add(image_key)
                    for interaction_id in step_think_interaction_ids:
                        if interaction_id:
                            global_think_ids.add(interaction_id)
                            split_think_ids.add(interaction_id)
                    for state_idx in state_lookup_history_indices[1:]:
                        if state_idx is not None:
                            state_keys_by_split[split].add((sequence_id, int(state_idx)))

                    if limit_per_split is not None and exported >= limit_per_split:
                        break
                if limit_per_split is not None and exported >= limit_per_split:
                    break

        split_stats[split] = {
            "rows": len(rows_by_split[split]),
            "unique_question_ids": len(split_question_ids),
            "unique_image_keys": len(split_image_keys),
            "unique_think_interaction_ids": len(split_think_ids),
            "expected_state_rows": len(state_keys_by_split[split]),
        }

    wanted = {
        "question_ids": global_question_ids,
        "image_keys": global_image_keys,
        "think_interaction_ids": global_think_ids,
        "state_keys_by_split": state_keys_by_split,
        "split_stats": split_stats,
    }
    return rows_by_split, wanted


def validate_alignment(
    generic_rows_by_split: dict[str, list[dict[str, Any]]],
    sidecar_rows_by_split: dict[str, list[dict[str, Any]]],
) -> None:
    for split in SPLITS:
        generic_rows = generic_rows_by_split[split]
        sidecar_rows = sidecar_rows_by_split[split]
        if len(generic_rows) != len(sidecar_rows):
            raise ValueError(f"{split}: generic rows={len(generic_rows)} != sidecar rows={len(sidecar_rows)}")
        for idx, (generic_row, sidecar_row) in enumerate(zip(generic_rows, sidecar_rows)):
            if sidecar_row["row_index"] != idx:
                raise ValueError(f"{split}: row_index mismatch at {idx}")
            seq_len = len(sidecar_row["step_question_ids"])
            if generic_row["target_question_id"] != sidecar_row["target_question_id"]:
                raise ValueError(f"{split}: target_question_id mismatch at row {idx}")
            if generic_row["target_interaction_id"] != sidecar_row["target_interaction_id"]:
                raise ValueError(f"{split}: target_interaction_id mismatch at row {idx}")
            if generic_row["target_index"] != sidecar_row["target_index"]:
                raise ValueError(f"{split}: target_index mismatch at row {idx}")
            if seq_len != len(generic_row["questions"]):
                raise ValueError(f"{split}: seq_len mismatch at row {idx}")
            if sidecar_row["selected_prediction_index"] != seq_len - 2:
                raise ValueError(f"{split}: selected_prediction_index mismatch at row {idx}")


def filter_embedding_cache(
    *,
    cache_path: Path | None,
    wanted_keys: set[str],
    output_path: Path,
) -> dict[str, Any]:
    if cache_path is None:
        return {
            "enabled": False,
            "source_cache": None,
            "output_cache": None,
            "wanted_keys": len(wanted_keys),
            "matched_keys": 0,
            "missing_keys": len(wanted_keys),
        }
    if not cache_path.exists():
        raise FileNotFoundError(cache_path)
    obj = torch.load(cache_path, map_location="cpu")
    keys = [str(key) for key in obj.get("keys", [])]
    embeddings = obj.get("embeddings")
    if embeddings is None or not keys:
        raise ValueError(f"Invalid embedding cache: {cache_path}")
    key_to_idx = {key: idx for idx, key in enumerate(keys)}
    matched_keys = sorted(key for key in wanted_keys if key in key_to_idx)
    indices = [key_to_idx[key] for key in matched_keys]
    filtered_embeddings = embeddings[indices].clone() if indices else embeddings[:0].clone()
    payload = {
        "keys": matched_keys,
        "embeddings": filtered_embeddings,
        "dim": int(obj.get("dim") or embeddings.shape[-1]),
        "source": obj.get("source"),
        "model": obj.get("model"),
        "original_cache": cache_path.as_posix(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    return {
        "enabled": True,
        "source_cache": cache_path.as_posix(),
        "output_cache": output_path.as_posix(),
        "wanted_keys": len(wanted_keys),
        "matched_keys": len(matched_keys),
        "missing_keys": len(wanted_keys) - len(matched_keys),
        "dim": int(payload["dim"]),
        "model": payload.get("model"),
    }


def filter_pvkt_feature_dir(
    *,
    input_dir: Path | None,
    expected_keys_by_split: dict[str, set[tuple[str, int]]],
    output_dir: Path,
) -> dict[str, Any]:
    if input_dir is None:
        return {
            "enabled": False,
            "source_dir": None,
            "output_dir": None,
            "splits": {split: {"wanted_rows": len(keys), "matched_rows": 0, "missing_rows": len(keys)} for split, keys in expected_keys_by_split.items()},
        }
    if not input_dir.exists():
        raise FileNotFoundError(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_stats: dict[str, dict[str, int]] = {}
    for split, expected_keys in expected_keys_by_split.items():
        remaining = set(expected_keys)
        rows: list[dict[str, Any]] = []
        input_path = input_dir / f"{split}_pvkt_feedback_features.jsonl"
        if not input_path.exists():
            raise FileNotFoundError(input_path)
        if remaining:
            with input_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    key = (str(row.get("sequence_id") or ""), int(row.get("history_index", 0)))
                    if key not in remaining:
                        continue
                    rows.append(row)
                    remaining.remove(key)
                    if not remaining:
                        break
        output_path = output_dir / f"{split}_pvkt_feedback_features.jsonl"
        write_jsonl(output_path, rows)
        split_stats[split] = {
            "wanted_rows": len(expected_keys),
            "matched_rows": len(rows),
            "missing_rows": len(remaining),
        }
    return {
        "enabled": True,
        "source_dir": input_dir.as_posix(),
        "output_dir": output_dir.as_posix(),
        "splits": split_stats,
    }


def filter_think_text_jsonl(
    *,
    input_path: Path | None,
    wanted_interaction_ids: set[str],
    output_path: Path,
) -> dict[str, Any]:
    if input_path is None:
        return {
            "enabled": False,
            "source_jsonl": None,
            "output_jsonl": None,
            "wanted_rows": len(wanted_interaction_ids),
            "matched_rows": 0,
            "missing_rows": len(wanted_interaction_ids),
        }
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    remaining = set(wanted_interaction_ids)
    rows: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row.get("id") or row.get("interaction_id") or "").strip()
            if key not in remaining:
                continue
            rows.append(row)
            remaining.remove(key)
            if not remaining:
                break
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_path, rows)
    return {
        "enabled": True,
        "source_jsonl": input_path.as_posix(),
        "output_jsonl": output_path.as_posix(),
        "wanted_rows": len(wanted_interaction_ids),
        "matched_rows": len(rows),
        "missing_rows": len(remaining),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export selected SketchKT subset for pyKT feature-adapter experiments."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--selected-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--limit-per-split", type=int, default=None)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SPLITS,
        default=list(SPLITS),
        help="Use train valid during subset discovery so no test source row is read or materialized.",
    )
    parser.add_argument("--question-embed-cache", type=Path, default=DEFAULT_QUESTION_EMBED_CACHE)
    parser.add_argument("--image-embed-cache", type=Path, default=DEFAULT_IMAGE_EMBED_CACHE)
    parser.add_argument("--pvkt4-feature-dir", type=Path, default=DEFAULT_PVKT4_FEATURE_DIR)
    parser.add_argument("--pvkt9-feature-dir", type=Path, default=DEFAULT_PVKT9_FEATURE_DIR)
    parser.add_argument("--pvkt9-text-jsonl", type=Path, default=DEFAULT_PVKT9_TEXT_JSONL)
    parser.add_argument("--disable-question-embed-cache", action="store_true")
    parser.add_argument("--disable-image-embed-cache", action="store_true")
    parser.add_argument("--disable-pvkt4-feature-dir", action="store_true")
    parser.add_argument("--disable-pvkt9-feature-dir", action="store_true")
    parser.add_argument("--disable-pvkt9-text-jsonl", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected_splits = tuple(args.splits)
    if "train" not in selected_splits or "valid" not in selected_splits:
        raise ValueError("pyKT exports require both train and valid splits")
    generic_rows_by_split, qmap, cmap, export_stats = build_export_rows(
        dataset_dir=args.dataset_dir,
        selected_root=args.selected_root,
        limit_per_split=args.limit_per_split,
        splits=selected_splits,
    )
    sidecar_rows_by_split, wanted = build_feature_sidecar_rows(
        dataset_dir=args.dataset_dir,
        selected_root=args.selected_root,
        limit_per_split=args.limit_per_split,
        splits=selected_splits,
    )
    validate_alignment(generic_rows_by_split, sidecar_rows_by_split)

    args.output_root.mkdir(parents=True, exist_ok=True)
    write_generic(args.output_root, generic_rows_by_split)
    write_pykt(args.output_root, generic_rows_by_split, num_q=len(qmap.value_to_id) + 1, num_c=len(cmap.value_to_id) + 1)
    write_akt_pid(args.output_root, generic_rows_by_split)
    write_json(
        args.output_root / "question_id_map.json",
        dict(sorted(qmap.to_jsonable().items(), key=lambda item: item[1])),
    )
    write_json(
        args.output_root / "concept_id_map.json",
        dict(sorted(cmap.to_jsonable().items(), key=lambda item: item[1])),
    )

    sidecar_root = args.output_root / "feature_sidecars"
    sidecar_root.mkdir(parents=True, exist_ok=True)
    for split, rows in sidecar_rows_by_split.items():
        write_jsonl(sidecar_root / f"{split}_rows.jsonl", rows)

    question_cache_stats = filter_embedding_cache(
        cache_path=None if args.disable_question_embed_cache else args.question_embed_cache,
        wanted_keys=set(wanted["question_ids"]),
        output_path=sidecar_root / "question_text_embeddings_selected.pt",
    )
    image_cache_stats = filter_embedding_cache(
        cache_path=None if args.disable_image_embed_cache else args.image_embed_cache,
        wanted_keys=set(wanted["image_keys"]),
        output_path=sidecar_root / "masked_scratch_image_embeddings_selected.pt",
    )
    pvkt4_stats = filter_pvkt_feature_dir(
        input_dir=None if args.disable_pvkt4_feature_dir else args.pvkt4_feature_dir,
        expected_keys_by_split=wanted["state_keys_by_split"],
        output_dir=sidecar_root / "pvkt4_kc_state",
    )
    pvkt9_stats = filter_pvkt_feature_dir(
        input_dir=None if args.disable_pvkt9_feature_dir else args.pvkt9_feature_dir,
        expected_keys_by_split=wanted["state_keys_by_split"],
        output_dir=sidecar_root / "pvkt9_kc_state",
    )
    think_stats = filter_think_text_jsonl(
        input_path=None if args.disable_pvkt9_text_jsonl else args.pvkt9_text_jsonl,
        wanted_interaction_ids=set(wanted["think_interaction_ids"]),
        output_path=sidecar_root / "pvkt9_think_text_filtered.jsonl",
    )

    metadata = {
        "dataset_dir": args.dataset_dir.as_posix(),
        "selected_root": args.selected_root.as_posix(),
        "output_root": args.output_root.as_posix(),
        "materialized_splits": list(selected_splits),
        "test_materialized": "test" in selected_splits,
        "question_vocab_size_plus_pad": len(qmap.value_to_id) + 1,
        "concept_vocab_size_plus_pad": len(cmap.value_to_id) + 1,
        "formats": ["generic", "pykt", "akt_pid", "feature_sidecars"],
        "base_export": export_stats,
        "feature_sidecars": {
            "row_files": {split: (sidecar_root / f"{split}_rows.jsonl").as_posix() for split in SPLITS},
            "question_embedding_cache": question_cache_stats.get("output_cache"),
            "image_embedding_cache": image_cache_stats.get("output_cache"),
            "pvkt4_feature_dir": pvkt4_stats.get("output_dir"),
            "pvkt9_feature_dir": pvkt9_stats.get("output_dir"),
            "pvkt9_think_text_jsonl": think_stats.get("output_jsonl"),
        },
        "coverage": {
            "row_sidecars": wanted["split_stats"],
            "question_text_embeddings": question_cache_stats,
            "image_embeddings": image_cache_stats,
            "pvkt4_kc_state": pvkt4_stats,
            "pvkt9_kc_state": pvkt9_stats,
            "pvkt9_think_text": think_stats,
        },
    }
    write_json(sidecar_root / "metadata.json", metadata)
    write_json(args.output_root / "metadata.json", metadata)
    print(json.dumps(metadata, ensure_ascii=False))


if __name__ == "__main__":
    main()
