#!/usr/bin/env python3
"""
Causal decoder KT baselines.

Two architectures are supported:

1. current_fusion
- At each position t, encode history interactions seq[0..t].
- Query the next interaction seq[t + 1].
- Predict whether the student answers seq[t + 1] correctly.

This is the older hybrid form:
P(R_{t+1} | Q_1, R_1, ..., Q_t, R_t, Q_{t+1}).

2. interleaved_qr
- Build a causal token stream Q_1, [ANS]_1, R_1, Q_2, [ANS]_2, R_2, ...
- Predict R_t only at [ANS]_t (or optionally Q_t) positions.
- R_t tokens contain ground-truth response only after the prediction position, so
  the model can use R_<t as KT evidence without seeing R_t when predicting R_t.

Question embeddings are learned question-id embeddings by default. An optional
lightweight trainable BoW encoder can add question_text features without pulling
in an external sentence-transformer dependency.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tkt.train_factorized_kt import (  # noqa: E402
    STRICT_RESIDUAL_PVKT_FEATURE_SET,
    build_knowledge_vocab,
    build_pvkt_feature_map,
    build_question_vocab,
    collect_filtered_labels,
    compute_pvkt_normalization,
    load_pvkt_feature_rows,
    select_pvkt_feature_keys,
    target_passes_filter,
)
from tkt.train_scratch_profile_kt import (  # noqa: E402
    SequenceWindowDataset,
    Vocabulary,
    evaluate,
    load_jsonl,
    resolve_class_weights,
    save_json,
    select_metric_value,
    set_seed,
    train_one_epoch,
)

try:
    import wandb
except Exception:
    wandb = None


ARCHITECTURES = ("current_fusion", "interleaved_qr", "cross_attention")
CONTENT_MODES = ("response_only", "kc", "qid", "qid_kc", "old_new_kc", "qid_old_new_kc")
TARGET_FILTERS = ("all", "known_kc", "same_kc_history", "known_same_kc_history")
RESPONSE_ENCODINGS = ("embedding", "scalar")
KC_POOLINGS = ("mean", "sum", "attention")
INTERLEAVED_PREDICTION_MODES = ("ans", "ans_scratch", "ans_compact", "question")
QUESTION_TEXT_ENCODERS = ("none", "trainable_bow", "sentence-transformer")
PVKT_TEXT_ENCODERS = ("none", "trainable_bow")
TARGET_SCRATCH_POLICIES = ("history_only", "diagnostic_current")
SCRATCH_FEATURE_MODES = ("real", "missing")
ATTENTION_VARIANTS = ("standard", "step_alibi", "stable_geometry", "step_alibi_stable_geometry")
TOKEN_TYPE_Q = 0
TOKEN_TYPE_R = 1
TOKEN_TYPE_ANS = 2
TOKEN_TYPE_S = 3
TOKEN_TYPE_PAD = 4
TOKEN_TYPE_NAMES = {
    TOKEN_TYPE_Q: "Q",
    TOKEN_TYPE_R: "R",
    TOKEN_TYPE_ANS: "ANS",
    TOKEN_TYPE_S: "S",
    TOKEN_TYPE_PAD: "PAD",
}
PVKT_FEATURE_SETS = (
    "none",
    "coverage",
    "kt_state",
    "kt_pvkt_state",
    "kt_pvkt_delta_state",
    "quality_gated_kt_pvkt_state",
    "residual_quality_gated_kt_pvkt_state",
    STRICT_RESIDUAL_PVKT_FEATURE_SET,
    "raw",
    "evidence",
    "raw_content",
    "evidence_content",
    "kc_state",
    "kc_state_content",
    "full_pvkt9_state",
)
BAD_KC_OVERRIDE_LABELS = {"", "未知知识点", "unknown", "kg_unknown", "kg_missing", "缺失知识点", "空数组", "[]"}


def clean_kc_override_label(label: Any) -> str:
    text = str(label or "").strip()
    text = text.replace("，", "").replace("。", "").replace("；", "")
    return "" if text in BAD_KC_OVERRIDE_LABELS else text


def load_question_kc_override(path: Path | None) -> dict[str, list[str]]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"Question KC override file not found: {path}")
    out: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row.get("question_id") or "").strip()
            if not qid:
                continue
            raw_labels = row.get("final_knowledge_texts") or row.get("knowledge_texts") or []
            labels: list[str] = []
            for label in raw_labels:
                clean = clean_kc_override_label(label)
                if clean and clean not in labels:
                    labels.append(clean)
            if labels:
                out[qid] = labels
    return out


def apply_question_kc_override(
    rows: list[dict[str, Any]],
    override: dict[str, list[str]],
    *,
    mode: str,
) -> dict[str, int]:
    if mode not in {"replace", "append", "separate"}:
        raise ValueError(f"Unsupported question KC override mode: {mode}")
    total_steps = 0
    overridden_steps = 0
    unique_qids: set[str] = set()
    overridden_qids: set[str] = set()
    for row in rows:
        for step in row.get("sequence") or []:
            total_steps += 1
            qid = str(step.get("question_id") or "").strip()
            if qid:
                unique_qids.add(qid)
            labels = override.get(qid)
            if not labels:
                continue
            old_ids = [clean_kc_override_label(x) for x in (step.get("knowledge_ids") or [])]
            old_ids = [x for x in old_ids if x]
            old_texts = [clean_kc_override_label(x) for x in (step.get("knowledge_texts") or [])]
            old_texts = [x for x in old_texts if x]
            if mode == "separate":
                step["old_knowledge_ids"] = old_ids
                step["old_knowledge_texts"] = old_texts
                step["new_knowledge_ids"] = list(labels)
                step["new_knowledge_texts"] = list(labels)
                # Keep merged labels in the standard fields so the shared
                # vocabulary builder can see both old and new KC strings.
                step["knowledge_ids"] = list(dict.fromkeys(old_ids + list(labels)))
                step["knowledge_texts"] = list(dict.fromkeys(old_texts + list(labels)))
            elif mode == "append":
                step["knowledge_ids"] = list(dict.fromkeys(old_ids + list(labels)))
                step["knowledge_texts"] = list(dict.fromkeys(old_texts + list(labels)))
            else:
                step["knowledge_ids"] = list(labels)
                step["knowledge_texts"] = list(labels)
            overridden_steps += 1
            overridden_qids.add(qid)
    return {
        "steps": total_steps,
        "overridden_steps": overridden_steps,
        "missing_steps": total_steps - overridden_steps,
        "unique_qids": len(unique_qids),
        "overridden_unique_qids": len(overridden_qids),
        "missing_unique_qids": len(unique_qids - overridden_qids),
    }


def collect_question_kc_override_target_coverage(
    rows: list[dict[str, Any]],
    override: dict[str, list[str]],
    target_filter: str,
    selected_target_keys: set[SelectedTargetKey] | None,
) -> dict[str, int]:
    total = 0
    overridden = 0
    unique_qids: set[str] = set()
    overridden_qids: set[str] = set()
    for row in rows:
        seq = row.get("sequence") or []
        sequence_id = str(row.get("sequence_id") or "")
        window_start = int(row.get("window_start", 0))
        for t, target in enumerate(seq):
            if not selected_target_passes(
                sequence_id=sequence_id,
                target_index=t,
                target=target,
                history=seq[:t],
                target_filter=target_filter,
                selected_target_keys=selected_target_keys,
                alternate_target_indices=(window_start + t,),
            ):
                continue
            total += 1
            qid = str(target.get("question_id") or "").strip()
            if qid:
                unique_qids.add(qid)
            if qid in override:
                overridden += 1
                overridden_qids.add(qid)
    return {
        "targets": total,
        "overridden_targets": overridden,
        "missing_targets": total - overridden,
        "unique_target_qids": len(unique_qids),
        "overridden_unique_target_qids": len(overridden_qids),
        "missing_unique_target_qids": len(unique_qids - overridden_qids),
    }


def build_question_type_vocab(train_rows: list[dict[str, Any]]) -> Vocabulary:
    qtypes: list[str] = []
    for row in train_rows:
        for step in row.get("sequence", []):
            qtypes.append(str(step.get("question_type") or "unknown"))
    return Vocabulary(qtypes)


def collect_question_type_counts(rows: list[dict[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in rows:
        for step in row.get("sequence", []):
            counts[str(step.get("question_type") or "unknown")] += 1
    return counts


TEXT_TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+")


def tokenize_text(text: str) -> list[str]:
    return [tok.lower() for tok in TEXT_TOKEN_PATTERN.findall(text or "")]


def tokenize_pvkt_text(text: str) -> list[str]:
    """Tokenize PVKT thinking text without pulling in a heavyweight tokenizer."""
    return tokenize_text(text)


def build_question_text_vocab(
    train_rows: list[dict[str, Any]],
    *,
    min_freq: int,
    max_vocab_size: int,
) -> Vocabulary:
    counter: Counter[str] = Counter()
    for row in train_rows:
        for step in row.get("sequence", []):
            counter.update(tokenize_text(str(step.get("question_text") or "")))
    items = [
        token
        for token, count in counter.most_common(max(0, max_vocab_size))
        if count >= min_freq
    ]
    return Vocabulary(items)


def collect_question_text_coverage(rows: list[dict[str, Any]]) -> dict[str, int]:
    total = 0
    matched = 0
    unique_question_ids: set[str] = set()
    matched_question_ids: set[str] = set()
    for row in rows:
        for step in row.get("sequence", []):
            qid = str(step.get("question_id") or "").strip()
            text = str(step.get("question_text") or "").strip()
            total += 1
            if qid:
                unique_question_ids.add(qid)
            if text:
                matched += 1
                if qid:
                    matched_question_ids.add(qid)
    return {
        "steps": total,
        "matched_steps": matched,
        "missing_steps": total - matched,
        "unique_question_ids": len(unique_question_ids),
        "matched_unique_question_ids": len(matched_question_ids),
        "missing_unique_question_ids": len(unique_question_ids - matched_question_ids),
    }


def load_pvkt_text_map(path: Path | None, *, text_field: str, key_field: str) -> dict[str, str]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"PVKT text jsonl not found: {path}")
    out: dict[str, str] = {}
    fields = [text_field] if text_field != "auto" else ["think_text", "raw_generation", "text"]
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row.get(key_field) or row.get("interaction_id") or row.get("id") or "").strip()
            if not key:
                continue
            text = ""
            for field in fields:
                value = row.get(field)
                if isinstance(value, str) and value.strip():
                    text = value.strip()
                    break
            if text:
                out[key] = text
    return out


def build_pvkt_text_vocab(
    train_rows: list[dict[str, Any]],
    text_map: dict[str, str],
    *,
    min_freq: int,
    max_vocab_size: int,
) -> Vocabulary:
    counter: Counter[str] = Counter()
    for row in train_rows:
        for step in row.get("sequence", []):
            interaction_id = str(step.get("interaction_id") or "").strip()
            text = text_map.get(interaction_id)
            if text:
                counter.update(tokenize_pvkt_text(text))
    items = [
        token
        for token, count in counter.most_common(max(0, max_vocab_size))
        if count >= min_freq
    ]
    return Vocabulary(items)


def collect_pvkt_text_coverage(rows: list[dict[str, Any]], text_map: dict[str, str]) -> dict[str, int]:
    total = 0
    matched = 0
    unique_ids: set[str] = set()
    matched_ids: set[str] = set()
    for row in rows:
        for step in row.get("sequence", []):
            interaction_id = str(step.get("interaction_id") or "").strip()
            if not interaction_id:
                continue
            total += 1
            unique_ids.add(interaction_id)
            if interaction_id in text_map:
                matched += 1
                matched_ids.add(interaction_id)
    return {
        "steps": total,
        "matched_steps": matched,
        "missing_steps": total - matched,
        "unique_interaction_ids": len(unique_ids),
        "matched_unique_interaction_ids": len(matched_ids),
        "missing_unique_interaction_ids": len(unique_ids - matched_ids),
    }


SelectedTargetKey = tuple[str, int, str]


def load_selected_target_keys(path: Path | None) -> set[SelectedTargetKey] | None:
    if path is None:
        return None
    keys: set[SelectedTargetKey] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            sequence_id = str(row.get("sequence_id") or "")
            target_index = int(row.get("target_index") if row.get("target_index") is not None else -1)
            interaction_id = str(row.get("target_interaction_id") or "")
            if sequence_id and target_index >= 0 and interaction_id:
                keys.add((sequence_id, target_index, interaction_id))
    return keys


def selected_target_passes(
    *,
    sequence_id: str,
    target_index: int,
    target: dict[str, Any],
    history: Sequence[dict[str, Any]],
    target_filter: str,
    selected_target_keys: set[SelectedTargetKey] | None,
    alternate_target_indices: Sequence[int] = (),
) -> bool:
    if not target_passes_filter(target, history, target_filter):
        return False
    if selected_target_keys is None:
        return True
    interaction_id = str(target.get("interaction_id") or "")
    for idx in (target_index, *alternate_target_indices):
        if (sequence_id, int(idx), interaction_id) in selected_target_keys:
            return True
    return False


def collect_current_fusion_filtered_labels(
    rows: list[dict[str, Any]],
    target_filter: str,
    selected_target_keys: set[SelectedTargetKey] | None = None,
) -> list[int]:
    labels: list[int] = []
    fallback: list[int] = []
    for row in rows:
        seq = row.get("sequence") or []
        sequence_id = str(row.get("sequence_id") or "")
        window_start = int(row.get("window_start", 0))
        for t in range(len(seq) - 1):
            target = seq[t + 1]
            label = int(target.get("is_correct") or 0)
            fallback.append(label)
            if selected_target_passes(
                sequence_id=sequence_id,
                target_index=t + 1,
                target=target,
                history=seq[: t + 1],
                target_filter=target_filter,
                selected_target_keys=selected_target_keys,
                alternate_target_indices=(window_start + t + 1,),
            ):
                labels.append(label)
    return labels or fallback


def collect_interleaved_filtered_labels(
    rows: list[dict[str, Any]],
    target_filter: str,
    selected_target_keys: set[SelectedTargetKey] | None = None,
) -> list[int]:
    labels: list[int] = []
    fallback: list[int] = []
    for row in rows:
        seq = row.get("sequence") or []
        sequence_id = str(row.get("sequence_id") or "")
        window_start = int(row.get("window_start", 0))
        for t, target in enumerate(seq):
            label = int(target.get("is_correct") or 0)
            fallback.append(label)
            if selected_target_passes(
                sequence_id=sequence_id,
                target_index=t,
                target=target,
                history=seq[:t],
                target_filter=target_filter,
                selected_target_keys=selected_target_keys,
                alternate_target_indices=(window_start + t,),
            ):
                labels.append(label)
    return labels or fallback


def collect_expected_feature_keys(rows: list[dict[str, Any]]) -> set[tuple[str, int]]:
    keys: set[tuple[str, int]] = set()
    for row in rows:
        sequence_id = str(row.get("sequence_id") or "")
        if not sequence_id:
            continue
        seq = row.get("sequence") or []
        for history_index in range(max(0, len(seq) - 1)):
            keys.add((sequence_id, history_index))
    return keys


def load_pvkt_feature_rows_for_keys(path: Path, expected_keys: set[tuple[str, int]]) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"PVKT feature file not found: {path}")
    if not expected_keys:
        return []
    remaining = set(expected_keys)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            sequence_id = str(row.get("sequence_id") or "")
            key = (sequence_id, int(row.get("history_index", 0)))
            if key not in remaining:
                continue
            rows.append(row)
            remaining.remove(key)
            if not remaining:
                break
    return rows


def step_image_key(step: dict[str, Any]) -> str:
    """Return the cache key used by the existing CLIP scratch-image cache."""
    key = str(step.get("scratch_image_path") or step.get("scratch_local_path") or "").strip()
    if key.startswith("images/"):
        return f"dataset_combined/{key}"
    return key


def collect_image_keys(rows: list[dict[str, Any]]) -> set[str]:
    keys: set[str] = set()
    for row in rows:
        for step in row.get("sequence") or []:
            key = step_image_key(step)
            if key:
                keys.add(key)
    return keys


def collect_interaction_ids(rows: list[dict[str, Any]]) -> set[str]:
    ids: set[str] = set()
    for row in rows:
        for step in row.get("sequence") or []:
            interaction_id = str(step.get("interaction_id") or "").strip()
            if interaction_id:
                ids.add(interaction_id)
    return ids


def load_image_embedding_maps(
    cache_path: Path | None,
    split_rows: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, dict[str, torch.Tensor]], int, dict[str, dict[str, int]]]:
    maps: dict[str, dict[str, torch.Tensor]] = {"train": {}, "valid": {}, "test": {}}
    coverage: dict[str, dict[str, int]] = {}
    if cache_path is None:
        return maps, 0, coverage
    if not cache_path.exists():
        raise FileNotFoundError(f"Image embedding cache not found: {cache_path}")
    obj = torch.load(cache_path, map_location="cpu")
    keys = [str(key) for key in obj.get("keys", [])]
    embeddings = obj.get("embeddings")
    if embeddings is None or not keys:
        raise ValueError(f"Invalid image embedding cache: {cache_path}")
    dim = int(obj.get("dim") or embeddings.shape[-1])
    key_to_idx = {key: idx for idx, key in enumerate(keys)}
    for split, rows in split_rows.items():
        wanted = collect_image_keys(rows)
        hit = 0
        split_map: dict[str, torch.Tensor] = {}
        for key in wanted:
            idx = key_to_idx.get(key)
            if idx is None:
                continue
            # Keep the cached CLIP vector as the raw feature. The model applies
            # LayerNorm before projection, so no extra offline standardization is needed.
            split_map[key] = embeddings[idx]
            hit += 1
        maps[split] = split_map
        coverage[split] = {
            "unique_image_keys": len(wanted),
            "matched_image_keys": hit,
            "missing_image_keys": len(wanted) - hit,
        }
    return maps, dim, coverage


def load_pvkt_text_embedding_maps(
    cache_path: Path | None,
    split_rows: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, dict[str, torch.Tensor]], int, dict[str, dict[str, int]]]:
    maps: dict[str, dict[str, torch.Tensor]] = {"train": {}, "valid": {}, "test": {}}
    coverage: dict[str, dict[str, int]] = {}
    if cache_path is None:
        return maps, 0, coverage
    if not cache_path.exists():
        raise FileNotFoundError(f"PVKT text embedding cache not found: {cache_path}")
    obj = torch.load(cache_path, map_location="cpu")
    keys = [str(key) for key in obj.get("keys", [])]
    embeddings = obj.get("embeddings")
    if embeddings is None or not keys:
        raise ValueError(f"Invalid PVKT text embedding cache: {cache_path}")
    dim = int(obj.get("dim") or embeddings.shape[-1])
    key_to_idx = {key: index for index, key in enumerate(keys)}
    for split, rows in split_rows.items():
        wanted = collect_interaction_ids(rows)
        mapped: dict[str, torch.Tensor] = {}
        for key in wanted:
            index = key_to_idx.get(key)
            if index is not None:
                mapped[key] = embeddings[index]
        maps[split] = mapped
        coverage[split] = {
            "unique_interaction_ids": len(wanted),
            "matched_interaction_ids": len(mapped),
            "missing_interaction_ids": len(wanted) - len(mapped),
        }
    return maps, dim, coverage


def load_selected_export_rows(
    *,
    generic_path: Path,
    feature_sidecar_path: Path,
    limit: int | None,
) -> list[dict[str, Any]]:
    """Join pyKT's selected prefixes with the same per-step feature sidecar.

    The generic export owns question/concept/response history and the sidecar
    owns exact image, think, question-type, and relative PVKT-state alignment.
    Keeping this join in memory avoids copying a second large selected dataset.
    """
    generic_rows = load_jsonl(generic_path, limit)
    feature_rows = load_jsonl(feature_sidecar_path, limit)
    if len(generic_rows) != len(feature_rows):
        raise ValueError(
            f"Selected export row count mismatch: {generic_path}={len(generic_rows)}, "
            f"{feature_sidecar_path}={len(feature_rows)}"
        )

    converted: list[dict[str, Any]] = []
    for row_index, (generic, feature) in enumerate(zip(generic_rows, feature_rows)):
        sequence_id = str(generic.get("sequence_id") or "")
        if not sequence_id or sequence_id != str(feature.get("sequence_id") or ""):
            raise ValueError(f"Selected export sequence_id mismatch at row {row_index}")
        questions = list(generic.get("questions") or [])
        concepts = list(generic.get("concepts") or [])
        responses = list(generic.get("responses") or [])
        selected_mask = list(generic.get("select_mask") or [])
        seq_len = int(feature.get("seq_len", len(questions)))
        think_interaction_ids = list(feature.get("step_think_interaction_ids") or feature.get("step_interaction_ids") or [])
        fields = {
            "questions": questions,
            "concepts": concepts,
            "responses": responses,
            "select_mask": selected_mask,
            "step_question_ids": list(feature.get("step_question_ids") or []),
            "step_primary_kcs": list(feature.get("step_primary_kcs") or []),
            "step_question_types": list(feature.get("step_question_types") or []),
            "step_image_keys": list(feature.get("step_image_keys") or []),
            "step_interaction_ids": list(feature.get("step_interaction_ids") or []),
            "step_think_interaction_ids": think_interaction_ids,
        }
        bad = [name for name, values in fields.items() if len(values) != seq_len]
        if bad:
            raise ValueError(f"Selected export length mismatch at row {row_index}: {bad}, expected {seq_len}")
        selected_step_index = int(feature.get("selected_step_index", seq_len - 1))
        if selected_step_index < 0 or selected_step_index >= seq_len or selected_mask[selected_step_index] != 1:
            raise ValueError(f"Selected target alignment mismatch at row {row_index}")

        sequence: list[dict[str, Any]] = []
        for step_index in range(seq_len):
            primary_kc = str(fields["step_primary_kcs"][step_index] or "").strip()
            fallback_concept = str(concepts[step_index]) if concepts[step_index] is not None else ""
            sequence.append(
                {
                    "interaction_id": str(
                        fields["step_think_interaction_ids"][step_index]
                        or fields["step_interaction_ids"][step_index]
                        or ""
                    ),
                    "question_id": str(fields["step_question_ids"][step_index] or questions[step_index]),
                    "knowledge_ids": [primary_kc or fallback_concept],
                    "question_type": str(fields["step_question_types"][step_index] or "unknown"),
                    "is_correct": int(responses[step_index]),
                    "scratch_image_path": str(fields["step_image_keys"][step_index] or ""),
                    # Feature-state keys are local to the selected prefix. The
                    # last target has no later selected prediction, so no state
                    # feature is required after its post-prediction S token.
                    "pvkt_state_history_index": step_index if step_index < seq_len - 1 else None,
                }
            )
        converted.append(
            {
                "sequence_id": sequence_id,
                "user_id": str(generic.get("uid") or ""),
                "window_start": int(generic.get("window_start", 0)),
                "sequence": sequence,
                "selected_export": True,
            }
        )
    return converted


class CausalDecoderCollator:
    def __init__(
        self,
        *,
        question_vocab: Vocabulary,
        knowledge_vocab: Vocabulary,
        question_type_vocab: Vocabulary,
        max_knowledge_per_item: int,
        target_filter: str,
        selected_target_keys: set[SelectedTargetKey] | None = None,
        pvkt_feature_map: dict[tuple[str, int], list[float]] | None = None,
        pvkt_feature_keys: Sequence[str] = (),
        pvkt_feature_mean: Sequence[float] = (),
        pvkt_feature_std: Sequence[float] = (),
        image_feature_map: dict[str, torch.Tensor] | None = None,
        image_feature_dim: int = 0,
        pvkt_text_map: dict[str, str] | None = None,
        pvkt_text_vocab: Vocabulary | None = None,
        pvkt_text_max_tokens: int = 0,
        pvkt_text_embedding_map: dict[str, torch.Tensor] | None = None,
        pvkt_text_feature_dim: int = 0,
        question_text_vocab: Vocabulary | None = None,
        question_text_max_tokens: int = 0,
        target_scratch_policy: str = "history_only",
        scratch_feature_mode: str = "real",
    ):
        if target_scratch_policy not in TARGET_SCRATCH_POLICIES:
            raise ValueError(f"Unsupported target_scratch_policy: {target_scratch_policy}")
        self.question_vocab = question_vocab
        self.knowledge_vocab = knowledge_vocab
        self.question_type_vocab = question_type_vocab
        self.max_knowledge_per_item = max_knowledge_per_item
        self.target_filter = target_filter
        self.selected_target_keys = selected_target_keys
        self.pvkt_feature_map = pvkt_feature_map or {}
        self.pvkt_feature_keys = list(pvkt_feature_keys)
        self.pvkt_feature_mean = list(pvkt_feature_mean)
        self.pvkt_feature_std = list(pvkt_feature_std)
        self.image_feature_map = image_feature_map or {}
        self.image_feature_dim = int(image_feature_dim)
        self.pvkt_text_map = pvkt_text_map or {}
        self.pvkt_text_vocab = pvkt_text_vocab
        self.pvkt_text_max_tokens = int(pvkt_text_max_tokens)
        self.pvkt_text_embedding_map = pvkt_text_embedding_map or {}
        self.pvkt_text_feature_dim = int(pvkt_text_feature_dim)
        self.question_text_vocab = question_text_vocab
        self.question_text_max_tokens = int(question_text_max_tokens)
        self.target_scratch_policy = target_scratch_policy
        if scratch_feature_mode not in SCRATCH_FEATURE_MODES:
            raise ValueError(f"Unsupported scratch_feature_mode: {scratch_feature_mode}")
        self.scratch_feature_mode = scratch_feature_mode

    def encode_kcs(self, step: dict[str, Any], field: str = "knowledge_ids") -> list[int]:
        ids = [
            self.knowledge_vocab.encode(str(kc))
            for kc in (step.get(field) or [])[: self.max_knowledge_per_item]
        ]
        if len(ids) < self.max_knowledge_per_item:
            ids.extend([self.knowledge_vocab.pad_id] * (self.max_knowledge_per_item - len(ids)))
        return ids

    def encode_pvkt_text(self, interaction_id: str) -> tuple[list[int], list[bool]]:
        if self.pvkt_text_vocab is None or self.pvkt_text_max_tokens <= 0:
            return [], []
        token_ids = [
            self.pvkt_text_vocab.encode(token)
            for token in tokenize_pvkt_text(self.pvkt_text_map.get(interaction_id, ""))[: self.pvkt_text_max_tokens]
        ]
        mask = [True] * len(token_ids)
        if len(token_ids) < self.pvkt_text_max_tokens:
            pad = self.pvkt_text_vocab.pad_id
            token_ids.extend([pad] * (self.pvkt_text_max_tokens - len(token_ids)))
            mask.extend([False] * (self.pvkt_text_max_tokens - len(mask)))
        return token_ids, mask

    def encode_question_text(self, step: dict[str, Any]) -> tuple[list[int], list[bool]]:
        if self.question_text_vocab is None or self.question_text_max_tokens <= 0:
            return [], []
        token_ids = [
            self.question_text_vocab.encode(token)
            for token in tokenize_text(str(step.get("question_text") or ""))[: self.question_text_max_tokens]
        ]
        mask = [True] * len(token_ids)
        if len(token_ids) < self.question_text_max_tokens:
            pad = self.question_text_vocab.pad_id
            token_ids.extend([pad] * (self.question_text_max_tokens - len(token_ids)))
            mask.extend([False] * (self.question_text_max_tokens - len(mask)))
        return token_ids, mask

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        batch_size = len(batch)
        max_steps = max(len(x["sequence"]) - 1 for x in batch)
        qpad = self.question_vocab.pad_id
        kpad = self.knowledge_vocab.pad_id
        tpad = self.question_type_vocab.pad_id

        hist_qids = torch.full((batch_size, max_steps), qpad, dtype=torch.long)
        hist_kcs = torch.full(
            (batch_size, max_steps, self.max_knowledge_per_item),
            kpad,
            dtype=torch.long,
        )
        hist_old_kcs = torch.full(
            (batch_size, max_steps, self.max_knowledge_per_item),
            kpad,
            dtype=torch.long,
        )
        hist_new_kcs = torch.full(
            (batch_size, max_steps, self.max_knowledge_per_item),
            kpad,
            dtype=torch.long,
        )
        hist_qtypes = torch.full((batch_size, max_steps), tpad, dtype=torch.long)
        hist_resp = torch.zeros((batch_size, max_steps), dtype=torch.long)

        query_qids = torch.full((batch_size, max_steps), qpad, dtype=torch.long)
        query_kcs = torch.full(
            (batch_size, max_steps, self.max_knowledge_per_item),
            kpad,
            dtype=torch.long,
        )
        query_old_kcs = torch.full(
            (batch_size, max_steps, self.max_knowledge_per_item),
            kpad,
            dtype=torch.long,
        )
        query_new_kcs = torch.full(
            (batch_size, max_steps, self.max_knowledge_per_item),
            kpad,
            dtype=torch.long,
        )
        query_qtypes = torch.full((batch_size, max_steps), tpad, dtype=torch.long)

        labels = torch.zeros(batch_size, max_steps, dtype=torch.float32)
        pred_mask = torch.zeros(batch_size, max_steps, dtype=torch.bool)
        loss_mask = torch.zeros(batch_size, max_steps, dtype=torch.bool)
        history_lengths = torch.zeros(batch_size, max_steps, dtype=torch.long)
        pvkt_features = torch.zeros(batch_size, max_steps, len(self.pvkt_feature_keys), dtype=torch.float32)
        pvkt_raw_features = torch.zeros(batch_size, max_steps, len(self.pvkt_feature_keys), dtype=torch.float32)
        image_features = torch.zeros(batch_size, max_steps, self.image_feature_dim, dtype=torch.float32)
        pvkt_text_token_ids = torch.zeros(batch_size, max_steps, self.pvkt_text_max_tokens, dtype=torch.long)
        pvkt_text_attention_mask = torch.zeros(batch_size, max_steps, self.pvkt_text_max_tokens, dtype=torch.bool)
        pvkt_text_features = torch.zeros(batch_size, max_steps, self.pvkt_text_feature_dim, dtype=torch.float32)
        hist_question_text_token_ids = torch.zeros(batch_size, max_steps, self.question_text_max_tokens, dtype=torch.long)
        hist_question_text_attention_mask = torch.zeros(
            batch_size,
            max_steps,
            self.question_text_max_tokens,
            dtype=torch.bool,
        )
        query_question_text_token_ids = torch.zeros(batch_size, max_steps, self.question_text_max_tokens, dtype=torch.long)
        query_question_text_attention_mask = torch.zeros(
            batch_size,
            max_steps,
            self.question_text_max_tokens,
            dtype=torch.bool,
        )
        meta: list[list[dict[str, Any]]] = []

        for bidx, sample in enumerate(batch):
            seq = sample["sequence"]
            window_start = int(sample.get("window_start", 0))
            sequence_id = str(sample.get("sequence_id") or "")
            sample_meta: list[dict[str, Any]] = []
            for t in range(len(seq) - 1):
                hist = seq[t]
                target = seq[t + 1]
                pred_mask[bidx, t] = True
                loss_mask[bidx, t] = selected_target_passes(
                    sequence_id=sequence_id,
                    target_index=t + 1,
                    target=target,
                    history=seq[: t + 1],
                    target_filter=self.target_filter,
                    selected_target_keys=self.selected_target_keys,
                    alternate_target_indices=(window_start + t + 1,),
                )
                labels[bidx, t] = float(int(target.get("is_correct") or 0))
                history_lengths[bidx, t] = window_start + t + 1

                hist_qids[bidx, t] = self.question_vocab.encode(str(hist.get("question_id") or ""))
                hist_kcs[bidx, t] = torch.tensor(self.encode_kcs(hist), dtype=torch.long)
                hist_old_kcs[bidx, t] = torch.tensor(self.encode_kcs(hist, "old_knowledge_ids"), dtype=torch.long)
                hist_new_kcs[bidx, t] = torch.tensor(self.encode_kcs(hist, "new_knowledge_ids"), dtype=torch.long)
                hist_qtypes[bidx, t] = self.question_type_vocab.encode(str(hist.get("question_type") or "unknown"))
                hist_resp[bidx, t] = int(hist.get("is_correct") or 0)

                query_qids[bidx, t] = self.question_vocab.encode(str(target.get("question_id") or ""))
                query_kcs[bidx, t] = torch.tensor(self.encode_kcs(target), dtype=torch.long)
                query_old_kcs[bidx, t] = torch.tensor(self.encode_kcs(target, "old_knowledge_ids"), dtype=torch.long)
                query_new_kcs[bidx, t] = torch.tensor(self.encode_kcs(target, "new_knowledge_ids"), dtype=torch.long)
                query_qtypes[bidx, t] = self.question_type_vocab.encode(str(target.get("question_type") or "unknown"))

                if self.pvkt_feature_keys:
                    key = (sequence_id, window_start + t)
                    raw_features = self.pvkt_feature_map.get(key)
                    if raw_features is not None:
                        pvkt_raw_features[bidx, t] = torch.tensor(raw_features, dtype=torch.float32)
                        values = [
                            (float(value) - float(mean)) / max(1e-6, float(std))
                            for value, mean, std in zip(raw_features, self.pvkt_feature_mean, self.pvkt_feature_std)
                        ]
                        pvkt_features[bidx, t] = torch.tensor(values, dtype=torch.float32)

                if self.image_feature_dim > 0 and self.scratch_feature_mode == "real":
                    scratch_step = hist if self.target_scratch_policy == "history_only" else target
                    image_key = step_image_key(scratch_step)
                    raw_image = self.image_feature_map.get(image_key)
                    if raw_image is not None:
                        image_features[bidx, t] = raw_image.to(dtype=torch.float32)

                if self.pvkt_text_max_tokens > 0 and self.scratch_feature_mode == "real":
                    scratch_step = hist if self.target_scratch_policy == "history_only" else target
                    token_ids, token_mask = self.encode_pvkt_text(str(scratch_step.get("interaction_id") or ""))
                    if token_ids:
                        pvkt_text_token_ids[bidx, t] = torch.tensor(token_ids, dtype=torch.long)
                        pvkt_text_attention_mask[bidx, t] = torch.tensor(token_mask, dtype=torch.bool)

                if self.pvkt_text_feature_dim > 0 and self.scratch_feature_mode == "real":
                    scratch_step = hist if self.target_scratch_policy == "history_only" else target
                    raw_text = self.pvkt_text_embedding_map.get(str(scratch_step.get("interaction_id") or ""))
                    if raw_text is not None:
                        pvkt_text_features[bidx, t] = raw_text.to(dtype=torch.float32)

                if self.question_text_max_tokens > 0:
                    hist_token_ids, hist_token_mask = self.encode_question_text(hist)
                    query_token_ids, query_token_mask = self.encode_question_text(target)
                    if hist_token_ids:
                        hist_question_text_token_ids[bidx, t] = torch.tensor(hist_token_ids, dtype=torch.long)
                        hist_question_text_attention_mask[bidx, t] = torch.tensor(hist_token_mask, dtype=torch.bool)
                    if query_token_ids:
                        query_question_text_token_ids[bidx, t] = torch.tensor(query_token_ids, dtype=torch.long)
                        query_question_text_attention_mask[bidx, t] = torch.tensor(query_token_mask, dtype=torch.bool)

                sample_meta.append(
                    {
                        "sequence_id": sample.get("sequence_id"),
                        "user_id": sample.get("user_id"),
                        "history_index": window_start + t,
                        "target_index": window_start + t + 1,
                        "target_interaction_id": target.get("interaction_id"),
                        "target_question_id": target.get("question_id"),
                        "target_kcs": target.get("knowledge_ids") or [],
                    }
                )
            meta.append(sample_meta)

        return {
            "hist_qids": hist_qids,
            "hist_kcs": hist_kcs,
            "hist_old_kcs": hist_old_kcs,
            "hist_new_kcs": hist_new_kcs,
            "hist_qtypes": hist_qtypes,
            "hist_resp": hist_resp,
            "query_qids": query_qids,
            "query_kcs": query_kcs,
            "query_old_kcs": query_old_kcs,
            "query_new_kcs": query_new_kcs,
            "query_qtypes": query_qtypes,
            "labels": labels,
            "pred_mask": pred_mask,
            "loss_mask": loss_mask,
            "response_loss_mask": loss_mask,
            "history_lengths": history_lengths,
            "pvkt_features": pvkt_features,
            "pvkt_raw_features": pvkt_raw_features,
            "image_features": image_features,
            "pvkt_text_token_ids": pvkt_text_token_ids,
            "pvkt_text_attention_mask": pvkt_text_attention_mask,
            "pvkt_text_features": pvkt_text_features,
            "hist_question_text_token_ids": hist_question_text_token_ids,
            "hist_question_text_attention_mask": hist_question_text_attention_mask,
            "query_question_text_token_ids": query_question_text_token_ids,
            "query_question_text_attention_mask": query_question_text_attention_mask,
            "meta": meta,
        }


class InterleavedQRCollator:
    """Build a no-leakage autoregressive KT stream.

    Default mode uses Q_t, [ANS]_t, R_t. The [ANS]_t token is the prediction
    position for R_t. R_t itself appears later in the causal stream and is only
    available to future predictions. R tokens intentionally carry only response
    evidence plus token type; the paired Q token immediately before it carries
    question/KC/type content, so we avoid duplicating item information.
    """

    def __init__(
        self,
        *,
        question_vocab: Vocabulary,
        knowledge_vocab: Vocabulary,
        question_type_vocab: Vocabulary,
        max_knowledge_per_item: int,
        target_filter: str,
        selected_target_keys: set[SelectedTargetKey] | None = None,
        prediction_mode: str = "ans",
        pvkt_feature_map: dict[tuple[str, int], list[float]] | None = None,
        pvkt_feature_keys: Sequence[str] = (),
        pvkt_feature_mean: Sequence[float] = (),
        pvkt_feature_std: Sequence[float] = (),
        image_feature_map: dict[str, torch.Tensor] | None = None,
        image_feature_dim: int = 0,
        pvkt_text_map: dict[str, str] | None = None,
        pvkt_text_vocab: Vocabulary | None = None,
        pvkt_text_max_tokens: int = 0,
        pvkt_text_embedding_map: dict[str, torch.Tensor] | None = None,
        pvkt_text_feature_dim: int = 0,
        question_text_vocab: Vocabulary | None = None,
        question_text_max_tokens: int = 0,
        target_scratch_policy: str = "history_only",
        scratch_feature_mode: str = "real",
    ):
        if prediction_mode not in INTERLEAVED_PREDICTION_MODES:
            raise ValueError(f"Unsupported prediction_mode: {prediction_mode}")
        if target_scratch_policy not in TARGET_SCRATCH_POLICIES:
            raise ValueError(f"Unsupported target_scratch_policy: {target_scratch_policy}")
        self.question_vocab = question_vocab
        self.knowledge_vocab = knowledge_vocab
        self.question_type_vocab = question_type_vocab
        self.max_knowledge_per_item = max_knowledge_per_item
        self.target_filter = target_filter
        self.selected_target_keys = selected_target_keys
        self.prediction_mode = prediction_mode
        self.tokens_per_step = 4 if prediction_mode == "ans_scratch" else (3 if prediction_mode in {"ans", "ans_compact"} else 2)
        self.pvkt_feature_map = pvkt_feature_map or {}
        self.pvkt_feature_keys = list(pvkt_feature_keys)
        self.pvkt_feature_mean = list(pvkt_feature_mean)
        self.pvkt_feature_std = list(pvkt_feature_std)
        self.image_feature_map = image_feature_map or {}
        self.image_feature_dim = int(image_feature_dim)
        self.pvkt_text_map = pvkt_text_map or {}
        self.pvkt_text_vocab = pvkt_text_vocab
        self.pvkt_text_max_tokens = int(pvkt_text_max_tokens)
        self.pvkt_text_embedding_map = pvkt_text_embedding_map or {}
        self.pvkt_text_feature_dim = int(pvkt_text_feature_dim)
        self.question_text_vocab = question_text_vocab
        self.question_text_max_tokens = int(question_text_max_tokens)
        self.target_scratch_policy = target_scratch_policy
        if scratch_feature_mode not in SCRATCH_FEATURE_MODES:
            raise ValueError(f"Unsupported scratch_feature_mode: {scratch_feature_mode}")
        self.scratch_feature_mode = scratch_feature_mode

    def encode_kcs(self, step: dict[str, Any], field: str = "knowledge_ids") -> list[int]:
        ids = [
            self.knowledge_vocab.encode(str(kc))
            for kc in (step.get(field) or [])[: self.max_knowledge_per_item]
        ]
        if len(ids) < self.max_knowledge_per_item:
            ids.extend([self.knowledge_vocab.pad_id] * (self.max_knowledge_per_item - len(ids)))
        return ids

    def encode_pvkt_text(self, interaction_id: str) -> tuple[list[int], list[bool]]:
        if self.pvkt_text_vocab is None or self.pvkt_text_max_tokens <= 0:
            return [], []
        token_ids = [
            self.pvkt_text_vocab.encode(token)
            for token in tokenize_pvkt_text(self.pvkt_text_map.get(interaction_id, ""))[: self.pvkt_text_max_tokens]
        ]
        mask = [True] * len(token_ids)
        if len(token_ids) < self.pvkt_text_max_tokens:
            pad = self.pvkt_text_vocab.pad_id
            token_ids.extend([pad] * (self.pvkt_text_max_tokens - len(token_ids)))
            mask.extend([False] * (self.pvkt_text_max_tokens - len(mask)))
        return token_ids, mask

    def encode_question_text(self, step: dict[str, Any]) -> tuple[list[int], list[bool]]:
        if self.question_text_vocab is None or self.question_text_max_tokens <= 0:
            return [], []
        token_ids = [
            self.question_text_vocab.encode(token)
            for token in tokenize_text(str(step.get("question_text") or ""))[: self.question_text_max_tokens]
        ]
        mask = [True] * len(token_ids)
        if len(token_ids) < self.question_text_max_tokens:
            pad = self.question_text_vocab.pad_id
            token_ids.extend([pad] * (self.question_text_max_tokens - len(token_ids)))
            mask.extend([False] * (self.question_text_max_tokens - len(mask)))
        return token_ids, mask

    def _token_positions(self, t: int) -> tuple[int, int, int | None, int]:
        base = t * self.tokens_per_step
        if self.prediction_mode == "ans_scratch":
            return base, base + 1, base + 2, base + 3
        if self.prediction_mode in {"ans", "ans_compact"}:
            return base, base + 1, None, base + 2
        return base, base, None, base + 1

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        batch_size = len(batch)
        max_steps = max(len(x["sequence"]) for x in batch)
        max_tokens = max_steps * self.tokens_per_step
        qpad = self.question_vocab.pad_id
        kpad = self.knowledge_vocab.pad_id
        tpad = self.question_type_vocab.pad_id

        token_type_ids = torch.full((batch_size, max_tokens), TOKEN_TYPE_PAD, dtype=torch.long)
        question_ids = torch.full((batch_size, max_tokens), qpad, dtype=torch.long)
        kc_ids = torch.full(
            (batch_size, max_tokens, self.max_knowledge_per_item),
            kpad,
            dtype=torch.long,
        )
        old_kc_ids = torch.full(
            (batch_size, max_tokens, self.max_knowledge_per_item),
            kpad,
            dtype=torch.long,
        )
        new_kc_ids = torch.full(
            (batch_size, max_tokens, self.max_knowledge_per_item),
            kpad,
            dtype=torch.long,
        )
        question_type_ids = torch.full((batch_size, max_tokens), tpad, dtype=torch.long)
        response_ids = torch.zeros((batch_size, max_tokens), dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_tokens), dtype=torch.bool)
        labels = torch.zeros((batch_size, max_tokens), dtype=torch.float32)
        response_loss_mask = torch.zeros((batch_size, max_tokens), dtype=torch.bool)
        history_lengths = torch.zeros((batch_size, max_tokens), dtype=torch.long)
        pvkt_features = torch.zeros(batch_size, max_tokens, len(self.pvkt_feature_keys), dtype=torch.float32)
        pvkt_raw_features = torch.zeros(batch_size, max_tokens, len(self.pvkt_feature_keys), dtype=torch.float32)
        image_features = torch.zeros(batch_size, max_tokens, self.image_feature_dim, dtype=torch.float32)
        pvkt_text_token_ids = torch.zeros(batch_size, max_tokens, self.pvkt_text_max_tokens, dtype=torch.long)
        pvkt_text_attention_mask = torch.zeros(batch_size, max_tokens, self.pvkt_text_max_tokens, dtype=torch.bool)
        pvkt_text_features = torch.zeros(batch_size, max_tokens, self.pvkt_text_feature_dim, dtype=torch.float32)
        question_text_token_ids = torch.zeros(batch_size, max_tokens, self.question_text_max_tokens, dtype=torch.long)
        question_text_attention_mask = torch.zeros(
            batch_size,
            max_tokens,
            self.question_text_max_tokens,
            dtype=torch.bool,
        )
        meta: list[list[dict[str, Any]]] = []

        for bidx, sample in enumerate(batch):
            seq = sample["sequence"]
            window_start = int(sample.get("window_start", 0))
            sequence_id = str(sample.get("sequence_id") or "")
            sample_meta: list[dict[str, Any]] = [{} for _ in range(max_tokens)]
            for t, step in enumerate(seq):
                q_pos, pred_pos, s_pos, r_pos = self._token_positions(t)
                label = float(int(step.get("is_correct") or 0))
                history_len = window_start + t

                token_type_ids[bidx, q_pos] = TOKEN_TYPE_Q
                question_ids[bidx, q_pos] = self.question_vocab.encode(str(step.get("question_id") or ""))
                kc_ids[bidx, q_pos] = torch.tensor(self.encode_kcs(step), dtype=torch.long)
                old_kc_ids[bidx, q_pos] = torch.tensor(self.encode_kcs(step, "old_knowledge_ids"), dtype=torch.long)
                new_kc_ids[bidx, q_pos] = torch.tensor(self.encode_kcs(step, "new_knowledge_ids"), dtype=torch.long)
                question_type_ids[bidx, q_pos] = self.question_type_vocab.encode(
                    str(step.get("question_type") or "unknown")
                )
                attention_mask[bidx, q_pos] = True
                history_lengths[bidx, q_pos] = history_len

                if self.prediction_mode in {"ans", "ans_scratch", "ans_compact"}:
                    token_type_ids[bidx, pred_pos] = TOKEN_TYPE_ANS
                    attention_mask[bidx, pred_pos] = True
                    history_lengths[bidx, pred_pos] = history_len

                labels[bidx, pred_pos] = label
                response_loss_mask[bidx, pred_pos] = selected_target_passes(
                    sequence_id=sequence_id,
                    target_index=t,
                    target=step,
                    history=seq[:t],
                    target_filter=self.target_filter,
                    selected_target_keys=self.selected_target_keys,
                    alternate_target_indices=(window_start + t,),
                )

                if s_pos is not None:
                    token_type_ids[bidx, s_pos] = TOKEN_TYPE_S
                    attention_mask[bidx, s_pos] = True
                    history_lengths[bidx, s_pos] = history_len

                token_type_ids[bidx, r_pos] = TOKEN_TYPE_R
                response_ids[bidx, r_pos] = int(step.get("is_correct") or 0)
                attention_mask[bidx, r_pos] = True
                history_lengths[bidx, r_pos] = window_start + t + 1

                if self.pvkt_feature_keys and (t > 0 or self.prediction_mode in {"ans_scratch", "ans_compact"}) and self.scratch_feature_mode == "real":
                    if "pvkt_state_history_index" in step:
                        state_history_index = step.get("pvkt_state_history_index")
                    else:
                        state_history_index = t
                    raw_features = (
                        self.pvkt_feature_map.get((sequence_id, int(state_history_index)))
                        if state_history_index is not None
                        else None
                    )
                    if raw_features is not None:
                        scratch_pos = s_pos if self.prediction_mode == "ans_scratch" else (r_pos if self.prediction_mode == "ans_compact" else pred_pos)
                        assert scratch_pos is not None
                        pvkt_raw_features[bidx, scratch_pos] = torch.tensor(raw_features, dtype=torch.float32)
                        values = [
                            (float(value) - float(mean)) / max(1e-6, float(std))
                            for value, mean, std in zip(raw_features, self.pvkt_feature_mean, self.pvkt_feature_std)
                        ]
                        pvkt_features[bidx, scratch_pos] = torch.tensor(values, dtype=torch.float32)

                if self.image_feature_dim > 0 and self.scratch_feature_mode == "real":
                    image_key = step_image_key(step)
                    raw_image = self.image_feature_map.get(image_key)
                    if raw_image is not None:
                        scratch_pos = (
                            s_pos
                            if self.prediction_mode == "ans_scratch"
                            else (r_pos if self.prediction_mode == "ans_compact" or self.target_scratch_policy == "history_only" else pred_pos)
                        )
                        assert scratch_pos is not None
                        image_features[bidx, scratch_pos] = raw_image.to(dtype=torch.float32)

                if self.pvkt_text_max_tokens > 0 and self.scratch_feature_mode == "real":
                    token_ids, token_mask = self.encode_pvkt_text(str(step.get("interaction_id") or ""))
                    if token_ids:
                        scratch_pos = (
                            s_pos
                            if self.prediction_mode == "ans_scratch"
                            else (r_pos if self.prediction_mode == "ans_compact" or self.target_scratch_policy == "history_only" else pred_pos)
                        )
                        assert scratch_pos is not None
                        pvkt_text_token_ids[bidx, scratch_pos] = torch.tensor(token_ids, dtype=torch.long)
                        pvkt_text_attention_mask[bidx, scratch_pos] = torch.tensor(token_mask, dtype=torch.bool)

                if self.pvkt_text_feature_dim > 0 and self.scratch_feature_mode == "real":
                    raw_text = self.pvkt_text_embedding_map.get(str(step.get("interaction_id") or ""))
                    if raw_text is not None:
                        scratch_pos = (
                            s_pos
                            if self.prediction_mode == "ans_scratch"
                            else (r_pos if self.prediction_mode == "ans_compact" or self.target_scratch_policy == "history_only" else pred_pos)
                        )
                        assert scratch_pos is not None
                        pvkt_text_features[bidx, scratch_pos] = raw_text.to(dtype=torch.float32)

                if self.question_text_max_tokens > 0:
                    token_ids, token_mask = self.encode_question_text(step)
                    if token_ids:
                        question_text_token_ids[bidx, q_pos] = torch.tensor(token_ids, dtype=torch.long)
                        question_text_attention_mask[bidx, q_pos] = torch.tensor(token_mask, dtype=torch.bool)

                sample_meta[pred_pos] = {
                    "sequence_id": sample.get("sequence_id"),
                    "user_id": sample.get("user_id"),
                    "history_index": window_start + t - 1,
                    "target_index": window_start + t,
                    "target_interaction_id": step.get("interaction_id"),
                    "target_question_id": step.get("question_id"),
                    "target_kcs": step.get("knowledge_ids") or [],
                    "prediction_token_index": pred_pos,
                    "prediction_token_type": TOKEN_TYPE_NAMES[int(token_type_ids[bidx, pred_pos].item())],
                    "prediction_mode": self.prediction_mode,
                }
            meta.append(sample_meta)

        return {
            "token_type_ids": token_type_ids,
            "question_ids": question_ids,
            "kc_ids": kc_ids,
            "old_kc_ids": old_kc_ids,
            "new_kc_ids": new_kc_ids,
            "question_type_ids": question_type_ids,
            "response_ids": response_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "response_loss_mask": response_loss_mask,
            "pred_mask": response_loss_mask,
            "history_lengths": history_lengths,
            "pvkt_features": pvkt_features,
            "pvkt_raw_features": pvkt_raw_features,
            "image_features": image_features,
            "pvkt_text_token_ids": pvkt_text_token_ids,
            "pvkt_text_attention_mask": pvkt_text_attention_mask,
            "pvkt_text_features": pvkt_text_features,
            "question_text_token_ids": question_text_token_ids,
            "question_text_attention_mask": question_text_attention_mask,
            "meta": meta,
        }


def _alibi_slopes(num_heads: int) -> torch.Tensor:
    def power_of_two_slopes(count: int) -> list[float]:
        start = 2.0 ** (-(2.0 ** -(math.log2(count) - 3.0)))
        return [start * (start**index) for index in range(count)]

    if math.log2(num_heads).is_integer():
        values = power_of_two_slopes(num_heads)
    else:
        lower = 2 ** math.floor(math.log2(num_heads))
        values = power_of_two_slopes(lower)
        values += _alibi_slopes(2 * lower).tolist()[0::2][: num_heads - lower]
    return -torch.tensor(values, dtype=torch.float32)


class StepAwareCausalAttention(nn.Module):
    """Causal MHA with interaction-step ALiBi and optional StableKT-style heads."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float,
        *,
        variant: str,
        geometry_r: float,
        geometry_gamma: float,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} must divide num_heads={num_heads}")
        if variant not in ATTENTION_VARIANTS or variant == "standard":
            raise ValueError(f"Unsupported custom attention variant: {variant}")
        if variant in {"stable_geometry", "step_alibi_stable_geometry"} and num_heads % 2 != 0:
            raise ValueError("Stable geometry attention requires an even number of heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.variant = variant
        self.geometry_r = float(geometry_r)
        self.geometry_gamma = float(geometry_gamma)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("alibi_slopes", _alibi_slopes(num_heads), persistent=False)

    def _geometry_scores(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        # The StableKT penumbral score operates per head. It is used only for
        # the latter half of heads, while the former half keep dot-product scores.
        qx = query[..., :-1]
        kx = key[..., :-1]
        qy = torch.sigmoid(query[..., -1]) * self.geometry_r
        ky = torch.sigmoid(key[..., -1]) * self.geometry_r
        qy_pair = qy.unsqueeze(-1)
        ky_pair = ky.unsqueeze(-2)
        q_cone = torch.sqrt((self.geometry_r**2 - qy_pair.square()).clamp_min(1e-6))
        k_cone = torch.sqrt((self.geometry_r**2 - ky_pair.square()).clamp_min(1e-6))
        pairwise_distance = torch.cdist(qx, kx)
        lca_height = torch.maximum(
            torch.maximum(qy_pair.square(), ky_pair.square()),
            self.geometry_r**2 - ((q_cone + k_cone - pairwise_distance) / 2.0).square(),
        )
        lca_height_outside = (
            (pairwise_distance.square() + ky_pair.square() - qy_pair.square())
            / (2.0 * pairwise_distance + 1e-6)
        ).square() + qy_pair.square()
        cone_exists = torch.logical_or(
            pairwise_distance <= q_cone,
            (pairwise_distance - q_cone).square() + ky_pair.square() <= self.geometry_r**2,
        )
        return -self.geometry_gamma * torch.where(cone_exists, lca_height, lca_height_outside)

    def forward(
        self,
        x: torch.Tensor,
        *,
        causal_mask: torch.Tensor,
        padding_mask: torch.Tensor,
        interaction_steps: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        query = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.variant in {"stable_geometry", "step_alibi_stable_geometry"}:
            geometry_start = self.num_heads // 2
            scores[:, geometry_start:] = self._geometry_scores(query[:, geometry_start:], key[:, geometry_start:]) / math.sqrt(
                self.head_dim
            )
        if self.variant in {"step_alibi", "step_alibi_stable_geometry"}:
            distances = (interaction_steps[:, None] - interaction_steps[None, :]).abs().to(dtype=scores.dtype)
            bias = self.alibi_slopes.to(dtype=scores.dtype).view(1, self.num_heads, 1, 1) * distances.view(
                1, 1, seq_len, seq_len
            )
            scores = scores + bias
        scores = scores.masked_fill(causal_mask.view(1, 1, seq_len, seq_len), float("-inf"))
        scores = scores.masked_fill(padding_mask.view(batch_size, 1, 1, seq_len), float("-inf"))
        invalid_query = padding_mask.view(batch_size, 1, seq_len, 1)
        scores = scores.masked_fill(invalid_query, 0.0)
        attention = torch.softmax(scores, dim=-1)
        attention = attention.masked_fill(invalid_query, 0.0)
        attention = self.dropout(attention)
        output = torch.matmul(attention, value).transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        return self.out_proj(output)


class CausalDecoderBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
        *,
        attention_variant: str = "standard",
        stable_geometry_r: float = 0.5,
        stable_geometry_gamma: float = 0.7,
    ):
        super().__init__()
        if attention_variant not in ATTENTION_VARIANTS:
            raise ValueError(f"Unsupported attention variant: {attention_variant}")
        self.norm1 = nn.LayerNorm(d_model)
        self.attention_variant = attention_variant
        self.self_attn = (
            nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
            if attention_variant == "standard"
            else StepAwareCausalAttention(
                d_model,
                num_heads,
                dropout,
                variant=attention_variant,
                geometry_r=stable_geometry_r,
                geometry_gamma=stable_geometry_gamma,
            )
        )
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        causal_mask: torch.Tensor,
        padding_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        interaction_steps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_input = self.norm1(x)
        if self.attention_variant == "standard":
            attn_out, _ = self.self_attn(
                attn_input,
                attn_input,
                attn_input,
                attn_mask=causal_mask,
                key_padding_mask=padding_mask,
                need_weights=False,
            )
        else:
            if interaction_steps is None:
                raise ValueError("Custom attention requires interaction-step positions")
            attn_out = self.self_attn(
                attn_input,
                causal_mask=causal_mask,
                padding_mask=padding_mask,
                interaction_steps=interaction_steps,
            )
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)
        x = (x + self.dropout1(attn_out)) * mask_f
        x = (x + self.ffn(self.norm2(x))) * mask_f
        return x


class CausalDecoderKT(nn.Module):
    def __init__(
        self,
        *,
        content_mode: str,
        use_question_type: bool,
        question_vocab_size: int,
        knowledge_vocab_size: int,
        question_type_vocab_size: int,
        qid_dim: int,
        knowledge_dim: int,
        question_type_dim: int,
        response_dim: int,
        response_encoding: str,
        kc_pooling: str,
        d_model: int,
        num_layers: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
        max_seq_len: int,
        loss_type: str,
        pos_class_weight: float,
        neg_class_weight: float,
        focal_gamma: float,
        pvkt_feature_dim: int = 0,
        pvkt_proj_dim: int = 64,
        pvkt_integration: str = "concat",
        pvkt_residual_logit_scale: float = 0.5,
        image_feature_dim: int = 0,
        image_proj_dim: int = 64,
        pvkt_text_encoder: str = "none",
        pvkt_text_vocab_size: int = 0,
        pvkt_text_dim: int = 128,
        pvkt_text_proj_dim: int = 64,
        pvkt_text_feature_dim: int = 0,
        question_text_encoder: str = "none",
        question_text_vocab_size: int = 0,
        question_text_dim: int = 128,
        question_text_proj_dim: int = 64,
        use_pos_embedding: bool = True,
        scratch_token_fusion: bool = False,
    ):
        super().__init__()
        if content_mode not in CONTENT_MODES:
            raise ValueError(f"Unsupported content_mode: {content_mode}")
        if pvkt_integration not in {"concat", "residual"}:
            raise ValueError(f"Unsupported pvkt_integration: {pvkt_integration}")
        if response_encoding not in RESPONSE_ENCODINGS:
            raise ValueError(f"Unsupported response_encoding: {response_encoding}")
        if kc_pooling not in KC_POOLINGS:
            raise ValueError(f"Unsupported kc_pooling: {kc_pooling}")
        if pvkt_text_encoder not in PVKT_TEXT_ENCODERS:
            raise ValueError(f"Unsupported pvkt_text_encoder: {pvkt_text_encoder}")
        if question_text_encoder not in QUESTION_TEXT_ENCODERS:
            raise ValueError(f"Unsupported question_text_encoder: {question_text_encoder}")
        if question_text_encoder == "sentence-transformer":
            raise NotImplementedError("Use --question-text-encoder trainable_bow for this script.")
        self.content_mode = content_mode
        self.use_qid = "qid" in content_mode
        self.use_old_new_kc = content_mode in {"old_new_kc", "qid_old_new_kc"}
        self.use_kc = ("kc" in content_mode) and not self.use_old_new_kc
        self.use_question_type = bool(use_question_type)
        self.response_encoding = response_encoding
        self.kc_pooling = kc_pooling
        self.loss_type = loss_type
        self.pos_class_weight = float(pos_class_weight)
        self.neg_class_weight = float(neg_class_weight)
        self.focal_gamma = float(focal_gamma)
        self.pvkt_feature_dim = int(pvkt_feature_dim)
        self.pvkt_integration = pvkt_integration
        self.pvkt_residual_logit_scale = float(pvkt_residual_logit_scale)
        self.image_feature_dim = int(image_feature_dim)
        self.pvkt_text_encoder = pvkt_text_encoder

        self.question_embed = nn.Embedding(max(1, question_vocab_size), qid_dim, padding_idx=0)
        self.knowledge_embed = nn.Embedding(max(1, knowledge_vocab_size), knowledge_dim, padding_idx=0)
        self.question_type_embed = nn.Embedding(max(1, question_type_vocab_size), question_type_dim, padding_idx=0)
        self.response_embed = nn.Embedding(2, response_dim) if response_encoding == "embedding" else None
        self.kc_attention = nn.Linear(knowledge_dim, 1) if kc_pooling == "attention" else None
        response_feature_dim = response_dim if response_encoding == "embedding" else 1

        hist_dim = response_feature_dim
        query_dim = 0
        if self.use_qid:
            hist_dim += qid_dim
            query_dim += qid_dim
        if self.use_kc:
            hist_dim += knowledge_dim
            query_dim += knowledge_dim
        if self.use_old_new_kc:
            hist_dim += knowledge_dim * 2
            query_dim += knowledge_dim * 2
        if self.use_question_type:
            hist_dim += question_type_dim
            query_dim += question_type_dim
        if query_dim <= 0:
            raise ValueError("content_mode must provide target question or KC features.")

        self.hist_proj = nn.Sequential(
            nn.Linear(hist_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.query_proj = nn.Sequential(
            nn.Linear(query_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [CausalDecoderBlock(d_model, num_heads, ffn_dim, dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.pvkt_proj = (
            nn.Sequential(
                nn.LayerNorm(pvkt_feature_dim),
                nn.Linear(pvkt_feature_dim, pvkt_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(pvkt_proj_dim, pvkt_proj_dim),
            )
            if pvkt_feature_dim > 0
            else None
        )

        classifier_dim = d_model * 3
        if self.pvkt_proj is not None and self.pvkt_integration == "concat":
            classifier_dim += pvkt_proj_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(classifier_dim),
            nn.Linear(classifier_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.pvkt_residual_classifier = (
            nn.Sequential(
                nn.LayerNorm(pvkt_proj_dim),
                nn.Linear(pvkt_proj_dim, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 1),
            )
            if self.pvkt_proj is not None and self.pvkt_integration == "residual"
            else None
        )
        self.image_proj = (
            nn.Sequential(
                nn.LayerNorm(image_feature_dim),
                nn.Linear(image_feature_dim, image_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(image_proj_dim, image_proj_dim),
            )
            if image_feature_dim > 0
            else None
        )
        if self.image_proj is not None:
            classifier_dim += image_proj_dim
            self.classifier = nn.Sequential(
                nn.LayerNorm(classifier_dim),
                nn.Linear(classifier_dim, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 1),
            )
        self.pvkt_text_embed = (
            nn.Embedding(max(1, pvkt_text_vocab_size), pvkt_text_dim, padding_idx=0)
            if pvkt_text_encoder != "none" and pvkt_text_vocab_size > 0
            else None
        )
        self.pvkt_text_proj = (
            nn.Sequential(
                nn.LayerNorm(pvkt_text_dim),
                nn.Linear(pvkt_text_dim, pvkt_text_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(pvkt_text_proj_dim, pvkt_text_proj_dim),
            )
            if self.pvkt_text_embed is not None
            else None
        )
        if self.pvkt_text_proj is not None:
            classifier_dim += pvkt_text_proj_dim
            self.classifier = nn.Sequential(
                nn.LayerNorm(classifier_dim),
                nn.Linear(classifier_dim, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 1),
            )

    def _pool_kc(self, ids: torch.Tensor) -> torch.Tensor:
        emb = self.knowledge_embed(ids)
        mask = ids != 0
        mask_f = mask.float().unsqueeze(-1)
        if self.kc_pooling == "sum":
            return (emb * mask_f).sum(dim=-2)
        if self.kc_pooling == "attention":
            assert self.kc_attention is not None
            scores = self.kc_attention(emb).squeeze(-1).masked_fill(~mask, -1e4)
            weights = torch.softmax(scores, dim=-1) * mask.float()
            return (emb * weights.unsqueeze(-1)).sum(dim=-2)
        denom = mask_f.sum(dim=-2).clamp_min(1.0)
        return (emb * mask_f).sum(dim=-2) / denom

    def _response_features(self, response_ids: torch.Tensor) -> torch.Tensor:
        response_ids = response_ids.clamp(min=0, max=1)
        if self.response_embed is not None:
            return self.response_embed(response_ids)
        return response_ids.float().unsqueeze(-1)

    def _pvkt_text_features(self, token_ids: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        assert self.pvkt_text_embed is not None
        emb = self.pvkt_text_embed(token_ids)
        mask_f = token_mask.unsqueeze(-1).to(emb.dtype)
        denom = mask_f.sum(dim=-2).clamp_min(1.0)
        pooled = (emb * mask_f).sum(dim=-2) / denom
        return pooled

    def _loss(self, logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = logits[mask]
        labels = labels[mask]
        if logits.numel() == 0:
            return logits.sum() * 0.0
        bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        if self.loss_type == "bce":
            return bce.mean()
        class_weights = torch.where(
            labels > 0.5,
            torch.full_like(labels, self.pos_class_weight),
            torch.full_like(labels, self.neg_class_weight),
        )
        if self.loss_type == "weighted_bce":
            return (bce * class_weights).mean()
        if self.loss_type == "focal_bce":
            probs = torch.sigmoid(logits)
            pt = probs * labels + (1.0 - probs) * (1.0 - labels)
            return (bce * class_weights * (1.0 - pt).pow(self.focal_gamma)).mean()
        raise ValueError(f"Unsupported loss_type: {self.loss_type}")

    def _history_features(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        pieces = [self._response_features(batch["hist_resp"])]
        if self.use_qid:
            pieces.append(self.question_embed(batch["hist_qids"]))
        if self.use_kc:
            pieces.append(self._pool_kc(batch["hist_kcs"]))
        if self.use_old_new_kc:
            pieces.append(self._pool_kc(batch["hist_old_kcs"]))
            pieces.append(self._pool_kc(batch["hist_new_kcs"]))
        if self.use_question_type:
            pieces.append(self.question_type_embed(batch["hist_qtypes"]))
        return torch.cat(pieces, dim=-1)

    def _query_features(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        pieces = []
        if self.use_qid:
            pieces.append(self.question_embed(batch["query_qids"]))
        if self.use_kc:
            pieces.append(self._pool_kc(batch["query_kcs"]))
        if self.use_old_new_kc:
            pieces.append(self._pool_kc(batch["query_old_kcs"]))
            pieces.append(self._pool_kc(batch["query_new_kcs"]))
        if self.use_question_type:
            pieces.append(self.question_type_embed(batch["query_qtypes"]))
        return torch.cat(pieces, dim=-1)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        labels = batch["labels"].to(device)
        pred_mask = batch["pred_mask"].to(device)
        loss_mask = batch.get("loss_mask", pred_mask).to(device)
        tensor_batch = {
            key: value.to(device)
            for key, value in batch.items()
            if isinstance(value, torch.Tensor)
            and key
            in {
                "hist_qids",
                "hist_kcs",
                "hist_old_kcs",
                "hist_new_kcs",
                "hist_qtypes",
                "hist_resp",
                "query_qids",
                "query_kcs",
                "query_old_kcs",
                "query_new_kcs",
                "query_qtypes",
                "pvkt_features",
                "pvkt_raw_features",
                "image_features",
                "pvkt_text_token_ids",
                "pvkt_text_attention_mask",
            }
        }

        hist_tokens = self.hist_proj(self._history_features(tensor_batch))
        seq_len = hist_tokens.size(1)
        hist_tokens = hist_tokens + self.pos_embed[:, :seq_len, :]
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)
        padding_mask = ~pred_mask
        hidden = hist_tokens * pred_mask.unsqueeze(-1).to(hist_tokens.dtype)
        for block in self.blocks:
            hidden = block(
                hidden,
                causal_mask=causal_mask,
                padding_mask=padding_mask,
                valid_mask=pred_mask,
            )
        history_state = self.final_norm(hidden)

        query_state = self.query_proj(self._query_features(tensor_batch))
        fused_pieces = [history_state, query_state, history_state * query_state]
        pvkt_hidden = None
        gate_mean = torch.tensor(0.0, device=device)
        if self.pvkt_proj is not None:
            pvkt_hidden = self.pvkt_proj(tensor_batch["pvkt_features"])
            if self.pvkt_integration == "concat":
                fused_pieces.append(pvkt_hidden)
            if bool(loss_mask.any()):
                observed = tensor_batch["pvkt_raw_features"].abs().sum(dim=-1) > 0
                gate_mean = observed[loss_mask].float().mean()
        if self.image_proj is not None:
            fused_pieces.append(self.image_proj(tensor_batch["image_features"]))
        if self.pvkt_text_proj is not None:
            fused_pieces.append(
                self.pvkt_text_proj(
                    self._pvkt_text_features(
                        tensor_batch["pvkt_text_token_ids"],
                        tensor_batch["pvkt_text_attention_mask"],
                    )
                )
            )
        fused = torch.cat(fused_pieces, dim=-1)
        logits = self.classifier(fused).squeeze(-1)
        if self.pvkt_residual_classifier is not None and pvkt_hidden is not None:
            residual_logits = self.pvkt_residual_classifier(pvkt_hidden).squeeze(-1)
            logits = logits + self.pvkt_residual_logit_scale * residual_logits

        loss = self._loss(logits, labels, loss_mask)
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()
        return {
            "loss": loss,
            "logits": logits,
            "probs": probs,
            "preds": preds,
            "labels": labels,
            "response_loss_mask": loss_mask,
            # Shared train/evaluate helpers still read pred_mask.
            "pred_mask": loss_mask,
            "gate_mean": gate_mean,
            "meta": batch.get("meta"),
        }


class CausalQRKT(nn.Module):
    """Autoregressive QR KT decoder.

    This model estimates P(R_t | Q_1, R_1, ..., Q_{t-1}, R_{t-1}, Q_t).
    With the default `ans` prediction mode, loss is computed at [ANS]_t
    tokens. The true R_t token is placed after [ANS]_t in the causal stream,
    so it cannot leak into the hidden state used to predict R_t.

    `content_mode=response_only` is an intentional shortcut ablation: Q/ANS
    tokens carry only token type, while past R tokens carry correctness. It
    removes question id, KC, and question type signals to measure how much can
    be learned from temporal response history alone.
    """

    def __init__(
        self,
        *,
        content_mode: str,
        use_question_type: bool,
        question_vocab_size: int,
        knowledge_vocab_size: int,
        question_type_vocab_size: int,
        qid_dim: int,
        knowledge_dim: int,
        question_type_dim: int,
        response_dim: int,
        token_type_dim: int,
        response_encoding: str,
        kc_pooling: str,
        d_model: int,
        num_layers: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
        max_token_len: int,
        loss_type: str,
        pos_class_weight: float,
        neg_class_weight: float,
        focal_gamma: float,
        pvkt_feature_dim: int = 0,
        pvkt_proj_dim: int = 64,
        image_feature_dim: int = 0,
        image_proj_dim: int = 64,
        pvkt_text_encoder: str = "none",
        pvkt_text_vocab_size: int = 0,
        pvkt_text_dim: int = 128,
        pvkt_text_proj_dim: int = 64,
        pvkt_text_feature_dim: int = 0,
        question_text_encoder: str = "none",
        question_text_vocab_size: int = 0,
        question_text_dim: int = 128,
        question_text_proj_dim: int = 64,
        use_pos_embedding: bool = True,
        tokens_per_step: int = 1,
        attention_variant: str = "standard",
        stable_geometry_r: float = 0.5,
        stable_geometry_gamma: float = 0.7,
        scratch_token_fusion: bool = False,
        scratch_fusion_on_response: bool = False,
    ):
        super().__init__()
        if content_mode not in CONTENT_MODES:
            raise ValueError(f"Unsupported content_mode: {content_mode}")
        if response_encoding not in RESPONSE_ENCODINGS:
            raise ValueError(f"Unsupported response_encoding: {response_encoding}")
        if kc_pooling not in KC_POOLINGS:
            raise ValueError(f"Unsupported kc_pooling: {kc_pooling}")
        if pvkt_text_encoder not in PVKT_TEXT_ENCODERS:
            raise ValueError(f"Unsupported pvkt_text_encoder: {pvkt_text_encoder}")
        if question_text_encoder not in QUESTION_TEXT_ENCODERS:
            raise ValueError(f"Unsupported question_text_encoder: {question_text_encoder}")
        if question_text_encoder == "sentence-transformer":
            raise NotImplementedError("Use --question-text-encoder trainable_bow for this script.")
        if attention_variant not in ATTENTION_VARIANTS:
            raise ValueError(f"Unsupported attention variant: {attention_variant}")
        if tokens_per_step < 1:
            raise ValueError(f"tokens_per_step must be positive, got {tokens_per_step}")
        self.content_mode = content_mode
        self.use_qid = "qid" in content_mode
        self.use_old_new_kc = content_mode in {"old_new_kc", "qid_old_new_kc"}
        self.use_kc = ("kc" in content_mode) and not self.use_old_new_kc
        self.use_question_type = bool(use_question_type)
        self.response_encoding = response_encoding
        self.kc_pooling = kc_pooling
        self.loss_type = loss_type
        self.pos_class_weight = float(pos_class_weight)
        self.neg_class_weight = float(neg_class_weight)
        self.focal_gamma = float(focal_gamma)
        self.pvkt_feature_dim = int(pvkt_feature_dim)
        self.image_feature_dim = int(image_feature_dim)
        self.pvkt_text_encoder = pvkt_text_encoder
        self.pvkt_text_feature_dim = int(pvkt_text_feature_dim)
        self.question_text_encoder = question_text_encoder
        self.use_pos_embedding = bool(use_pos_embedding)
        self.tokens_per_step = int(tokens_per_step)
        self.attention_variant = attention_variant
        self.stable_geometry_r = float(stable_geometry_r)
        self.stable_geometry_gamma = float(stable_geometry_gamma)
        self.use_scratch_token_fusion = bool(scratch_token_fusion)
        self.scratch_fusion_on_response = bool(scratch_fusion_on_response)

        self.question_embed = nn.Embedding(max(1, question_vocab_size), qid_dim, padding_idx=0)
        self.knowledge_embed = nn.Embedding(max(1, knowledge_vocab_size), knowledge_dim, padding_idx=0)
        self.question_type_embed = nn.Embedding(max(1, question_type_vocab_size), question_type_dim, padding_idx=0)
        self.response_embed = nn.Embedding(2, response_dim) if response_encoding == "embedding" else None
        self.token_type_embed = nn.Embedding(5, token_type_dim, padding_idx=TOKEN_TYPE_PAD)
        self.kc_attention = nn.Linear(knowledge_dim, 1) if kc_pooling == "attention" else None
        response_feature_dim = response_dim if response_encoding == "embedding" else 1

        feature_dim = token_type_dim + response_feature_dim
        if self.use_qid:
            feature_dim += qid_dim
        if self.use_kc:
            feature_dim += knowledge_dim
        if self.use_old_new_kc:
            feature_dim += knowledge_dim * 2
        if self.use_question_type:
            feature_dim += question_type_dim

        self.pvkt_proj = (
            nn.Sequential(
                nn.LayerNorm(pvkt_feature_dim),
                nn.Linear(pvkt_feature_dim, pvkt_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(pvkt_proj_dim, pvkt_proj_dim),
            )
            if pvkt_feature_dim > 0 and not self.use_scratch_token_fusion
            else None
        )
        if self.pvkt_proj is not None:
            feature_dim += pvkt_proj_dim
        self.image_proj = (
            nn.Sequential(
                nn.LayerNorm(image_feature_dim),
                nn.Linear(image_feature_dim, image_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(image_proj_dim, image_proj_dim),
            )
            if image_feature_dim > 0 and not self.use_scratch_token_fusion
            else None
        )
        if self.image_proj is not None:
            feature_dim += image_proj_dim
        self.pvkt_text_embed = (
            nn.Embedding(max(1, pvkt_text_vocab_size), pvkt_text_dim, padding_idx=0)
            if pvkt_text_encoder != "none" and pvkt_text_vocab_size > 0
            else None
        )
        self.pvkt_text_proj = (
            nn.Sequential(
                nn.LayerNorm(pvkt_text_dim),
                nn.Linear(pvkt_text_dim, pvkt_text_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(pvkt_text_proj_dim, pvkt_text_proj_dim),
            )
            if self.pvkt_text_embed is not None and not self.use_scratch_token_fusion
            else None
        )
        if self.pvkt_text_proj is not None:
            feature_dim += pvkt_text_proj_dim
        self.question_text_embed = (
            nn.Embedding(max(1, question_text_vocab_size), question_text_dim, padding_idx=0)
            if question_text_encoder == "trainable_bow" and question_text_vocab_size > 0
            else None
        )
        self.question_text_proj = (
            nn.Sequential(
                nn.LayerNorm(question_text_dim),
                nn.Linear(question_text_dim, question_text_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(question_text_proj_dim, question_text_proj_dim),
            )
            if self.question_text_embed is not None
            else None
        )
        if self.question_text_proj is not None:
            feature_dim += question_text_proj_dim

        scratch_input_dim = self.pvkt_feature_dim + self.image_feature_dim + self.pvkt_text_feature_dim + 3
        self.scratch_fuser = (
            nn.Sequential(
                nn.LayerNorm(scratch_input_dim),
                nn.Linear(scratch_input_dim, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            if self.use_scratch_token_fusion
            else None
        )
        self.scratch_missing = nn.Parameter(torch.zeros(d_model)) if self.use_scratch_token_fusion else None

        self.input_proj = nn.Sequential(
            nn.Linear(feature_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.pos_embed = (
            nn.Parameter(torch.randn(1, max_token_len, d_model) * 0.02)
            if self.use_pos_embedding
            else None
        )
        self.blocks = nn.ModuleList(
            [
                CausalDecoderBlock(
                    d_model,
                    num_heads,
                    ffn_dim,
                    dropout,
                    attention_variant=attention_variant,
                    stable_geometry_r=stable_geometry_r,
                    stable_geometry_gamma=stable_geometry_gamma,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.response_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def _pool_kc(self, ids: torch.Tensor) -> torch.Tensor:
        emb = self.knowledge_embed(ids)
        mask = ids != 0
        mask_f = mask.float().unsqueeze(-1)
        if self.kc_pooling == "sum":
            return (emb * mask_f).sum(dim=-2)
        if self.kc_pooling == "attention":
            assert self.kc_attention is not None
            scores = self.kc_attention(emb).squeeze(-1).masked_fill(~mask, -1e4)
            weights = torch.softmax(scores, dim=-1) * mask.float()
            return (emb * weights.unsqueeze(-1)).sum(dim=-2)
        denom = mask_f.sum(dim=-2).clamp_min(1.0)
        return (emb * mask_f).sum(dim=-2) / denom

    def _response_features(self, response_ids: torch.Tensor, token_type_ids: torch.Tensor) -> torch.Tensor:
        response_mask = token_type_ids.eq(TOKEN_TYPE_R)
        response_ids = response_ids.clamp(min=0, max=1)
        if self.response_embed is not None:
            out = torch.zeros(
                *response_ids.shape,
                self.response_embed.embedding_dim,
                dtype=self.response_embed.weight.dtype,
                device=response_ids.device,
            )
            if bool(response_mask.any()):
                out[response_mask] = self.response_embed(response_ids[response_mask])
            return out
        return response_ids.float().unsqueeze(-1) * response_mask.unsqueeze(-1).float()

    def _pvkt_text_features(self, token_ids: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        assert self.pvkt_text_embed is not None
        emb = self.pvkt_text_embed(token_ids)
        mask_f = token_mask.unsqueeze(-1).to(emb.dtype)
        denom = mask_f.sum(dim=-2).clamp_min(1.0)
        pooled = (emb * mask_f).sum(dim=-2) / denom
        return pooled

    def _question_text_features(self, token_ids: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        assert self.question_text_embed is not None
        emb = self.question_text_embed(token_ids)
        mask_f = token_mask.unsqueeze(-1).to(emb.dtype)
        denom = mask_f.sum(dim=-2).clamp_min(1.0)
        pooled = (emb * mask_f).sum(dim=-2) / denom
        return pooled

    def _scratch_token_features(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        assert self.scratch_fuser is not None
        batch_size, token_count = batch["token_type_ids"].shape
        dtype = batch["image_features"].dtype
        device = batch["token_type_ids"].device
        state = batch["pvkt_features"] if self.pvkt_feature_dim > 0 else torch.zeros(
            batch_size, token_count, 0, device=device, dtype=dtype
        )
        image = batch["image_features"] if self.image_feature_dim > 0 else torch.zeros(
            batch_size, token_count, 0, device=device, dtype=dtype
        )
        text = batch["pvkt_text_features"] if self.pvkt_text_feature_dim > 0 else torch.zeros(
            batch_size, token_count, 0, device=device, dtype=dtype
        )
        state_present = (
            batch["pvkt_raw_features"].abs().sum(dim=-1, keepdim=True).gt(0).to(dtype)
            if self.pvkt_feature_dim > 0
            else torch.zeros(batch_size, token_count, 1, device=device, dtype=dtype)
        )
        image_present = (
            image.abs().sum(dim=-1, keepdim=True).gt(0).to(dtype)
            if self.image_feature_dim > 0
            else torch.zeros(batch_size, token_count, 1, device=device, dtype=dtype)
        )
        text_present = (
            text.abs().sum(dim=-1, keepdim=True).gt(0).to(dtype)
            if self.pvkt_text_feature_dim > 0
            else torch.zeros(batch_size, token_count, 1, device=device, dtype=dtype)
        )
        scratch_input = torch.cat([state, image, text, state_present, image_present, text_present], dim=-1)
        fused = self.scratch_fuser(scratch_input)
        any_present = torch.cat([state_present, image_present, text_present], dim=-1).bool().any(dim=-1, keepdim=True)
        assert self.scratch_missing is not None
        missing = self.scratch_missing.view(1, 1, -1).expand_as(fused)
        return torch.where(any_present, fused, missing)

    def _loss(self, logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = logits[mask]
        labels = labels[mask]
        if logits.numel() == 0:
            return logits.sum() * 0.0
        bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        if self.loss_type == "bce":
            return bce.mean()
        class_weights = torch.where(
            labels > 0.5,
            torch.full_like(labels, self.pos_class_weight),
            torch.full_like(labels, self.neg_class_weight),
        )
        if self.loss_type == "weighted_bce":
            return (bce * class_weights).mean()
        if self.loss_type == "focal_bce":
            probs = torch.sigmoid(logits)
            pt = probs * labels + (1.0 - probs) * (1.0 - labels)
            return (bce * class_weights * (1.0 - pt).pow(self.focal_gamma)).mean()
        raise ValueError(f"Unsupported loss_type: {self.loss_type}")

    def _input_features(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        token_type_ids = batch["token_type_ids"]
        pieces = [self.token_type_embed(token_type_ids)]
        pieces.append(self._response_features(batch["response_ids"], token_type_ids))
        if self.use_qid:
            pieces.append(self.question_embed(batch["question_ids"]))
        if self.use_kc:
            pieces.append(self._pool_kc(batch["kc_ids"]))
        if self.use_old_new_kc:
            pieces.append(self._pool_kc(batch["old_kc_ids"]))
            pieces.append(self._pool_kc(batch["new_kc_ids"]))
        if self.use_question_type:
            pieces.append(self.question_type_embed(batch["question_type_ids"]))
        if self.pvkt_proj is not None:
            pieces.append(self.pvkt_proj(batch["pvkt_features"]))
        if self.image_proj is not None:
            pieces.append(self.image_proj(batch["image_features"]))
        if self.pvkt_text_proj is not None:
            pieces.append(
                self.pvkt_text_proj(
                    self._pvkt_text_features(
                        batch["pvkt_text_token_ids"],
                        batch["pvkt_text_attention_mask"],
                    )
                )
            )
        if self.question_text_proj is not None:
            pieces.append(
                self.question_text_proj(
                    self._question_text_features(
                        batch["question_text_token_ids"],
                        batch["question_text_attention_mask"],
                    )
                )
            )
        return torch.cat(pieces, dim=-1)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        tensor_batch = {
            key: value.to(device)
            for key, value in batch.items()
            if isinstance(value, torch.Tensor)
            and key
            in {
                "token_type_ids",
                "question_ids",
                "kc_ids",
                "old_kc_ids",
                "new_kc_ids",
                "question_type_ids",
                "response_ids",
                "attention_mask",
                "labels",
                "response_loss_mask",
                "pvkt_features",
                "pvkt_raw_features",
                "image_features",
                "pvkt_text_token_ids",
                "pvkt_text_attention_mask",
                "pvkt_text_features",
                "question_text_token_ids",
                "question_text_attention_mask",
            }
        }
        labels = tensor_batch["labels"]
        attention_mask = tensor_batch["attention_mask"]
        response_loss_mask = tensor_batch["response_loss_mask"]

        tokens = self.input_proj(self._input_features(tensor_batch))
        if self.use_scratch_token_fusion:
            scratch_token_type = TOKEN_TYPE_R if self.scratch_fusion_on_response else TOKEN_TYPE_S
            scratch_mask = tensor_batch["token_type_ids"].eq(scratch_token_type).unsqueeze(-1)
            ans_mask = tensor_batch["token_type_ids"].eq(TOKEN_TYPE_ANS).unsqueeze(-1)
            scratch_tokens = self._scratch_token_features(tensor_batch)
            assert self.scratch_missing is not None
            ans_missing = self.scratch_missing.view(1, 1, -1)
            tokens = tokens + scratch_tokens * scratch_mask.to(tokens.dtype)
            tokens = tokens + ans_missing * ans_mask.to(tokens.dtype)
        seq_len = tokens.size(1)
        if self.pos_embed is not None:
            if seq_len > self.pos_embed.size(1):
                raise ValueError(f"Token length {seq_len} exceeds max positional length {self.pos_embed.size(1)}")
            tokens = tokens + self.pos_embed[:, :seq_len, :]
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)
        interaction_steps = torch.div(
            torch.arange(seq_len, device=device),
            self.tokens_per_step,
            rounding_mode="floor",
        )
        padding_mask = ~attention_mask
        hidden = tokens * attention_mask.unsqueeze(-1).to(tokens.dtype)
        for block in self.blocks:
            hidden = block(
                hidden,
                causal_mask=causal_mask,
                padding_mask=padding_mask,
                valid_mask=attention_mask,
                interaction_steps=interaction_steps,
            )
        hidden = self.final_norm(hidden)
        logits = self.response_head(hidden).squeeze(-1)
        loss = self._loss(logits, labels, response_loss_mask)
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()

        gate_mean = torch.tensor(0.0, device=device)
        if self.pvkt_proj is not None and bool(response_loss_mask.any()):
            observed = tensor_batch["pvkt_raw_features"].abs().sum(dim=-1) > 0
            gate_mean = observed[response_loss_mask].float().mean()

        return {
            "loss": loss,
            "logits": logits,
            "probs": probs,
            "preds": preds,
            "labels": labels,
            "response_loss_mask": response_loss_mask,
            # Shared train/evaluate helpers still read pred_mask.
            "pred_mask": response_loss_mask,
            "token_type_ids": tensor_batch["token_type_ids"],
            "gate_mean": gate_mean,
            "meta": batch.get("meta"),
        }


class CrossAttentionKT(nn.Module):
    """Reserved scaffold for a future explicit query-to-history KT decoder.

    Intended form:
    - history encoder: encodes past (Q_i, R_i), i < t
    - target query encoder: encodes current Q_t
    - cross-attention decoder: lets Q_t attend to historical memory
    - classifier: predicts R_t
    """

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__()
        raise NotImplementedError(
            "cross_attention is intentionally reserved as a scaffold. "
            "Use --architecture interleaved_qr for the implemented causal decoder."
        )


@torch.no_grad()
def write_predictions(model: nn.Module, loader: DataLoader, output_path: Path) -> int:
    model.eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with output_path.open("w", encoding="utf-8") as f:
        for batch in loader:
            out = model(batch)
            out_mask = out.get("response_loss_mask")
            if out_mask is None:
                out_mask = out["pred_mask"]
            mask = out_mask.detach().cpu()
            probs = out["probs"].detach().cpu()
            preds = out["preds"].detach().cpu()
            labels = out["labels"].detach().cpu()
            history_lengths = batch["history_lengths"].detach().cpu()
            for bidx, sample_meta in enumerate(batch["meta"]):
                for tidx, meta in enumerate(sample_meta):
                    if not bool(mask[bidx, tidx]):
                        continue
                    row = dict(meta)
                    row.update(
                        {
                            "history_len": int(history_lengths[bidx, tidx]),
                            "label": int(labels[bidx, tidx].item()),
                            "prob": float(probs[bidx, tidx].item()),
                            "pred": int(preds[bidx, tidx].item()),
                        }
                    )
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    rows += 1
    return rows


def _vocab_item(vocab: Vocabulary, idx: int) -> str:
    if 0 <= idx < len(vocab.itos):
        return vocab.itos[idx]
    return f"<bad:{idx}>"


def format_interleaved_debug_batch(
    batch: dict[str, Any],
    *,
    question_vocab: Vocabulary,
    knowledge_vocab: Vocabulary,
    question_type_vocab: Vocabulary,
    max_examples: int = 1,
    max_tokens: int = 48,
) -> str:
    lines = ["# Interleaved QR alignment debug"]
    bsz = min(max_examples, int(batch["token_type_ids"].size(0)))
    for bidx in range(bsz):
        lines.append(f"sample={bidx}")
        token_type_ids = batch["token_type_ids"][bidx]
        attention_mask = batch["attention_mask"][bidx]
        response_loss_mask = batch["response_loss_mask"][bidx]
        labels = batch["labels"][bidx]
        for tidx in range(min(max_tokens, token_type_ids.numel())):
            if not bool(attention_mask[tidx]):
                continue
            token_type = TOKEN_TYPE_NAMES.get(int(token_type_ids[tidx].item()), "?")
            qid = _vocab_item(question_vocab, int(batch["question_ids"][bidx, tidx].item()))
            qtype = _vocab_item(question_type_vocab, int(batch["question_type_ids"][bidx, tidx].item()))
            kc_tokens = [
                _vocab_item(knowledge_vocab, int(k.item()))
                for k in batch["kc_ids"][bidx, tidx]
                if int(k.item()) != knowledge_vocab.pad_id
            ]
            response = int(batch["response_ids"][bidx, tidx].item()) if token_type == "R" else "."
            loss = int(labels[tidx].item()) if bool(response_loss_mask[tidx]) else "."
            loss_mark = "LOSS" if bool(response_loss_mask[tidx]) else ""
            lines.append(
                f"  pos={tidx:03d} type={token_type:<3} q={qid} kc={kc_tokens} "
                f"qtype={qtype} resp={response} label={loss} {loss_mark}"
            )
    return "\n".join(lines)


def run_toy_alignment_test() -> str:
    rows = [
        {
            "user_id": "toy_user",
            "sequence_id": "toy_seq",
            "sequence": [
                {
                    "interaction_id": "I1",
                    "question_id": "Q1",
                    "knowledge_ids": ["KC1"],
                    "question_type": "algebra",
                    "is_correct": 1,
                },
                {
                    "interaction_id": "I2",
                    "question_id": "Q2",
                    "knowledge_ids": ["KC2"],
                    "question_type": "geometry",
                    "is_correct": 0,
                },
                {
                    "interaction_id": "I3",
                    "question_id": "Q3",
                    "knowledge_ids": ["KC1", "KC2"],
                    "question_type": "algebra",
                    "is_correct": 1,
                },
            ],
            "window_start": 0,
        }
    ]
    question_vocab = build_question_vocab(rows)
    knowledge_vocab = build_knowledge_vocab(rows)
    question_type_vocab = build_question_type_vocab(rows)
    collator = InterleavedQRCollator(
        question_vocab=question_vocab,
        knowledge_vocab=knowledge_vocab,
        question_type_vocab=question_type_vocab,
        max_knowledge_per_item=4,
        target_filter="all",
        prediction_mode="ans",
    )
    batch = collator(rows)
    expected_types = [
        TOKEN_TYPE_Q,
        TOKEN_TYPE_ANS,
        TOKEN_TYPE_R,
        TOKEN_TYPE_Q,
        TOKEN_TYPE_ANS,
        TOKEN_TYPE_R,
        TOKEN_TYPE_Q,
        TOKEN_TYPE_ANS,
        TOKEN_TYPE_R,
    ]
    actual_types = batch["token_type_ids"][0, :9].tolist()
    if actual_types != expected_types:
        raise AssertionError(f"Unexpected token types: {actual_types}")
    expected_loss_positions = [1, 4, 7]
    actual_loss_positions = batch["response_loss_mask"][0].nonzero(as_tuple=False).flatten().tolist()
    if actual_loss_positions != expected_loss_positions:
        raise AssertionError(f"Unexpected loss positions: {actual_loss_positions}")
    labels = [int(batch["labels"][0, pos].item()) for pos in expected_loss_positions]
    if labels != [1, 0, 1]:
        raise AssertionError(f"Unexpected labels: {labels}")
    if batch["response_loss_mask"][0, [2, 5, 8]].any():
        raise AssertionError("R tokens must not carry loss; they are future evidence only.")
    if not batch["attention_mask"][0, :9].all():
        raise AssertionError("Toy valid tokens should all be attended.")
    return format_interleaved_debug_batch(
        batch,
        question_vocab=question_vocab,
        knowledge_vocab=knowledge_vocab,
        question_type_vocab=question_type_vocab,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Causal decoder Temporal KT baseline")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument(
        "--selected-generic-dir",
        type=Path,
        default=None,
        help="Optional pyKT generic selected-prefix directory containing {split}_selected_sequences.jsonl.",
    )
    parser.add_argument(
        "--selected-feature-sidecar-root",
        type=Path,
        default=None,
        help="Feature-sidecar directory paired with --selected-generic-dir for exact selected-prefix inputs.",
    )
    parser.add_argument("--architecture", type=str, default="interleaved_qr", choices=ARCHITECTURES)
    parser.add_argument("--content-mode", type=str, default="qid_kc", choices=CONTENT_MODES)
    parser.add_argument("--use-question-type", action="store_true", default=True)
    parser.add_argument("--no-question-type", dest="use_question_type", action="store_false")
    parser.add_argument("--response-encoding", type=str, default="embedding", choices=RESPONSE_ENCODINGS)
    parser.add_argument("--kc-pooling", type=str, default="mean", choices=KC_POOLINGS)
    parser.add_argument("--interleaved-prediction-mode", type=str, default="ans", choices=INTERLEAVED_PREDICTION_MODES)
    parser.add_argument("--question-text-encoder", type=str, default="none", choices=QUESTION_TEXT_ENCODERS)
    parser.add_argument("--question-text-max-tokens", type=int, default=96)
    parser.add_argument("--question-text-vocab-size", type=int, default=30000)
    parser.add_argument("--question-text-min-freq", type=int, default=2)
    parser.add_argument("--question-text-dim", type=int, default=128)
    parser.add_argument("--question-text-proj-dim", type=int, default=64)
    parser.add_argument(
        "--question-kc-override-file",
        type=Path,
        default=None,
        help=(
            "Optional question-level KC annotation JSONL. When set, steps with matching "
            "question_id use final_knowledge_texts as knowledge_ids/knowledge_texts in memory."
        ),
    )
    parser.add_argument(
        "--question-kc-override-mode",
        type=str,
        default="replace",
        choices=["replace", "append", "separate"],
        help=(
            "replace uses only override KC; append mixes original and override KC; "
            "separate keeps old_knowledge_* and new_knowledge_* as distinct feature groups."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-seq-len", type=int, default=100)
    parser.add_argument("--window-stride", type=int, default=100)
    parser.add_argument("--max-knowledge-per-item", type=int, default=4)
    parser.add_argument("--qid-dim", type=int, default=128)
    parser.add_argument("--knowledge-dim", type=int, default=64)
    parser.add_argument("--question-type-dim", type=int, default=32)
    parser.add_argument("--response-dim", type=int, default=32)
    parser.add_argument("--token-type-dim", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ffn-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--use-pos-embedding", action="store_true", default=True)
    parser.add_argument("--no-pos-embedding", dest="use_pos_embedding", action="store_false")
    parser.add_argument("--attention-variant", type=str, default="standard", choices=ATTENTION_VARIANTS)
    parser.add_argument("--stable-geometry-r", type=float, default=0.5)
    parser.add_argument("--stable-geometry-gamma", type=float, default=0.7)
    parser.add_argument("--loss-type", type=str, default="weighted_bce", choices=["bce", "weighted_bce", "focal_bce"])
    parser.add_argument("--auto-class-weight", action="store_true", default=False)
    parser.add_argument("--pos-class-weight", type=float, default=None)
    parser.add_argument("--neg-class-weight", type=float, default=None)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--history-bin-edges", type=int, nargs="*", default=[10, 30, 50, 80])
    parser.add_argument("--target-filter", type=str, default="all", choices=TARGET_FILTERS)
    parser.add_argument(
        "--pvkt-feature-dir",
        type=Path,
        default=None,
        help="Directory containing {split}_pvkt_feedback_features.jsonl.",
    )
    parser.add_argument("--pvkt-feature-set", type=str, default="none", choices=PVKT_FEATURE_SETS)
    parser.add_argument(
        "--pvkt-load-relevant-only",
        action="store_true",
        default=False,
        help="Only load PVKT feature rows needed by the loaded dataset rows. Useful for smoke tests.",
    )
    parser.add_argument("--pvkt-proj-dim", type=int, default=64)
    parser.add_argument("--pvkt-integration", type=str, default="concat", choices=["concat", "residual"])
    parser.add_argument("--pvkt-residual-logit-scale", type=float, default=0.5)
    parser.add_argument(
        "--image-embed-cache",
        type=Path,
        default=None,
        help="Optional torch cache with CLIP scratch image embeddings keyed by scratch_image_path.",
    )
    parser.add_argument("--image-proj-dim", type=int, default=64)
    parser.add_argument(
        "--target-scratch-policy",
        type=str,
        default="history_only",
        choices=TARGET_SCRATCH_POLICIES,
        help=(
            "`history_only` puts scratch image and PVKT think-text on the completed R_t token, "
            "so they can only inform later interactions. `diagnostic_current` restores the old "
            "current-target injection for leakage diagnostics only."
        ),
    )
    parser.add_argument(
        "--pvkt-text-jsonl",
        type=Path,
        default=None,
        help="Optional PVKT prediction jsonl keyed by interaction id; e.g. ckpt300_predictions_merged.jsonl.",
    )
    parser.add_argument("--pvkt-text-key-field", type=str, default="id")
    parser.add_argument("--pvkt-text-field", type=str, default="think_text")
    parser.add_argument("--pvkt-text-encoder", type=str, default="none", choices=PVKT_TEXT_ENCODERS)
    parser.add_argument(
        "--pvkt-text-embed-cache",
        type=Path,
        default=None,
        help="Optional fixed embedding cache keyed by interaction_id. Used for fair shared think-text features.",
    )
    parser.add_argument("--pvkt-text-max-tokens", type=int, default=160)
    parser.add_argument("--pvkt-text-vocab-size", type=int, default=30000)
    parser.add_argument("--pvkt-text-min-freq", type=int, default=2)
    parser.add_argument("--pvkt-text-dim", type=int, default=128)
    parser.add_argument("--pvkt-text-proj-dim", type=int, default=64)
    parser.add_argument(
        "--scratch-feature-mode",
        type=str,
        default="real",
        choices=SCRATCH_FEATURE_MODES,
        help="`missing` replaces every scratch modality with the shared scratch-missing representation.",
    )
    parser.add_argument(
        "--select-metric",
        type=str,
        default="balanced_accuracy",
        choices=["loss", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "gate_mean"],
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--valid-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument(
        "--selected-target-key-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory containing {split}/{selected-target-key-name}. "
            "When set, full sequences are still used as context, but loss/eval/prediction "
            "masks keep only listed target positions."
        ),
    )
    parser.add_argument(
        "--selected-target-key-name",
        type=str,
        default="selected_target_keys.jsonl",
        help="File name under each split directory for --selected-target-key-dir.",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--write-predictions", action="store_true", default=True)
    parser.add_argument("--no-write-predictions", dest="write_predictions", action="store_false")
    parser.add_argument("--debug-print-batch", action="store_true", default=False)
    parser.add_argument("--debug-max-tokens", type=int, default=48)
    parser.add_argument("--run-toy-alignment-test", action="store_true", default=False)
    parser.add_argument("--toy-alignment-test-only", action="store_true", default=False)
    parser.add_argument("--use-wandb", action="store_true", default=False)
    parser.add_argument("--wandb-project", type=str, default="SketchKT")
    parser.add_argument("--wandb-name", type=str, default=None)
    parser.add_argument("--wandb-mode", type=str, default="offline", choices=["online", "offline", "disabled"])
    return parser.parse_args()


def load_pvkt_features(
    args: argparse.Namespace,
    split_rows: dict[str, list[dict[str, Any]]],
) -> tuple[
    dict[str, list[dict[str, Any]]],
    list[str],
    dict[str, dict[tuple[str, int], list[float]]],
    list[float],
    list[float],
]:
    rows: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test": []}
    keys: list[str] = []
    maps: dict[str, dict[tuple[str, int], list[float]]] = {"train": {}, "valid": {}, "test": {}}
    mean: list[float] = []
    std: list[float] = []
    if args.pvkt_feature_set == "none":
        return rows, keys, maps, mean, std
    if args.pvkt_feature_dir is None:
        raise ValueError("--pvkt-feature-dir is required when --pvkt-feature-set is not none")
    for split in rows:
        path = args.pvkt_feature_dir / f"{split}_pvkt_feedback_features.jsonl"
        if args.pvkt_load_relevant_only:
            rows[split] = load_pvkt_feature_rows_for_keys(path, collect_expected_feature_keys(split_rows[split]))
        else:
            rows[split] = load_pvkt_feature_rows(path)
    keys = select_pvkt_feature_keys(args.pvkt_feature_set, rows["train"])
    if not keys:
        raise ValueError(f"No PVKT feature keys selected for feature set {args.pvkt_feature_set}")
    for split, feature_rows in rows.items():
        maps[split] = build_pvkt_feature_map(feature_rows, keys)
    mean, std = compute_pvkt_normalization(maps["train"], len(keys))
    expected_by_split = {
        split: collect_expected_feature_keys(source_rows)
        for split, source_rows in split_rows.items()
    }
    args.pvkt_feature_coverage = {
        split: {
            "expected_state_slots": len(expected),
            "matched_state_slots": sum(1 for key in expected if key in maps[split]),
            "missing_state_slots": sum(1 for key in expected if key not in maps[split]),
        }
        for split, expected in expected_by_split.items()
    }
    return rows, keys, maps, mean, std


def main() -> None:
    args = parse_args()
    if args.question_text_encoder == "sentence-transformer":
        raise NotImplementedError(
            "Sentence Transformer question text embeddings are reserved for a later path. "
            "Use --question-text-encoder trainable_bow for the lightweight semantic ablation."
        )
    if args.question_text_encoder != "none" and args.architecture != "interleaved_qr":
        raise ValueError("--question-text-encoder is currently supported for --architecture interleaved_qr only")
    if args.pvkt_text_encoder != "none" and args.pvkt_text_jsonl is None:
        raise ValueError("--pvkt-text-jsonl is required when --pvkt-text-encoder is not none")
    if args.architecture == "cross_attention":
        raise NotImplementedError(
            "cross_attention is scaffolded but not implemented yet. Use --architecture interleaved_qr."
        )
    set_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if args.run_toy_alignment_test:
        toy_debug = run_toy_alignment_test()
        print(toy_debug)
        (args.save_dir / "toy_alignment_debug.txt").write_text(toy_debug + "\n", encoding="utf-8")
        if args.toy_alignment_test_only:
            return

    if (args.selected_generic_dir is None) != (args.selected_feature_sidecar_root is None):
        raise ValueError("--selected-generic-dir and --selected-feature-sidecar-root must be provided together")
    if args.selected_generic_dir is not None:
        train_rows = load_selected_export_rows(
            generic_path=args.selected_generic_dir / "train_selected_sequences.jsonl",
            feature_sidecar_path=args.selected_feature_sidecar_root / "train_rows.jsonl",
            limit=args.train_limit,
        )
        valid_rows = load_selected_export_rows(
            generic_path=args.selected_generic_dir / "valid_selected_sequences.jsonl",
            feature_sidecar_path=args.selected_feature_sidecar_root / "valid_rows.jsonl",
            limit=args.valid_limit,
        )
        test_rows = load_selected_export_rows(
            generic_path=args.selected_generic_dir / "test_selected_sequences.jsonl",
            feature_sidecar_path=args.selected_feature_sidecar_root / "test_rows.jsonl",
            limit=args.test_limit,
        )
        args.local_input_source = "pykt_selected_generic_plus_feature_sidecar"
    else:
        train_rows = load_jsonl(args.dataset_dir / "train_sequences.jsonl", args.train_limit)
        valid_rows = load_jsonl(args.dataset_dir / "valid_sequences.jsonl", args.valid_limit)
        test_rows = load_jsonl(args.dataset_dir / "test_sequences.jsonl", args.test_limit)
        args.local_input_source = "dataset_dir_sequences"
    selected_target_keys: dict[str, set[SelectedTargetKey] | None] = {
        "train": None,
        "valid": None,
        "test": None,
    }
    if args.selected_target_key_dir is not None:
        for split in selected_target_keys:
            selected_target_keys[split] = load_selected_target_keys(
                args.selected_target_key_dir / split / args.selected_target_key_name
            )
    args.selected_target_key_counts = {
        split: (len(keys) if keys is not None else 0) for split, keys in selected_target_keys.items()
    }
    if args.selected_target_key_dir is not None:
        print(json.dumps({"selected_target_key_counts": args.selected_target_key_counts}, ensure_ascii=False))

    question_kc_override = load_question_kc_override(args.question_kc_override_file)
    args.question_kc_override_size = len(question_kc_override)
    question_kc_override_step_coverage: dict[str, dict[str, int]] = {}
    question_kc_override_target_coverage: dict[str, dict[str, int]] = {}
    if question_kc_override:
        for split, rows in {"train": train_rows, "valid": valid_rows, "test": test_rows}.items():
            question_kc_override_target_coverage[split] = collect_question_kc_override_target_coverage(
                rows,
                question_kc_override,
                args.target_filter,
                selected_target_keys[split],
            )
            question_kc_override_step_coverage[split] = apply_question_kc_override(
                rows,
                question_kc_override,
                mode=args.question_kc_override_mode,
            )
        print(
            json.dumps(
                {
                    "question_kc_override_file": args.question_kc_override_file.as_posix()
                    if args.question_kc_override_file
                    else None,
                    "question_kc_override_mode": args.question_kc_override_mode,
                    "question_kc_override_size": len(question_kc_override),
                    "question_kc_override_step_coverage": question_kc_override_step_coverage,
                    "question_kc_override_target_coverage": question_kc_override_target_coverage,
                },
                ensure_ascii=False,
            )
        )

    split_rows = {"train": train_rows, "valid": valid_rows, "test": test_rows}
    pvkt_text_map = load_pvkt_text_map(
        args.pvkt_text_jsonl,
        text_field=args.pvkt_text_field,
        key_field=args.pvkt_text_key_field,
    ) if args.pvkt_text_jsonl is not None else {}
    pvkt_text_vocab = None
    pvkt_text_coverage: dict[str, dict[str, int]] = {}
    if args.pvkt_text_encoder != "none":
        pvkt_text_vocab = build_pvkt_text_vocab(
            train_rows,
            pvkt_text_map,
            min_freq=args.pvkt_text_min_freq,
            max_vocab_size=args.pvkt_text_vocab_size,
        )
        args.pvkt_text_vocab_size_effective = len(pvkt_text_vocab)
        pvkt_text_coverage = {
            split: collect_pvkt_text_coverage(rows, pvkt_text_map)
            for split, rows in split_rows.items()
        }
        print(
            json.dumps(
                {
                    "pvkt_text_coverage": pvkt_text_coverage,
                    "pvkt_text_vocab_size": len(pvkt_text_vocab),
                    "pvkt_text_encoder": args.pvkt_text_encoder,
                    "pvkt_text_field": args.pvkt_text_field,
                },
                ensure_ascii=False,
            )
        )
    else:
        args.pvkt_text_vocab_size_effective = 0
    question_text_vocab = None
    question_text_coverage: dict[str, dict[str, int]] = {}
    if args.question_text_encoder != "none":
        question_text_vocab = build_question_text_vocab(
            train_rows,
            min_freq=args.question_text_min_freq,
            max_vocab_size=args.question_text_vocab_size,
        )
        args.question_text_vocab_size_effective = len(question_text_vocab)
        question_text_coverage = {
            split: collect_question_text_coverage(rows)
            for split, rows in split_rows.items()
        }
        print(
            json.dumps(
                {
                    "question_text_coverage": question_text_coverage,
                    "question_text_vocab_size": len(question_text_vocab),
                    "question_text_encoder": args.question_text_encoder,
                },
                ensure_ascii=False,
            )
        )
    else:
        args.question_text_vocab_size_effective = 0
    _, pvkt_feature_keys, pvkt_feature_maps, pvkt_feature_mean, pvkt_feature_std = load_pvkt_features(args, split_rows)
    args.pvkt_feature_keys = pvkt_feature_keys
    args.pvkt_feature_mean = pvkt_feature_mean
    args.pvkt_feature_std = pvkt_feature_std
    args.pvkt_feature_dim = len(pvkt_feature_keys)
    if args.pvkt_feature_set != "none":
        print(json.dumps({"pvkt_feature_coverage": args.pvkt_feature_coverage}, ensure_ascii=False))
    image_feature_maps, image_feature_dim, image_coverage = load_image_embedding_maps(
        args.image_embed_cache,
        split_rows,
    )
    args.image_feature_dim = image_feature_dim
    args.image_embedding_coverage = image_coverage
    if args.image_embed_cache is not None:
        print(json.dumps({"image_embedding_coverage": image_coverage}, ensure_ascii=False))
    pvkt_text_embedding_maps, pvkt_text_feature_dim, pvkt_text_embedding_coverage = load_pvkt_text_embedding_maps(
        args.pvkt_text_embed_cache,
        split_rows,
    )
    args.pvkt_text_feature_dim = pvkt_text_feature_dim
    args.pvkt_text_embedding_coverage = pvkt_text_embedding_coverage
    if args.pvkt_text_embed_cache is not None:
        print(json.dumps({"pvkt_text_embedding_coverage": pvkt_text_embedding_coverage}, ensure_ascii=False))

    question_vocab = build_question_vocab(train_rows)
    knowledge_vocab = build_knowledge_vocab(train_rows)
    question_type_vocab = build_question_type_vocab(train_rows)
    question_type_counts = collect_question_type_counts(train_rows)
    save_json(
        args.save_dir / "vocab.json",
        {
            "question": question_vocab.to_dict(),
            "knowledge": knowledge_vocab.to_dict(),
            "question_type": question_type_vocab.to_dict(),
            "pvkt_text": pvkt_text_vocab.to_dict() if pvkt_text_vocab is not None else None,
            "question_text": question_text_vocab.to_dict() if question_text_vocab is not None else None,
        },
    )
    save_json(args.save_dir / "question_type_counts.json", dict(question_type_counts.most_common()))
    print(
        json.dumps(
            {"question_type_top_counts": question_type_counts.most_common(20)},
            ensure_ascii=False,
        )
    )

    if args.architecture == "interleaved_qr":
        train_labels = collect_interleaved_filtered_labels(
            train_rows,
            args.target_filter,
            selected_target_keys["train"],
        )
    else:
        train_labels = collect_current_fusion_filtered_labels(
            train_rows,
            args.target_filter,
            selected_target_keys["train"],
        )
    eff_pos_w, eff_neg_w, label_stats = resolve_class_weights(
        train_labels,
        loss_type=args.loss_type,
        auto_class_weight=args.auto_class_weight,
        pos_class_weight=args.pos_class_weight,
        neg_class_weight=args.neg_class_weight,
    )
    args.effective_pos_class_weight = eff_pos_w
    args.effective_neg_class_weight = eff_neg_w
    args.train_label_stats = label_stats

    collator_kwargs = {
        "question_vocab": question_vocab,
        "knowledge_vocab": knowledge_vocab,
        "question_type_vocab": question_type_vocab,
        "max_knowledge_per_item": args.max_knowledge_per_item,
        "target_filter": args.target_filter,
        "selected_target_keys": selected_target_keys["train"],
        "pvkt_feature_keys": pvkt_feature_keys,
        "pvkt_feature_mean": pvkt_feature_mean,
        "pvkt_feature_std": pvkt_feature_std,
        "image_feature_dim": image_feature_dim,
        "pvkt_text_map": pvkt_text_map,
        "pvkt_text_vocab": pvkt_text_vocab,
        "pvkt_text_max_tokens": args.pvkt_text_max_tokens if args.pvkt_text_encoder == "trainable_bow" else 0,
        "pvkt_text_feature_dim": pvkt_text_feature_dim,
        "question_text_vocab": question_text_vocab,
        "question_text_max_tokens": args.question_text_max_tokens if args.question_text_encoder != "none" else 0,
        "target_scratch_policy": args.target_scratch_policy,
        "scratch_feature_mode": args.scratch_feature_mode,
    }
    if args.architecture == "interleaved_qr":
        args.tokens_per_step = 4 if args.interleaved_prediction_mode == "ans_scratch" else (3 if args.interleaved_prediction_mode in {"ans", "ans_compact"} else 2)
        collator_cls = InterleavedQRCollator
        collator_kwargs["prediction_mode"] = args.interleaved_prediction_mode
    else:
        args.tokens_per_step = 1
        collator_cls = CausalDecoderCollator
    collator = collator_cls(
        pvkt_feature_map=pvkt_feature_maps["train"],
        image_feature_map=image_feature_maps["train"],
        pvkt_text_embedding_map=pvkt_text_embedding_maps["train"],
        **collator_kwargs,
    )
    valid_collator_kwargs = dict(collator_kwargs)
    valid_collator_kwargs["selected_target_keys"] = selected_target_keys["valid"]
    test_collator_kwargs = dict(collator_kwargs)
    test_collator_kwargs["selected_target_keys"] = selected_target_keys["test"]
    valid_collator = collator_cls(
        pvkt_feature_map=pvkt_feature_maps["valid"],
        image_feature_map=image_feature_maps["valid"],
        pvkt_text_embedding_map=pvkt_text_embedding_maps["valid"],
        **valid_collator_kwargs,
    )
    test_collator = collator_cls(
        pvkt_feature_map=pvkt_feature_maps["test"],
        image_feature_map=image_feature_maps["test"],
        pvkt_text_embedding_map=pvkt_text_embedding_maps["test"],
        **test_collator_kwargs,
    )

    train_dataset = SequenceWindowDataset(train_rows, args.max_seq_len, args.window_stride)
    valid_dataset = SequenceWindowDataset(valid_rows, args.max_seq_len, args.window_stride)
    test_dataset = SequenceWindowDataset(test_rows, args.max_seq_len, args.window_stride)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collator,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=valid_collator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=test_collator,
    )

    if args.debug_print_batch and args.architecture == "interleaved_qr":
        debug_batch = next(iter(train_loader))
        debug_text = format_interleaved_debug_batch(
            debug_batch,
            question_vocab=question_vocab,
            knowledge_vocab=knowledge_vocab,
            question_type_vocab=question_type_vocab,
            max_tokens=args.debug_max_tokens,
        )
        print(debug_text)
        (args.save_dir / "train_batch_alignment_debug.txt").write_text(debug_text + "\n", encoding="utf-8")

    if args.architecture == "interleaved_qr":
        model = CausalQRKT(
            content_mode=args.content_mode,
            use_question_type=args.use_question_type,
            question_vocab_size=len(question_vocab),
            knowledge_vocab_size=len(knowledge_vocab),
            question_type_vocab_size=len(question_type_vocab),
            qid_dim=args.qid_dim,
            knowledge_dim=args.knowledge_dim,
            question_type_dim=args.question_type_dim,
            response_dim=args.response_dim,
            token_type_dim=args.token_type_dim,
            response_encoding=args.response_encoding,
            kc_pooling=args.kc_pooling,
            d_model=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            ffn_dim=args.ffn_dim,
            dropout=args.dropout,
            max_token_len=args.max_seq_len * args.tokens_per_step,
            loss_type=args.loss_type,
            pos_class_weight=eff_pos_w,
            neg_class_weight=eff_neg_w,
            focal_gamma=args.focal_gamma,
            pvkt_feature_dim=len(pvkt_feature_keys),
            pvkt_proj_dim=args.pvkt_proj_dim,
            image_feature_dim=image_feature_dim,
            image_proj_dim=args.image_proj_dim,
            pvkt_text_encoder=args.pvkt_text_encoder,
            pvkt_text_vocab_size=len(pvkt_text_vocab) if pvkt_text_vocab is not None else 0,
            pvkt_text_dim=args.pvkt_text_dim,
            pvkt_text_proj_dim=args.pvkt_text_proj_dim,
            pvkt_text_feature_dim=pvkt_text_feature_dim,
            question_text_encoder=args.question_text_encoder,
            question_text_vocab_size=len(question_text_vocab) if question_text_vocab is not None else 0,
            question_text_dim=args.question_text_dim,
            question_text_proj_dim=args.question_text_proj_dim,
            use_pos_embedding=args.use_pos_embedding,
            tokens_per_step=args.tokens_per_step,
            attention_variant=args.attention_variant,
            stable_geometry_r=args.stable_geometry_r,
            stable_geometry_gamma=args.stable_geometry_gamma,
            scratch_token_fusion=(args.interleaved_prediction_mode in {"ans_scratch", "ans_compact"}),
            scratch_fusion_on_response=(args.interleaved_prediction_mode == "ans_compact"),
        ).to(device)
    else:
        model = CausalDecoderKT(
            content_mode=args.content_mode,
            use_question_type=args.use_question_type,
            question_vocab_size=len(question_vocab),
            knowledge_vocab_size=len(knowledge_vocab),
            question_type_vocab_size=len(question_type_vocab),
            qid_dim=args.qid_dim,
            knowledge_dim=args.knowledge_dim,
            question_type_dim=args.question_type_dim,
            response_dim=args.response_dim,
            response_encoding=args.response_encoding,
            kc_pooling=args.kc_pooling,
            d_model=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            ffn_dim=args.ffn_dim,
            dropout=args.dropout,
            max_seq_len=args.max_seq_len,
            loss_type=args.loss_type,
            pos_class_weight=eff_pos_w,
            neg_class_weight=eff_neg_w,
            focal_gamma=args.focal_gamma,
            pvkt_feature_dim=len(pvkt_feature_keys),
            pvkt_proj_dim=args.pvkt_proj_dim,
            pvkt_integration=args.pvkt_integration,
            pvkt_residual_logit_scale=args.pvkt_residual_logit_scale,
            image_feature_dim=image_feature_dim,
            image_proj_dim=args.image_proj_dim,
            pvkt_text_encoder=args.pvkt_text_encoder,
            pvkt_text_vocab_size=len(pvkt_text_vocab) if pvkt_text_vocab is not None else 0,
            pvkt_text_dim=args.pvkt_text_dim,
            pvkt_text_proj_dim=args.pvkt_text_proj_dim,
        ).to(device)

    num_trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(
        json.dumps(
            {
                "model_trainable_parameters": num_trainable_parameters,
                "model_parameter_millions": round(num_trainable_parameters / 1_000_000, 3),
            }
        )
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, len(train_loader) * args.num_epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available() and device.type == "cuda")

    save_json(args.save_dir / "train_args.json", vars(args))
    wandb_run = None
    if args.use_wandb:
        if wandb is None:
            raise ImportError("wandb is not installed in the current environment.")
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_name,
            mode=args.wandb_mode,
            config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        )

    best_valid_score = float("-inf")
    history = []
    start_time = time.time()
    for epoch in range(1, args.num_epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, epoch)
        valid_metrics, valid_bins = evaluate(model, valid_loader, args.history_bin_edges)
        row = {"epoch": epoch, "train": train_metrics.to_dict(), "valid": valid_metrics.to_dict()}
        if valid_bins:
            row["valid_history_bins"] = valid_bins
        history.append(row)
        print(json.dumps(row, ensure_ascii=False, indent=2))
        save_json(args.save_dir / "metrics.json", history)

        if wandb_run is not None:
            wandb_run.log(
                {
                    "epoch": epoch,
                    **{f"train/{key}": value for key, value in train_metrics.to_dict().items()},
                    **{f"valid/{key}": value for key, value in valid_metrics.to_dict().items()},
                }
            )

        valid_score = select_metric_value(valid_metrics, args.select_metric)
        if valid_score > best_valid_score:
            best_valid_score = valid_score
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "valid_metrics": valid_metrics.to_dict(),
                    "select_metric": args.select_metric,
                    "select_metric_value": valid_score,
                },
                args.save_dir / "best.pt",
            )

    checkpoint = torch.load(args.save_dir / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics, test_bins = evaluate(model, test_loader, args.history_bin_edges)
    prediction_rows = 0
    if args.write_predictions:
        prediction_rows = write_predictions(model, test_loader, args.save_dir / "test_predictions.jsonl")
    final_report = {
        "model_family": "causal_decoder_kt",
        "architecture": args.architecture,
        "local_input_source": args.local_input_source,
        "selected_generic_dir": args.selected_generic_dir.as_posix() if args.selected_generic_dir else None,
        "selected_feature_sidecar_root": (
            args.selected_feature_sidecar_root.as_posix() if args.selected_feature_sidecar_root else None
        ),
        "num_trainable_parameters": num_trainable_parameters,
        "model_parameter_millions": round(num_trainable_parameters / 1_000_000, 3),
        "content_mode": args.content_mode,
        "response_encoding": args.response_encoding,
        "kc_pooling": args.kc_pooling,
        "interleaved_prediction_mode": args.interleaved_prediction_mode,
        "question_text_encoder": args.question_text_encoder,
        "question_text_max_tokens": args.question_text_max_tokens,
        "question_text_vocab_size": len(question_text_vocab) if question_text_vocab is not None else 0,
        "question_text_coverage": question_text_coverage,
        "question_kc_override_file": args.question_kc_override_file.as_posix()
        if args.question_kc_override_file
        else None,
        "question_kc_override_mode": args.question_kc_override_mode,
        "question_kc_override_size": args.question_kc_override_size,
        "question_kc_override_step_coverage": question_kc_override_step_coverage,
        "question_kc_override_target_coverage": question_kc_override_target_coverage,
        "use_question_type": bool(args.use_question_type),
        "use_pos_embedding": bool(args.use_pos_embedding),
        "attention_variant": args.attention_variant,
        "stable_geometry_r": args.stable_geometry_r,
        "stable_geometry_gamma": args.stable_geometry_gamma,
        "interaction_step_tokens": args.tokens_per_step,
        "pvkt_feature_set": args.pvkt_feature_set,
        "pvkt_feature_dim": len(pvkt_feature_keys),
        "pvkt_feature_coverage": getattr(args, "pvkt_feature_coverage", {}),
        "pvkt_integration": args.pvkt_integration,
        "image_embed_cache": args.image_embed_cache.as_posix() if args.image_embed_cache else None,
        "image_feature_dim": image_feature_dim,
        "image_embedding_coverage": image_coverage,
        "target_scratch_policy": args.target_scratch_policy,
        "pvkt_text_jsonl": args.pvkt_text_jsonl.as_posix() if args.pvkt_text_jsonl else None,
        "pvkt_text_encoder": args.pvkt_text_encoder,
        "pvkt_text_embed_cache": args.pvkt_text_embed_cache.as_posix() if args.pvkt_text_embed_cache else None,
        "pvkt_text_feature_dim": pvkt_text_feature_dim,
        "pvkt_text_embedding_coverage": pvkt_text_embedding_coverage,
        "pvkt_text_field": args.pvkt_text_field,
        "pvkt_text_max_tokens": args.pvkt_text_max_tokens,
        "pvkt_text_vocab_size": len(pvkt_text_vocab) if pvkt_text_vocab is not None else 0,
        "pvkt_text_coverage": pvkt_text_coverage,
        "scratch_feature_mode": args.scratch_feature_mode,
        "best_epoch": checkpoint["epoch"],
        "best_valid": checkpoint["valid_metrics"],
        "select_metric": checkpoint.get("select_metric", args.select_metric),
        "select_metric_value": checkpoint.get("select_metric_value"),
        "test": test_metrics.to_dict(),
        "test_history_bins": test_bins,
        "test_prediction_rows": prediction_rows,
        "selected_target_key_counts": args.selected_target_key_counts,
        "elapsed_seconds": round(time.time() - start_time, 2),
        "num_train_windows": len(train_dataset),
        "num_valid_windows": len(valid_dataset),
        "num_test_windows": len(test_dataset),
    }
    save_json(args.save_dir / "final_report.json", final_report)
    print(json.dumps(final_report, ensure_ascii=False, indent=2))

    if wandb_run is not None:
        wandb_run.summary.update(
            {
                "best_epoch": checkpoint["epoch"],
                **{f"best_valid/{key}": value for key, value in checkpoint["valid_metrics"].items()},
                **{f"test/{key}": value for key, value in test_metrics.to_dict().items()},
            }
        )
        wandb_run.finish()


if __name__ == "__main__":
    main()
