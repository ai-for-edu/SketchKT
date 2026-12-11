#!/usr/bin/env python3
"""
Factorized KT sanity baselines.

Modes intentionally separate:
- response_only: history correctness only, no target identity/content.
- target_qid_only / target_kc_only / target_qid_kc: target prior only, no history correctness.
- response_target_*: history correctness plus target prior, no history qid/kc sequence.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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

from tkt.train_scratch_profile_kt import (  # noqa: E402
    SequenceWindowDataset,
    Vocabulary,
    collect_sequence_labels,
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


MODES = (
    "response_only",
    "target_qid_only",
    "target_kc_only",
    "target_qid_kc",
    "response_target_qid",
    "response_target_kc",
    "response_target_qid_kc",
)

TARGET_FILTERS = (
    "all",
    "known_kc",
    "same_kc_history",
    "known_same_kc_history",
)

UNKNOWN_KCS = {"", "kg_unknown", "kg_missing", "unknown", "none", "null"}
PVKT_RAW_EXCLUDE_SUBSTRINGS = (
    "evidence",
    "guess_risk",
    "teacher_weight",
)
PVKT_COVERAGE_FEATURES = {
    "pvkt_history_count",
    "pvkt_target_kc_coverage",
    "pvkt_target_known_kc_count",
}
PVKT_CONTENT_EXCLUDE_FEATURES = PVKT_COVERAGE_FEATURES
KT_STATE_FEATURES = {
    "kt_history_count",
    "kt_correct_rate_mean",
    "kt_recent_correct_rate_mean",
    "kt_recent_incorrect_rate",
    "kt_target_kc_coverage",
    "kt_target_known_kc_count",
    "kt_target_kc_correct_rate_min",
    "kt_target_kc_correct_rate_max",
    "kt_target_kc_recent_correct_rate_min",
    "kt_target_kc_recent_correct_rate_max",
}
PVKT_KC_STATE_FEATURES = {
    "pvkt_mastery_score_mean",
    "pvkt_evidence_weighted_mastery_score_mean",
    "pvkt_recent_mastery_score_mean",
    "pvkt_signal_positive_rate",
    "pvkt_signal_partial_rate",
    "pvkt_signal_negative_rate",
    "pvkt_recent_bad_rate",
    "pvkt_recent_negative_rate",
    "pvkt_error_calculation_or_algebra_rate",
    "pvkt_error_conceptual_or_setup_rate",
    "pvkt_error_missing_or_incomplete_step_rate",
    "pvkt_error_misread_question_or_format_rate",
    "pvkt_error_unreadable_or_insufficient_rate",
    "pvkt_process_quality_mean",
    "pvkt_quality_weight_mean",
    "pvkt_observed_history_count",
    "pvkt_confidence_mean",
    "pvkt_evidence_strength_mean",
    "pvkt_guess_risk_mean",
    "pvkt_teacher_weight_mean",
    "pvkt_target_kc_mastery_min",
    "pvkt_target_kc_mastery_max",
    "pvkt_target_kc_negative_max",
    "pvkt_target_kc_recent_bad_max",
    "pvkt_target_kc_conceptual_error_max",
    "pvkt_target_kc_missing_step_error_max",
    "pvkt_target_kc_guess_risk_max",
    "pvkt_target_kc_evidence_strength_min",
}
PVKT_KT_DELTA_FEATURES = {
    "pvkt_minus_kt_mastery_mean",
    "pvkt_minus_kt_recent_mastery_mean",
    "pvkt_minus_kt_target_mastery_min",
    "pvkt_kt_coverage_gap",
}
PVKT_GATE_FEATURES = {
    "pvkt_process_quality_mean",
    "pvkt_teacher_weight_mean",
    "pvkt_target_kc_coverage",
    "pvkt_quality_weight_mean",
    "pvkt_minus_kt_mastery_mean",
    "pvkt_minus_kt_recent_mastery_mean",
    "pvkt_minus_kt_target_mastery_min",
    "pvkt_kt_coverage_gap",
    "kt_target_kc_coverage",
}
PVKT_KC_STATE_COVERAGE_FEATURES = PVKT_COVERAGE_FEATURES | {
    "pvkt_target_kc_coverage",
    "pvkt_target_known_kc_count",
}
PVKT_GATE_META_FEATURES = {
    "pvkt_process_quality_mean",
    "pvkt_quality_weight_mean",
    "pvkt_teacher_weight_mean",
    "pvkt_observed_history_count",
    "pvkt_target_kc_coverage",
    "pvkt_target_known_kc_count",
}
PVKT_GATED_SIGNAL_FEATURES = (PVKT_KC_STATE_FEATURES | PVKT_KT_DELTA_FEATURES) - PVKT_GATE_META_FEATURES
PVKT_ENGINEERED_GATE_FEATURE = "pvkt_quality_coverage_teacher_gate"
PVKT_ENGINEERED_GATED_PREFIX = "gated__"
STRICT_RESIDUAL_PVKT_FEATURE_SET = "strict_residual_quality_gated_kt_pvkt_state"


def clean_kcs(step: dict) -> set[str]:
    out = set()
    for kc in step.get("knowledge_ids") or []:
        key = str(kc).strip()
        low = key.lower()
        if not key or low in UNKNOWN_KCS or low.startswith("kg_unknown"):
            continue
        out.add(key)
    return out


def target_passes_filter(target: dict, history: Sequence[dict], target_filter: str) -> bool:
    if target_filter == "all":
        return True
    target_kcs = clean_kcs(target)
    known = bool(target_kcs)
    hist_kcs = set()
    for step in history:
        hist_kcs.update(clean_kcs(step))
    same = bool(target_kcs & hist_kcs)
    if target_filter == "known_kc":
        return known
    if target_filter == "same_kc_history":
        return same
    if target_filter == "known_same_kc_history":
        return known and same
    raise ValueError(f"Unsupported target_filter: {target_filter}")


def build_question_vocab(train_rows: List[dict]) -> Vocabulary:
    qids = []
    for row in train_rows:
        for step in row["sequence"]:
            qids.append(str(step.get("question_id") or ""))
    return Vocabulary(qids)


def build_knowledge_vocab(train_rows: List[dict]) -> Vocabulary:
    knowledge = []
    for row in train_rows:
        for step in row["sequence"]:
            knowledge.extend(str(k) for k in (step.get("knowledge_ids") or []))
    return Vocabulary(knowledge)


def collect_filtered_labels(rows: List[dict], target_filter: str) -> List[int]:
    labels: List[int] = []
    for row in rows:
        seq = row.get("sequence", [])
        for t in range(len(seq) - 1):
            target = seq[t + 1]
            if target_passes_filter(target, seq[: t + 1], target_filter):
                labels.append(int(target.get("is_correct", 0)))
    if not labels:
        return collect_sequence_labels(rows)
    return labels


def load_pvkt_feature_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"PVKT feature file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def select_pvkt_feature_keys(feature_set: str, rows: list[dict[str, Any]]) -> list[str]:
    if feature_set == "none":
        return []
    keys: set[str] = set()
    for row in rows:
        keys.update(str(key) for key in (row.get("features") or {}))
    if feature_set == "coverage":
        return sorted(key for key in keys if key in PVKT_COVERAGE_FEATURES)
    if feature_set == "kt_state":
        return sorted(key for key in keys if key in KT_STATE_FEATURES)
    if feature_set == "kt_pvkt_state":
        return sorted(key for key in keys if key in (KT_STATE_FEATURES | PVKT_KC_STATE_FEATURES))
    if feature_set == "kt_pvkt_delta_state":
        return sorted(key for key in keys if key in (KT_STATE_FEATURES | PVKT_KC_STATE_FEATURES | PVKT_KT_DELTA_FEATURES))
    if feature_set == "quality_gated_kt_pvkt_state":
        return sorted(
            key
            for key in keys
            if key in (KT_STATE_FEATURES | PVKT_KC_STATE_FEATURES | PVKT_KT_DELTA_FEATURES | PVKT_GATE_FEATURES)
        )
    if feature_set in {"residual_quality_gated_kt_pvkt_state", STRICT_RESIDUAL_PVKT_FEATURE_SET}:
        gated = [
            f"{PVKT_ENGINEERED_GATED_PREFIX}{key}"
            for key in sorted(key for key in keys if key in PVKT_GATED_SIGNAL_FEATURES)
        ]
        return sorted(key for key in keys if key in KT_STATE_FEATURES) + [PVKT_ENGINEERED_GATE_FEATURE] + gated
    if feature_set == "raw":
        return sorted(
            key
            for key in keys
            if key.startswith("pvkt_") and not any(part in key for part in PVKT_RAW_EXCLUDE_SUBSTRINGS)
        )
    if feature_set == "raw_content":
        return sorted(
            key
            for key in keys
            if key.startswith("pvkt_")
            and key not in PVKT_CONTENT_EXCLUDE_FEATURES
            and not any(part in key for part in PVKT_RAW_EXCLUDE_SUBSTRINGS)
        )
    if feature_set == "evidence":
        return sorted(key for key in keys if key.startswith("pvkt_"))
    if feature_set == "evidence_content":
        return sorted(
            key for key in keys if key.startswith("pvkt_") and key not in PVKT_CONTENT_EXCLUDE_FEATURES
        )
    if feature_set == "kc_state":
        return sorted(key for key in keys if key in (PVKT_KC_STATE_FEATURES | PVKT_KC_STATE_COVERAGE_FEATURES))
    if feature_set == "kc_state_content":
        return sorted(key for key in keys if key in PVKT_KC_STATE_FEATURES)
    if feature_set == "full_pvkt9_state":
        return sorted(keys)
    raise ValueError(f"Unsupported PVKT feature set: {feature_set}")


def pvkt_quality_gate(features: dict[str, Any]) -> float:
    quality = max(0.0, min(1.0, float(features.get("pvkt_process_quality_mean") or 0.0)))
    coverage = max(0.0, min(1.0, float(features.get("pvkt_target_kc_coverage") or 0.0)))
    teacher = max(0.0, min(1.0, float(features.get("pvkt_teacher_weight_mean") or 0.0)))
    observed = 1.0 if float(features.get("pvkt_observed_history_count") or 0.0) > 0.0 else 0.0
    return quality * coverage * teacher * observed


def pvkt_feature_value(features: dict[str, Any], name: str) -> float:
    if name == PVKT_ENGINEERED_GATE_FEATURE:
        return pvkt_quality_gate(features)
    if name.startswith(PVKT_ENGINEERED_GATED_PREFIX):
        base_name = name[len(PVKT_ENGINEERED_GATED_PREFIX) :]
        return pvkt_quality_gate(features) * float(features.get(base_name) or 0.0)
    return float(features.get(name) or 0.0)


def build_pvkt_feature_map(
    rows: list[dict[str, Any]],
    feature_keys: Sequence[str],
) -> dict[tuple[str, int], list[float]]:
    out: dict[tuple[str, int], list[float]] = {}
    for row in rows:
        sequence_id = str(row.get("sequence_id") or "")
        if not sequence_id:
            continue
        key = (sequence_id, int(row.get("history_index", 0)))
        features = row.get("features") or {}
        out[key] = [pvkt_feature_value(features, name) for name in feature_keys]
    return out


def compute_pvkt_normalization(
    feature_map: dict[tuple[str, int], list[float]],
    feature_dim: int,
) -> tuple[list[float], list[float]]:
    if feature_dim == 0 or not feature_map:
        return [], []
    tensor = torch.tensor(list(feature_map.values()), dtype=torch.float32)
    mean = tensor.mean(dim=0)
    std = tensor.std(dim=0).clamp_min(1e-6)
    return mean.tolist(), std.tolist()


class FactorizedCollator:
    def __init__(
        self,
        *,
        question_vocab: Vocabulary | None,
        knowledge_vocab: Vocabulary | None,
        max_knowledge_per_item: int,
        target_filter: str,
        pvkt_feature_map: dict[tuple[str, int], list[float]] | None = None,
        pvkt_feature_keys: Sequence[str] = (),
        pvkt_feature_mean: Sequence[float] = (),
        pvkt_feature_std: Sequence[float] = (),
    ):
        self.question_vocab = question_vocab
        self.knowledge_vocab = knowledge_vocab
        self.max_knowledge_per_item = max_knowledge_per_item
        self.target_filter = target_filter
        self.pvkt_feature_map = pvkt_feature_map or {}
        self.pvkt_feature_keys = list(pvkt_feature_keys)
        self.pvkt_feature_mean = list(pvkt_feature_mean)
        self.pvkt_feature_std = list(pvkt_feature_std)

    def encode_knowledge_ids(self, knowledge_ids: Sequence[str]) -> List[int]:
        assert self.knowledge_vocab is not None
        ids = [self.knowledge_vocab.encode(str(k)) for k in knowledge_ids[: self.max_knowledge_per_item]]
        if len(ids) < self.max_knowledge_per_item:
            ids.extend([self.knowledge_vocab.pad_id] * (self.max_knowledge_per_item - len(ids)))
        return ids

    def __call__(self, batch: List[dict]) -> Dict[str, torch.Tensor]:
        batch_size = len(batch)
        max_steps = max(len(x["sequence"]) - 1 for x in batch)
        qpad = self.question_vocab.pad_id if self.question_vocab is not None else 0
        kpad = self.knowledge_vocab.pad_id if self.knowledge_vocab is not None else 0

        hist_resp = torch.full((batch_size, max_steps), 2, dtype=torch.long)
        query_qids = torch.full((batch_size, max_steps), qpad, dtype=torch.long)
        query_knowledge_ids = torch.full(
            (batch_size, max_steps, self.max_knowledge_per_item),
            kpad,
            dtype=torch.long,
        )
        labels = torch.zeros(batch_size, max_steps, dtype=torch.float32)
        pred_mask = torch.zeros(batch_size, max_steps, dtype=torch.bool)
        loss_mask = torch.zeros(batch_size, max_steps, dtype=torch.bool)
        history_lengths = torch.zeros(batch_size, max_steps, dtype=torch.long)
        pvkt_features = torch.zeros(batch_size, max_steps, len(self.pvkt_feature_keys), dtype=torch.float32)
        pvkt_raw_features = torch.zeros(batch_size, max_steps, len(self.pvkt_feature_keys), dtype=torch.float32)

        for bidx, sample in enumerate(batch):
            seq = sample["sequence"]
            window_start = int(sample.get("window_start", 0))
            for t in range(len(seq) - 1):
                hist = seq[t]
                nxt = seq[t + 1]
                pred_mask[bidx, t] = True
                loss_mask[bidx, t] = target_passes_filter(nxt, seq[: t + 1], self.target_filter)
                labels[bidx, t] = float(nxt["is_correct"])
                history_lengths[bidx, t] = window_start + t + 1
                hist_resp[bidx, t] = int(hist["is_correct"])
                if self.pvkt_feature_keys:
                    key = (str(sample.get("sequence_id") or ""), window_start + t)
                    raw_features = self.pvkt_feature_map.get(key)
                    if raw_features is not None:
                        pvkt_raw_features[bidx, t] = torch.tensor(raw_features, dtype=torch.float32)
                        values = []
                        for value, mean, std in zip(raw_features, self.pvkt_feature_mean, self.pvkt_feature_std):
                            values.append((float(value) - float(mean)) / max(1e-6, float(std)))
                        pvkt_features[bidx, t] = torch.tensor(values, dtype=torch.float32)
                if self.question_vocab is not None:
                    query_qids[bidx, t] = self.question_vocab.encode(str(nxt.get("question_id") or ""))
                if self.knowledge_vocab is not None:
                    query_knowledge_ids[bidx, t] = torch.tensor(
                        self.encode_knowledge_ids(nxt.get("knowledge_ids", [])),
                        dtype=torch.long,
                    )

        return {
            "hist_resp": hist_resp,
            "query_qids": query_qids,
            "query_knowledge_ids": query_knowledge_ids,
            "labels": labels,
            "pred_mask": pred_mask,
            "loss_mask": loss_mask,
            "history_lengths": history_lengths,
            "pvkt_features": pvkt_features,
            "pvkt_raw_features": pvkt_raw_features,
        }


class FactorizedKT(nn.Module):
    def __init__(
        self,
        *,
        mode: str,
        question_vocab_size: int,
        knowledge_vocab_size: int,
        qid_dim: int,
        knowledge_dim: int,
        response_dim: int,
        d_model: int,
        question_layers: int,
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
        pvkt_feature_set: str = "none",
        pvkt_feature_keys: Sequence[str] = (),
        pvkt_gate_supervision_weight: float = 0.0,
        pvkt_gate_target: str = "quality_coverage",
        pvkt_residual_logit_scale: float = 0.5,
    ):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.loss_type = loss_type
        self.pos_class_weight = float(pos_class_weight)
        self.neg_class_weight = float(neg_class_weight)
        self.focal_gamma = float(focal_gamma)

        self.uses_response = mode.startswith("response")
        self.uses_qid = "qid" in mode
        self.uses_kc = "kc" in mode
        self.pvkt_feature_dim = int(pvkt_feature_dim)
        self.pvkt_feature_set = pvkt_feature_set
        self.pvkt_feature_keys = list(pvkt_feature_keys)
        self.pvkt_gate_supervision_weight = float(pvkt_gate_supervision_weight)
        self.pvkt_gate_target = pvkt_gate_target
        self.pvkt_residual_logit_scale = float(pvkt_residual_logit_scale)
        self.quality_gated_pvkt = pvkt_feature_set == "quality_gated_kt_pvkt_state"
        self.strict_residual_pvkt = pvkt_feature_set == STRICT_RESIDUAL_PVKT_FEATURE_SET
        self.kt_feature_indices = [
            idx for idx, key in enumerate(self.pvkt_feature_keys) if key in KT_STATE_FEATURES
        ]
        self.pvkt_state_feature_indices = [
            idx
            for idx, key in enumerate(self.pvkt_feature_keys)
            if key in (PVKT_KC_STATE_FEATURES | PVKT_KT_DELTA_FEATURES)
        ]
        self.gate_feature_indices = [
            idx for idx, key in enumerate(self.pvkt_feature_keys) if key in PVKT_GATE_FEATURES
        ]
        self.engineered_residual_feature_indices = [
            idx for idx, key in enumerate(self.pvkt_feature_keys) if key.startswith(PVKT_ENGINEERED_GATED_PREFIX)
        ]
        self.raw_feature_index = {key: idx for idx, key in enumerate(self.pvkt_feature_keys)}

        self.response_embed = nn.Embedding(3, response_dim)
        self.question_embed = nn.Embedding(max(1, question_vocab_size), qid_dim, padding_idx=0)
        self.knowledge_embed = nn.Embedding(max(1, knowledge_vocab_size), knowledge_dim, padding_idx=0)
        self.pvkt_proj = (
            nn.Sequential(
                nn.LayerNorm(self.pvkt_feature_dim),
                nn.Linear(self.pvkt_feature_dim, pvkt_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(pvkt_proj_dim, pvkt_proj_dim),
            )
            if self.pvkt_feature_dim > 0
            and not self.quality_gated_pvkt
            and not self.strict_residual_pvkt
            else None
        )
        if self.quality_gated_pvkt and (not self.kt_feature_indices or not self.pvkt_state_feature_indices):
            raise ValueError(
                "quality_gated_kt_pvkt_state requires both KT_STATE_FEATURES and PVKT_KC_STATE_FEATURES."
            )
        if self.strict_residual_pvkt and (
            not self.kt_feature_indices
            or not self.engineered_residual_feature_indices
            or PVKT_ENGINEERED_GATE_FEATURE not in self.raw_feature_index
        ):
            raise ValueError(
                f"{STRICT_RESIDUAL_PVKT_FEATURE_SET} requires KT state, engineered gated PVKT residual features, and the engineered gate."
            )
        self.kt_state_proj = (
            nn.Sequential(
                nn.LayerNorm(len(self.kt_feature_indices)),
                nn.Linear(len(self.kt_feature_indices), pvkt_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(pvkt_proj_dim, pvkt_proj_dim),
            )
            if self.quality_gated_pvkt or self.strict_residual_pvkt
            else None
        )
        self.pvkt_residual_proj = (
            nn.Sequential(
                nn.LayerNorm(
                    len(self.pvkt_state_feature_indices)
                    if self.quality_gated_pvkt
                    else len(self.engineered_residual_feature_indices)
                ),
                nn.Linear(
                    len(self.pvkt_state_feature_indices)
                    if self.quality_gated_pvkt
                    else len(self.engineered_residual_feature_indices),
                    pvkt_proj_dim,
                ),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(pvkt_proj_dim, pvkt_proj_dim),
            )
            if self.quality_gated_pvkt or self.strict_residual_pvkt
            else None
        )
        self.gate_proj = (
            nn.Sequential(
                nn.LayerNorm(len(self.gate_feature_indices)),
                nn.Linear(len(self.gate_feature_indices), max(16, pvkt_proj_dim // 2)),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(max(16, pvkt_proj_dim // 2), 1),
            )
            if self.quality_gated_pvkt
            else None
        )

        self.response_proj = nn.Sequential(
            nn.Linear(response_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.response_encoder = nn.TransformerEncoder(encoder_layer, num_layers=question_layers)

        feature_dim = 0
        if self.uses_response:
            feature_dim += d_model
        if self.uses_qid:
            feature_dim += qid_dim
        if self.uses_kc:
            feature_dim += knowledge_dim
        if self.pvkt_proj is not None:
            feature_dim += pvkt_proj_dim
        if self.kt_state_proj is not None:
            feature_dim += pvkt_proj_dim
        if feature_dim == 0:
            feature_dim = 1
            self.bias_feature = nn.Parameter(torch.zeros(1))
        else:
            self.bias_feature = None

        self.classifier = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.residual_classifier = (
            nn.Sequential(
                nn.LayerNorm(pvkt_proj_dim),
                nn.Linear(pvkt_proj_dim, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 1),
            )
            if self.quality_gated_pvkt or self.strict_residual_pvkt
            else None
        )

    def _mean_pool_knowledge(self, ids: torch.Tensor) -> torch.Tensor:
        emb = self.knowledge_embed(ids)
        mask = (ids != 0).float().unsqueeze(-1)
        denom = mask.sum(dim=-2).clamp_min(1.0)
        return (emb * mask).sum(dim=-2) / denom

    def _compute_loss(self, logits: torch.Tensor, labels: torch.Tensor, pred_mask: torch.Tensor) -> torch.Tensor:
        if not bool(pred_mask.any()):
            return logits.sum() * 0.0
        logits = logits[pred_mask]
        labels = labels[pred_mask]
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

    @staticmethod
    def _select_feature_columns(features: torch.Tensor, indices: Sequence[int]) -> torch.Tensor:
        idx = torch.tensor(list(indices), dtype=torch.long, device=features.device)
        return features.index_select(dim=-1, index=idx)

    def _raw_feature(self, raw_features: torch.Tensor, name: str, default: float = 0.0) -> torch.Tensor:
        idx = self.raw_feature_index.get(name)
        if idx is None:
            return torch.full(raw_features.shape[:2], float(default), dtype=raw_features.dtype, device=raw_features.device)
        return raw_features[..., idx]

    def _gate_target(self, raw_features: torch.Tensor) -> torch.Tensor:
        quality = self._raw_feature(raw_features, "pvkt_process_quality_mean").clamp(0.0, 1.0)
        coverage = self._raw_feature(raw_features, "pvkt_target_kc_coverage", default=1.0).clamp(0.0, 1.0)
        teacher = self._raw_feature(raw_features, "pvkt_teacher_weight_mean", default=1.0).clamp(0.0, 1.0)
        observed = (self._raw_feature(raw_features, "pvkt_observed_history_count") > 0).to(raw_features.dtype)
        if self.pvkt_gate_target == "quality":
            target = quality
        elif self.pvkt_gate_target == "quality_coverage":
            target = quality * coverage
        elif self.pvkt_gate_target == "quality_coverage_teacher":
            target = quality * coverage * teacher
        else:
            raise ValueError(f"Unsupported pvkt_gate_target: {self.pvkt_gate_target}")
        return (target * observed).clamp(0.0, 1.0)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        labels = batch["labels"].to(device)
        pred_mask = batch["pred_mask"].to(device)
        loss_mask = batch.get("loss_mask", batch["pred_mask"]).to(device)
        features = []
        pvkt_features = batch["pvkt_features"].to(device)
        pvkt_raw_features = batch.get("pvkt_raw_features")
        if pvkt_raw_features is not None:
            pvkt_raw_features = pvkt_raw_features.to(device)

        if self.uses_response:
            hist_resp = batch["hist_resp"].to(device).clamp(min=0, max=2)
            hidden = self.response_proj(self.response_embed(hist_resp))
            seq_len = hidden.size(1)
            hidden = hidden + self.pos_embed[:, :seq_len, :]
            causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)
            hidden = self.response_encoder(hidden, mask=causal_mask, src_key_padding_mask=~pred_mask)
            hidden = hidden * pred_mask.unsqueeze(-1).to(hidden.dtype)
            features.append(hidden)
        if self.uses_qid:
            features.append(self.question_embed(batch["query_qids"].to(device)))
        if self.uses_kc:
            features.append(self._mean_pool_knowledge(batch["query_knowledge_ids"].to(device)))
        if self.pvkt_proj is not None:
            features.append(self.pvkt_proj(pvkt_features))
        gate = None
        strict_residual_features = None
        if self.quality_gated_pvkt:
            kt_features = self._select_feature_columns(pvkt_features, self.kt_feature_indices)
            pvkt_state_features = self._select_feature_columns(pvkt_features, self.pvkt_state_feature_indices)
            gate_features = self._select_feature_columns(pvkt_features, self.gate_feature_indices)
            features.append(self.kt_state_proj(kt_features))
        if self.strict_residual_pvkt:
            kt_features = self._select_feature_columns(pvkt_features, self.kt_feature_indices)
            strict_residual_features = self._select_feature_columns(
                pvkt_features,
                self.engineered_residual_feature_indices,
            )
            features.append(self.kt_state_proj(kt_features))
        if features:
            fused = torch.cat(features, dim=-1)
        else:
            fused = self.bias_feature.view(1, 1, 1).expand(labels.size(0), labels.size(1), 1)

        logits = self.classifier(fused).squeeze(-1)
        if self.quality_gated_pvkt:
            assert self.pvkt_residual_proj is not None
            assert self.residual_classifier is not None
            assert self.gate_proj is not None
            residual_hidden = self.pvkt_residual_proj(pvkt_state_features)
            residual_logits = self.residual_classifier(residual_hidden).squeeze(-1)
            gate = torch.sigmoid(self.gate_proj(gate_features)).squeeze(-1)
            logits = logits + gate * residual_logits
        if self.strict_residual_pvkt:
            assert self.pvkt_residual_proj is not None
            assert self.residual_classifier is not None
            assert strict_residual_features is not None
            residual_hidden = self.pvkt_residual_proj(strict_residual_features)
            residual_logits = self.residual_classifier(residual_hidden).squeeze(-1)
            logits = logits + self.pvkt_residual_logit_scale * residual_logits
            if pvkt_raw_features is not None:
                gate = self._raw_feature(pvkt_raw_features, PVKT_ENGINEERED_GATE_FEATURE).clamp(0.0, 1.0)
        loss = self._compute_loss(logits, labels, loss_mask)
        if (
            self.quality_gated_pvkt
            and self.pvkt_gate_supervision_weight > 0.0
            and gate is not None
            and pvkt_raw_features is not None
            and bool(loss_mask.any())
        ):
            gate_target = self._gate_target(pvkt_raw_features)
            gate_loss = F.mse_loss(gate[loss_mask], gate_target[loss_mask])
            loss = loss + self.pvkt_gate_supervision_weight * gate_loss
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()
        if gate is None:
            gate_mean = torch.tensor(0.0, device=device)
        elif bool(loss_mask.any()):
            gate_mean = gate[loss_mask].mean()
        else:
            gate_mean = gate.mean()
        return {
            "loss": loss,
            "logits": logits,
            "probs": probs,
            "preds": preds,
            "labels": labels,
            "pred_mask": loss_mask,
            "gate_mean": gate_mean,
        }


def parse_args():
    parser = argparse.ArgumentParser(description="Factorized KT sanity baseline")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--mode", type=str, required=True, choices=MODES)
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
    parser.add_argument("--response-dim", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--question-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ffn-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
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
        help="Directory containing {split}_pvkt_feedback_features.jsonl. Disabled when omitted.",
    )
    parser.add_argument(
        "--pvkt-feature-set",
        type=str,
        default="none",
        choices=[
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
        ],
        help="PVKT aggregate feature subset to append to the Temporal KT model.",
    )
    parser.add_argument("--pvkt-proj-dim", type=int, default=64)
    parser.add_argument(
        "--pvkt-residual-logit-scale",
        type=float,
        default=0.5,
        help="Conservative scale for strict residual PVKT logits.",
    )
    parser.add_argument(
        "--pvkt-gate-supervision-weight",
        type=float,
        default=0.0,
        help="Optional auxiliary BCE weight that nudges quality_gated_kt_pvkt_state gates toward a sketch-quality target.",
    )
    parser.add_argument(
        "--pvkt-gate-target",
        type=str,
        default="quality_coverage",
        choices=["quality", "quality_coverage", "quality_coverage_teacher"],
        help="Soft target used when --pvkt-gate-supervision-weight > 0.",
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
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use-wandb", action="store_true", default=False)
    parser.add_argument("--wandb-project", type=str, default="SketchKT")
    parser.add_argument("--wandb-name", type=str, default=None)
    parser.add_argument("--wandb-mode", type=str, default="offline", choices=["online", "offline", "disabled"])
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    train_rows = load_jsonl(args.dataset_dir / "train_sequences.jsonl", args.train_limit)
    valid_rows = load_jsonl(args.dataset_dir / "valid_sequences.jsonl", args.valid_limit)
    test_rows = load_jsonl(args.dataset_dir / "test_sequences.jsonl", args.test_limit)

    pvkt_feature_rows: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test": []}
    pvkt_feature_keys: list[str] = []
    pvkt_feature_maps: dict[str, dict[tuple[str, int], list[float]]] = {"train": {}, "valid": {}, "test": {}}
    pvkt_feature_mean: list[float] = []
    pvkt_feature_std: list[float] = []
    if args.pvkt_feature_set != "none":
        if args.pvkt_feature_dir is None:
            raise ValueError("--pvkt-feature-dir is required when --pvkt-feature-set is not none")
        for split in pvkt_feature_rows:
            pvkt_feature_rows[split] = load_pvkt_feature_rows(args.pvkt_feature_dir / f"{split}_pvkt_feedback_features.jsonl")
        pvkt_feature_keys = select_pvkt_feature_keys(args.pvkt_feature_set, pvkt_feature_rows["train"])
        if not pvkt_feature_keys:
            raise ValueError(f"No PVKT feature keys selected for feature set {args.pvkt_feature_set}")
        for split, rows in pvkt_feature_rows.items():
            pvkt_feature_maps[split] = build_pvkt_feature_map(rows, pvkt_feature_keys)
        pvkt_feature_mean, pvkt_feature_std = compute_pvkt_normalization(
            pvkt_feature_maps["train"],
            len(pvkt_feature_keys),
        )
    args.pvkt_feature_keys = pvkt_feature_keys
    args.pvkt_feature_mean = pvkt_feature_mean
    args.pvkt_feature_std = pvkt_feature_std
    args.pvkt_feature_dim = len(pvkt_feature_keys)

    question_vocab = build_question_vocab(train_rows) if "qid" in args.mode else None
    knowledge_vocab = build_knowledge_vocab(train_rows) if "kc" in args.mode else None
    save_json(
        args.save_dir / "vocab.json",
        {
            "question": question_vocab.to_dict() if question_vocab is not None else None,
            "knowledge": knowledge_vocab.to_dict() if knowledge_vocab is not None else None,
        },
    )

    train_labels = collect_filtered_labels(train_rows, args.target_filter)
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

    collator = FactorizedCollator(
        question_vocab=question_vocab,
        knowledge_vocab=knowledge_vocab,
        max_knowledge_per_item=args.max_knowledge_per_item,
        target_filter=args.target_filter,
        pvkt_feature_map=pvkt_feature_maps["train"],
        pvkt_feature_keys=pvkt_feature_keys,
        pvkt_feature_mean=pvkt_feature_mean,
        pvkt_feature_std=pvkt_feature_std,
    )
    valid_collator = FactorizedCollator(
        question_vocab=question_vocab,
        knowledge_vocab=knowledge_vocab,
        max_knowledge_per_item=args.max_knowledge_per_item,
        target_filter=args.target_filter,
        pvkt_feature_map=pvkt_feature_maps["valid"],
        pvkt_feature_keys=pvkt_feature_keys,
        pvkt_feature_mean=pvkt_feature_mean,
        pvkt_feature_std=pvkt_feature_std,
    )
    test_collator = FactorizedCollator(
        question_vocab=question_vocab,
        knowledge_vocab=knowledge_vocab,
        max_knowledge_per_item=args.max_knowledge_per_item,
        target_filter=args.target_filter,
        pvkt_feature_map=pvkt_feature_maps["test"],
        pvkt_feature_keys=pvkt_feature_keys,
        pvkt_feature_mean=pvkt_feature_mean,
        pvkt_feature_std=pvkt_feature_std,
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

    model = FactorizedKT(
        mode=args.mode,
        question_vocab_size=len(question_vocab) if question_vocab is not None else 1,
        knowledge_vocab_size=len(knowledge_vocab) if knowledge_vocab is not None else 1,
        qid_dim=args.qid_dim,
        knowledge_dim=args.knowledge_dim,
        response_dim=args.response_dim,
        d_model=args.d_model,
        question_layers=args.question_layers,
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
        pvkt_feature_set=args.pvkt_feature_set,
        pvkt_feature_keys=pvkt_feature_keys,
        pvkt_gate_supervision_weight=args.pvkt_gate_supervision_weight,
        pvkt_gate_target=args.pvkt_gate_target,
        pvkt_residual_logit_scale=args.pvkt_residual_logit_scale,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, len(train_loader) * args.num_epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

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
                    **{f"train/{k}": v for k, v in train_metrics.to_dict().items()},
                    **{f"valid/{k}": v for k, v in valid_metrics.to_dict().items()},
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
    final_report = {
        "mode": args.mode,
        "best_epoch": checkpoint["epoch"],
        "best_valid": checkpoint["valid_metrics"],
        "select_metric": checkpoint.get("select_metric", args.select_metric),
        "select_metric_value": checkpoint.get("select_metric_value"),
        "test": test_metrics.to_dict(),
        "test_history_bins": test_bins,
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
                **{f"best_valid/{k}": v for k, v in checkpoint["valid_metrics"].items()},
                **{f"test/{k}": v for k, v in test_metrics.to_dict().items()},
            }
        )
        wandb_run.finish()


if __name__ == "__main__":
    main()
