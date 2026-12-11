#!/usr/bin/env python3
"""
Scratch-profile KT model on full sequences.

Design:
- Question branch: causal Transformer over history question tokens
- Scratch branch: reliability-gated Mamba-style selective SSM over history scratch tokens
- Query branch: next-question embedding
- Fusion: concat(question_hidden, scratch_state, query_token, reliability_gate) -> classifier

This keeps scratch as an auxiliary student-profile signal instead of a direct task-image feature.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn import metrics as sklearn_metrics
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tkt.selected_targets import (  # noqa: E402
    SelectedTargetKey,
    filter_rows_for_selected_next_targets,
    load_selected_target_keys,
    matches_selected_target,
)

try:
    import wandb
except Exception:
    wandb = None


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path, limit: Optional[int] = None) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            if line.strip():
                rows.append(json.loads(line))
    return rows


class EmbeddingCache:
    def __init__(self, path: Path):
        data = torch.load(path, map_location="cpu")
        self.keys = data["keys"]
        self.embeddings = data["embeddings"].float()
        self.dim = int(data["dim"])
        self.index = {k: i for i, k in enumerate(self.keys)}

    def get(self, key: str) -> Optional[torch.Tensor]:
        idx = self.index.get(key)
        if idx is None:
            return None
        return self.embeddings[idx]


def build_permuted_key_map(keys: Sequence[str], seed: int) -> Dict[str, str]:
    keys = list(keys)
    if len(keys) <= 1:
        return {k: k for k in keys}
    rng = random.Random(seed)
    base = list(keys)
    rng.shuffle(base)
    shift = rng.randint(1, len(base) - 1)
    rotated = base[shift:] + base[:shift]
    return {src: dst for src, dst in zip(base, rotated)}


def build_random_other_key_map(keys: Sequence[str], seed: int) -> Dict[str, str]:
    keys = list(keys)
    if len(keys) <= 1:
        return {k: k for k in keys}
    rng = random.Random(seed)
    mapping: Dict[str, str] = {}
    for key in keys:
        candidate = key
        while candidate == key:
            candidate = keys[rng.randrange(len(keys))]
        mapping[key] = candidate
    return mapping


class Vocabulary:
    def __init__(self, items: Sequence[str], specials: Sequence[str] = ("<pad>", "<unk>")):
        seen = set(specials)
        uniq = []
        for item in items:
            if item in seen:
                continue
            seen.add(item)
            uniq.append(item)
        self.itos = list(specials) + uniq
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.pad_id = self.stoi["<pad>"]
        self.unk_id = self.stoi["<unk>"]

    def encode(self, token: str) -> int:
        return self.stoi.get(token, self.unk_id)

    def __len__(self):
        return len(self.itos)

    def to_dict(self) -> dict:
        return {"itos": self.itos, "pad_id": self.pad_id, "unk_id": self.unk_id}


def build_vocabularies(train_rows: List[dict]) -> Dict[str, Vocabulary]:
    knowledge = []
    qtypes = []
    for row in train_rows:
        for step in row["sequence"]:
            knowledge.extend(step.get("knowledge_ids", []))
            qtypes.append(step.get("question_type", "unknown"))
    return {
        "knowledge": Vocabulary(knowledge),
        "question_type": Vocabulary(qtypes),
    }


class SequenceWindowDataset(Dataset):
    def __init__(self, rows: List[dict], max_seq_len: int, window_stride: int):
        self.windows = []
        for row in rows:
            seq = row["sequence"]
            if len(seq) < 2:
                continue
            if len(seq) <= max_seq_len:
                self.windows.append(
                    {
                        "user_id": row["user_id"],
                        "sequence_id": row.get("sequence_id"),
                        "source_sequence_id": row.get("source_sequence_id"),
                        "window_index": row.get("window_index"),
                        "sequence": seq,
                        "window_start": 0,
                    }
                )
                continue
            start = 0
            while start < len(seq) - 1:
                window = seq[start : start + max_seq_len]
                if len(window) >= 2:
                    self.windows.append(
                        {
                            "user_id": row["user_id"],
                            "sequence_id": row.get("sequence_id"),
                            "source_sequence_id": row.get("source_sequence_id"),
                            "window_index": row.get("window_index"),
                            "sequence": window,
                            "window_start": start,
                        }
                    )
                if start + max_seq_len >= len(seq):
                    break
                start += window_stride

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        return self.windows[idx]


class SequenceCollator:
    def __init__(
        self,
        question_cache: EmbeddingCache,
        image_cache: EmbeddingCache,
        knowledge_vocab: Vocabulary,
        question_type_vocab: Vocabulary,
        max_knowledge_per_item: int = 4,
        scratch_image_mode: str = "real",
        scratch_key_map: Optional[Dict[str, str]] = None,
        scratch_keep_map: Optional[Dict[str, bool]] = None,
        scratch_keep_default: bool = True,
        selected_target_keys: set[SelectedTargetKey] | None = None,
    ):
        self.question_cache = question_cache
        self.image_cache = image_cache
        self.knowledge_vocab = knowledge_vocab
        self.question_type_vocab = question_type_vocab
        self.max_knowledge_per_item = max_knowledge_per_item
        self.scratch_image_mode = scratch_image_mode
        self.scratch_key_map = scratch_key_map or {}
        self.scratch_keep_map = scratch_keep_map
        self.scratch_keep_default = bool(scratch_keep_default)
        self.selected_target_keys = selected_target_keys

    def encode_knowledge_ids(self, knowledge_ids: Sequence[str]) -> List[int]:
        ids = [self.knowledge_vocab.encode(k) for k in knowledge_ids[: self.max_knowledge_per_item]]
        if len(ids) < self.max_knowledge_per_item:
            ids.extend([self.knowledge_vocab.pad_id] * (self.max_knowledge_per_item - len(ids)))
        return ids

    @staticmethod
    def get_scratch_image_key(step: dict) -> Optional[str]:
        return step.get("scratch_image_path")

    def remap_scratch_image_key(self, key: Optional[str]) -> Optional[str]:
        if not key or self.scratch_image_mode == "real":
            return key
        return self.scratch_key_map.get(key)

    def keep_scratch_image_key(self, key: Optional[str]) -> Optional[str]:
        if not key:
            return None
        if self.scratch_keep_map is not None and not self.scratch_keep_map.get(key, self.scratch_keep_default):
            return None
        return key

    def __call__(self, batch: List[dict]) -> Dict[str, torch.Tensor]:
        batch_size = len(batch)
        max_steps = max(len(x["sequence"]) - 1 for x in batch)
        qdim = self.question_cache.dim
        idim = self.image_cache.dim

        hist_question_embeds = torch.zeros(batch_size, max_steps, qdim, dtype=torch.float32)
        hist_scratch_embeds = torch.zeros(batch_size, max_steps, idim, dtype=torch.float32)
        hist_has_scratch = torch.zeros(batch_size, max_steps, dtype=torch.bool)
        hist_knowledge_ids = torch.full(
            (batch_size, max_steps, self.max_knowledge_per_item),
            self.knowledge_vocab.pad_id,
            dtype=torch.long,
        )
        hist_question_type_ids = torch.full((batch_size, max_steps), self.question_type_vocab.pad_id, dtype=torch.long)
        hist_response_ids = torch.full((batch_size, max_steps), 2, dtype=torch.long)

        query_question_embeds = torch.zeros(batch_size, max_steps, qdim, dtype=torch.float32)
        query_knowledge_ids = torch.full(
            (batch_size, max_steps, self.max_knowledge_per_item),
            self.knowledge_vocab.pad_id,
            dtype=torch.long,
        )
        query_question_type_ids = torch.full((batch_size, max_steps), self.question_type_vocab.pad_id, dtype=torch.long)
        labels = torch.zeros(batch_size, max_steps, dtype=torch.float32)
        sequence_mask = torch.zeros(batch_size, max_steps, dtype=torch.bool)
        pred_mask = torch.zeros(batch_size, max_steps, dtype=torch.bool)
        history_lengths = torch.zeros(batch_size, max_steps, dtype=torch.long)

        for bidx, sample in enumerate(batch):
            seq = sample["sequence"]
            window_start = int(sample.get("window_start", 0))
            sequence_id = str(sample.get("sequence_id") or "")
            for t in range(len(seq) - 1):
                hist = seq[t]
                nxt = seq[t + 1]
                sequence_mask[bidx, t] = True
                pred_mask[bidx, t] = matches_selected_target(
                    self.selected_target_keys,
                    sequence_id=sequence_id,
                    target_index=t + 1,
                    interaction_id=str(nxt.get("interaction_id") or ""),
                    alternate_target_indices=(window_start + t + 1,),
                )
                labels[bidx, t] = float(nxt["is_correct"])
                history_lengths[bidx, t] = window_start + t + 1

                qfeat = self.question_cache.get(hist["question_id"])
                if qfeat is not None:
                    hist_question_embeds[bidx, t] = qfeat
                skey = self.keep_scratch_image_key(self.get_scratch_image_key(hist))
                skey = self.remap_scratch_image_key(skey)
                if skey:
                    hist_has_scratch[bidx, t] = True
                    ifeat = self.image_cache.get(skey)
                    if ifeat is not None:
                        hist_scratch_embeds[bidx, t] = ifeat
                hist_knowledge_ids[bidx, t] = torch.tensor(self.encode_knowledge_ids(hist.get("knowledge_ids", [])))
                hist_question_type_ids[bidx, t] = self.question_type_vocab.encode(hist.get("question_type", "unknown"))
                hist_response_ids[bidx, t] = int(hist["is_correct"])

                qfeat2 = self.question_cache.get(nxt["question_id"])
                if qfeat2 is not None:
                    query_question_embeds[bidx, t] = qfeat2
                query_knowledge_ids[bidx, t] = torch.tensor(self.encode_knowledge_ids(nxt.get("knowledge_ids", [])))
                query_question_type_ids[bidx, t] = self.question_type_vocab.encode(nxt.get("question_type", "unknown"))

        return {
            "hist_question_embeds": hist_question_embeds,
            "hist_scratch_embeds": hist_scratch_embeds,
            "hist_has_scratch": hist_has_scratch,
            "hist_knowledge_ids": hist_knowledge_ids,
            "hist_question_type_ids": hist_question_type_ids,
            "hist_response_ids": hist_response_ids,
            "query_question_embeds": query_question_embeds,
            "query_knowledge_ids": query_knowledge_ids,
            "query_question_type_ids": query_question_type_ids,
            "labels": labels,
            "sequence_mask": sequence_mask,
            "pred_mask": pred_mask,
            "history_lengths": history_lengths,
        }


class SelectiveSSMCore(nn.Module):
    """
    A lightweight Mamba-style diagonal selective SSM.
    This is intentionally simple and dependency-free so we can swap to real Mamba later.
    """

    def __init__(self, d_model: int, expansion: int = 2, conv_kernel: int = 3, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expansion
        self.in_proj = nn.Linear(d_model, self.d_inner)
        self.dw_conv = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=conv_kernel,
            padding=conv_kernel - 1,
            groups=self.d_inner,
        )
        self.delta_proj = nn.Linear(self.d_inner, self.d_inner)
        self.value_proj = nn.Linear(self.d_inner, self.d_inner)
        self.gate_proj = nn.Linear(self.d_inner, self.d_inner)
        self.a_log = nn.Parameter(torch.zeros(self.d_inner))
        self.skip = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D], mask: [B, T]
        bsz, seq_len, _ = x.shape
        u = self.in_proj(x)
        u_conv = self.dw_conv(u.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        u = u + u_conv

        delta = F.softplus(self.delta_proj(u))
        value = torch.tanh(self.value_proj(u))
        gate = torch.sigmoid(self.gate_proj(u))
        a = -torch.exp(self.a_log).view(1, self.d_inner)

        h = torch.zeros(bsz, self.d_inner, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(seq_len):
            active = mask[:, t].unsqueeze(-1).to(x.dtype)
            a_t = torch.exp(a * delta[:, t, :])
            proposal = a_t * h + (1.0 - a_t) * value[:, t, :]
            h = active * proposal + (1.0 - active) * h
            y_t = active * gate[:, t, :] * (h + self.skip * value[:, t, :])
            outputs.append(y_t)
        y = torch.stack(outputs, dim=1)
        y = self.out_proj(self.dropout(y))
        return y * mask.unsqueeze(-1).to(y.dtype)


class ResidualSelectiveSSMBlock(nn.Module):
    def __init__(self, d_model: int, expansion: int = 2, ffn_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.ssm = SelectiveSSMCore(d_model, expansion=expansion, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_f = mask.unsqueeze(-1).to(x.dtype)
        x = x + self.ssm(self.norm1(x), mask)
        x = x * mask_f
        x = x + self.ffn(self.norm2(x))
        x = x * mask_f
        return x


class ScratchProfileKT(nn.Module):
    def __init__(
        self,
        question_dim: int,
        image_dim: int,
        knowledge_vocab_size: int,
        question_type_vocab_size: int,
        d_model: int = 384,
        scratch_d_model: int = 256,
        question_layers: int = 2,
        scratch_layers: int = 2,
        num_heads: int = 8,
        ffn_dim: int = 768,
        scratch_ffn_dim: int = 512,
        dropout: float = 0.1,
        knowledge_dim: int = 64,
        question_type_dim: int = 32,
        response_dim: int = 32,
        max_seq_len: int = 50,
        disable_scratch_branch: bool = False,
        disable_reliability_gate: bool = False,
        loss_type: str = "bce",
        pos_class_weight: float = 1.0,
        neg_class_weight: float = 1.0,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        self.loss_type = loss_type
        self.pos_class_weight = float(pos_class_weight)
        self.neg_class_weight = float(neg_class_weight)
        self.focal_gamma = float(focal_gamma)
        self.disable_scratch_branch = disable_scratch_branch
        self.disable_reliability_gate = disable_reliability_gate

        self.knowledge_embed = nn.Embedding(knowledge_vocab_size, knowledge_dim, padding_idx=0)
        self.question_type_embed = nn.Embedding(question_type_vocab_size, question_type_dim, padding_idx=0)
        self.response_embed = nn.Embedding(3, response_dim)

        question_hist_dim = question_dim + knowledge_dim + question_type_dim + response_dim
        query_dim = question_dim + knowledge_dim + question_type_dim
        scratch_gate_dim = image_dim + question_dim + knowledge_dim + question_type_dim + response_dim

        self.question_hist_proj = nn.Sequential(
            nn.Linear(question_hist_dim, d_model),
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
        self.scratch_proj = nn.Sequential(
            nn.Linear(scratch_gate_dim, scratch_d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(scratch_d_model, scratch_d_model),
        )
        self.reliability_gate = nn.Sequential(
            nn.Linear(scratch_gate_dim, scratch_d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(scratch_d_model, 1),
        )

        self.question_pos_embed = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)
        question_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.question_encoder = nn.TransformerEncoder(question_layer, num_layers=question_layers)

        self.scratch_blocks = nn.ModuleList(
            [
                ResidualSelectiveSSMBlock(
                    d_model=scratch_d_model,
                    expansion=2,
                    ffn_dim=scratch_ffn_dim,
                    dropout=dropout,
                )
                for _ in range(scratch_layers)
            ]
        )
        self.scratch_out_norm = nn.LayerNorm(scratch_d_model)

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model + scratch_d_model + d_model + 1),
            nn.Linear(d_model + scratch_d_model + d_model + 1, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def _mean_pool_knowledge(self, ids: torch.Tensor) -> torch.Tensor:
        emb = self.knowledge_embed(ids)
        mask = (ids != 0).float().unsqueeze(-1)
        denom = mask.sum(dim=-2).clamp_min(1.0)
        return (emb * mask).sum(dim=-2) / denom

    def _compute_loss(self, logits: torch.Tensor, labels: torch.Tensor, pred_mask: torch.Tensor) -> torch.Tensor:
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
            focal_factor = (1.0 - pt).pow(self.focal_gamma)
            return (bce * class_weights * focal_factor).mean()
        raise ValueError(f"Unsupported loss_type: {self.loss_type}")

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        hist_q = batch["hist_question_embeds"].to(device)
        hist_s = batch["hist_scratch_embeds"].to(device)
        hist_has_s = batch["hist_has_scratch"].to(device)
        hist_kg = batch["hist_knowledge_ids"].to(device)
        hist_qtype = batch["hist_question_type_ids"].to(device)
        hist_resp = batch["hist_response_ids"].to(device)
        query_q = batch["query_question_embeds"].to(device)
        query_kg = batch["query_knowledge_ids"].to(device)
        query_qtype = batch["query_question_type_ids"].to(device)
        labels = batch["labels"].to(device)
        sequence_mask = batch["sequence_mask"].to(device)
        pred_mask = batch["pred_mask"].to(device)

        hist_kg_feat = self._mean_pool_knowledge(hist_kg)
        query_kg_feat = self._mean_pool_knowledge(query_kg)
        hist_qtype_feat = self.question_type_embed(hist_qtype)
        query_qtype_feat = self.question_type_embed(query_qtype)
        hist_resp_feat = self.response_embed(hist_resp.clamp(min=0, max=2))

        question_hist_feat = torch.cat([hist_q, hist_kg_feat, hist_qtype_feat, hist_resp_feat], dim=-1)
        question_hist_tokens = self.question_hist_proj(question_hist_feat)
        seq_len = question_hist_tokens.size(1)
        question_hist_tokens = question_hist_tokens + self.question_pos_embed[:, :seq_len, :]
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)
        question_hidden = self.question_encoder(
            question_hist_tokens,
            mask=causal_mask,
            src_key_padding_mask=~sequence_mask,
        )
        question_hidden = question_hidden * sequence_mask.unsqueeze(-1).to(question_hidden.dtype)

        query_feat = torch.cat([query_q, query_kg_feat, query_qtype_feat], dim=-1)
        query_token = self.query_proj(query_feat)

        scratch_context = torch.cat([hist_s, hist_q, hist_kg_feat, hist_qtype_feat, hist_resp_feat], dim=-1)
        gate_logits = self.reliability_gate(scratch_context).squeeze(-1)
        if self.disable_reliability_gate:
            gate = hist_has_s.float()
        else:
            gate = torch.sigmoid(gate_logits) * hist_has_s.float()

        scratch_token = self.scratch_proj(scratch_context)
        scratch_token = scratch_token * gate.unsqueeze(-1)

        if self.disable_scratch_branch:
            scratch_hidden = torch.zeros(
                hist_q.size(0),
                hist_q.size(1),
                self.scratch_out_norm.normalized_shape[0],
                device=device,
                dtype=hist_q.dtype,
            )
            gate = torch.zeros_like(gate)
        else:
            scratch_hidden = scratch_token
            for block in self.scratch_blocks:
                scratch_hidden = block(scratch_hidden, sequence_mask)
            scratch_hidden = self.scratch_out_norm(scratch_hidden)
            scratch_hidden = scratch_hidden * sequence_mask.unsqueeze(-1).to(scratch_hidden.dtype)

        fused = torch.cat([question_hidden, scratch_hidden, query_token, gate.unsqueeze(-1)], dim=-1)
        logits = self.classifier(fused).squeeze(-1)
        loss = self._compute_loss(logits, labels, pred_mask)

        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()
        gate_mean = gate[pred_mask].mean() if pred_mask.any() else torch.tensor(0.0, device=device)
        return {
            "loss": loss,
            "logits": logits,
            "probs": probs,
            "preds": preds,
            "labels": labels,
            "pred_mask": pred_mask,
            "gate_mean": gate_mean,
        }


@dataclass
class MetricResult:
    n: int
    loss: float
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    specificity: float
    auc: float | None
    roc_auc: float | None
    pr_auc: float | None
    positive_rate: float
    threshold: float
    confusion_matrix: Dict[str, int]
    gate_mean: float

    def to_dict(self):
        return self.__dict__


def compute_metrics(
    losses: List[float],
    preds: List[int],
    labels: List[int],
    gate_means: List[float],
    scores: Optional[List[float]] = None,
) -> MetricResult:
    tp = sum(int(p == 1 and y == 1) for p, y in zip(preds, labels))
    tn = sum(int(p == 0 and y == 0) for p, y in zip(preds, labels))
    fp = sum(int(p == 1 and y == 0) for p, y in zip(preds, labels))
    fn = sum(int(p == 0 and y == 1) for p, y in zip(preds, labels))
    total = max(1, len(labels))
    tpr = tp / max(1, tp + fn)
    tnr = tn / max(1, tn + fp)
    precision = tp / max(1, tp + fp)
    recall = tpr
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    roc_auc = None
    pr_auc = None
    if scores is not None:
        if len(scores) != len(labels):
            raise ValueError(f"scores/labels length mismatch: {len(scores)} != {len(labels)}")
        if len(set(labels)) > 1:
            roc_auc = float(sklearn_metrics.roc_auc_score(labels, scores))
            pr_auc = float(sklearn_metrics.average_precision_score(labels, scores))
    return MetricResult(
        n=len(labels),
        loss=sum(losses) / max(1, len(losses)),
        accuracy=(tp + tn) / total,
        balanced_accuracy=0.5 * (tpr + tnr),
        precision=precision,
        recall=recall,
        f1=f1,
        specificity=tnr,
        auc=roc_auc,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        positive_rate=(sum(labels) / total) if labels else 0.0,
        threshold=0.5,
        confusion_matrix={"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        gate_mean=sum(gate_means) / max(1, len(gate_means)),
    )


def compute_classification_metrics(preds: List[int], labels: List[int]) -> dict:
    if not labels:
        return {
            "num_samples": 0,
            "accuracy": None,
            "balanced_accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
        }
    metrics = compute_metrics([], preds, labels, [])
    return {
        "num_samples": len(labels),
        "accuracy": metrics.accuracy,
        "balanced_accuracy": metrics.balanced_accuracy,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
    }


def make_history_bin_name(history_len: int, edges: Sequence[int]) -> str:
    lower = 1
    for edge in edges:
        if history_len <= edge:
            return f"{lower}-{edge}"
        lower = edge + 1
    return f"{lower}+"


def collect_sequence_labels(rows: List[dict]) -> List[int]:
    labels: List[int] = []
    for row in rows:
        seq = row.get("sequence", [])
        labels.extend(int(step["is_correct"]) for step in seq[1:])
    return labels


def collect_selected_sequence_labels(
    rows: List[dict],
    selected_target_keys: set[SelectedTargetKey] | None = None,
) -> List[int]:
    if selected_target_keys is None:
        return collect_sequence_labels(rows)
    labels: List[int] = []
    for row in rows:
        seq = row.get("sequence", [])
        sequence_id = str(row.get("sequence_id") or "")
        window_start = int(row.get("window_start", 0))
        for t in range(len(seq) - 1):
            target = seq[t + 1]
            if matches_selected_target(
                selected_target_keys,
                sequence_id=sequence_id,
                target_index=t + 1,
                interaction_id=str(target.get("interaction_id") or ""),
                alternate_target_indices=(window_start + t + 1,),
            ):
                labels.append(int(target["is_correct"]))
    return labels or collect_sequence_labels(rows)


def collect_scratch_keys(*rows_groups: List[dict]) -> List[str]:
    keys = set()
    for rows in rows_groups:
        for row in rows:
            for step in row.get("sequence", []):
                skey = step.get("scratch_image_path")
                if skey:
                    keys.add(skey)
    return sorted(keys)


def load_score_map(csv_path: Path, score_column: str) -> Dict[str, float]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Scratch score CSV not found: {csv_path}")
    score_map: Dict[str, float] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "rel_path" not in reader.fieldnames:
            raise KeyError(f"{csv_path} must contain a 'rel_path' column. Found: {reader.fieldnames}")
        if score_column not in reader.fieldnames:
            raise KeyError(f"{csv_path} must contain score column '{score_column}'. Found: {reader.fieldnames}")
        for row in reader:
            rel_path = (row.get("rel_path") or "").strip()
            raw_score = row.get(score_column)
            if not rel_path or raw_score in (None, ""):
                continue
            try:
                score_map[rel_path] = float(raw_score)
            except Exception:
                continue
    return score_map


def build_scratch_keep_map(
    candidate_keys: Sequence[str],
    keep_policy: str,
    keep_ratio: float,
    seed: int,
    score_map: Optional[Dict[str, float]] = None,
    min_score: Optional[float] = None,
):
    candidate_keys = sorted(set(candidate_keys))
    keep_ratio = float(max(0.0, min(1.0, keep_ratio)))
    if keep_policy == "all":
        return None, {
            "keep_policy": "all",
            "keep_ratio_requested": keep_ratio,
            "num_candidate_keys": len(candidate_keys),
            "num_kept_keys": len(candidate_keys),
            "effective_keep_ratio": 1.0 if candidate_keys else 0.0,
        }

    keep_n = int(len(candidate_keys) * keep_ratio)
    if keep_ratio > 0 and keep_n == 0 and candidate_keys:
        keep_n = 1
    keep_n = min(len(candidate_keys), keep_n)

    if keep_policy == "random_ratio":
        rng = random.Random(seed)
        kept = set(rng.sample(candidate_keys, keep_n)) if keep_n > 0 else set()
        keep_map = {k: (k in kept) for k in candidate_keys}
        return keep_map, {
            "keep_policy": keep_policy,
            "keep_ratio_requested": keep_ratio,
            "num_candidate_keys": len(candidate_keys),
            "num_kept_keys": len(kept),
            "effective_keep_ratio": len(kept) / max(1, len(candidate_keys)),
        }

    if keep_policy == "score_threshold":
        if score_map is None:
            raise ValueError("score_map is required when keep_policy=score_threshold")
        if min_score is None:
            raise ValueError("min_score is required when keep_policy=score_threshold")
        kept = {k for k in candidate_keys if score_map.get(k, float("-inf")) >= float(min_score)}
        keep_map = {k: (k in kept) for k in candidate_keys}
        return keep_map, {
            "keep_policy": keep_policy,
            "min_score": float(min_score),
            "num_candidate_keys": len(candidate_keys),
            "num_scored_keys": sum(int(k in score_map) for k in candidate_keys),
            "num_kept_keys": len(kept),
            "effective_keep_ratio": len(kept) / max(1, len(candidate_keys)),
        }

    if keep_policy == "top_ratio":
        if score_map is None:
            raise ValueError("score_map is required when keep_policy=top_ratio")
        scored = [(k, score_map[k]) for k in candidate_keys if k in score_map]
        scored.sort(key=lambda x: (x[1], x[0]), reverse=True)
        if keep_n > len(scored):
            keep_n = len(scored)
        kept_pairs = scored[:keep_n]
        kept = {k for k, _ in kept_pairs}
        keep_map = {k: (k in kept) for k in candidate_keys}
        threshold = kept_pairs[-1][1] if kept_pairs else None
        return keep_map, {
            "keep_policy": keep_policy,
            "keep_ratio_requested": keep_ratio,
            "num_candidate_keys": len(candidate_keys),
            "num_scored_keys": len(scored),
            "num_kept_keys": len(kept),
            "effective_keep_ratio": len(kept) / max(1, len(candidate_keys)),
            "score_threshold_inclusive": threshold,
            "score_column_coverage": len(scored) / max(1, len(candidate_keys)),
        }

    raise ValueError(f"Unsupported keep policy: {keep_policy}")


def resolve_class_weights(
    labels: List[int],
    loss_type: str,
    auto_class_weight: bool,
    pos_class_weight: Optional[float],
    neg_class_weight: Optional[float],
):
    pos = sum(int(x == 1) for x in labels)
    neg = sum(int(x == 0) for x in labels)
    total = max(1, pos + neg)
    stats = {
        "num_labels": pos + neg,
        "num_positive": pos,
        "num_negative": neg,
        "positive_rate": pos / total,
    }
    eff_pos = 1.0 if pos_class_weight is None else float(pos_class_weight)
    eff_neg = 1.0 if neg_class_weight is None else float(neg_class_weight)
    if auto_class_weight and loss_type in {"weighted_bce", "focal_bce"}:
        eff_pos = total / max(1, 2 * pos)
        eff_neg = total / max(1, 2 * neg)
    return eff_pos, eff_neg, stats


def save_json(path: Path, obj: dict):
    def _default(x):
        if isinstance(x, Path):
            return str(x)
        if isinstance(x, torch.device):
            return str(x)
        raise TypeError

    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_default), encoding="utf-8")


def maybe_load_init_checkpoint(model: nn.Module, checkpoint_path: Optional[Path], device: torch.device) -> dict:
    if checkpoint_path is None:
        return {"loaded": False}
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model_state = model.state_dict()
    filtered_state = {}
    skipped_mismatch = []
    for key, value in state_dict.items():
        if key not in model_state:
            continue
        if model_state[key].shape != value.shape:
            skipped_mismatch.append(
                {
                    "key": key,
                    "checkpoint_shape": list(value.shape),
                    "model_shape": list(model_state[key].shape),
                }
            )
            continue
        filtered_state[key] = value
    load_result = model.load_state_dict(filtered_state, strict=False)
    return {
        "loaded": True,
        "path": str(checkpoint_path),
        "missing_keys": list(load_result.missing_keys),
        "unexpected_keys": list(load_result.unexpected_keys),
        "skipped_mismatch": skipped_mismatch,
        "num_loaded_tensors": len(filtered_state),
    }


def apply_freeze_prefixes(model: nn.Module, prefixes: Sequence[str]) -> dict:
    prefixes = [p for p in prefixes if p]
    if not prefixes:
        return {
            "prefixes": [],
            "num_frozen_params": 0,
            "num_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        }
    frozen = 0
    trainable = 0
    for name, param in model.named_parameters():
        if any(name.startswith(prefix) for prefix in prefixes):
            param.requires_grad = False
            frozen += param.numel()
        else:
            trainable += param.numel()
    return {
        "prefixes": list(prefixes),
        "num_frozen_params": int(frozen),
        "num_trainable_params": int(trainable),
    }


def select_metric_value(metrics: MetricResult, metric_name: str) -> float:
    if not hasattr(metrics, metric_name):
        raise ValueError(f"Unsupported select metric: {metric_name}")
    value = getattr(metrics, metric_name)
    return -float(value) if metric_name == "loss" else float(value)


def train_one_epoch(model, loader, optimizer, scheduler, scaler, epoch: int):
    model.train()
    losses, preds, labels, scores, gate_means = [], [], [], [], []
    pbar = tqdm(loader, desc=f"train epoch {epoch}", leave=False)
    for batch in pbar:
        optimizer.zero_grad(set_to_none=True)
        use_amp = scaler is not None and torch.cuda.is_available()
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(batch)
            loss = out["loss"]
        if scaler is not None and torch.cuda.is_available():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        scheduler.step()

        pmask = out["pred_mask"].detach().cpu()
        pred_vals = out["preds"].detach().cpu()[pmask].int().tolist()
        label_vals = out["labels"].detach().cpu()[pmask].int().tolist()
        score_vals = out["probs"].detach().cpu()[pmask].float().tolist()
        preds.extend(pred_vals)
        labels.extend(label_vals)
        scores.extend(score_vals)
        losses.append(out["loss"].item())
        gate_means.append(float(out["gate_mean"].detach().cpu()))
        pbar.set_postfix(loss=f"{sum(losses)/len(losses):.4f}", gate=f"{sum(gate_means)/len(gate_means):.3f}")
    return compute_metrics(losses, preds, labels, gate_means, scores)


@torch.no_grad()
def evaluate(model, loader, history_bin_edges: Optional[Sequence[int]] = None):
    model.eval()
    losses, preds, labels, scores, gate_means = [], [], [], [], []
    history_bin_records: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: {"preds": [], "labels": []})
    for batch in tqdm(loader, desc="eval", leave=False):
        out = model(batch)
        pmask = out["pred_mask"].detach().cpu()
        pred_vals = out["preds"].detach().cpu()[pmask].int().tolist()
        label_vals = out["labels"].detach().cpu()[pmask].int().tolist()
        score_vals = out["probs"].detach().cpu()[pmask].float().tolist()
        preds.extend(pred_vals)
        labels.extend(label_vals)
        scores.extend(score_vals)
        losses.append(out["loss"].item())
        gate_means.append(float(out["gate_mean"].detach().cpu()))
        if history_bin_edges is not None:
            hist_vals = batch["history_lengths"][pmask].cpu().tolist()
            for pred, label, history_len in zip(pred_vals, label_vals, hist_vals):
                bin_name = make_history_bin_name(int(history_len), history_bin_edges)
                history_bin_records[bin_name]["preds"].append(int(pred))
                history_bin_records[bin_name]["labels"].append(int(label))
    metrics = compute_metrics(losses, preds, labels, gate_means, scores)
    history_bins = {
        name: compute_classification_metrics(bucket["preds"], bucket["labels"])
        for name, bucket in history_bin_records.items()
    }
    return metrics, history_bins


def parse_args():
    parser = argparse.ArgumentParser(description="Scratch-profile KT with Transformer + reliability-gated selective SSM")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument(
        "--question-embed-cache",
        type=Path,
        default=Path("dataset/cache/clip-vit-base-patch32/question_text_embeddings.pt"),
    )
    parser.add_argument(
        "--image-embed-cache",
        type=Path,
        default=Path("dataset/cache/clip-vit-base-patch32/scratch_image_embeddings.pt"),
    )
    parser.add_argument("--save-dir", type=Path, default=Path("outputs/scratch_profile_kt"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-seq-len", type=int, default=50)
    parser.add_argument("--window-stride", type=int, default=25)
    parser.add_argument("--max-knowledge-per-item", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--scratch-d-model", type=int, default=256)
    parser.add_argument("--question-layers", type=int, default=2)
    parser.add_argument("--scratch-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ffn-dim", type=int, default=768)
    parser.add_argument("--scratch-ffn-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--loss-type", type=str, default="weighted_bce", choices=["bce", "weighted_bce", "focal_bce"])
    parser.add_argument("--auto-class-weight", action="store_true", default=False)
    parser.add_argument("--pos-class-weight", type=float, default=None)
    parser.add_argument("--neg-class-weight", type=float, default=None)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--disable-scratch-branch", action="store_true", default=False)
    parser.add_argument("--disable-reliability-gate", action="store_true", default=False)
    parser.add_argument(
        "--scratch-keep-policy",
        type=str,
        default="all",
        choices=["all", "top_ratio", "random_ratio", "score_threshold"],
    )
    parser.add_argument("--scratch-keep-ratio", type=float, default=1.0)
    parser.add_argument("--scratch-score-csv", type=Path, default=None)
    parser.add_argument("--scratch-score-column", type=str, default="clip_semantic_score")
    parser.add_argument("--scratch-min-score", type=float, default=None)
    parser.add_argument(
        "--scratch-image-mode",
        type=str,
        default="real",
        choices=["real", "permute", "random_other"],
    )
    parser.add_argument("--history-bin-edges", type=int, nargs="*", default=[10, 50, 200])
    parser.add_argument(
        "--select-metric",
        type=str,
        default="f1",
        choices=["loss", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "gate_mean"],
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--valid-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--selected-target-key-dir", type=Path, default=None)
    parser.add_argument("--selected-target-key-name", type=str, default="selected_target_keys.jsonl")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use-wandb", action="store_true", default=False)
    parser.add_argument("--wandb-project", type=str, default="SketchKT")
    parser.add_argument("--wandb-name", type=str, default=None)
    parser.add_argument("--wandb-mode", type=str, default="online", choices=["online", "offline", "disabled"])
    parser.add_argument("--eval-only", action="store_true", default=False)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--freeze-module-prefixes", type=str, nargs="*", default=[])
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    train_rows = load_jsonl(args.dataset_dir / "train_sequences.jsonl", args.train_limit)
    valid_rows = load_jsonl(args.dataset_dir / "valid_sequences.jsonl", args.valid_limit)
    test_rows = load_jsonl(args.dataset_dir / "test_sequences.jsonl", args.test_limit)

    selected_target_keys: dict[str, set[SelectedTargetKey] | None] = {"train": None, "valid": None, "test": None}
    if args.selected_target_key_dir is not None:
        for split in selected_target_keys:
            selected_target_keys[split] = load_selected_target_keys(
                args.selected_target_key_dir / split / args.selected_target_key_name
            )

    args.row_counts_before_selected_filter = {
        "train": len(train_rows),
        "valid": len(valid_rows),
        "test": len(test_rows),
    }
    train_rows = filter_rows_for_selected_next_targets(train_rows, selected_target_keys["train"])
    valid_rows = filter_rows_for_selected_next_targets(valid_rows, selected_target_keys["valid"])
    test_rows = filter_rows_for_selected_next_targets(test_rows, selected_target_keys["test"])
    args.row_counts_after_selected_filter = {
        "train": len(train_rows),
        "valid": len(valid_rows),
        "test": len(test_rows),
    }
    args.selected_target_key_counts = {
        split: (len(keys) if keys is not None else 0)
        for split, keys in selected_target_keys.items()
    }

    vocabs = build_vocabularies(train_rows)
    save_json(args.save_dir / "vocab.json", {k: v.to_dict() for k, v in vocabs.items()})

    train_labels = collect_selected_sequence_labels(train_rows, selected_target_keys["train"])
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

    qcache = EmbeddingCache(args.question_embed_cache)
    icache = EmbeddingCache(args.image_embed_cache)
    scratch_keys = collect_scratch_keys(train_rows, valid_rows, test_rows)
    scratch_key_map = None
    if args.scratch_image_mode == "permute":
        scratch_key_map = build_permuted_key_map(icache.keys, args.seed)
    elif args.scratch_image_mode == "random_other":
        scratch_key_map = build_random_other_key_map(icache.keys, args.seed)
    score_map = None
    if args.scratch_score_csv is not None:
        score_map = load_score_map(args.scratch_score_csv, args.scratch_score_column)
    scratch_keep_map, scratch_keep_stats = build_scratch_keep_map(
        candidate_keys=scratch_keys,
        keep_policy=args.scratch_keep_policy,
        keep_ratio=args.scratch_keep_ratio,
        seed=args.seed,
        score_map=score_map,
        min_score=args.scratch_min_score,
    )
    args.scratch_keep_stats = scratch_keep_stats
    collator = SequenceCollator(
        question_cache=qcache,
        image_cache=icache,
        knowledge_vocab=vocabs["knowledge"],
        question_type_vocab=vocabs["question_type"],
        max_knowledge_per_item=args.max_knowledge_per_item,
        scratch_image_mode=args.scratch_image_mode,
        scratch_key_map=scratch_key_map,
        scratch_keep_map=scratch_keep_map,
        scratch_keep_default=False,
        selected_target_keys=selected_target_keys["train"],
    )
    save_json(args.save_dir / "scratch_keep_stats.json", scratch_keep_stats)

    train_dataset = SequenceWindowDataset(train_rows, args.max_seq_len, args.window_stride)
    valid_dataset = SequenceWindowDataset(valid_rows, args.max_seq_len, args.window_stride)
    test_dataset = SequenceWindowDataset(test_rows, args.max_seq_len, args.window_stride)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collator)
    valid_collator = SequenceCollator(
        question_cache=qcache,
        image_cache=icache,
        knowledge_vocab=vocabs["knowledge"],
        question_type_vocab=vocabs["question_type"],
        max_knowledge_per_item=args.max_knowledge_per_item,
        scratch_image_mode=args.scratch_image_mode,
        scratch_key_map=scratch_key_map,
        scratch_keep_map=scratch_keep_map,
        scratch_keep_default=False,
        selected_target_keys=selected_target_keys["valid"],
    )
    test_collator = SequenceCollator(
        question_cache=qcache,
        image_cache=icache,
        knowledge_vocab=vocabs["knowledge"],
        question_type_vocab=vocabs["question_type"],
        max_knowledge_per_item=args.max_knowledge_per_item,
        scratch_image_mode=args.scratch_image_mode,
        scratch_key_map=scratch_key_map,
        scratch_keep_map=scratch_keep_map,
        scratch_keep_default=False,
        selected_target_keys=selected_target_keys["test"],
    )
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=valid_collator)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=test_collator)

    model = ScratchProfileKT(
        question_dim=qcache.dim,
        image_dim=icache.dim,
        knowledge_vocab_size=len(vocabs["knowledge"]),
        question_type_vocab_size=len(vocabs["question_type"]),
        d_model=args.d_model,
        scratch_d_model=args.scratch_d_model,
        question_layers=args.question_layers,
        scratch_layers=args.scratch_layers,
        num_heads=args.num_heads,
        ffn_dim=args.ffn_dim,
        scratch_ffn_dim=args.scratch_ffn_dim,
        dropout=args.dropout,
        max_seq_len=args.max_seq_len,
        disable_scratch_branch=args.disable_scratch_branch,
        disable_reliability_gate=args.disable_reliability_gate,
        loss_type=args.loss_type,
        pos_class_weight=eff_pos_w,
        neg_class_weight=eff_neg_w,
        focal_gamma=args.focal_gamma,
    ).to(device)

    init_load_info = maybe_load_init_checkpoint(model, args.init_checkpoint, device)
    freeze_info = apply_freeze_prefixes(model, args.freeze_module_prefixes)
    args.init_checkpoint_info = init_load_info
    args.freeze_info = freeze_info

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, len(train_loader) * args.num_epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    save_json(args.save_dir / "train_args.json", vars(args))

    if args.eval_only:
        checkpoint_path = args.checkpoint or (args.save_dir / "best.pt")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        valid_metrics, valid_bins = evaluate(model, valid_loader, args.history_bin_edges)
        test_metrics, test_bins = evaluate(model, test_loader, args.history_bin_edges)
        final_report = {
            "checkpoint": str(checkpoint_path),
            "best_epoch": checkpoint.get("epoch"),
            "best_valid_from_checkpoint": checkpoint.get("valid_metrics"),
            "valid": valid_metrics.to_dict(),
            "valid_history_bins": valid_bins,
            "test": test_metrics.to_dict(),
            "test_history_bins": test_bins,
            "num_train_windows": len(train_dataset),
            "num_valid_windows": len(valid_dataset),
            "num_test_windows": len(test_dataset),
        }
        save_json(args.save_dir / "eval_report.json", final_report)
        print(json.dumps(final_report, ensure_ascii=False, indent=2))
        return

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

    best_valid = None
    best_valid_score = float("-inf")
    best_epoch = -1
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
        if best_valid is None or valid_score > best_valid_score:
            best_valid = valid_metrics
            best_valid_score = valid_score
            best_epoch = epoch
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
    elapsed = time.time() - start_time
    final_report = {
        "best_epoch": checkpoint["epoch"],
        "best_valid": checkpoint["valid_metrics"],
        "select_metric": checkpoint.get("select_metric", args.select_metric),
        "select_metric_value": checkpoint.get("select_metric_value"),
        "test": test_metrics.to_dict(),
        "test_history_bins": test_bins,
        "elapsed_seconds": round(elapsed, 2),
        "question_embed_cache": str(args.question_embed_cache),
        "image_embed_cache": str(args.image_embed_cache),
        "num_train_windows": len(train_dataset),
        "num_valid_windows": len(valid_dataset),
        "num_test_windows": len(test_dataset),
        "selected_target_key_counts": args.selected_target_key_counts,
        "row_counts_before_selected_filter": args.row_counts_before_selected_filter,
        "row_counts_after_selected_filter": args.row_counts_after_selected_filter,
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
