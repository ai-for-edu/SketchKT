from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn import metrics
from torch.nn.functional import one_hot
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from pykt.models.train_model import cal_loss
from pykt.models.utils import pos_encode, ut_mask

SPLITS: tuple[str, ...] = ("train", "valid", "test")
MODALITY_NAMES: tuple[str, ...] = ("question", "image", "state", "think")
SCRATCH_MODALITY_NAMES: tuple[str, ...] = ("image", "state", "think")
THINK_TEXT_CACHE_NAME = "pvkt9_think_text_clip_embeddings_selected.pt"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _source_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": path.as_posix(),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _signature_matches(payload: dict[str, Any], path: Path) -> bool:
    signature = payload.get("source_signature")
    if not isinstance(signature, dict):
        return False
    current = _source_signature(path)
    return signature == current


def _cache_file(path: Path, suffix: str) -> Path:
    return path.with_name(f"{path.name}.{suffix}.pt")


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=path.stem + ".tmp.",
        suffix=path.suffix,
        delete=False,
    ) as tmp:
        tmp_path = Path(tmp.name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _load_torch_cache_if_valid(path: Path, source_path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        return None
    if not _signature_matches(payload, source_path):
        return None
    return payload


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    cache_path = _cache_file(path, "jsonl_cache")
    cached = _load_torch_cache_if_valid(cache_path, path)
    if cached is not None:
        rows = cached.get("rows")
        if isinstance(rows, list):
            return rows

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    _atomic_torch_save(
        cache_path,
        {
            "source_signature": _source_signature(path),
            "rows": rows,
        },
    )
    return rows


def refresh_pykt_cache(pykt_dir: Path) -> None:
    for path in pykt_dir.glob("*.pkl"):
        path.unlink()


def metric_dict(
    y_true: list[int],
    y_score: list[float],
    *,
    loss: float | None = None,
) -> dict[str, Any]:
    if not y_true:
        return {
            "n": 0,
            "loss": loss,
            "auc": None,
            "roc_auc": None,
            "pr_auc": None,
            "accuracy": None,
            "acc": None,
            "balanced_accuracy": None,
            "balanced_acc": None,
            "f1": None,
            "precision": None,
            "recall": None,
            "specificity": None,
            "positive_rate": None,
            "threshold": 0.5,
            "confusion_matrix": {"tn": None, "fp": None, "fn": None, "tp": None},
        }
    pred = [1 if value >= 0.5 else 0 for value in y_score]
    roc_auc = None
    pr_auc = None
    if len(set(y_true)) > 1:
        roc_auc = float(metrics.roc_auc_score(y_true, y_score))
        pr_auc = float(metrics.average_precision_score(y_true, y_score))
    tn, fp, fn, tp = metrics.confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    acc = float(metrics.accuracy_score(y_true, pred))
    bacc = float(metrics.balanced_accuracy_score(y_true, pred))
    out = {
        "n": len(y_true),
        "loss": None if loss is None else float(loss),
        # Keep the historical short field while making the AUC type explicit.
        "auc": roc_auc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "accuracy": acc,
        "acc": acc,
        "balanced_accuracy": bacc,
        "balanced_acc": bacc,
        "f1": float(metrics.f1_score(y_true, pred, zero_division=0)),
        "precision": float(metrics.precision_score(y_true, pred, zero_division=0)),
        "recall": float(metrics.recall_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / max(1, tn + fp)),
        "positive_rate": float(sum(y_true) / len(y_true)),
        "threshold": 0.5,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    return out


class EmbeddingCache:
    def __init__(self, path: Path | None):
        self.path = path
        self.dim = 0
        self.index: dict[str, int] = {}
        self.embeddings = torch.empty(0, 0, dtype=torch.float32)
        self.model_name: str | None = None
        if path is None:
            return
        data = torch.load(path, map_location="cpu", weights_only=False)
        keys = [str(key) for key in data.get("keys", [])]
        embeddings = data.get("embeddings")
        if embeddings is None:
            raise ValueError(f"Invalid embedding cache: {path}")
        self.embeddings = embeddings.float().contiguous()
        self.dim = int(data.get("dim") or self.embeddings.shape[-1])
        self.index = {key: idx for idx, key in enumerate(keys)}
        self.model_name = str(data.get("model") or "") or None

    @property
    def enabled(self) -> bool:
        return self.path is not None and self.dim > 0

    def get(self, key: str) -> torch.Tensor | None:
        idx = self.index.get(key)
        if idx is None:
            return None
        return self.embeddings[idx]


class StateFeatureCache:
    def __init__(self, root: Path | None):
        self.root = root
        self.dim = 0
        self.feature_names: list[str] = []
        self.by_split: dict[str, dict[tuple[str, int], torch.Tensor]] = {split: {} for split in SPLITS}
        if root is None:
            return
        for split in SPLITS:
            path = root / f"{split}_pvkt_feedback_features.jsonl"
            if not path.exists():
                raise FileNotFoundError(path)
            cache_path = _cache_file(path, "state_cache")
            cached = _load_torch_cache_if_valid(cache_path, path)
            mapping: dict[tuple[str, int], torch.Tensor]
            if cached is not None:
                cached_feature_names = cached.get("feature_names")
                cached_mapping = cached.get("mapping")
                if isinstance(cached_feature_names, list) and isinstance(cached_mapping, dict):
                    if not self.feature_names:
                        self.feature_names = [str(name) for name in cached_feature_names]
                        self.dim = len(self.feature_names)
                    mapping = cached_mapping
                    self.by_split[split] = mapping
                    continue

            mapping = {}
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    features = row.get("features") or {}
                    if not self.feature_names:
                        self.feature_names = sorted(str(key) for key in features)
                        self.dim = len(self.feature_names)
                    values = [float(features.get(key, 0.0)) for key in self.feature_names]
                    key = (str(row.get("sequence_id") or ""), int(row.get("history_index", -1)))
                    mapping[key] = torch.tensor(values, dtype=torch.float32)
            _atomic_torch_save(
                cache_path,
                {
                    "source_signature": _source_signature(path),
                    "feature_names": self.feature_names,
                    "mapping": mapping,
                },
            )
            self.by_split[split] = mapping

    @property
    def enabled(self) -> bool:
        return self.root is not None and self.dim > 0

    def get(self, split: str, sequence_id: str, history_index: int) -> torch.Tensor | None:
        return self.by_split.get(split, {}).get((sequence_id, int(history_index)))


def _select_think_text(row: dict[str, Any]) -> str:
    for field in ("think_text", "raw_generation", "text"):
        text = str(row.get(field) or "").strip()
        if text:
            return text
    return "[blank]"


def build_clip_text_embedding_cache(
    *,
    input_jsonl: Path,
    output_cache: Path,
    clip_model_name_or_path: str,
    batch_size: int,
    device: str,
    max_length: int = 77,
) -> Path:
    from transformers import AutoTokenizer, CLIPModel

    if output_cache.exists():
        return output_cache

    items: list[tuple[str, str]] = []
    seen: set[str] = set()
    with input_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row.get("interaction_id") or row.get("id") or "").strip()
            if not key or key in seen:
                continue
            seen.add(key)
            items.append((key, _select_think_text(row)))
    items.sort(key=lambda item: item[0])
    if not items:
        raise ValueError(f"No think-text rows found in {input_jsonl}")

    tokenizer = AutoTokenizer.from_pretrained(clip_model_name_or_path)
    model = CLIPModel.from_pretrained(clip_model_name_or_path).to(device)
    model.eval()

    keys: list[str] = []
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in tqdm(range(0, len(items), batch_size), desc="think-text-clip"):
            batch = items[start : start + batch_size]
            batch_keys = [item[0] for item in batch]
            batch_texts = [item[1] for item in batch]
            inputs = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            inputs = {key: value.to(device) for key, value in inputs.items()}
            feats = model.get_text_features(**inputs)
            feats = F.normalize(feats, dim=-1).detach().cpu().half()
            keys.extend(batch_keys)
            chunks.append(feats)
    embeddings = torch.cat(chunks, dim=0)

    output_cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output_cache.parent,
        prefix=output_cache.stem + ".tmp.",
        suffix=output_cache.suffix,
        delete=False,
    ) as tmp:
        tmp_path = Path(tmp.name)
    try:
        torch.save(
            {
                "keys": keys,
                "embeddings": embeddings,
                "dim": int(embeddings.shape[-1]),
                "source": "interaction_id",
                "model": clip_model_name_or_path,
                "input_jsonl": input_jsonl.as_posix(),
            },
            tmp_path,
        )
        os.replace(tmp_path, output_cache)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return output_cache


@dataclass
class FeatureResources:
    question: EmbeddingCache
    image: EmbeddingCache
    state: StateFeatureCache
    think: EmbeddingCache

    @property
    def dims(self) -> dict[str, int]:
        return {
            "question": self.question.dim,
            "image": self.image.dim,
            "state": self.state.dim,
            "think": self.think.dim,
        }


def apply_control_mode_to_rows(
    rows: list[dict[str, Any]],
    *,
    control_mode: str = "strict_target_scratch_missing",
    permute_seed: int = 42,
    split: str = "train",
) -> list[dict[str, Any]]:
    """Enforce zero target-side visual leakage and apply requested correspondence controls."""
    from tkt.make_strict_sidecars import (
        PERMUTE_MODES,
        STRUCTURAL_CONTROL_MODES,
        permute_rows,
        structural_control_rows,
    )
    from tkt.make_history_image_controls import (
        PERMUTE_MODES as STRICT_PERMUTE_MODES,
        RETENTION_RATES,
        WINDOW_SIZES,
        build_cross_student_control,
        build_history_retention_control,
        build_recent_window_control,
    )

    alias_map = {
        "real": "strict_target_scratch_missing",
    }
    mode = alias_map.get(str(control_mode or "strict_target_scratch_missing"), str(control_mode))

    # Step 1: Always strip target/future scratch modalities first so no control can leak target t.
    already_strict = all(
        bool(r.get("strict_target_scratch_missing"))
        and not (r.get("step_image_keys") or [""])[int(r.get("selected_step_index", max(len(r.get("step_image_keys") or []) - 1, 0)))]
        for r in rows
    )
    if not already_strict:
        strict_mode = mode if mode in STRUCTURAL_CONTROL_MODES else "strict_target_scratch_missing"
        rows, _ = structural_control_rows(rows, mode=strict_mode, seed=permute_seed)
        for r in rows:
            r["strict_target_scratch_missing"] = True

    # Step 2: Apply requested permutation/window/retention control if not already pre-applied with same seed.
    already_applied = bool(rows) and all(
        str(r.get("image_control_mode") or "") == mode
        and (
            mode in STRUCTURAL_CONTROL_MODES
            or r.get("image_control_seed") is None
            or int(r.get("image_control_seed")) == int(permute_seed)
        )
        for r in rows
    )
    if already_applied or mode in STRUCTURAL_CONTROL_MODES:
        return rows
    if mode in STRICT_PERMUTE_MODES:
        controlled, _ = build_cross_student_control(
            rows,
            split=split,
            mode=mode,
            seed=permute_seed,
            available_image_keys=None,
        )
        for r in controlled:
            r["strict_target_scratch_missing"] = True
        return controlled
    if mode in WINDOW_SIZES:
        controlled, _ = build_recent_window_control(
            rows,
            split=split,
            mode=mode,
            seed=permute_seed,
        )
        for r in controlled:
            r["strict_target_scratch_missing"] = True
        return controlled
    if mode in RETENTION_RATES:
        controlled, _ = build_history_retention_control(
            rows,
            split=split,
            mode=mode,
            seed=permute_seed,
        )
        for r in controlled:
            r["strict_target_scratch_missing"] = True
        return controlled
    if mode in PERMUTE_MODES:
        controlled, _ = permute_rows(rows, mode=mode, seed=permute_seed)
        for r in controlled:
            r["strict_target_scratch_missing"] = True
        return controlled
    raise ValueError(f"Unsupported control_mode: {control_mode!r}")


class FeatureSidecarDataset(Dataset):
    def __init__(
        self,
        *,
        base_dataset: Dataset,
        row_sidecar_path: Path,
        split: str,
        resources: FeatureResources,
        control_mode: str = "strict_target_scratch_missing",
        permute_seed: int = 42,
    ):
        self.base_dataset = base_dataset
        self.row_sidecar_path = row_sidecar_path
        self.control_mode = str(control_mode or "strict_target_scratch_missing")
        self.permute_seed = int(permute_seed)
        raw_rows = load_jsonl(row_sidecar_path)
        self.split = split
        self.rows = apply_control_mode_to_rows(
            raw_rows,
            control_mode=self.control_mode,
            permute_seed=self.permute_seed,
            split=self.split,
        )
        self.resources = resources
        if len(self.rows) != len(self.base_dataset):
            raise ValueError(
                f"{split}: dataset rows {len(self.base_dataset)} != sidecar rows {len(self.rows)}"
            )
        self.coverage = self._load_or_compute_coverage()

    def _coverage_signature(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "control_mode": self.control_mode,
            "permute_seed": self.permute_seed,
            "question_cache": None if self.resources.question.path is None else self.resources.question.path.as_posix(),
            "image_cache": None if self.resources.image.path is None else self.resources.image.path.as_posix(),
            "state_root": None if self.resources.state.root is None else self.resources.state.root.as_posix(),
            "think_cache": None if self.resources.think.path is None else self.resources.think.path.as_posix(),
        }

    def _coverage_cache_path(self) -> Path:
        payload = json.dumps(self._coverage_signature(), ensure_ascii=False, sort_keys=True).encode("utf-8")
        digest = hashlib.sha1(payload).hexdigest()[:12]
        return self.row_sidecar_path.with_name(f"{self.row_sidecar_path.name}.coverage.{digest}.json")

    def _load_or_compute_coverage(self) -> dict[str, Any]:
        cache_path = self._coverage_cache_path()
        if cache_path.exists():
            try:
                payload = load_json(cache_path)
                if (
                    payload.get("source_signature") == _source_signature(self.row_sidecar_path)
                    and payload.get("coverage_signature") == self._coverage_signature()
                    and isinstance(payload.get("coverage"), dict)
                ):
                    return payload["coverage"]
            except Exception:
                pass
        coverage = self._compute_coverage()
        write_json(
            cache_path,
            {
                "source_signature": _source_signature(self.row_sidecar_path),
                "coverage_signature": self._coverage_signature(),
                "coverage": coverage,
            },
        )
        return coverage

    def _compute_coverage(self) -> dict[str, Any]:
        counts: dict[str, dict[str, int]] = {
            name: {"present": 0, "missing": 0}
            for name in MODALITY_NAMES
            if getattr(self.resources, name).enabled
        }
        total_steps = 0
        for row in self.rows:
            seq_len = int(row["seq_len"])
            total_steps += seq_len
            if self.resources.question.enabled:
                for key in row["step_question_ids"]:
                    if self.resources.question.get(str(key)) is None:
                        counts["question"]["missing"] += 1
                    else:
                        counts["question"]["present"] += 1
            if self.resources.image.enabled:
                for key in row["step_image_keys"]:
                    key = str(key or "")
                    if not key or self.resources.image.get(key) is None:
                        counts["image"]["missing"] += 1
                    else:
                        counts["image"]["present"] += 1
            if self.resources.state.enabled:
                source_sequence_ids = row.get("state_lookup_sequence_ids") or [row["sequence_id"]] * len(
                    row["state_lookup_history_indices"]
                )
                for pos, history_index in enumerate(row["state_lookup_history_indices"]):
                    source_sequence_id = source_sequence_ids[pos] if pos < len(source_sequence_ids) else row["sequence_id"]
                    if history_index is None or not source_sequence_id:
                        counts["state"]["missing"] += 1
                        continue
                    if self.resources.state.get(self.split, str(source_sequence_id), int(history_index)) is None:
                        counts["state"]["missing"] += 1
                    else:
                        counts["state"]["present"] += 1
            if self.resources.think.enabled:
                for key in row["step_interaction_ids"]:
                    if self.resources.think.get(str(key)) is None:
                        counts["think"]["missing"] += 1
                    else:
                        counts["think"]["present"] += 1
        return {"split": self.split, "rows": len(self.rows), "steps": total_steps, "modalities": counts}

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = dict(self.base_dataset[index])
        row = self.rows[index]

        full_seq_len = int(item["qseqs"].shape[0]) + 1
        real_seq_len = int(row["seq_len"])
        if real_seq_len > full_seq_len:
            raise ValueError(
                f"{self.split} row {index}: sidecar seq_len {real_seq_len} exceeds dataset full_seq_len {full_seq_len}"
            )

        valid_mask = torch.zeros(full_seq_len, dtype=torch.bool)
        valid_mask[:real_seq_len] = True
        item["feature_full_valid_mask"] = valid_mask

        # Enforce strict causal zero-leakage (Paper Section 4.3.3): target-step
        # visual/sketch-derived features (image, state, think) are unconditionally
        # masked at target_pos so P(y_t | H_{<t}, q_t, I_t) is strictly invariant to I_t.
        target_scratch_missing_mask = torch.zeros(full_seq_len, dtype=torch.bool)
        target_pos = int(row.get("selected_step_index", real_seq_len - 1))
        if 0 <= target_pos < real_seq_len:
            target_scratch_missing_mask[target_pos:] = True
        item["feature_target_scratch_missing_mask"] = target_scratch_missing_mask

        for name in MODALITY_NAMES:
            cache = getattr(self.resources, name)
            dim = int(getattr(cache, "dim", 0))
            features = torch.zeros(full_seq_len, dim, dtype=torch.float32)
            masks = torch.zeros(full_seq_len, dtype=torch.bool)
            if dim > 0:
                if name == "question":
                    for pos, key in enumerate(row["step_question_ids"][:real_seq_len]):
                        value = self.resources.question.get(str(key))
                        if value is None:
                            continue
                        features[pos] = value
                        masks[pos] = True
                elif name == "image":
                    for pos, key in enumerate(row["step_image_keys"][:real_seq_len]):
                        if bool(target_scratch_missing_mask[pos]):
                            continue
                        value = self.resources.image.get(str(key or ""))
                        if value is None:
                            continue
                        features[pos] = value
                        masks[pos] = True
                elif name == "state":
                    source_sequence_ids = row.get("state_lookup_sequence_ids") or [row["sequence_id"]] * len(
                        row["state_lookup_history_indices"]
                    )
                    for pos, history_index in enumerate(row["state_lookup_history_indices"][:real_seq_len]):
                        if bool(target_scratch_missing_mask[pos]):
                            continue
                        source_sequence_id = source_sequence_ids[pos] if pos < len(source_sequence_ids) else row["sequence_id"]
                        if history_index is None or not source_sequence_id:
                            continue
                        value = self.resources.state.get(self.split, str(source_sequence_id), int(history_index))
                        if value is None:
                            continue
                        features[pos] = value
                        masks[pos] = True
                elif name == "think":
                    think_keys = row.get("step_think_interaction_ids", row["step_interaction_ids"])
                    for pos, key in enumerate(think_keys[:real_seq_len]):
                        if bool(target_scratch_missing_mask[pos]):
                            continue
                        value = self.resources.think.get(str(key))
                        if value is None:
                            continue
                        features[pos] = value
                        masks[pos] = True
            item[f"{name}_features"] = features
            item[f"{name}_feature_mask"] = masks

        item["feature_row_index"] = torch.tensor(int(row["row_index"]), dtype=torch.long)
        item["feature_seq_len"] = torch.tensor(real_seq_len, dtype=torch.long)
        item["feature_selected_prediction_index"] = torch.tensor(
            int(row["selected_prediction_index"]),
            dtype=torch.long,
        )
        return item


class AdditiveFeatureAdapter(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, output_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(output_dim, output_dim)
        self.missing = nn.Parameter(torch.zeros(output_dim))

    def forward(
        self,
        x: torch.Tensor,
        feature_mask: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        y = self.fc2(self.drop(self.act(self.fc1(self.norm(x.float())))))
        missing = self.missing.view(1, 1, -1).expand_as(y)
        y = torch.where(feature_mask.unsqueeze(-1), y, missing)
        y = torch.where(valid_mask.unsqueeze(-1), y, torch.zeros_like(y))
        return y


class FeatureAdapterBank(nn.Module):
    def __init__(
        self,
        input_dims: dict[str, int],
        output_dim: int,
        dropout: float,
        fusion: str = "additive",
        active_scratch_modalities: set[str] | None = None,
    ):
        super().__init__()
        if fusion not in {"additive", "concat"}:
            raise ValueError(f"Unsupported feature fusion: {fusion}")
        self.output_dim = output_dim
        self.fusion = fusion
        if active_scratch_modalities is not None:
            unknown_modalities = set(active_scratch_modalities) - set(SCRATCH_MODALITY_NAMES)
            if unknown_modalities:
                raise ValueError(f"Unknown scratch modalities: {sorted(unknown_modalities)}")
            self.active_scratch_modalities: frozenset[str] | None = frozenset(active_scratch_modalities)
        else:
            self.active_scratch_modalities = None
        self.adapters = nn.ModuleDict(
            {
                name: AdditiveFeatureAdapter(dim, output_dim, dropout)
                for name, dim in input_dims.items()
                if dim > 0
            }
        )
        concat_dim = output_dim * len(self.adapters)
        self.concat_fuser = (
            nn.Sequential(
                nn.LayerNorm(concat_dim),
                nn.Linear(concat_dim, output_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(output_dim, output_dim),
            )
            if fusion == "concat" and concat_dim > 0
            else None
        )

    def forward(self, batch: dict[str, Any], device: torch.device) -> torch.Tensor:
        valid_mask = batch["feature_full_valid_mask"].to(device)
        target_scratch_missing_mask = batch.get("feature_target_scratch_missing_mask")
        if isinstance(target_scratch_missing_mask, torch.Tensor):
            target_scratch_missing_mask = target_scratch_missing_mask.to(device).bool()
        else:
            target_scratch_missing_mask = None
        pieces: list[torch.Tensor] = []
        for name, adapter in self.adapters.items():
            features = batch[f"{name}_features"].to(device)
            masks = batch[f"{name}_feature_mask"].to(device)
            if (
                name in SCRATCH_MODALITY_NAMES
                and self.active_scratch_modalities is not None
                and name not in self.active_scratch_modalities
            ):
                # Fixed scratch-space controls retain this modality's learned
                # missing vector instead of removing its adapter/fuser slot.
                masks = torch.zeros_like(masks)
            if name in {"image", "state", "think"} and target_scratch_missing_mask is not None:
                masks = masks & ~target_scratch_missing_mask
            pieces.append(adapter(features, masks, valid_mask))
        if not pieces:
            return torch.zeros(valid_mask.shape[0], valid_mask.shape[1], self.output_dim, device=device)
        if self.concat_fuser is not None:
            fused = self.concat_fuser(torch.cat(pieces, dim=-1))
            return torch.where(valid_mask.unsqueeze(-1), fused, torch.zeros_like(fused))
        return torch.stack(pieces, dim=0).sum(dim=0)


def _skvmn_triangular_identity_indices(correlation_weight: torch.Tensor) -> torch.Tensor:
    bs, seqlen, _ = correlation_weight.shape
    device = correlation_weight.device

    scaled = torch.minimum(
        (correlation_weight - 0.075) / (0.088 - 0.075),
        (1.0 - correlation_weight) / (1.0 - 0.088),
    )
    scaled = torch.clamp_min(scaled, 0.0)

    identity = torch.zeros_like(scaled)
    identity = torch.where(scaled >= 0.1, torch.ones_like(identity), identity)
    identity = torch.where(scaled >= 0.6, torch.full_like(identity, 2.0), identity)

    norms = (identity * identity).sum(dim=-1)
    distances = norms.unsqueeze(2) + norms.unsqueeze(1) - 2.0 * torch.bmm(identity, identity.transpose(1, 2))

    lower_mask = torch.tril(
        torch.ones(seqlen, seqlen, device=device, dtype=torch.bool),
        diagonal=-1,
    ).unsqueeze(0)
    candidate_prev = torch.arange(seqlen, device=device, dtype=torch.long).view(1, 1, seqlen)
    prev_indices = torch.where(
        distances.eq(0) & lower_mask,
        candidate_prev,
        torch.full_like(candidate_prev, -1),
    ).max(dim=-1).values

    coords = (prev_indices >= 0).transpose(0, 1).nonzero(as_tuple=False)
    if coords.numel() == 0:
        return torch.empty((0, 3), device=device, dtype=torch.long)
    matched_prev = prev_indices.transpose(0, 1)[coords[:, 0], coords[:, 1]].unsqueeze(-1)
    return torch.cat([coords.long(), matched_prev.long()], dim=1)


class FeatureAwarePyKTModel(nn.Module):
    def __init__(
        self,
        base_model: nn.Module,
        input_dims: dict[str, int],
        adapter_dropout: float = 0.1,
        feature_fusion: str = "additive",
        active_scratch_modalities: set[str] | None = None,
    ):
        super().__init__()
        if feature_fusion not in {"additive", "concat"}:
            raise ValueError(f"Unsupported feature fusion: {feature_fusion}")
        self.base_model = base_model
        self.model_name = getattr(base_model, "model_name")
        self.emb_type = getattr(base_model, "emb_type", "qid")
        self.feature_fusion = feature_fusion
        self.active_scratch_modalities = (
            None if active_scratch_modalities is None else frozenset(active_scratch_modalities)
        )
        self.output_dim = self._infer_output_dim()
        self.adapters = FeatureAdapterBank(
            input_dims=input_dims,
            output_dim=self.output_dim,
            dropout=adapter_dropout,
            fusion=feature_fusion,
            active_scratch_modalities=active_scratch_modalities,
        )
        self.concat_injector = (
            nn.Sequential(
                nn.LayerNorm(self.output_dim * 2),
                nn.Linear(self.output_dim * 2, self.output_dim),
                nn.GELU(),
                nn.Dropout(adapter_dropout),
                nn.Linear(self.output_dim, self.output_dim),
            )
            if feature_fusion == "concat"
            else None
        )

    def _infer_output_dim(self) -> int:
        model = self.base_model
        if self.model_name in {"atkt", "atktfix"}:
            return int(model.skill_dim + model.answer_dim)
        if hasattr(model, "interaction_emb"):
            return int(model.interaction_emb.embedding_dim)
        if hasattr(model, "k_emb_layer"):
            return int(model.k_emb_layer.embedding_dim)
        if hasattr(model, "q_embed"):
            return int(model.q_embed.embedding_dim)
        if hasattr(model, "embd_pos"):
            return int(model.embd_pos.embedding_dim)
        raise ValueError(f"Cannot infer adapter output dim for model {self.model_name}")

    def __getattr__(self, name: str) -> Any:
        if name in {
            "base_model",
            "model_name",
            "emb_type",
            "feature_fusion",
            "active_scratch_modalities",
            "output_dim",
            "adapters",
            "concat_injector",
        }:
            return super().__getattr__(name)
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_model, name)

    def _device(self) -> torch.device:
        return next(self.parameters()).device

    def _inject_feature(self, base: torch.Tensor, feature: torch.Tensor) -> torch.Tensor:
        if self.concat_injector is None:
            return base + feature
        return self.concat_injector(torch.cat([base, feature], dim=-1))

    def _prepare_common(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        device = self._device()
        q = batch["qseqs"].to(device).long()
        c = batch["cseqs"].to(device).long()
        r = batch["rseqs"].to(device)
        qshft = batch["shft_qseqs"].to(device).long()
        cshft = batch["shft_cseqs"].to(device).long()
        rshft = batch["shft_rseqs"].to(device)
        sm = batch["smasks"].to(device)
        step_delta = self.adapters(batch, device)
        cc = torch.cat((c[:, 0:1], cshft), dim=1)
        cq = torch.cat((q[:, 0:1], qshft), dim=1)
        cr = torch.cat((r[:, 0:1], rshft), dim=1).long()
        return {
            "device": device,
            "q": q,
            "c": c,
            "r": r,
            "qshft": qshft,
            "cshft": cshft,
            "rshft": rshft,
            "sm": sm,
            "step_delta": step_delta,
            "hist_delta": step_delta[:, :-1],
            "query_delta": step_delta[:, 1:],
            "cc": cc,
            "cq": cq,
            "cr": cr,
        }

    def _forward_dkt(self, common: dict[str, torch.Tensor], *, plus: bool) -> dict[str, Any]:
        model = self.base_model
        c = common["c"]
        r = common["r"].long()
        cshft = common["cshft"]
        x = c + model.num_c * r
        xemb = self._inject_feature(model.interaction_emb(x), common["hist_delta"])
        h, _ = model.lstm_layer(xemb)
        h = model.dropout_layer(h)
        y_all = torch.sigmoid(model.out_layer(h))
        y_next = (y_all * one_hot(cshft.long(), model.num_c)).sum(-1)
        out = {
            "ys": [y_next],
            "preloss": [],
            "metric_probs": y_next,
            "r": common["r"],
            "rshft": common["rshft"],
            "sm": common["sm"],
        }
        if plus:
            y_curr = (y_all * one_hot(c.long(), model.num_c)).sum(-1)
            out["ys"] = [y_next, y_curr, y_all]
        return out

    def _forward_dkvmn(self, common: dict[str, torch.Tensor]) -> dict[str, Any]:
        model = self.base_model
        cc = common["cc"]
        cr = common["cr"]
        step_delta = common["step_delta"]
        x = cc + model.num_c * cr
        k = self._inject_feature(model.k_emb_layer(cc), step_delta)
        v = self._inject_feature(model.v_emb_layer(x), step_delta)

        batch_size = cc.shape[0]
        mvt = model.Mv0.unsqueeze(0).repeat(batch_size, 1, 1)
        mv = [mvt]
        w = torch.softmax(torch.matmul(k, model.Mk.T), dim=-1)
        e = torch.sigmoid(model.e_layer(v))
        a = torch.tanh(model.a_layer(v))
        for et, at, wt in zip(e.permute(1, 0, 2), a.permute(1, 0, 2), w.permute(1, 0, 2)):
            mvt = mvt * (1 - (wt.unsqueeze(-1) * et.unsqueeze(1))) + (wt.unsqueeze(-1) * at.unsqueeze(1))
            mv.append(mvt)
        mv = torch.stack(mv, dim=1)
        f = torch.tanh(
            model.f_layer(
                torch.cat(
                    [
                        (w.unsqueeze(-1) * mv[:, :-1]).sum(-2),
                        k,
                    ],
                    dim=-1,
                )
            )
        )
        p = torch.sigmoid(model.p_layer(model.dropout_layer(f))).squeeze(-1)
        return {
            "ys": [p[:, 1:]],
            "preloss": [],
            "metric_probs": p[:, 1:],
            "r": common["r"],
            "rshft": common["rshft"],
            "sm": common["sm"],
        }

    def _forward_deep_irt(self, common: dict[str, torch.Tensor]) -> dict[str, Any]:
        model = self.base_model
        cc = common["cc"]
        cr = common["cr"]
        step_delta = common["step_delta"]
        x = cc + model.num_c * cr
        k = self._inject_feature(model.k_emb_layer(cc), step_delta)
        v = self._inject_feature(model.v_emb_layer(x), step_delta)

        batch_size = cc.shape[0]
        mvt = model.Mv0.unsqueeze(0).repeat(batch_size, 1, 1)
        memory_values = [mvt]
        weights = torch.softmax(torch.matmul(k, model.Mk.T), dim=-1)
        erase = torch.sigmoid(model.e_layer(v))
        add = torch.tanh(model.a_layer(v))
        for erase_t, add_t, weight_t in zip(erase.permute(1, 0, 2), add.permute(1, 0, 2), weights.permute(1, 0, 2)):
            mvt = mvt * (1 - (weight_t.unsqueeze(-1) * erase_t.unsqueeze(1))) + (weight_t.unsqueeze(-1) * add_t.unsqueeze(1))
            memory_values.append(mvt)
        memory_values_t = torch.stack(memory_values, dim=1)
        f = torch.tanh(
            model.f_layer(
                torch.cat(
                    [
                        (weights.unsqueeze(-1) * memory_values_t[:, :-1]).sum(-2),
                        k,
                    ],
                    dim=-1,
                )
            )
        )
        ability = model.ability_layer(model.dropout_layer(f))
        difficulty = model.diff_layer(model.dropout_layer(k))
        probabilities = torch.sigmoid(3.0 * ability - difficulty).squeeze(-1)
        return {
            "ys": [probabilities[:, 1:]],
            "preloss": [],
            "metric_probs": probabilities[:, 1:],
            "r": common["r"],
            "rshft": common["rshft"],
            "sm": common["sm"],
        }

    def _forward_atkt(self, common: dict[str, torch.Tensor]) -> dict[str, Any]:
        model = self.base_model
        c = common["c"]
        r = common["r"].long()
        cshft = common["cshft"]
        skill_embedding = model.skill_emb(c)
        answer_embedding = model.answer_emb(r)
        skill_then_answer = torch.cat((skill_embedding, answer_embedding), dim=-1)
        answer_then_skill = torch.cat((answer_embedding, skill_embedding), dim=-1)
        interaction_embedding = torch.where(r.unsqueeze(-1).expand_as(skill_then_answer) == 1, skill_then_answer, answer_then_skill)
        interaction_embedding = self._inject_feature(interaction_embedding, common["hist_delta"])
        recurrent_output, _ = model.rnn(interaction_embedding)
        attended_output = model.attention_module(recurrent_output)
        probability_all = torch.sigmoid(model.fc(model.dropout_layer(attended_output)))
        probabilities = (probability_all * one_hot(cshft.long(), model.num_c)).sum(-1)
        return {
            "ys": [probabilities],
            "preloss": [],
            "metric_probs": probabilities,
            "r": common["r"],
            "rshft": common["rshft"],
            "sm": common["sm"],
        }

    def _forward_skvmn(self, common: dict[str, torch.Tensor]) -> dict[str, Any]:
        model = self.base_model
        cc = common["cc"]
        cr = common["cr"]
        step_delta = common["step_delta"]
        bs = cc.shape[0]
        seqlen = cc.shape[1]
        x = cc + model.num_c * cr
        k = self._inject_feature(model.k_emb_layer(cc), step_delta)
        k_steps = k.transpose(0, 1)
        value_steps = (
            None
            if model.use_onehot
            else self._inject_feature(model.x_emb_layer(x), step_delta)
        )

        mem_value = model.Mv0.unsqueeze(0).repeat(bs, 1, 1).to(common["device"])
        correlation_weight_list = []
        ft: list[torch.Tensor] = []
        if model.use_onehot:
            q_data = cc.reshape(bs * seqlen, 1)
            r_onehot = torch.zeros(bs * seqlen, model.num_c).long().to(common["device"])
            r_data = cr.unsqueeze(2).expand(-1, -1, model.num_c).reshape(bs * seqlen, model.num_c)
            r_onehot_content = r_onehot.scatter(1, q_data, r_data).reshape(bs, seqlen, -1)
        else:
            r_onehot_content = None

        for i in range(seqlen):
            q_i = k_steps[i]
            correlation_weight = model.mem.attention(q_i)
            read_content = model.mem.read(correlation_weight, mem_value)
            correlation_weight_list.append(correlation_weight)
            f = torch.tanh(model.f_layer(torch.cat([read_content, q_i], dim=1)))
            ft.append(f)
            if model.use_onehot:
                y_i = r_onehot_content[:, i, :]
            else:
                y_i = value_steps[:, i, :]
            write_embed = model.a_embed(torch.cat([f, y_i], dim=1))
            mem_value = model.mem.write(correlation_weight, write_embed, mem_value)

        w = torch.cat([weight.unsqueeze(1) for weight in correlation_weight_list], dim=1)
        ft_t = torch.stack(ft, dim=0)
        # pyKT's native triangular_layer is semantically simple but very slow
        # because it rebuilds large intermediate tensors on every batch.
        idx_values = _skvmn_triangular_identity_indices(w)

        hidden_dim = int(model.hx.shape[1])
        hidden_state = torch.empty((seqlen, bs, hidden_dim), device=ft_t.device, dtype=ft_t.dtype)
        cell_state = torch.empty((seqlen, bs, hidden_dim), device=ft_t.device, dtype=ft_t.dtype)
        hx, cx = model.hx.repeat(bs, 1), model.cx.repeat(bs, 1)
        cursor = 0
        total_links = int(idx_values.shape[0])
        for i in range(seqlen):
            if cursor < total_links and int(idx_values[cursor, 0].item()) == i:
                end = cursor
                while end < total_links and int(idx_values[end, 0].item()) == i:
                    end += 1
                rows = idx_values[cursor:end, 1].long()
                prev_idx = idx_values[cursor:end, 2].long()
                hx = hx.clone()
                cx = cx.clone()
                hx[rows] = hidden_state[prev_idx, rows]
                cx[rows] = cell_state[prev_idx, rows]
                cursor = end
            hx, cx = model.lstm_cell(ft_t[i], (hx, cx))
            hidden_state[i] = hx
            cell_state[i] = cx
        hidden_state = hidden_state.permute(1, 0, 2)
        p = torch.sigmoid(model.p_layer(model.dropout_layer(hidden_state))).squeeze(-1)
        return {
            "ys": [p[:, 1:]],
            "preloss": [],
            "metric_probs": p[:, 1:],
            "r": common["r"],
            "rshft": common["rshft"],
            "sm": common["sm"],
        }

    def _forward_sakt(self, common: dict[str, torch.Tensor]) -> dict[str, Any]:
        model = self.base_model
        c = common["c"]
        r = common["r"].long()
        cshft = common["cshft"]
        x = c + model.num_c * r
        qshftemb = self._inject_feature(model.exercise_emb(cshft), common["query_delta"])
        xemb = self._inject_feature(model.interaction_emb(x), common["hist_delta"])
        posemb = model.position_emb(pos_encode(xemb.shape[1]))
        xemb = xemb + posemb
        for block in model.blocks:
            xemb = block(qshftemb, xemb, xemb)
        p = torch.sigmoid(model.pred(model.dropout_layer(xemb))).squeeze(-1)
        return {
            "ys": [p],
            "preloss": [],
            "metric_probs": p,
            "r": common["r"],
            "rshft": common["rshft"],
            "sm": common["sm"],
        }

    def _saint_encoder_only(self, block: nn.Module, out: torch.Tensor) -> torch.Tensor:
        out = out.permute(1, 0, 2)
        n = out.shape[0]
        out = block.layer_norm1(out)
        skip = out
        out, _ = block.multi_en(out, out, out, attn_mask=ut_mask(seq_len=n))
        out = block.dropout1(out)
        out = out + skip
        out = out.permute(1, 0, 2)
        out = block.layer_norm2(out)
        skip = out
        out = block.ffn_en(out)
        out = block.dropout2(out)
        out = out + skip
        return out

    def _forward_saint(self, common: dict[str, torch.Tensor]) -> dict[str, Any]:
        model = self.base_model
        cq = common["cq"]
        cc = common["cc"]
        r = common["r"].long()
        step_delta = common["step_delta"]
        in_pos = model.embd_pos(pos_encode(cq.shape[1]))

        enc_out: torch.Tensor | None = None
        for i, block in enumerate(model.encoder):
            if i == 0:
                embs: list[torch.Tensor] = []
                if block.total_ex > 0:
                    if block.emb_path == "":
                        ex = block.embd_ex(cq)
                    else:
                        ex = block.linear(block.exercise_embed(cq))
                    embs.append(ex)
                if block.total_cat > 0:
                    embs.append(block.emb_cat(cc))
                enc_out = embs[0]
                for extra in embs[1:]:
                    enc_out = enc_out + extra
                enc_out = self._inject_feature(enc_out + in_pos, step_delta)
                enc_out = self._saint_encoder_only(block, enc_out)
            else:
                assert enc_out is not None
                enc_out = self._saint_encoder_only(block, enc_out)

        assert enc_out is not None
        start_token = torch.tensor([[2]], device=common["device"]).repeat(r.shape[0], 1)
        dec_in = torch.cat((start_token, r.long()), dim=-1)
        for i, block in enumerate(model.decoder):
            dec_in = block(dec_in, in_pos, en_out=enc_out, first_block=(i == 0))
        res = torch.sigmoid(model.out(model.dropout(dec_in))).squeeze(-1)
        return {
            "ys": [res[:, 1:]],
            "preloss": [],
            "metric_probs": res[:, 1:],
            "r": common["r"],
            "rshft": common["rshft"],
            "sm": common["sm"],
        }

    def _forward_akt_family(self, common: dict[str, torch.Tensor], *, use_architecture: str) -> dict[str, Any]:
        model = self.base_model
        cc = common["cc"]
        cq = common["cq"]
        cr = common["cr"]
        step_delta = common["step_delta"]

        if model.emb_type.startswith("qid"):
            if hasattr(model, "base_emb"):
                q_embed_data, qa_embed_data = model.base_emb(cc, cr)
            else:
                q_embed_data = model.q_embed(cc)
                if model.separate_qa:
                    qa_data = cc + model.n_question * cr
                    qa_embed_data = model.qa_embed(qa_data)
                else:
                    qa_embed_data = model.qa_embed(cr) + q_embed_data
        q_embed_data = self._inject_feature(q_embed_data, step_delta)
        qa_embed_data = self._inject_feature(qa_embed_data, step_delta)

        pid_embed_data = None
        if getattr(model, "n_pid", 0) > 0:
            q_embed_diff_data = model.q_embed_diff(cc)
            pid_embed_data = model.difficult_param(cq)
            q_embed_data = q_embed_data + pid_embed_data * q_embed_diff_data
            qa_embed_diff_data = model.qa_embed_diff(cr)
            if getattr(model, "separate_qa", False):
                qa_embed_data = qa_embed_data + pid_embed_data * qa_embed_diff_data
            else:
                qa_embed_data = qa_embed_data + pid_embed_data * (qa_embed_diff_data + q_embed_diff_data)
            c_reg_loss = (pid_embed_data**2.0).sum() * getattr(model, "l2", 0.0)
        else:
            c_reg_loss = torch.tensor(0.0, device=common["device"])

        if use_architecture == "akt":
            d_output = model.model(q_embed_data, qa_embed_data, pid_embed_data)
        elif use_architecture == "simplekt":
            d_output = model.model(q_embed_data, qa_embed_data)
        else:
            raise ValueError(use_architecture)

        concat_q = torch.cat([d_output, q_embed_data], dim=-1)
        output = model.out(concat_q).squeeze(-1)
        preds = torch.sigmoid(output)

        if use_architecture == "simplekt":
            ys = [
                preds[:, 1:],
                torch.tensor(0.0, device=common["device"]),
                torch.tensor(0.0, device=common["device"]),
            ]
            preloss: list[torch.Tensor] = []
        else:
            ys = [preds[:, 1:]]
            preloss = [c_reg_loss]

        return {
            "ys": ys,
            "preloss": preloss,
            "metric_probs": preds[:, 1:],
            "r": common["r"],
            "rshft": common["rshft"],
            "sm": common["sm"],
        }

    def forward_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        common = self._prepare_common(batch)
        if self.model_name == "dkt":
            return self._forward_dkt(common, plus=False)
        if self.model_name == "dkt+":
            return self._forward_dkt(common, plus=True)
        if self.model_name == "dkvmn":
            return self._forward_dkvmn(common)
        if self.model_name == "deep_irt":
            return self._forward_deep_irt(common)
        if self.model_name in {"atkt", "atktfix"}:
            return self._forward_atkt(common)
        if self.model_name == "skvmn":
            return self._forward_skvmn(common)
        if self.model_name == "sakt":
            return self._forward_sakt(common)
        if self.model_name == "saint":
            return self._forward_saint(common)
        if self.model_name in {"akt", "robustkt"}:
            return self._forward_akt_family(common, use_architecture="akt")
        if self.model_name in {"simplekt", "stablekt"}:
            return self._forward_akt_family(common, use_architecture="simplekt")
        raise ValueError(f"Unsupported feature-aware pyKT model: {self.model_name}")


def evaluate_feature_model(
    model: FeatureAwarePyKTModel,
    loader: DataLoader,
) -> dict[str, Any]:
    model.eval()
    losses: list[float] = []
    y_true: list[int] = []
    y_score: list[float] = []
    with torch.no_grad():
        for batch in loader:
            output = model.forward_batch(batch)
            loss = cal_loss(model, output["ys"], output["r"], output["rshft"], output["sm"], output["preloss"])
            losses.append(float(loss.detach().cpu()))
            scores = torch.masked_select(output["metric_probs"], output["sm"]).detach().cpu().tolist()
            targets = torch.masked_select(output["rshft"], output["sm"]).detach().cpu().tolist()
            y_score.extend(float(value) for value in scores)
            y_true.extend(int(value) for value in targets)
    return metric_dict(y_true, y_score, loss=(sum(losses) / len(losses) if losses else None))


@torch.no_grad()
def collect_selected_feature_predictions(
    model: FeatureAwarePyKTModel,
    loader: DataLoader,
) -> list[dict[str, Any]]:
    """Collect the one selected prediction associated with each exported row."""
    model.eval()
    records: list[dict[str, Any]] = []
    for batch in loader:
        output = model.forward_batch(batch)
        probabilities = output["metric_probs"].detach().float().cpu()
        labels = output["rshft"].detach().float().cpu()
        selected_indices = batch["feature_selected_prediction_index"].detach().long().cpu()
        row_indices = batch["feature_row_index"].detach().long().cpu()
        score_mask = output["sm"].detach().bool().cpu()
        for batch_index, selected_index in enumerate(selected_indices.tolist()):
            if selected_index < 0 or selected_index >= probabilities.shape[1]:
                raise IndexError(f"Selected prediction index out of range: {selected_index}")
            if not bool(score_mask[batch_index, selected_index]):
                raise AssertionError(f"Selected prediction is not part of the evaluation mask: {selected_index}")
            records.append(
                {
                    "row_index": int(row_indices[batch_index].item()),
                    "selected_prediction_index": int(selected_index),
                    "label": int(labels[batch_index, selected_index].item()),
                    "probability": float(probabilities[batch_index, selected_index].item()),
                }
            )
    return records


def train_one_epoch_feature_model(
    model: FeatureAwarePyKTModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
) -> float:
    model.train()
    losses: list[float] = []
    for batch in loader:
        optimizer.zero_grad()
        output = model.forward_batch(batch)
        loss = cal_loss(model, output["ys"], output["r"], output["rshft"], output["sm"], output["preloss"])
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(sum(losses) / len(losses)) if losses else math.nan


def build_feature_datasets(
    *,
    pykt_root: Path,
    export_root: Path,
    row_sidecar_root: Path,
    resources: FeatureResources,
    dataset_name: str,
    fold: int,
    refresh_cache: bool,
    splits: tuple[str, ...] = SPLITS,
    control_mode: str = "strict_target_scratch_missing",
    permute_seed: int = 42,
) -> tuple[dict[str, Dataset], dict[str, Any]]:
    from pykt.datasets.data_loader import KTDataset

    export_pykt_dir = export_root / "pykt"
    data_config_all = load_json(export_pykt_dir / "data_config_sketchkt_selected.json")
    data_config = data_config_all[dataset_name]
    all_folds = set(int(value) for value in data_config["folds"])
    train_folds = all_folds - {int(fold)}
    if refresh_cache:
        refresh_pykt_cache(export_pykt_dir)

    train_valid_path = export_pykt_dir / data_config["train_valid_file"]
    test_path = export_pykt_dir / data_config["test_file"]
    requested_splits = tuple(dict.fromkeys(splits))
    unknown_splits = set(requested_splits) - set(SPLITS)
    if unknown_splits:
        raise ValueError(f"Unsupported dataset splits: {sorted(unknown_splits)}")

    datasets: dict[str, Dataset] = {}
    if "train" in requested_splits:
        datasets["train"] = FeatureSidecarDataset(
            base_dataset=KTDataset(train_valid_path.as_posix(), data_config["input_type"], train_folds),
            row_sidecar_path=row_sidecar_root / "train_rows.jsonl",
            split="train",
            resources=resources,
            control_mode=control_mode,
            permute_seed=permute_seed,
        )
    if "valid" in requested_splits:
        datasets["valid"] = FeatureSidecarDataset(
            base_dataset=KTDataset(train_valid_path.as_posix(), data_config["input_type"], {fold}),
            row_sidecar_path=row_sidecar_root / "valid_rows.jsonl",
            split="valid",
            resources=resources,
            control_mode=control_mode,
            permute_seed=permute_seed,
        )
    if "test" in requested_splits:
        datasets["test"] = FeatureSidecarDataset(
            base_dataset=KTDataset(test_path.as_posix(), data_config["input_type"], {-1}),
            row_sidecar_path=row_sidecar_root / "test_rows.jsonl",
            split="test",
            resources=resources,
            control_mode=control_mode,
            permute_seed=permute_seed,
        )
    meta = {
        "data_config": copy.deepcopy(data_config),
        "coverage": {split: datasets[split].coverage for split in requested_splits},
    }
    return datasets, meta
