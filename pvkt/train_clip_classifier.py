#!/usr/bin/env python3
"""Train a reference-answer-aware CLIP concat baseline for PVKT.

The model receives only three modalities for each interaction:
  1. masked scratch-work image;
  2. question text; and
  3. reference-answer text.

The same trainable CLIP model encodes the image and each text separately. Their
L2-normalised projected embeddings are concatenated and passed to an MLP binary
classifier. Student answers and labels are never included in the model inputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoTokenizer, CLIPModel, get_cosine_schedule_with_warmup


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PVKTExample:
    interaction_id: str
    question_id: str
    image_path: str
    question_text: str
    reference_answer: str
    label: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the PVKT CLIP image+question+reference-answer concat baseline.")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--valid-jsonl", type=Path, required=True)
    parser.add_argument("--test-jsonl", type=Path, required=True)
    parser.add_argument("--clip-model-name-or-path", required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--encoder-lr", type=float, default=1e-6)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--hidden-dim", type=int, default=0, help="0 selects 2 * CLIP projection dim.")
    parser.add_argument("--max-text-length", type=int, default=77)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--freeze-clip", action="store_true", help="Diagnostic only; default finetunes both CLIP encoders.")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--valid-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-every", type=int, default=25)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compact_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def parse_question_text(row: dict[str, Any]) -> str:
    metadata = row.get("metadata") or {}
    for key in ("question_text", "question_content", "problem"):
        value = compact_text(metadata.get(key))
        if value:
            return value
    messages = row.get("messages") or []
    for message in reversed(messages):
        content = compact_text(message.get("content")) if isinstance(message, dict) else ""
        if "题目：" in content:
            return compact_text(content.rsplit("题目：", 1)[-1])
    return ""


def parse_reference_answer(row: dict[str, Any]) -> str:
    metadata = row.get("metadata") or {}
    for key in ("gold_answer_text", "reference_answer", "gold_answer"):
        value = compact_text(metadata.get(key))
        if value:
            return value
    solution = str(row.get("solution") or "")
    match = re.search(r"<gold_answer>\s*([\s\S]*?)\s*</gold_answer>", solution, flags=re.IGNORECASE)
    return compact_text(match.group(1)) if match else ""


def parse_label(row: dict[str, Any]) -> int | None:
    metadata = row.get("metadata") or {}
    value = metadata.get("is_correct", row.get("is_correct"))
    if value is not None:
        try:
            return int(value)
        except (TypeError, ValueError):
            pass
    solution = str(row.get("solution") or "")
    match = re.search(r"<answer>\s*(correct|incorrect)\s*</answer>", solution, flags=re.IGNORECASE)
    if match:
        return 1 if match.group(1).lower() == "correct" else 0
    return None


def parse_image_path(row: dict[str, Any]) -> str:
    images = row.get("images") or []
    if images:
        return str(images[0])
    metadata = row.get("metadata") or {}
    return str(metadata.get("masked_image_path") or metadata.get("image_path") or "")


def read_examples(path: Path, limit: int | None, repo_root: Path) -> tuple[list[PVKTExample], dict[str, int]]:
    examples: list[PVKTExample] = []
    counters = {
        "rows_read": 0,
        "kept": 0,
        "missing_question": 0,
        "missing_reference_answer": 0,
        "missing_label": 0,
        "missing_image_path": 0,
        "missing_image_file": 0,
    }
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            if limit is not None and counters["rows_read"] >= limit:
                break
            counters["rows_read"] += 1
            row = json.loads(line)
            question_text = parse_question_text(row)
            reference_answer = parse_reference_answer(row)
            label = parse_label(row)
            image_path = parse_image_path(row)
            metadata = row.get("metadata") or {}
            interaction_id = str(row.get("id") or metadata.get("interaction_id") or row.get("interaction_id") or "")
            question_id = str(metadata.get("question_id") or row.get("question_id") or "")
            if not question_text:
                counters["missing_question"] += 1
                continue
            if not reference_answer:
                counters["missing_reference_answer"] += 1
                continue
            if label not in {0, 1}:
                counters["missing_label"] += 1
                continue
            if not image_path:
                counters["missing_image_path"] += 1
                continue
            absolute_path = Path(image_path)
            if not absolute_path.is_absolute():
                absolute_path = repo_root / absolute_path
            if not absolute_path.is_file():
                counters["missing_image_file"] += 1
                continue
            examples.append(
                PVKTExample(
                    interaction_id=interaction_id,
                    question_id=question_id,
                    image_path=image_path,
                    question_text=question_text,
                    reference_answer=reference_answer,
                    label=int(label),
                )
            )
    counters["kept"] = len(examples)
    return examples, counters


class PVKTClipDataset(Dataset[PVKTExample]):
    def __init__(self, examples: list[PVKTExample]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> PVKTExample:
        return self.examples[index]


def load_image(image_path: str, repo_root: Path) -> Image.Image:
    path = Path(image_path)
    if not path.is_absolute():
        path = repo_root / path
    with Image.open(path) as image:
        return image.convert("RGB")


class PVKTClipCollator:
    def __init__(self, repo_root: Path, tokenizer: Any, image_processor: Any, max_text_length: int):
        self.repo_root = repo_root
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.max_text_length = max_text_length

    def __call__(self, examples: list[PVKTExample]) -> dict[str, Any]:
        images = [load_image(example.image_path, self.repo_root) for example in examples]
        question_texts = [f"Question: {example.question_text}" for example in examples]
        reference_texts = [f"Reference answer: {example.reference_answer}" for example in examples]
        return {
            "pixel_values": self.image_processor(images=images, return_tensors="pt")["pixel_values"],
            "question_inputs": self.tokenizer(
                question_texts,
                padding=True,
                truncation=True,
                max_length=self.max_text_length,
                return_tensors="pt",
            ),
            "reference_inputs": self.tokenizer(
                reference_texts,
                padding=True,
                truncation=True,
                max_length=self.max_text_length,
                return_tensors="pt",
            ),
            "labels": torch.tensor([example.label for example in examples], dtype=torch.float32),
            "examples": examples,
        }


class CLIPConcatPVKTClassifier(nn.Module):
    def __init__(
        self,
        clip_model_name_or_path: str,
        hidden_dim: int,
        dropout: float,
        freeze_clip: bool,
        gradient_checkpointing: bool,
    ) -> None:
        super().__init__()
        self.clip = CLIPModel.from_pretrained(clip_model_name_or_path)
        self.freeze_clip = freeze_clip
        if gradient_checkpointing:
            self.clip.gradient_checkpointing_enable()
        if freeze_clip:
            for parameter in self.clip.parameters():
                parameter.requires_grad = False
        self.embedding_dim = int(self.clip.config.projection_dim)
        fusion_dim = self.embedding_dim * 3
        if hidden_dim <= 0:
            hidden_dim = self.embedding_dim * 2
        self.image_norm = nn.LayerNorm(self.embedding_dim)
        self.question_norm = nn.LayerNorm(self.embedding_dim)
        self.reference_norm = nn.LayerNorm(self.embedding_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, max(64, hidden_dim // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(64, hidden_dim // 2), 1),
        )

    def _encode_text(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.freeze_clip:
            with torch.no_grad():
                outputs = self.clip.text_model(**inputs)
                features = self.clip.text_projection(outputs.pooler_output)
        else:
            outputs = self.clip.text_model(**inputs)
            features = self.clip.text_projection(outputs.pooler_output)
        return F.normalize(features, dim=-1)

    def _encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.freeze_clip:
            with torch.no_grad():
                outputs = self.clip.vision_model(pixel_values=pixel_values)
                features = self.clip.visual_projection(outputs.pooler_output)
        else:
            outputs = self.clip.vision_model(pixel_values=pixel_values)
            features = self.clip.visual_projection(outputs.pooler_output)
        return F.normalize(features, dim=-1)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        image_features = self.image_norm(self._encode_image(batch["pixel_values"].to(device)))
        question_inputs = {key: value.to(device) for key, value in batch["question_inputs"].items()}
        reference_inputs = {key: value.to(device) for key, value in batch["reference_inputs"].items()}
        question_features = self.question_norm(self._encode_text(question_inputs))
        reference_features = self.reference_norm(self._encode_text(reference_inputs))
        fused = torch.cat([image_features, question_features, reference_features], dim=-1)
        logits = self.classifier(fused).squeeze(-1)
        labels = batch["labels"].to(device)
        return {"logits": logits, "loss": F.binary_cross_entropy_with_logits(logits, labels)}


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def save_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=to_jsonable), encoding="utf-8")


def label_counts(examples: Iterable[PVKTExample]) -> dict[str, int]:
    counts = {"incorrect": 0, "correct": 0}
    for example in examples:
        counts["correct" if example.label else "incorrect"] += 1
    return counts


def optimal_threshold(labels: list[int], probabilities: list[float]) -> float:
    best_threshold = 0.5
    best_score = -float("inf")
    for threshold in np.linspace(0.02, 0.98, num=193):
        predictions = [int(value >= threshold) for value in probabilities]
        score = balanced_accuracy_score(labels, predictions)
        if score > best_score + 1e-12 or (abs(score - best_score) <= 1e-12 and abs(threshold - 0.5) < abs(best_threshold - 0.5)):
            best_threshold = float(threshold)
            best_score = float(score)
    return best_threshold


def compute_metrics(labels: list[int], probabilities: list[float], threshold: float, mean_loss: float | None) -> dict[str, Any]:
    predictions = [int(value >= threshold) for value in probabilities]
    tp = sum(int(label == 1 and prediction == 1) for label, prediction in zip(labels, predictions))
    tn = sum(int(label == 0 and prediction == 0) for label, prediction in zip(labels, predictions))
    fp = sum(int(label == 0 and prediction == 1) for label, prediction in zip(labels, predictions))
    fn = sum(int(label == 1 and prediction == 0) for label, prediction in zip(labels, predictions))
    try:
        auc = float(roc_auc_score(labels, probabilities))
    except ValueError:
        auc = float("nan")
    try:
        ap = float(average_precision_score(labels, probabilities))
    except ValueError:
        ap = float("nan")
    return {
        "loss": mean_loss,
        "num_samples": len(labels),
        "threshold": threshold,
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "auc": auc,
        "average_precision": ap,
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "specificity": tn / max(tn + fp, 1),
        "false_positive_rate": fp / max(tn + fp, 1),
        "false_negative_rate": fn / max(fn + tp, 1),
        "negative_predictive_value": tn / max(tn + fn, 1),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "cohen_kappa": float(cohen_kappa_score(labels, predictions)),
        "positive_rate_pred": sum(predictions) / max(len(predictions), 1),
        "prevalence_true": sum(labels) / max(len(labels), 1),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "confusion_matrix": {"labels": ["incorrect", "correct"], "matrix": [[tn, fp], [fn, tp]]},
    }


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return batch


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    device: torch.device,
    use_amp: bool,
    gradient_accumulation: int,
    max_grad_norm: float,
    log_every: int,
) -> dict[str, Any]:
    model.train()
    losses: list[float] = []
    probabilities: list[float] = []
    labels: list[int] = []
    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(loader, desc="train", leave=False)
    for step, batch in enumerate(pbar, start=1):
        batch = move_batch_to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            output = model(batch)
            loss = output["loss"] / gradient_accumulation
        scaler.scale(loss).backward()
        if step % gradient_accumulation == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
        batch_probabilities = torch.sigmoid(output["logits"]).detach().float().cpu().tolist()
        batch_labels = batch["labels"].int().tolist()
        losses.append(float(output["loss"].detach().float().cpu()))
        probabilities.extend(batch_probabilities)
        labels.extend(batch_labels)
        if step % log_every == 0:
            pbar.set_postfix(loss=f"{np.mean(losses):.4f}", bacc=f"{balanced_accuracy_score(labels, [int(x >= 0.5) for x in probabilities]):.4f}")
    return compute_metrics(labels, probabilities, threshold=0.5, mean_loss=float(np.mean(losses)))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool, split: str) -> tuple[list[dict[str, Any]], list[int], list[float], float]:
    model.eval()
    records: list[dict[str, Any]] = []
    labels: list[int] = []
    probabilities: list[float] = []
    losses: list[float] = []
    for batch in tqdm(loader, desc=split, leave=False):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            output = model(batch)
        batch_probabilities = torch.sigmoid(output["logits"]).float().cpu().tolist()
        batch_labels = batch["labels"].int().tolist()
        losses.append(float(output["loss"].float().cpu()))
        for example, label, probability in zip(batch["examples"], batch_labels, batch_probabilities):
            records.append(
                {
                    "id": example.interaction_id,
                    "interaction_id": example.interaction_id,
                    "question_id": example.question_id,
                    "gold": label,
                    "prob_correct": probability,
                    "pred_correct": None,
                }
            )
        labels.extend(batch_labels)
        probabilities.extend(batch_probabilities)
    return records, labels, probabilities, float(np.mean(losses)) if losses else float("nan")


def write_predictions(path: Path, records: list[dict[str, Any]], threshold: float) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            output = {**record, "pred_correct": int(float(record["prob_correct"]) >= threshold), "threshold": threshold}
            file.write(json.dumps(output, ensure_ascii=False) + "\n")


def optimizer_for(model: CLIPConcatPVKTClassifier, encoder_lr: float, head_lr: float, weight_decay: float) -> torch.optim.Optimizer:
    encoder_parameters = [parameter for parameter in model.clip.parameters() if parameter.requires_grad]
    head_parameters = [parameter for name, parameter in model.named_parameters() if not name.startswith("clip.") and parameter.requires_grad]
    groups: list[dict[str, Any]] = [{"params": head_parameters, "lr": head_lr, "weight_decay": weight_decay}]
    if encoder_parameters:
        groups.insert(0, {"params": encoder_parameters, "lr": encoder_lr, "weight_decay": weight_decay})
    return torch.optim.AdamW(groups)


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.gradient_accumulation <= 0:
        raise ValueError("batch size and gradient accumulation must be positive")
    args.save_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but CUDA is unavailable")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_examples, train_audit = read_examples(args.train_jsonl, args.train_limit, ROOT)
    valid_examples, valid_audit = read_examples(args.valid_jsonl, args.valid_limit, ROOT)
    test_examples, test_audit = read_examples(args.test_jsonl, args.test_limit, ROOT)
    if not train_examples or not valid_examples or not test_examples:
        raise RuntimeError("At least one split has no usable examples; inspect dataset_audit.json.")
    dataset_audit = {
        "train": {**train_audit, "label_counts": label_counts(train_examples)},
        "valid": {**valid_audit, "label_counts": label_counts(valid_examples)},
        "test": {**test_audit, "label_counts": label_counts(test_examples)},
        "input_contract": {
            "used": ["masked sketch image", "question text", "reference answer text"],
            "never_used": ["student answer", "ground-truth label as model input", "unmasked image"],
        },
    }
    save_json(args.save_dir / "dataset_audit.json", dataset_audit)

    tokenizer = AutoTokenizer.from_pretrained(args.clip_model_name_or_path)
    image_processor = AutoImageProcessor.from_pretrained(args.clip_model_name_or_path)
    collator = PVKTClipCollator(ROOT, tokenizer, image_processor, args.max_text_length)
    eval_batch_size = args.eval_batch_size or args.batch_size
    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "collate_fn": collator,
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(PVKTClipDataset(train_examples), batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    valid_loader = DataLoader(PVKTClipDataset(valid_examples), batch_size=eval_batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(PVKTClipDataset(test_examples), batch_size=eval_batch_size, shuffle=False, **loader_kwargs)

    model = CLIPConcatPVKTClassifier(
        args.clip_model_name_or_path,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        freeze_clip=args.freeze_clip,
        gradient_checkpointing=args.gradient_checkpointing,
    ).to(device)
    optimizer = optimizer_for(model, args.encoder_lr, args.head_lr, args.weight_decay)
    optimizer_steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation)
    total_steps = max(1, optimizer_steps_per_epoch * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(0, round(total_steps * args.warmup_ratio)),
        num_training_steps=total_steps,
    )
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    run_config = {
        **vars(args),
        "repo_root": str(ROOT),
        "torch_version": torch.__version__,
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "clip_projection_dim": model.embedding_dim,
        "fusion": "concat(L2Norm(image), L2Norm(question), L2Norm(reference_answer)) -> MLP",
        "trainable_clip": not args.freeze_clip,
    }
    save_json(args.save_dir / "train_args.json", run_config)

    best_score = -float("inf")
    best_epoch = 0
    bad_epochs = 0
    history: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            scaler,
            device,
            use_amp,
            args.gradient_accumulation,
            args.max_grad_norm,
            args.log_every,
        )
        _, valid_labels, valid_probabilities, valid_loss = evaluate(model, valid_loader, device, use_amp, "valid")
        valid_threshold = optimal_threshold(valid_labels, valid_probabilities)
        valid_metrics = compute_metrics(valid_labels, valid_probabilities, valid_threshold, valid_loss)
        epoch_record = {"epoch": epoch, "train": train_metrics, "valid": valid_metrics}
        history.append(epoch_record)
        save_json(args.save_dir / "metrics.json", {"epochs": history})
        print(json.dumps(epoch_record, ensure_ascii=False), flush=True)

        score = float(valid_metrics["balanced_accuracy"])
        if score > best_score + 1e-12:
            best_score = score
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "epoch": epoch,
                    "valid_metrics": valid_metrics,
                    "threshold": valid_threshold,
                    "model_state_dict": model.state_dict(),
                },
                args.save_dir / "best.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs > args.patience:
                print(json.dumps({"event": "early_stop", "epoch": epoch, "best_epoch": best_epoch}), flush=True)
                break

    checkpoint = torch.load(args.save_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    threshold = float(checkpoint["threshold"])
    test_records, test_labels, test_probabilities, test_loss = evaluate(model, test_loader, device, use_amp, "test")
    test_metrics = compute_metrics(test_labels, test_probabilities, threshold, test_loss)
    test_metrics_default = compute_metrics(test_labels, test_probabilities, 0.5, test_loss)
    write_predictions(args.save_dir / "test_predictions.jsonl", test_records, threshold)
    final_report = {
        "method": "reference-answer-aware trainable CLIP concat classifier",
        "best_epoch": int(checkpoint["epoch"]),
        "selection_metric": "valid balanced_accuracy",
        "selected_threshold": threshold,
        "best_valid": checkpoint["valid_metrics"],
        "test": test_metrics,
        "test_at_0_5": test_metrics_default,
        "elapsed_seconds": round(time.time() - started, 2),
        "comparison_note": "This baseline uses the gold/reference answer as an explicit input and is not information-equivalent to the standard PVKT model.",
    }
    save_json(args.save_dir / "final_report.json", final_report)
    with (args.save_dir / "test_metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[key for key, value in test_metrics.items() if not isinstance(value, dict)])
        writer.writeheader()
        writer.writerow({key: value for key, value in test_metrics.items() if not isinstance(value, dict)})
    print(json.dumps(final_report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
