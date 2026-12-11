#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoTokenizer, CLIPModel


def parse_args():
    parser = argparse.ArgumentParser(description="Precompute CLIP embeddings for SketchKT")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--clip-model-name-or-path", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/cache/clip-vit-base-patch32"))
    parser.add_argument("--batch-size-text", type=int, default=256)
    parser.add_argument("--batch-size-image", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def format_text(question_text: str, knowledge_texts: List[str]) -> str:
    knowledge_text = "；".join(knowledge_texts) if knowledge_texts else "未知知识点"
    return f"题目：{question_text}\n知识点：{knowledge_text}"


def gather_from_sample_file(path: Path, question_map: Dict[str, str], image_paths: set):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            for step in obj.get("history", []):
                qid = step["question_id"]
                question_map.setdefault(qid, format_text(step["question_text"], step.get("knowledge_texts", [])))
                if step.get("scratch_image_path"):
                    image_paths.add(step["scratch_image_path"])
                if step.get("question_image_path"):
                    image_paths.add(step["question_image_path"])
            target = obj["target"]
            question_map.setdefault(
                target["question_id"],
                format_text(target["question_text"], target.get("knowledge_texts", [])),
            )
            if target.get("question_image_path"):
                image_paths.add(target["question_image_path"])


def gather_from_sequence_file(path: Path, question_map: Dict[str, str], image_paths: set):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            for step in obj.get("sequence", []):
                qid = step["question_id"]
                question_map.setdefault(qid, format_text(step["question_text"], step.get("knowledge_texts", [])))
                if step.get("scratch_image_path"):
                    image_paths.add(step["scratch_image_path"])
                if step.get("question_image_path"):
                    image_paths.add(step["question_image_path"])


class TextDataset(Dataset):
    def __init__(self, items: List[Tuple[str, str]]):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class ImageDataset(Dataset):
    def __init__(self, repo_root: Path, keys: List[str]):
        self.repo_root = repo_root
        self.keys = keys

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        key = self.keys[idx]
        path = Path(key)
        if not path.is_absolute():
            path = self.repo_root / path
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), color=(255, 255, 255))
        return key, img


def collate_text(batch, tokenizer):
    keys = [x[0] for x in batch]
    texts = [x[1] for x in batch]
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
    return keys, inputs


def collate_image(batch, processor):
    keys = [x[0] for x in batch]
    images = [x[1] for x in batch]
    inputs = processor(images=images, return_tensors="pt")
    return keys, inputs


def extract_feature_output(out):
    if hasattr(out, "pooler_output"):
        out = out.pooler_output
    elif hasattr(out, "last_hidden_state"):
        out = out.last_hidden_state[:, 0]
    return F.normalize(out, dim=-1)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[1]
    device = torch.device(args.device)

    question_map: Dict[str, str] = {}
    image_paths: set = set()
    for name in ["train.jsonl", "valid.jsonl", "test.jsonl"]:
        gather_from_sample_file(args.dataset_dir / name, question_map, image_paths)
    for name in ["train_sequences.jsonl", "valid_sequences.jsonl", "test_sequences.jsonl"]:
        gather_from_sequence_file(args.dataset_dir / name, question_map, image_paths)

    question_items = sorted(question_map.items(), key=lambda x: x[0])
    image_keys = sorted(image_paths)

    print(f"questions: {len(question_items)}")
    print(f"images: {len(image_keys)}")

    model = CLIPModel.from_pretrained(args.clip_model_name_or_path).to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.clip_model_name_or_path)
    processor = AutoImageProcessor.from_pretrained(args.clip_model_name_or_path)
    projection_dim = int(model.config.projection_dim)

    # text
    text_loader = DataLoader(
        TextDataset(question_items),
        batch_size=args.batch_size_text,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda batch: collate_text(batch, tokenizer),
    )
    text_keys = []
    text_feats = []
    with torch.no_grad():
        for keys, inputs in tqdm(text_loader, desc="text"):
            inputs = {k: v.to(device) for k, v in inputs.items()}
            out = model.get_text_features(**inputs)
            feats = extract_feature_output(out).cpu().half()
            text_keys.extend(keys)
            text_feats.append(feats)
    text_tensor = (
        torch.cat(text_feats, dim=0)
        if text_feats
        else torch.empty(0, projection_dim, dtype=torch.float16)
    )
    torch.save(
        {
            "keys": text_keys,
            "embeddings": text_tensor,
            "dim": projection_dim,
            "source": "question_id",
            "model": args.clip_model_name_or_path,
        },
        args.output_dir / "question_text_embeddings.pt",
    )

    # images
    image_loader = DataLoader(
        ImageDataset(repo_root, image_keys),
        batch_size=args.batch_size_image,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda batch: collate_image(batch, processor),
    )
    img_keys = []
    img_feats = []
    with torch.no_grad():
        for keys, inputs in tqdm(image_loader, desc="image"):
            pixel_values = inputs["pixel_values"].to(device)
            out = model.get_image_features(pixel_values=pixel_values)
            feats = extract_feature_output(out).cpu().half()
            img_keys.extend(keys)
            img_feats.append(feats)
    img_tensor = (
        torch.cat(img_feats, dim=0)
        if img_feats
        else torch.empty(0, projection_dim, dtype=torch.float16)
    )
    torch.save(
        {
            "keys": img_keys,
            "embeddings": img_tensor,
            "dim": projection_dim,
            "source": "image_path",
            "model": args.clip_model_name_or_path,
        },
        args.output_dir / "scratch_image_embeddings.pt",
    )

    meta = {
        "num_questions": len(text_keys),
        "num_images": len(img_keys),
        "clip_model_name_or_path": args.clip_model_name_or_path,
    }
    (args.output_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
