#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SPLITS = ("train", "valid", "test")
TRAIN_VALID_FOLD = {"train": 1, "valid": 0}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_selected_keys(path: Path) -> dict[tuple[str, str], dict[int, int]]:
    """Load target positions and optional left boundaries for selected windows.

    Historical selectors stored only ``target_index`` and therefore retain the
    legacy prefix window ``[0, target]``.  Target-anchored selectors can also
    provide ``history_start_index`` so the exported context is exactly
    ``[history_start_index, target]`` while the target remains the final item.
    """
    out: dict[tuple[str, str], dict[int, int]] = defaultdict(dict)
    if not path.exists():
        raise FileNotFoundError(path)
    for row in load_jsonl(path):
        sequence_id = str(row.get("sequence_id") or "")
        interaction_id = str(row.get("target_interaction_id") or "")
        if not sequence_id or not interaction_id:
            continue
        target_index = row.get("target_index")
        if target_index is None:
            continue
        target_index = int(target_index)
        history_start_index = int(row.get("history_start_index", 0) or 0)
        if history_start_index < 0 or history_start_index > target_index:
            raise ValueError(
                f"Invalid history_start_index={history_start_index} for target_index={target_index} in {path}"
            )
        previous = out[(sequence_id, interaction_id)].get(target_index)
        if previous is not None and previous != history_start_index:
            raise ValueError(
                f"Conflicting history starts for {(sequence_id, interaction_id, target_index)} in {path}"
            )
        out[(sequence_id, interaction_id)][target_index] = history_start_index
    return out


class IdMap:
    def __init__(self) -> None:
        self.value_to_id: dict[str, int] = {}

    def get(self, value: Any) -> int:
        text = str(value or "").strip()
        if not text:
            text = "__unknown__"
        if text not in self.value_to_id:
            self.value_to_id[text] = len(self.value_to_id) + 1
        return self.value_to_id[text]

    def to_jsonable(self) -> dict[str, int]:
        return dict(sorted(self.value_to_id.items(), key=lambda item: item[1]))


def primary_concept(step: dict[str, Any]) -> str:
    values = step.get("knowledge_ids") or step.get("knowledge_texts") or []
    for value in values:
        text = str(value or "").strip()
        if text:
            return text
    return "__unknown__"


def selected_indices_for_sample(
    *,
    sample: dict[str, Any],
    selected: dict[tuple[str, str], dict[int, int]],
) -> list[tuple[int, int]]:
    sequence_id = str(sample.get("sequence_id") or "")
    window_start = int(sample.get("window_start", 0) or 0)
    indices: list[tuple[int, int]] = []
    for local_idx, step in enumerate(sample.get("sequence") or []):
        interaction_id = str(step.get("interaction_id") or "")
        selected_starts = selected.get((sequence_id, interaction_id))
        if not selected_starts:
            continue
        for selected_index in (local_idx, window_start + local_idx):
            history_start_index = selected_starts.get(selected_index)
            if history_start_index is None:
                continue
            # A global target index may be paired with a global history start.
            if selected_index != local_idx and history_start_index >= window_start:
                history_start_index -= window_start
            if 0 <= history_start_index <= local_idx:
                indices.append((local_idx, history_start_index))
            break
    return indices


def build_export_rows(
    *,
    dataset_dir: Path,
    selected_root: Path,
    limit_per_split: int | None,
    splits: tuple[str, ...] = SPLITS,
) -> tuple[dict[str, list[dict[str, Any]]], IdMap, IdMap, dict[str, Any]]:
    invalid_splits = set(splits) - set(SPLITS)
    if invalid_splits:
        raise ValueError(f"Unsupported splits: {sorted(invalid_splits)}")
    qmap = IdMap()
    cmap = IdMap()
    rows_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    stats: dict[str, Any] = {
        "materialized_splits": list(splits),
        "splits": {split: {"materialized": False} for split in SPLITS},
    }

    for split in splits:
        selected = load_selected_keys(selected_root / split / "selected_target_keys.jsonl")
        selected_total = sum(len(indices) for indices in selected.values())
        exported = 0
        missing = 0
        labels = Counter()
        lengths: list[int] = []

        sequence_path = dataset_dir / f"{split}_sequences.jsonl"
        with sequence_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                sample = json.loads(line)
                source_sequence = list(sample.get("sequence") or [])
                source_window_start = int(sample.get("window_start", 0) or 0)
                for source_target_index, history_start_index in selected_indices_for_sample(
                    sample=sample,
                    selected=selected,
                ):
                    seq = source_sequence[history_start_index : source_target_index + 1]
                    if len(seq) < 2:
                        continue
                    questions = [qmap.get(step.get("question_id")) for step in seq]
                    concepts = [cmap.get(primary_concept(step)) for step in seq]
                    responses = [int(step.get("is_correct") or 0) for step in seq]
                    select_mask = [0] * len(seq)
                    select_mask[-1] = 1
                    target = seq[-1]
                    row = {
                        "split": split,
                        "uid": str(sample.get("user_id") or sample.get("sequence_id") or ""),
                        "sequence_id": str(sample.get("sequence_id") or ""),
                        "window_start": source_window_start + history_start_index,
                        "source_window_start": source_window_start,
                        "history_start_index": history_start_index,
                        "source_target_index": source_target_index,
                        "target_index": len(seq) - 1,
                        "target_global_index": source_window_start + source_target_index,
                        "target_interaction_id": str(target.get("interaction_id") or ""),
                        "target_question_id": str(target.get("question_id") or ""),
                        "label": responses[-1],
                        "questions": questions,
                        "concepts": concepts,
                        "responses": responses,
                        "select_mask": select_mask,
                        "history_len": len(seq) - 1,
                    }
                    rows_by_split[split].append(row)
                    exported += 1
                    labels[responses[-1]] += 1
                    lengths.append(len(seq))
                    if limit_per_split is not None and exported >= limit_per_split:
                        break
                if limit_per_split is not None and exported >= limit_per_split:
                    break
        missing = max(0, selected_total - exported)
        stats["splits"][split] = {
            "materialized": True,
            "selected_keys": selected_total,
            "exported_rows": exported,
            "missing_or_limited": missing,
            "positive": labels.get(1, 0),
            "negative": labels.get(0, 0),
            "min_len": min(lengths) if lengths else None,
            "max_len": max(lengths) if lengths else None,
        }
    return rows_by_split, qmap, cmap, stats


def join_ints(values: list[int]) -> str:
    return ",".join(str(int(value)) for value in values)


def padded(values: list[int], length: int, pad_value: int = -1) -> list[int]:
    if len(values) >= length:
        return list(values[:length])
    return list(values) + [pad_value] * (length - len(values))


def write_generic(output_root: Path, rows_by_split: dict[str, list[dict[str, Any]]]) -> None:
    generic_root = output_root / "generic"
    for split, rows in rows_by_split.items():
        write_jsonl(generic_root / f"{split}_selected_sequences.jsonl", rows)


def write_pykt(
    output_root: Path,
    rows_by_split: dict[str, list[dict[str, Any]]],
    *,
    num_q: int,
    num_c: int,
) -> None:
    pykt_root = output_root / "pykt"
    pykt_root.mkdir(parents=True, exist_ok=True)
    fieldnames = ["fold", "uid", "questions", "concepts", "responses", "selectmasks"]
    pykt_len = max(
        2,
        max((len(row["responses"]) for rows in rows_by_split.values() for row in rows), default=0),
    )

    def csv_row(row: dict[str, Any], fold: int) -> dict[str, Any]:
        selectmasks = [-1] * len(row["select_mask"])
        for idx, flag in enumerate(row["select_mask"]):
            if flag:
                selectmasks[idx] = 1
        return {
            "fold": fold,
            "uid": row["uid"],
            "questions": join_ints(padded(row["questions"], pykt_len)),
            "concepts": join_ints(padded(row["concepts"], pykt_len)),
            "responses": join_ints(padded(row["responses"], pykt_len)),
            "selectmasks": join_ints(padded(selectmasks, pykt_len)),
        }

    train_valid_path = pykt_root / "train_valid_sequences.csv"
    with train_valid_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for split in ("train", "valid"):
            for row in rows_by_split[split]:
                writer.writerow(csv_row(row, TRAIN_VALID_FOLD[split]))

    for filename in ("test_sequences.csv", "test_window_sequences.csv"):
        with (pykt_root / filename).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows_by_split["test"]:
                writer.writerow(csv_row(row, -1))

    # Question-level models in pykt look for *_quelevel filenames. The primary
    # concept export is still one concept per item, so these can be aliases.
    for src, dst in (
        ("train_valid_sequences.csv", "train_valid_sequences_quelevel.csv"),
        ("test_sequences.csv", "test_sequences_quelevel.csv"),
        ("test_window_sequences.csv", "test_window_sequences_quelevel.csv"),
    ):
        (pykt_root / dst).write_text((pykt_root / src).read_text(encoding="utf-8"), encoding="utf-8")

    data_config = {
        "dataset_name": "sketchkt_selected",
        "dpath": pykt_root.as_posix(),
        "num_q": num_q,
        "num_c": num_c,
        "input_type": ["questions", "concepts"],
        "max_concepts": 1,
        "folds": [0, 1],
        "train_valid_file": "train_valid_sequences.csv",
        "train_valid_file_quelevel": "train_valid_sequences_quelevel.csv",
        "test_file": "test_sequences.csv",
        "test_window_file": "test_window_sequences.csv",
        "test_file_quelevel": "test_sequences_quelevel.csv",
        "test_window_file_quelevel": "test_window_sequences_quelevel.csv",
    }
    (pykt_root / "data_config_sketchkt_selected.json").write_text(
        json.dumps({"sketchkt_selected": data_config}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_akt_pid(output_root: Path, rows_by_split: dict[str, list[dict[str, Any]]]) -> None:
    akt_root = output_root / "akt_pid"
    akt_root.mkdir(parents=True, exist_ok=True)
    name_by_split = {"train": "sketchkt_train1.csv", "valid": "sketchkt_valid1.csv", "test": "sketchkt_test1.csv"}
    for split, rows in rows_by_split.items():
        with (akt_root / name_by_split[split]).open("w", encoding="utf-8") as f:
            for idx, row in enumerate(rows):
                f.write(f"{idx},{row['uid']}\n")
                f.write(join_ints(row["questions"]) + "\n")
                f.write(join_ints(row["concepts"]) + "\n")
                f.write(join_ints(row["responses"]) + "\n")
    write_jsonl(akt_root / "target_masks.jsonl", [
        {
            "split": row["split"],
            "row_index": idx,
            "uid": row["uid"],
            "sequence_id": row["sequence_id"],
            "target_index": row["target_index"],
            "target_interaction_id": row["target_interaction_id"],
            "select_mask": row["select_mask"],
        }
        for split, rows in rows_by_split.items()
        for idx, row in enumerate(rows)
    ])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export selected SketchKT subsets for external KT baselines.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/temporal"),
    )
    parser.add_argument("--selected-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--limit-per-split", type=int, default=None)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SPLITS,
        default=list(SPLITS),
        help="Splits to materialize; train+valid keeps test completely unread for discovery.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows_by_split, qmap, cmap, stats = build_export_rows(
        dataset_dir=args.dataset_dir,
        selected_root=args.selected_root,
        limit_per_split=args.limit_per_split,
        splits=tuple(args.splits),
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_generic(args.output_root, rows_by_split)
    write_pykt(args.output_root, rows_by_split, num_q=len(qmap.value_to_id) + 1, num_c=len(cmap.value_to_id) + 1)
    write_akt_pid(args.output_root, rows_by_split)

    stats.update(
        {
            "dataset_dir": args.dataset_dir.as_posix(),
            "selected_root": args.selected_root.as_posix(),
            "output_root": args.output_root.as_posix(),
            "question_vocab_size_plus_pad": len(qmap.value_to_id) + 1,
            "concept_vocab_size_plus_pad": len(cmap.value_to_id) + 1,
            "formats": ["generic", "pykt", "akt_pid"],
        }
    )
    (args.output_root / "question_id_map.json").write_text(
        json.dumps(qmap.to_jsonable(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_root / "concept_id_map.json").write_text(
        json.dumps(cmap.to_jsonable(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_root / "metadata.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
