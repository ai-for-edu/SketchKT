#!/usr/bin/env python3
"""Build leakage-free history-image controls from a strict target-missing sidecar."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


SPLITS = ("train", "valid", "test")
PERMUTE_MODES = {
    "cross_student_global",
    "cross_student_within_primary_kc",
    "cross_student_within_question_type",
    "same_student_other_time",
}
WINDOW_SIZES = {
    "recent_1": 1,
    "recent_5": 5,
}
RETENTION_RATES = {
    "history_image_keep_75": 0.75,
    "history_image_keep_50": 0.50,
    "history_image_keep_25": 0.25,
}
MODES = tuple(sorted(PERMUTE_MODES | set(WINDOW_SIZES) | set(RETENTION_RATES)))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def selected_step(row: dict[str, Any]) -> int:
    image_keys = row.get("step_image_keys") or []
    return int(row.get("selected_step_index", len(image_keys) - 1))


def source_target_is_missing(row: dict[str, Any]) -> bool:
    index = selected_step(row)
    image_keys = row.get("step_image_keys") or []
    think_keys = row.get("step_think_interaction_ids") or []
    state_indices = row.get("state_lookup_history_indices") or []
    return (
        0 <= index < len(image_keys)
        and not image_keys[index]
        and (index >= len(think_keys) or not think_keys[index])
        and (index >= len(state_indices) or state_indices[index] is None)
    )


def group_key(mode: str, row: dict[str, Any], step_index: int) -> str:
    if mode == "same_student_other_time":
        return str(row.get("uid") or "__missing_uid__")
    if mode == "cross_student_global":
        return "__global__"
    if mode == "cross_student_within_primary_kc":
        values = row.get("step_primary_kcs") or []
        return str(values[step_index] if step_index < len(values) else "__missing_primary_kc__")
    if mode == "cross_student_within_question_type":
        values = row.get("step_question_types") or []
        return str(values[step_index] if step_index < len(values) else "__missing_question_type__")
    raise ValueError(f"Unsupported permutation mode: {mode}")


def stable_choice_index(*parts: object, size: int) -> int:
    payload = "\t".join(str(part) for part in parts).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:16], 16) % size


def image_available(key: object, available_image_keys: set[str] | None) -> bool:
    value = str(key or "")
    return bool(value) and (available_image_keys is None or value in available_image_keys)


def build_candidate_pools(
    rows: list[dict[str, Any]],
    mode: str,
    available_image_keys: set[str] | None,
) -> dict[str, dict[bool, dict[str, set[str]]]]:
    pools: dict[str, dict[bool, dict[str, set[str]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(set))
    )
    for row in rows:
        uid = str(row.get("uid") or "__missing_uid__")
        for step_index, image_key in enumerate(row.get("step_image_keys") or []):
            if image_key:
                available = image_available(image_key, available_image_keys)
                pools[group_key(mode, row, step_index)][available][str(image_key)].add(uid)
    return pools


def _build_donor_provenance(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, set[str]], dict[tuple[str, str], int]]:
    """Map interaction IDs to image keys and track latest global step per (uid, image_key) to prevent temporal donor leakage."""
    iid_to_images: dict[str, set[str]] = defaultdict(set)
    uid_img_max_gidx: dict[tuple[str, str], int] = {}
    for row in rows:
        uid = str(row.get("uid") or "__missing_uid__")
        image_keys = row.get("step_image_keys") or []
        iids = row.get("step_interaction_ids") or []
        gidxs = row.get("step_global_indices") or []
        for idx, img in enumerate(image_keys):
            if not img:
                continue
            img_str = str(img)
            if idx < len(iids) and iids[idx]:
                iid_to_images[str(iids[idx])].add(img_str)
            if idx < len(gidxs) and gidxs[idx] is not None:
                g = int(gidxs[idx])
                prev = uid_img_max_gidx.get((uid, img_str))
                uid_img_max_gidx[(uid, img_str)] = g if prev is None else max(prev, g)
    return iid_to_images, uid_img_max_gidx


def _is_donor_temporally_forbidden(
    candidate: str,
    *,
    uid: str,
    row: dict[str, Any],
    target_index: int,
    iid_to_images: dict[str, set[str]],
    uid_img_max_gidx: dict[tuple[str, str], int],
) -> bool:
    """Forbid any donor image that belongs to the recipient's target interaction or a future interaction of the same student."""
    target_iid = str(row.get("target_interaction_id") or "")
    if target_iid and candidate in iid_to_images.get(target_iid, ()):
        return True
    base_keys = row.get("base_step_image_keys") or []
    if 0 <= target_index < len(base_keys) and base_keys[target_index] and candidate == str(base_keys[target_index]):
        return True
    target_gidx = row.get("target_global_index")
    if target_gidx is not None:
        donor_gidx = uid_img_max_gidx.get((uid, candidate))
        if donor_gidx is not None and donor_gidx >= int(target_gidx):
            return True
    return False


def build_cross_student_control(
    rows: list[dict[str, Any]],
    *,
    split: str,
    mode: str,
    seed: int,
    available_image_keys: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pools = build_candidate_pools(rows, mode, available_image_keys)
    iid_to_images, uid_img_max_gidx = _build_donor_provenance(rows)
    pool_keys = {
        group: {
            available: list(key_to_uids)
            for available, key_to_uids in availability_pools.items()
        }
        for group, availability_pools in pools.items()
    }
    changed = 0
    blanked = 0
    unchanged_no_alternative = 0
    source_uid_violations = 0
    availability_violations = 0
    min_pool_size: int | None = None
    max_pool_size = 0
    controlled_rows: list[dict[str, Any]] = []

    for row_index, row in enumerate(rows):
        if not source_target_is_missing(row):
            raise ValueError(f"Input strict sidecar exposes target scratch at {split}[{row_index}]")
        uid = str(row.get("uid") or "__missing_uid__")
        target_key = str(row.get("selected_target_key") or row.get("selected_interaction_id") or row_index)
        image_keys = list(row.get("step_image_keys") or [])
        controlled_keys = list(image_keys)
        target_index = selected_step(row)

        for step_index, image_key in enumerate(image_keys):
            if not image_key or step_index >= target_index:
                continue
            group = group_key(mode, row, step_index)
            original_available = image_available(image_key, available_image_keys)
            candidates = pool_keys.get(group, {}).get(original_available, [])
            pool_size = len(candidates)
            min_pool_size = pool_size if min_pool_size is None else min(min_pool_size, pool_size)
            max_pool_size = max(max_pool_size, pool_size)
            if not candidates:
                controlled_keys[step_index] = ""
                blanked += 1
                changed += 1
                continue
            start = stable_choice_index(
                seed,
                split,
                uid,
                target_key,
                step_index,
                image_key,
                mode,
                size=pool_size,
            )
            choice = ""
            for offset in range(pool_size):
                candidate = candidates[(start + offset) % pool_size]
                candidate_uids = pools[group][original_available][candidate]
                same_student_ok = mode == "same_student_other_time" and uid in candidate_uids
                cross_student_ok = mode != "same_student_other_time" and uid not in candidate_uids
                if candidate != image_key and (same_student_ok or cross_student_ok) and not _is_donor_temporally_forbidden(
                    candidate,
                    uid=uid,
                    row=row,
                    target_index=target_index,
                    iid_to_images=iid_to_images,
                    uid_img_max_gidx=uid_img_max_gidx,
                ):
                    choice = candidate
                    break
            if not choice:
                if original_available:
                    controlled_keys[step_index] = image_key
                    unchanged_no_alternative += 1
                else:
                    controlled_keys[step_index] = ""
                    blanked += 1
                    changed += 1
                continue
            if mode != "same_student_other_time" and uid in pools[group][original_available][choice]:
                source_uid_violations += 1
            controlled_keys[step_index] = choice
            if choice != image_key:
                changed += 1

        if available_image_keys is not None:
            for original, controlled in zip(image_keys, controlled_keys):
                if image_available(original, available_image_keys) != image_available(controlled, available_image_keys):
                    availability_violations += 1

        copied = dict(row)
        copied["strict_source_step_image_keys"] = image_keys
        copied["step_image_keys"] = controlled_keys
        copied["strict_target_scratch_missing"] = True
        copied["image_control_mode"] = mode
        copied["image_control_seed"] = seed
        copied["image_control_source_uid_policy"] = (
            "same_student_other_time_only"
            if mode == "same_student_other_time"
            else "different_student_only"
        )
        controlled_rows.append(copied)

    if source_uid_violations:
        raise AssertionError(f"Found {source_uid_violations} same-student source violations")
    if availability_violations:
        raise AssertionError(f"Found {availability_violations} image availability violations")
    return controlled_rows, {
        "mode": mode,
        "seed": seed,
        "rows": len(rows),
        "changed_history_image_slots": changed,
        "blanked_history_image_slots": blanked,
        "unchanged_no_alternative_slots": unchanged_no_alternative,
        "source_uid_violations": source_uid_violations,
        "availability_violations": availability_violations,
        "availability_matched": available_image_keys is not None,
        "source_uid_policy": (
            "same_student_other_time_only"
            if mode == "same_student_other_time"
            else "different_student_only"
        ),
        "candidate_pool_size_min": min_pool_size or 0,
        "candidate_pool_size_max": max_pool_size,
        "target_contract": "target image/think/state inherited as missing from source strict sidecar",
    }


def build_recent_window_control(
    rows: list[dict[str, Any]],
    *,
    split: str,
    mode: str,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    keep_count = WINDOW_SIZES[mode]
    changed = 0
    kept = 0
    controlled_rows: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        if not source_target_is_missing(row):
            raise ValueError(f"Input strict sidecar exposes target scratch at {split}[{row_index}]")
        image_keys = list(row.get("step_image_keys") or [])
        target_index = selected_step(row)
        history_positions = [index for index, key in enumerate(image_keys[:target_index]) if key]
        keep_positions = set(history_positions[-keep_count:])
        controlled_keys = list(image_keys)
        for index in history_positions:
            if index in keep_positions:
                kept += 1
            else:
                controlled_keys[index] = ""
                changed += 1
        copied = dict(row)
        copied["strict_source_step_image_keys"] = image_keys
        copied["step_image_keys"] = controlled_keys
        copied["strict_target_scratch_missing"] = True
        copied["image_control_mode"] = mode
        copied["image_control_seed"] = seed
        copied["image_control_history_window"] = keep_count
        controlled_rows.append(copied)
    return controlled_rows, {
        "mode": mode,
        "seed": seed,
        "rows": len(rows),
        "kept_history_image_slots": kept,
        "blanked_history_image_slots": changed,
        "target_contract": "target image/think/state inherited as missing from source strict sidecar",
    }


def build_history_retention_control(
    rows: list[dict[str, Any]],
    *,
    split: str,
    mode: str,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    keep_rate = RETENTION_RATES[mode]
    kept = 0
    blanked = 0
    controlled_rows: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        if not source_target_is_missing(row):
            raise ValueError(f"Input strict sidecar exposes target scratch at {split}[{row_index}]")
        uid = str(row.get("uid") or "__missing_uid__")
        target_key = str(row.get("target_interaction_id") or row_index)
        image_keys = list(row.get("step_image_keys") or [])
        controlled_keys = list(image_keys)
        target_index = selected_step(row)
        for index, image_key in enumerate(image_keys[:target_index]):
            if not image_key:
                continue
            digest = hashlib.sha256(
                f"{seed}\t{split}\t{uid}\t{target_key}\t{index}\t{image_key}\t{mode}".encode("utf-8")
            ).hexdigest()
            uniform = int(digest[:16], 16) / float(0xFFFFFFFFFFFFFFFF)
            if uniform < keep_rate:
                kept += 1
            else:
                controlled_keys[index] = ""
                blanked += 1
        copied = dict(row)
        copied["strict_source_step_image_keys"] = image_keys
        copied["step_image_keys"] = controlled_keys
        copied["strict_target_scratch_missing"] = True
        copied["image_control_mode"] = mode
        copied["image_control_seed"] = seed
        copied["image_control_history_keep_rate"] = keep_rate
        controlled_rows.append(copied)
    return controlled_rows, {
        "mode": mode,
        "seed": seed,
        "rows": len(rows),
        "history_keep_rate": keep_rate,
        "kept_history_image_slots": kept,
        "blanked_history_image_slots": blanked,
        "target_contract": "target image/think/state inherited as missing from source strict sidecar",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--image-embedding-cache",
        type=Path,
        default=None,
        help="Optional cache whose keys define present/missing image slots for matched controls.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.source_root.exists():
        raise FileNotFoundError(args.source_root)
    available_image_keys: set[str] | None = None
    if args.image_embedding_cache is not None:
        import torch

        payload = torch.load(args.image_embedding_cache, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or not isinstance(payload.get("keys"), list):
            raise ValueError(f"Unsupported image embedding cache: {args.image_embedding_cache}")
        available_image_keys = {str(key) for key in payload["keys"]}
    summaries: dict[str, Any] = {}
    for split in SPLITS:
        rows = read_jsonl(args.source_root / f"{split}_rows.jsonl")
        if args.mode in PERMUTE_MODES:
            controlled, summary = build_cross_student_control(
                rows,
                split=split,
                mode=args.mode,
                seed=args.seed,
                available_image_keys=available_image_keys,
            )
        elif args.mode in WINDOW_SIZES:
            controlled, summary = build_recent_window_control(
                rows,
                split=split,
                mode=args.mode,
                seed=args.seed,
            )
        else:
            controlled, summary = build_history_retention_control(
                rows,
                split=split,
                mode=args.mode,
                seed=args.seed,
            )
        for row in controlled:
            if not source_target_is_missing(row):
                raise AssertionError(f"Target contract changed while building {args.mode}/{split}")
        write_jsonl(args.output_root / f"{split}_rows.jsonl", controlled)
        summaries[split] = summary

    metadata = {
        "protocol": "strict_target_scratch_missing_then_history_image_control_v1",
        "source_root": args.source_root.as_posix(),
        "output_root": args.output_root.as_posix(),
        "mode": args.mode,
        "seed": args.seed,
        "image_embedding_cache": (
            args.image_embedding_cache.as_posix() if args.image_embedding_cache is not None else None
        ),
        "availability_matched": available_image_keys is not None,
        "splits": summaries,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
