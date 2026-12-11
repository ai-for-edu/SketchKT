#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any


SPLITS = ("train", "valid", "test")
MODES = (
    "global_permute",
    "within_primary_kc_permute",
    "within_question_type_permute",
    "same_student_other_time",
    "no_current_scratch",
    "history_scratch_only",
    "strict_history_scratch_only",
    "strict_target_scratch_missing",
)
PERMUTE_MODES = (
    "global_permute",
    "within_primary_kc_permute",
    "within_question_type_permute",
    "same_student_other_time",
)
STRUCTURAL_CONTROL_MODES = (
    "no_current_scratch",
    "history_scratch_only",
    "strict_history_scratch_only",
    "strict_target_scratch_missing",
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def group_for(mode: str, row: dict[str, Any], step_index: int) -> str:
    if mode == "global_permute":
        return "__global__"
    if mode == "within_primary_kc_permute":
        values = row.get("step_primary_kcs") or []
        return str(values[step_index] or "__missing_primary_kc__")
    if mode == "within_question_type_permute":
        values = row.get("step_question_types") or []
        return str(values[step_index] or "__missing_question_type__")
    if mode == "same_student_other_time":
        return str(row.get("uid") or "__missing_uid__")
    raise ValueError(f"Unsupported mode: {mode}")


def rotated_mapping(keys: list[str], *, seed: int) -> dict[str, str]:
    uniq = list(dict.fromkeys(keys))
    if len(uniq) <= 1:
        return {key: key for key in uniq}
    rng = random.Random(seed)
    shuffled = list(uniq)
    rng.shuffle(shuffled)
    shift = rng.randint(1, len(shuffled) - 1)
    rotated = shuffled[shift:] + shuffled[:shift]
    return {src: dst for src, dst in zip(shuffled, rotated)}


def build_group_mappings(rows: list[dict[str, Any]], *, mode: str, seed: int) -> dict[str, dict[str, str]]:
    if mode not in PERMUTE_MODES:
        raise ValueError(f"Grouping is only supported for permute modes: {mode}")
    grouped_keys: dict[str, list[str]] = {}
    for row in rows:
        image_keys = row.get("step_image_keys") or []
        for step_index, image_key in enumerate(image_keys):
            if not image_key:
                continue
            group = group_for(mode, row, step_index)
            grouped_keys.setdefault(group, []).append(str(image_key))
    mappings: dict[str, dict[str, str]] = {}
    for group, keys in grouped_keys.items():
        digest = hashlib.md5(f"{mode}\t{group}".encode("utf-8")).hexdigest()
        group_seed = seed + int(digest[:8], 16)
        mappings[group] = rotated_mapping(keys, seed=group_seed)
    return mappings


def _build_donor_provenance(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, set[str]], dict[tuple[str, str], int]]:
    iid_to_images: dict[str, set[str]] = {}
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
                iid_to_images.setdefault(str(iids[idx]), set()).add(img_str)
            if idx < len(gidxs) and gidxs[idx] is not None:
                g = int(gidxs[idx])
                prev = uid_img_max_gidx.get((uid, img_str))
                uid_img_max_gidx[(uid, img_str)] = g if prev is None else max(prev, g)
    return iid_to_images, uid_img_max_gidx


def _donor_is_forbidden(
    candidate: str,
    *,
    uid: str,
    row: dict[str, Any],
    iid_to_images: dict[str, set[str]],
    uid_img_max_gidx: dict[tuple[str, str], int],
) -> bool:
    target_iid = str(row.get("target_interaction_id") or "")
    if target_iid and candidate in iid_to_images.get(target_iid, ()):
        return True
    target_idx = int(row.get("selected_step_index", max(len(row.get("step_image_keys") or []) - 1, 0)))
    base_keys = row.get("base_step_image_keys") or []
    if 0 <= target_idx < len(base_keys) and base_keys[target_idx] and candidate == str(base_keys[target_idx]):
        return True
    target_gidx = row.get("target_global_index")
    if target_gidx is not None:
        donor_gidx = uid_img_max_gidx.get((uid, candidate))
        if donor_gidx is not None and donor_gidx >= int(target_gidx):
            return True
    return False


def permute_rows(rows: list[dict[str, Any]], *, mode: str, seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if mode not in PERMUTE_MODES:
        raise ValueError(f"permute_rows only supports permute modes: {mode}")
    mappings = build_group_mappings(rows, mode=mode, seed=seed)
    iid_to_images, uid_img_max_gidx = _build_donor_provenance(rows)
    permuted_rows: list[dict[str, Any]] = []
    changed = 0
    total_nonempty = 0
    for row in rows:
        uid = str(row.get("uid") or "__missing_uid__")
        image_keys = list(row.get("step_image_keys") or [])
        permuted_keys: list[str] = []
        for step_index, image_key in enumerate(image_keys):
            if not image_key:
                permuted_keys.append("")
                continue
            total_nonempty += 1
            group = group_for(mode, row, step_index)
            group_map = mappings.get(group, {})
            mapped = group_map.get(str(image_key), str(image_key))
            if _donor_is_forbidden(
                mapped,
                uid=uid,
                row=row,
                iid_to_images=iid_to_images,
                uid_img_max_gidx=uid_img_max_gidx,
            ):
                # Walk group pool for a causally safe donor; blank if none exists.
                safe = ""
                for alt in group_map.values():
                    if alt != str(image_key) and not _donor_is_forbidden(
                        alt,
                        uid=uid,
                        row=row,
                        iid_to_images=iid_to_images,
                        uid_img_max_gidx=uid_img_max_gidx,
                    ):
                        safe = alt
                        break
                mapped = safe
            if mapped != image_key:
                changed += 1
            permuted_keys.append(mapped)
        copied = dict(row)
        copied["base_step_image_keys"] = image_keys
        copied["step_image_keys"] = permuted_keys
        copied["image_control_mode"] = mode
        copied["image_control_seed"] = seed
        permuted_rows.append(copied)
    summary = {
        "mode": mode,
        "seed": seed,
        "rows": len(rows),
        "nonempty_image_slots": total_nonempty,
        "changed_image_slots": changed,
        "change_rate": 0.0 if total_nonempty == 0 else changed / total_nonempty,
        "groups": len(mappings),
        "groups_singleton": sum(1 for mapping in mappings.values() if len(mapping) <= 1),
    }
    return permuted_rows, summary


def structural_control_rows(
    rows: list[dict[str, Any]],
    *,
    mode: str,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if mode not in STRUCTURAL_CONTROL_MODES:
        raise ValueError(f"structural_control_rows only supports structural modes: {mode}")

    controlled_rows: list[dict[str, Any]] = []
    changed = 0
    total_nonempty = 0
    blanked_current_slots = 0
    blanked_future_slots = 0
    blanked_current_think_slots = 0
    blanked_future_think_slots = 0
    blanked_current_state_slots = 0
    blanked_future_state_slots = 0
    preserved_history_nonempty_slots = 0
    rows_selected_last = 0

    for row in rows:
        image_keys = list(row.get("step_image_keys") or [])
        controlled_keys = list(image_keys)
        think_keys = list(row.get("step_think_interaction_ids") or row.get("step_interaction_ids") or [])
        controlled_think_keys = list(think_keys)
        state_lookup = list(row.get("state_lookup_history_indices") or [])
        controlled_state_lookup = list(state_lookup)
        state_global_lookup = list(row.get("state_lookup_history_global_indices") or [])
        controlled_state_global_lookup = list(state_global_lookup)
        selected_step_index = int(row.get("selected_step_index", len(image_keys) - 1))
        if selected_step_index == len(image_keys) - 1:
            rows_selected_last += 1

        for image_key in image_keys:
            if image_key:
                total_nonempty += 1

        if 0 <= selected_step_index < len(controlled_keys):
            if mode == "no_current_scratch":
                blank_range = range(selected_step_index, min(selected_step_index + 1, len(controlled_keys)))
            else:
                blank_range = range(selected_step_index, len(controlled_keys))

            for pos in blank_range:
                if not controlled_keys[pos]:
                    continue
                if pos == selected_step_index:
                    blanked_current_slots += 1
                else:
                    blanked_future_slots += 1
                controlled_keys[pos] = ""
                changed += 1

            if mode in {"strict_history_scratch_only", "strict_target_scratch_missing"}:
                for pos in blank_range:
                    if pos >= len(controlled_think_keys) or not controlled_think_keys[pos]:
                        continue
                    if pos == selected_step_index:
                        blanked_current_think_slots += 1
                    else:
                        blanked_future_think_slots += 1
                    controlled_think_keys[pos] = ""

            if mode == "strict_target_scratch_missing":
                for pos in blank_range:
                    if pos >= len(controlled_state_lookup) or controlled_state_lookup[pos] is None:
                        continue
                    if pos == selected_step_index:
                        blanked_current_state_slots += 1
                    else:
                        blanked_future_state_slots += 1
                    controlled_state_lookup[pos] = None
                    if pos < len(controlled_state_global_lookup):
                        controlled_state_global_lookup[pos] = None

            preserved_history_nonempty_slots += sum(
                1 for key in image_keys[:selected_step_index] if key
            )

        copied = dict(row)
        copied["base_step_image_keys"] = image_keys
        copied["step_image_keys"] = controlled_keys
        if mode in {"strict_history_scratch_only", "strict_target_scratch_missing"}:
            copied["base_step_think_interaction_ids"] = think_keys
            copied["step_think_interaction_ids"] = controlled_think_keys
        if mode == "strict_target_scratch_missing":
            copied["base_state_lookup_history_indices"] = state_lookup
            copied["state_lookup_history_indices"] = controlled_state_lookup
            if state_global_lookup:
                copied["base_state_lookup_history_global_indices"] = state_global_lookup
                copied["state_lookup_history_global_indices"] = controlled_state_global_lookup
        copied["image_control_mode"] = mode
        copied["image_control_seed"] = seed
        controlled_rows.append(copied)

    notes: list[str] = []
    if mode == "history_scratch_only" and rows_selected_last == len(rows):
        notes.append(
            "selected_step_index is the last visible step for every row, so history_scratch_only "
            "is operationally equivalent to no_current_scratch on this prefix export."
        )
    if mode == "strict_history_scratch_only":
        notes.append(
            "Strict history-only mode blanks target/future scratch images and PVKT think-text keys; "
            "lagged PVKT state remains available because it is derived from prior interactions."
        )
    if mode == "strict_target_scratch_missing":
        notes.append(
            "Target/future image, think-text, and PVKT-state slots are all blanked so the pyKT target query "
            "uses only the learned scratch-missing representation."
        )

    summary = {
        "mode": mode,
        "seed": seed,
        "rows": len(rows),
        "nonempty_image_slots": total_nonempty,
        "changed_image_slots": changed,
        "change_rate": 0.0 if total_nonempty == 0 else changed / total_nonempty,
        "blanked_current_slots": blanked_current_slots,
        "blanked_future_slots": blanked_future_slots,
        "blanked_current_think_slots": blanked_current_think_slots,
        "blanked_future_think_slots": blanked_future_think_slots,
        "blanked_current_state_slots": blanked_current_state_slots,
        "blanked_future_state_slots": blanked_future_state_slots,
        "preserved_history_nonempty_slots": preserved_history_nonempty_slots,
        "rows_selected_last": rows_selected_last,
        "notes": notes,
    }
    return controlled_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Create image-permute feature sidecars for pyKT exports.")
    parser.add_argument("--export-root", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, default="global_permute")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SPLITS,
        default=list(SPLITS),
        help="Limit materialization to selected splits; use train valid during validation-only discovery.",
    )
    args = parser.parse_args()

    base_sidecar_root = args.export_root / "feature_sidecars"
    if not base_sidecar_root.exists():
        raise FileNotFoundError(base_sidecar_root)

    output_root = base_sidecar_root / "permuted" / args.mode / f"seed{args.seed}"
    split_summaries: dict[str, Any] = {}
    for split in args.splits:
        base_rows = load_jsonl(base_sidecar_root / f"{split}_rows.jsonl")
        if args.mode in PERMUTE_MODES:
            controlled_rows, summary = permute_rows(base_rows, mode=args.mode, seed=args.seed)
        else:
            controlled_rows, summary = structural_control_rows(base_rows, mode=args.mode, seed=args.seed)
        write_jsonl(output_root / f"{split}_rows.jsonl", controlled_rows)
        split_summaries[split] = summary

    metadata = {
        "export_root": args.export_root.as_posix(),
        "base_sidecar_root": base_sidecar_root.as_posix(),
        "mode": args.mode,
        "seed": args.seed,
        "output_root": output_root.as_posix(),
        "mode_kind": "permute" if args.mode in PERMUTE_MODES else "structural_control",
        "materialized_splits": list(args.splits),
        "test_materialized": "test" in args.splits,
        "splits": split_summaries,
    }
    write_json(output_root / "metadata.json", metadata)
    print(json.dumps(metadata, ensure_ascii=False))


if __name__ == "__main__":
    main()
