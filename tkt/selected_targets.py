from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence, TypeAlias


SelectedTargetKey: TypeAlias = tuple[str, int, str]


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


def matches_selected_target(
    selected_target_keys: set[SelectedTargetKey] | None,
    *,
    sequence_id: str,
    target_index: int,
    interaction_id: str,
    alternate_target_indices: Sequence[int] = (),
) -> bool:
    if selected_target_keys is None:
        return True
    if not sequence_id or not interaction_id:
        return False
    for idx in (target_index, *alternate_target_indices):
        if (sequence_id, int(idx), interaction_id) in selected_target_keys:
            return True
    return False


def row_has_selected_next_target(
    row: dict[str, Any],
    selected_target_keys: set[SelectedTargetKey] | None,
) -> bool:
    if selected_target_keys is None:
        return True
    sequence_id = str(row.get("sequence_id") or "")
    window_start = int(row.get("window_start", 0))
    seq = row.get("sequence") or []
    for t in range(len(seq) - 1):
        target = seq[t + 1]
        interaction_id = str(target.get("interaction_id") or "")
        if matches_selected_target(
            selected_target_keys,
            sequence_id=sequence_id,
            target_index=t + 1,
            interaction_id=interaction_id,
            alternate_target_indices=(window_start + t + 1,),
        ):
            return True
    return False


def filter_rows_for_selected_next_targets(
    rows: list[dict[str, Any]],
    selected_target_keys: set[SelectedTargetKey] | None,
) -> list[dict[str, Any]]:
    if selected_target_keys is None:
        return rows
    return [row for row in rows if row_has_selected_next_target(row, selected_target_keys)]
