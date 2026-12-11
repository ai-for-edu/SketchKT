#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256_hex(chunks: list[bytes]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk)
    return digest.hexdigest()


def fingerprint_file(path: Path) -> dict[str, Any]:
    stat = path.stat()
    payload = {
        "kind": "file",
        "path": path.as_posix(),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    payload["stat_fingerprint_sha256"] = _sha256_hex(
        [json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")]
    )
    return payload


def fingerprint_directory(path: Path) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for child in sorted(p for p in path.rglob("*") if p.is_file()):
        stat = child.stat()
        entries.append(
            {
                "relative_path": child.relative_to(path).as_posix(),
                "size_bytes": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            }
        )
    payload = {
        "kind": "directory",
        "path": path.as_posix(),
        "file_count": len(entries),
        "entries": entries,
    }
    payload["stat_fingerprint_sha256"] = _sha256_hex(
        [json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")]
    )
    return payload


def fingerprint_path(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return {
            "kind": "missing",
            "path": p.as_posix(),
            "exists": False,
        }
    if p.is_dir():
        return fingerprint_directory(p)
    return fingerprint_file(p)

