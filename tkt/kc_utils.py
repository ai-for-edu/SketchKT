#!/usr/bin/env python3
from __future__ import annotations

import re
import unicodedata
from typing import Any


UNKNOWN_KCS = {"", "kg_unknown", "kg_missing", "unknown", "none", "null"}
KC_SPLIT_RE = re.compile(r"\s*(?:、|，|,|；|;|/|／|\||=|＝|\n|\t)\s*")
SPACE_RE = re.compile(r"\s+")
CONTENT_RE = re.compile(r"[\w\u4e00-\u9fff]")


def normalize_kc_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).strip()
    text = SPACE_RE.sub(" ", text)
    low = text.lower()
    if not text or low in UNKNOWN_KCS or low.startswith("kg_unknown") or not CONTENT_RE.search(text):
        return ""
    return text


def split_kc_terms(value: Any) -> list[str]:
    text = normalize_kc_text(value)
    if not text:
        return []
    terms: list[str] = []
    seen: set[str] = set()
    for part in KC_SPLIT_RE.split(text):
        item = normalize_kc_text(part)
        if item and item not in seen:
            seen.add(item)
            terms.append(item)
    return terms


def step_kc_terms(step: dict[str, Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    values = step.get("knowledge_texts") or step.get("knowledge_ids") or []
    for value in values:
        for kc in split_kc_terms(value):
            if kc not in seen:
                seen.add(kc)
                out.append(kc)
    return out
