"""Previewed, approval-gated BookOrbit metadata write-back."""

from __future__ import annotations

import hashlib
import json
from typing import Mapping


def writeback_payload(reconciliation_proposal: Mapping[str, object]) -> dict[str, object]:
    metadata = reconciliation_proposal.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Reconciliation proposal has no metadata object")
    allowed = {
        "title", "subtitle", "authors", "description", "publisher", "publishedYear",
        "language", "pageCount", "isbn10", "isbn13", "seriesName", "seriesIndex",
        "genres", "tags",
    }
    payload = {key: value for key, value in metadata.items() if key in allowed and value is not None}
    if isinstance(payload.get("seriesIndex"), (int, float)):
        payload["seriesIndex"] = str(payload["seriesIndex"])
    if not isinstance(payload.get("title"), str) or not isinstance(payload.get("authors"), list):
        raise ValueError("Write-back metadata requires title and authors")
    return payload


def remote_fingerprint(item: Mapping[str, object]) -> str:
    guarded = {
        "id": item.get("id"),
        "updatedAt": item.get("updatedAt"),
        "metadataEditedAt": item.get("metadataEditedAt"),
        "selectedMetadata": item.get("selectedMetadata"),
    }
    encoded = json.dumps(guarded, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def metadata_diff(current: object, proposed: Mapping[str, object]) -> dict[str, object]:
    before = current if isinstance(current, dict) else {}
    return {
        key: {"before": before.get(key), "after": value}
        for key, value in proposed.items()
        if before.get(key) != value
    }


def verify_metadata(item: Mapping[str, object], expected: Mapping[str, object]) -> list[str]:
    selected = item.get("selectedMetadata")
    if not isinstance(selected, dict):
        return ["BookOrbit response has no selectedMetadata object"]
    return [
        f"{key}: expected {value!r}, got {selected.get(key)!r}"
        for key, value in expected.items()
        if selected.get(key) != value
    ]
