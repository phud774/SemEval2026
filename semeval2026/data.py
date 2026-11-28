"""JSONL validation and document-level splitting shared by both tasks."""

from __future__ import annotations

import json
import random
from pathlib import Path

MARKER_TYPES = ("Action", "Actor", "Effect", "Evidence", "Victim")


def read_jsonl(path: str | Path, *, require_text: bool = True) -> list[dict]:
    records: list[dict] = []
    seen: dict[str, dict] = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(item, dict) or not isinstance(item.get("_id"), str):
                raise ValueError(f"{path}:{line_number}: expected an object with string _id")
            if require_text and not isinstance(item.get("text"), str):
                raise ValueError(f"{path}:{line_number}: missing text; use rehydrated data")
            if item["_id"] in seen:
                if item != seen[item["_id"]]:
                    raise ValueError(f"{path}:{line_number}: conflicting duplicate _id {item['_id']}")
                continue
            seen[item["_id"]] = item
            records.append(item)
    return records


def write_jsonl(path: str | Path, records: list[dict]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def split_records(records: list[dict], *, validation_fraction: float = 0.2,
                  seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Split by document ID so all windows of a document stay together."""
    if not 0 < validation_fraction < 1 or len(records) < 2:
        raise ValueError("Need at least two documents and 0 < validation_fraction < 1")
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    count = max(1, min(len(shuffled) - 1, round(len(shuffled) * validation_fraction)))
    return shuffled[count:], shuffled[:count]


def validate_markers(record: dict) -> None:
    text = record["text"]
    for marker in record.get("markers", []):
        start, end, kind = marker["startIndex"], marker["endIndex"], marker["type"]
        if kind not in MARKER_TYPES or not (0 <= start < end <= len(text)):
            raise ValueError(f"{record['_id']}: invalid marker {marker}")
        if "text" in marker and text[start:end] != marker["text"]:
            raise ValueError(f"{record['_id']}: marker text disagrees with offsets")
