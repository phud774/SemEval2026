"""Sliding-window candidate construction and span score aggregation."""

from __future__ import annotations

from dataclasses import dataclass

from .data import MARKER_TYPES, validate_markers


@dataclass(frozen=True)
class SpanWindow:
    input_ids: list[int]
    offsets: list[tuple[int, int]]
    spans: list[tuple[int, int]]  # token indices, including leading special token
    labels: list[list[int]]


def make_windows(record: dict, tokenizer, *, chunk_length: int = 64,
                 stride: int = 32, max_span_width: int = 20,
                 window_index: int | None = None) -> list[SpanWindow]:
    if chunk_length < 1 or not 1 <= stride <= chunk_length or max_span_width < 1:
        raise ValueError("Require positive chunk_length and max_span_width, and 1 <= stride <= chunk_length")
    text = record["text"]
    if isinstance(record.get("markers"), list):
        validate_markers(record)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    offsets = [tuple(pair) for pair in encoded["offset_mapping"]]
    if not ids:
        return []
    special = tokenizer.num_special_tokens_to_add(pair=False)
    if special != 2:
        raise ValueError("This RoBERTa implementation expects two special tokens")
    gold = {(m["startIndex"], m["endIndex"], m["type"])
            for m in (record.get("markers") or [])}
    windows: list[SpanWindow] = []
    for index, begin in enumerate(window_starts(len(ids), chunk_length, stride)):
        if window_index is not None and index != window_index:
            continue
        content = ids[begin:begin + chunk_length]
        local_offsets = offsets[begin:begin + chunk_length]
        input_ids = tokenizer.build_inputs_with_special_tokens(content)
        spans: list[tuple[int, int]] = []
        labels: list[list[int]] = []
        for start in range(len(content)):
            for end in range(start, min(len(content), start + max_span_width)):
                spans.append((start + 1, end + 1))
                char_start, char_end = local_offsets[start][0], local_offsets[end][1]
                labels.append([int((char_start, char_end, kind) in gold) for kind in MARKER_TYPES])
        windows.append(SpanWindow(input_ids, local_offsets, spans, labels))
    return windows


def window_starts(token_count: int, chunk_length: int, stride: int) -> list[int]:
    if token_count < 0 or chunk_length < 1 or not 1 <= stride <= chunk_length:
        raise ValueError("Invalid sliding window settings")
    result = []
    for begin in range(0, token_count, stride):
        result.append(begin)
        if begin + chunk_length >= token_count:
            break
    return result


def merge_window_scores(windows: list[SpanWindow], scores: list,
                        *, threshold: float = 0.45, text: str | None = None) -> list[dict]:
    """Use the paper's maximum score for each (character span, type)."""
    if len(windows) != len(scores):
        raise ValueError("One score matrix is required per window")
    merged: dict[tuple[int, int, str], float] = {}
    for window, matrix in zip(windows, scores):
        if len(window.spans) != len(matrix):
            raise ValueError("Score count differs from candidate count")
        for (start, end), row in zip(window.spans, matrix):
            for kind, score in zip(MARKER_TYPES, row):
                key = (window.offsets[start - 1][0], window.offsets[end - 1][1], kind)
                merged[key] = max(merged.get(key, 0.0), float(score))
    return [{"startIndex": start, "endIndex": end, "type": kind,
             **({"text": text[start:end]} if text is not None else {}), "score": score}
            for (start, end, kind), score in sorted(merged.items()) if score >= threshold]


def average_model_scores(predictions: list[list[dict]], *, threshold: float = 0.45) -> list[dict]:
    """Average every model's score, including zero for missing candidates."""
    if not predictions:
        raise ValueError("At least one model is required")
    totals: dict[tuple[int, int, str], float] = {}
    texts: dict[tuple[int, int, str], str] = {}
    for model_predictions in predictions:
        for item in model_predictions:
            key = item["startIndex"], item["endIndex"], item["type"]
            totals[key] = totals.get(key, 0.0) + item["score"]
            texts[key] = item["text"]
    return [{"startIndex": start, "endIndex": end, "type": kind, "text": texts[key]}
            for key, total in sorted(totals.items())
            for start, end, kind in [key] if total / len(predictions) >= threshold]
