import json

import numpy as np
import pytest

from semeval2026.data import read_jsonl, split_records, validate_markers, write_jsonl
from semeval2026.emotions import GO_EMOTIONS, QuantileScaler, SELECTED_EMOTIONS
from semeval2026.spans import average_model_scores, make_windows, merge_window_scores
from semeval2026.runner import combine_predictions, merge_labels


class CharacterTokenizer:
    pad_token_id = 0

    def __call__(self, text, **kwargs):
        return {"input_ids": list(range(10, 10 + len(text))),
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def build_inputs_with_special_tokens(self, content):
        return [1, *content, 2]


def test_windows_preserve_gold_and_merge_overlap_by_max():
    text = "abcdefgh"
    item = {"_id": "x", "text": text, "markers": [
        {"startIndex": 2, "endIndex": 4, "type": "Actor", "text": "cd"}]}
    windows = make_windows(item, CharacterTokenizer(), chunk_length=4, stride=2,
                           max_span_width=2)
    assert [len(w.input_ids) for w in windows] == [6, 6, 6]
    assert sum(sum(label[1] for label in window.labels) for window in windows) == 2
    scores = [[[0.0] * 5 for _ in window.spans] for window in windows]
    for wi, window in enumerate(windows):
        for si, (start, end) in enumerate(window.spans):
            if (window.offsets[start - 1][0], window.offsets[end - 1][1]) == (2, 4):
                scores[wi][si][1] = 0.4 if wi == 0 else 0.8
    merged = merge_window_scores(windows, scores, threshold=0.45, text=text)
    assert merged == [{"startIndex": 2, "endIndex": 4, "type": "Actor",
                       "text": "cd", "score": 0.8}]


def test_ensemble_counts_absent_model_as_zero():
    candidate = {"startIndex": 0, "endIndex": 2, "type": "Actor",
                 "text": "ab", "score": 0.8}
    assert average_model_scores([[candidate], []], threshold=0.45) == []
    assert average_model_scores([[candidate], []], threshold=0.4) == [
        {key: value for key, value in candidate.items() if key != "score"}]


def test_scaler_uses_named_order_and_clips():
    def record(identifier, value):
        return {"_id": identifier, "emotion_scores": {
            name: value for name in GO_EMOTIONS}}
    scaler = QuantileScaler.fit([record("low", 0.1), record("high", 0.9)])
    np.testing.assert_array_equal(scaler.transform(record("test", 1.0)),
                                  np.ones(len(SELECTED_EMOTIONS)))
    restored = QuantileScaler.from_dict(scaler.to_dict())
    np.testing.assert_array_equal(restored.transform(record("test", 0.0)),
                                  np.zeros(len(SELECTED_EMOTIONS)))
    array_record = {"_id": "array", "emotion_scores": [
        i / 100 for i in range(len(GO_EMOTIONS))]}
    assert restored.transform(array_record).shape == (19,)


def test_document_split_and_io_validation(tmp_path):
    records = [{"_id": str(i), "text": "x"} for i in range(10)]
    path = tmp_path / "data.jsonl"
    write_jsonl(path, records)
    loaded = read_jsonl(path)
    train, valid = split_records(loaded, seed=2)
    assert len(train) == 8 and len(valid) == 2
    assert {item["_id"] for item in train}.isdisjoint(
        {item["_id"] for item in valid})
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(records[0]) + "\n")
    assert len(read_jsonl(path)) == 10
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"_id": "0", "text": "different"}) + "\n")
    with pytest.raises(ValueError, match="conflicting duplicate _id"):
        read_jsonl(path)


def test_marker_offsets_are_checked():
    with pytest.raises(ValueError, match="disagrees"):
        validate_markers({"_id": "x", "text": "abc", "markers": [
            {"startIndex": 0, "endIndex": 1, "type": "Actor", "text": "b"}]})


def test_inference_accepts_null_markers():
    windows = make_windows({"_id": "x", "text": "abc", "markers": None},
                           CharacterTokenizer())
    assert len(windows) == 1
    assert not any(any(row) for row in windows[0].labels)


def test_combine_predictions_by_id(tmp_path):
    class Args:
        spans = tmp_path / "spans.jsonl"
        detection = tmp_path / "detection.jsonl"
        output = tmp_path / "combined.jsonl"
    write_jsonl(Args.spans, [{"_id": "a", "markers": []},
                             {"_id": "b", "markers": []}])
    write_jsonl(Args.detection, [{"_id": "b", "conspiracy": "No"},
                                 {"_id": "a", "conspiracy": "Yes"}])
    combine_predictions(Args)
    assert [item["conspiracy"] for item in read_jsonl(
        Args.output, require_text=False)] == ["Yes", "No"]


def test_merge_labels_by_id(tmp_path):
    class Args:
        text = tmp_path / "text.jsonl"
        labels = tmp_path / "labels.jsonl"
        output = tmp_path / "merged.jsonl"
    write_jsonl(Args.text, [{"_id": "a", "text": "abc", "markers": None},
                            {"_id": "b", "text": "xyz", "markers": None}])
    write_jsonl(Args.labels, [
        {"_id": "b", "conspiracy": "No", "markers": []},
        {"_id": "a", "conspiracy": "Yes", "markers": [
            {"startIndex": 0, "endIndex": 1, "type": "Actor", "text": "a"}]}])
    merge_labels(Args)
    merged = read_jsonl(Args.output)
    assert [item["conspiracy"] for item in merged] == ["Yes", "No"]
    assert merged[0]["markers"][0]["text"] == "a"
