"""Frozen GoEmotions features and train-only quantile normalization."""

from __future__ import annotations

import numpy as np

# SamLowe/roberta-base-go_emotions model label order.
GO_EMOTIONS = (
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
)

# Appendix D, Table 8 of the paper.
SELECTED_EMOTIONS = (
    "neutral", "approval", "annoyance", "admiration", "realization",
    "excitement", "disappointment", "anger", "joy", "curiosity",
    "amusement", "confusion", "optimism", "sadness", "fear", "desire",
    "surprise", "gratitude", "remorse",
)


def selected_scores(record: dict) -> np.ndarray:
    scores = record.get("emotion_scores")
    if isinstance(scores, dict):
        try:
            values = [scores[name] for name in SELECTED_EMOTIONS]
        except KeyError as exc:
            raise ValueError(f"{record['_id']}: missing emotion {exc}") from exc
    elif isinstance(scores, list) and len(scores) == len(GO_EMOTIONS):
        values = [scores[GO_EMOTIONS.index(name)] for name in SELECTED_EMOTIONS]
    else:
        raise ValueError(f"{record['_id']}: expected 28 emotion scores or a named mapping")
    result = np.asarray(values, dtype=np.float32)
    if not np.isfinite(result).all() or (result < 0).any() or (result > 1).any():
        raise ValueError(f"{record['_id']}: emotion scores must be finite probabilities")
    return result


class QuantileScaler:
    def __init__(self, low: list[float], high: list[float]):
        self.low = np.asarray(low, dtype=np.float32)
        self.high = np.asarray(high, dtype=np.float32)
        if self.low.shape != (len(SELECTED_EMOTIONS),) or self.high.shape != self.low.shape:
            raise ValueError("Scaler must match the selected emotion count")

    @classmethod
    def fit(cls, records: list[dict]) -> "QuantileScaler":
        if not records:
            raise ValueError("Cannot fit emotion scaler on empty training data")
        matrix = np.stack([selected_scores(item) for item in records])
        return cls(np.quantile(matrix, 0.05, axis=0).tolist(),
                   np.quantile(matrix, 0.95, axis=0).tolist())

    def transform(self, record: dict) -> np.ndarray:
        denominator = np.maximum(self.high - self.low, 1e-8)
        return np.clip((selected_scores(record) - self.low) / denominator, 0, 1)

    def to_dict(self) -> dict:
        return {"low": self.low.tolist(), "high": self.high.tolist(),
                "emotions": list(SELECTED_EMOTIONS)}

    @classmethod
    def from_dict(cls, config: dict) -> "QuantileScaler":
        if config["emotions"] != list(SELECTED_EMOTIONS):
            raise ValueError("Checkpoint uses a different emotion order")
        return cls(config["low"], config["high"])


def extract_emotions(records: list[dict], *, model_name: str = "SamLowe/roberta-base-go_emotions",
                     batch_size: int = 16, device: str | None = None) -> list[dict]:
    """Attach 28 scores by label name; the extractor is never fine-tuned."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    names = [model.config.id2label[i] for i in range(model.config.num_labels)]
    if set(names) != set(GO_EMOTIONS):
        raise ValueError("Emotion model labels differ from expected GoEmotions labels")
    output = []
    for offset in range(0, len(records), batch_size):
        group = records[offset:offset + batch_size]
        inputs = tokenizer([item["text"] for item in group], padding=True,
                           truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.inference_mode():
            probabilities = model(**inputs).logits.sigmoid().cpu().tolist()
        for item, row in zip(group, probabilities):
            output.append({**item, "emotion_scores": dict(zip(names, row))})
    return output
