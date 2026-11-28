"""Training and inference entry points for the published systems."""

from __future__ import annotations

import random
from glob import glob
from pathlib import Path

from .data import MARKER_TYPES, read_jsonl, split_records, validate_markers, write_jsonl
from .emotions import QuantileScaler, extract_emotions
from .spans import make_windows, merge_window_scores, window_starts


def _dependencies():
    try:
        import numpy as np
        import torch
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install the training extras: pip install -e '.[train]'") from exc
    return np, torch, AutoTokenizer


def _seed_everything(seed: int) -> None:
    np, torch, _ = _dependencies()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device(requested: str | None):
    _, torch, _ = _dependencies()
    return torch.device(requested or ("cuda" if torch.cuda.is_available() else "cpu"))


def _load_sources(paths: list[str]) -> list[dict]:
    result = []
    seen: dict[str, dict] = {}
    for path in paths:
        for item in read_jsonl(path):
            if item["_id"] in seen:
                if item != seen[item["_id"]]:
                    raise ValueError(f"Conflicting duplicate _id across inputs: {item['_id']}")
                continue
            seen[item["_id"]] = item
            result.append(item)
    return result


def _checkpoint_paths(patterns: list[str]) -> list[str]:
    paths = [path for pattern in patterns for path in (sorted(glob(pattern)) or [pattern])]
    missing = [path for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing checkpoints: {missing}")
    if len(paths) != len(set(paths)):
        raise ValueError("Checkpoint list contains duplicates")
    return paths


def _save_checkpoint(path: Path, model, config: dict) -> None:
    _, torch, _ = _dependencies()
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save({"config": config, "state_dict": weights}, path)


def _load_checkpoint(path: str, expected_task: str, device):
    _, torch, _ = _dependencies()
    from .models import EmotionGatedClassifier, SpanModel

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["task"] != expected_task:
        raise ValueError(f"{path}: expected {expected_task} checkpoint")
    if expected_task == "spans" and config["marker_types"] != list(MARKER_TYPES):
        raise ValueError(f"{path}: marker label order differs from this package")
    model = (SpanModel(config["encoder"], config["max_span_width"],
                       config["width_embedding_dim"], pretrained=False)
             if expected_task == "spans" else
             EmotionGatedClassifier(config["encoder"], pretrained=False))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), config


def _span_collate(batch, tokenizer):
    _, torch, _ = _dependencies()
    max_tokens = max(len(window.input_ids) for window in batch)
    max_spans = max(len(window.spans) for window in batch)
    ids, attention, spans, labels, masks = [], [], [], [], []
    for window in batch:
        token_padding = max_tokens - len(window.input_ids)
        span_padding = max_spans - len(window.spans)
        ids.append(window.input_ids + [tokenizer.pad_token_id] * token_padding)
        attention.append([1] * len(window.input_ids) + [0] * token_padding)
        spans.append(window.spans + [(0, 0)] * span_padding)
        labels.append(window.labels + [[0] * len(MARKER_TYPES) for _ in range(span_padding)])
        masks.append([True] * len(window.spans) + [False] * span_padding)
    return (torch.tensor(ids), torch.tensor(attention), torch.tensor(spans),
            torch.tensor(labels, dtype=torch.float32), torch.tensor(masks))


class _SpanDataset:
    """Keep a small document index; construct candidate spans only for requested windows."""

    def __init__(self, records: list[dict], tokenizer, args):
        self.records, self.tokenizer, self.args = records, tokenizer, args
        self.index: list[tuple[int, int]] = []
        for document_index, record in enumerate(records):
            token_count = len(tokenizer(record["text"], add_special_tokens=False)["input_ids"])
            self.index.extend((document_index, window_index) for window_index, _ in enumerate(
                window_starts(token_count, args.chunk_length, args.stride)))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        document_index, window_index = self.index[index]
        return make_windows(self.records[document_index], self.tokenizer,
                            chunk_length=self.args.chunk_length, stride=self.args.stride,
                            max_span_width=self.args.max_span_width,
                            window_index=window_index)[0]


def train_spans(args) -> None:
    _, torch, AutoTokenizer = _dependencies()
    from torch.utils.data import DataLoader
    from .models import SpanModel, focal_loss

    records = _load_sources(args.data)
    missing = [item["_id"] for item in records if not isinstance(item.get("markers"), list)]
    if missing:
        raise ValueError(f"Span training requires labeled markers; missing for {len(missing)} documents")
    train, valid = split_records(records, seed=args.split_seed)
    tokenizer = AutoTokenizer.from_pretrained(args.encoder, use_fast=True)
    training, validation = _SpanDataset(train, tokenizer, args), _SpanDataset(valid, tokenizer, args)
    if not training or not validation:
        raise ValueError("No span windows in train or validation split")
    device = _device(args.device)
    for seed in args.seeds:
        _seed_everything(seed)
        model = SpanModel(args.encoder, args.max_span_width, args.width_embedding_dim).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        loader = DataLoader(training, batch_size=args.batch_size, shuffle=True,
                            collate_fn=lambda batch: _span_collate(batch, tokenizer))
        valid_loader = DataLoader(validation, batch_size=args.batch_size,
                                  collate_fn=lambda batch: _span_collate(batch, tokenizer))
        best = float("inf")
        for epoch in range(args.epochs):
            model.train()
            train_loss = 0.0
            for ids, attention, spans, labels, mask in loader:
                ids, attention, spans = ids.to(device), attention.to(device), spans.to(device)
                labels, mask = labels.to(device), mask.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = focal_loss(model(ids, attention, spans), labels, mask)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            model.eval()
            valid_loss = 0.0
            with torch.inference_mode():
                for ids, attention, spans, labels, mask in valid_loader:
                    loss = focal_loss(model(ids.to(device), attention.to(device), spans.to(device)),
                                      labels.to(device), mask.to(device))
                    valid_loss += loss.item()
            valid_loss /= len(valid_loader)
            print(f"seed={seed} epoch={epoch + 1} train_loss={train_loss / len(loader):.4f} "
                  f"valid_loss={valid_loss:.4f}")
            if valid_loss < best:
                best = valid_loss
                _save_checkpoint(Path(args.output_dir) / f"spans_seed{seed}.pt", model,
                                 {"task": "spans", "encoder": args.encoder,
                                  "max_span_width": args.max_span_width,
                                  "width_embedding_dim": args.width_embedding_dim,
                                  "chunk_length": args.chunk_length, "stride": args.stride,
                                  "seed": seed, "split_seed": args.split_seed,
                                  "marker_types": list(MARKER_TYPES)})


def _span_scores(record: dict, model, tokenizer, config: dict, device):
    _, torch, _ = _dependencies()
    windows = make_windows(record, tokenizer, chunk_length=config["chunk_length"],
                           stride=config["stride"], max_span_width=config["max_span_width"])
    matrices = []
    with torch.inference_mode():
        for window in windows:
            ids = torch.tensor([window.input_ids], device=device)
            attention = torch.ones_like(ids)
            spans = torch.tensor([window.spans], device=device)
            matrices.append(model(ids, attention, spans).sigmoid()[0].cpu().tolist())
    return merge_window_scores(windows, matrices, threshold=0.0, text=record["text"])


def predict_spans(args) -> None:
    _, torch, AutoTokenizer = _dependencies()
    device = _device(args.device)
    paths = _checkpoint_paths(args.checkpoints)
    comparable = ("encoder", "max_span_width", "width_embedding_dim", "chunk_length",
                  "stride", "marker_types")
    records = read_jsonl(args.input)
    totals: list[dict[tuple[int, int, str], float]] = [{} for _ in records]
    reference = None
    for path in paths:
        model, config = _load_checkpoint(path, "spans", device)
        if reference is None:
            reference = config
            tokenizer = AutoTokenizer.from_pretrained(config["encoder"], use_fast=True)
        elif any(config[key] != reference[key] for key in comparable):
            raise ValueError("Ensemble checkpoints use incompatible span configurations")
        for index, record in enumerate(records):
            for item in _span_scores(record, model, tokenizer, config, device):
                key = item["startIndex"], item["endIndex"], item["type"]
                totals[index][key] = totals[index].get(key, 0.0) + item["score"]
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    output = []
    for record, scores in zip(records, totals):
        markers = [{"startIndex": start, "endIndex": end, "type": kind,
                    "text": record["text"][start:end]}
                   for (start, end, kind), score in sorted(scores.items())
                   if score / len(paths) >= args.threshold]
        output.append({"_id": record["_id"], "conspiracy": None, "markers": markers})
    write_jsonl(args.output, output)


def _detection_collate(batch, tokenizer, scaler: QuantileScaler, max_length: int):
    _, torch, _ = _dependencies()
    inputs = tokenizer([item["text"] for item in batch], padding=True, truncation=True,
                       max_length=max_length, return_tensors="pt")
    emotions = torch.tensor([scaler.transform(item).tolist() for item in batch],
                            dtype=torch.float32)
    labels = torch.tensor([float(item["conspiracy"] == "Yes") for item in batch])
    return inputs, emotions, labels


def train_detection(args) -> None:
    _, torch, AutoTokenizer = _dependencies()
    from torch.nn import functional as F
    from torch.utils.data import DataLoader
    from .models import EmotionGatedClassifier

    source = _load_sources(args.data)
    missing = [item["_id"] for item in source if item.get("conspiracy") is None]
    if missing:
        raise ValueError(f"Detection training requires labels; missing for {len(missing)} documents")
    unexpected = {item["conspiracy"] for item in source} - {"Yes", "No", "Can't tell"}
    if unexpected:
        raise ValueError(f"Unexpected conspiracy labels: {unexpected}")
    original = [item for item in source if item["conspiracy"] in ("Yes", "No")]
    train, valid = split_records(original, seed=args.split_seed)
    if args.augmentation:
        valid_ids = {item["_id"] for item in valid}
        train_ids = {item["_id"] for item in train}
        for item in _load_sources(args.augmentation):
            if item.get("conspiracy") not in ("Yes", "No"):
                continue
            if item["_id"] in valid_ids or item["_id"] in train_ids:
                raise ValueError(f"Augmentation duplicates a source document: {item['_id']}")
            train.append(item)
            train_ids.add(item["_id"])
    scaler = QuantileScaler.fit(train)
    tokenizer = AutoTokenizer.from_pretrained(args.encoder, use_fast=True)
    device = _device(args.device)
    collate = lambda batch: _detection_collate(batch, tokenizer, scaler, args.max_length)
    for seed in args.seeds:
        _seed_everything(seed)
        model = EmotionGatedClassifier(args.encoder).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        training = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
        validation = DataLoader(valid, batch_size=args.batch_size, collate_fn=collate)
        best = float("inf")
        for epoch in range(args.epochs):
            model.train()
            train_loss = 0.0
            for inputs, emotions, labels in training:
                optimizer.zero_grad(set_to_none=True)
                logits = model(**inputs.to(device), emotions=emotions.to(device))
                loss = F.binary_cross_entropy_with_logits(logits, labels.to(device))
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            model.eval()
            valid_loss = 0.0
            with torch.inference_mode():
                for inputs, emotions, labels in validation:
                    logits = model(**inputs.to(device), emotions=emotions.to(device))
                    valid_loss += F.binary_cross_entropy_with_logits(
                        logits, labels.to(device)).item()
            valid_loss /= len(validation)
            print(f"seed={seed} epoch={epoch + 1} train_loss={train_loss / len(training):.4f} "
                  f"valid_loss={valid_loss:.4f}")
            if valid_loss < best:
                best = valid_loss
                _save_checkpoint(Path(args.output_dir) / f"detection_seed{seed}.pt", model,
                                 {"task": "detection", "encoder": args.encoder,
                                  "max_length": args.max_length, "scaler": scaler.to_dict(),
                                  "seed": seed, "split_seed": args.split_seed})


def predict_detection(args) -> None:
    _, torch, AutoTokenizer = _dependencies()
    device = _device(args.device)
    paths = _checkpoint_paths(args.checkpoints)
    records = read_jsonl(args.input)
    votes = [0] * len(records)
    reference = None
    for path in paths:
        model, config = _load_checkpoint(path, "detection", device)
        if reference is None:
            reference = config
            tokenizer = AutoTokenizer.from_pretrained(config["encoder"], use_fast=True)
        elif (config["encoder"] != reference["encoder"] or
              config["max_length"] != reference["max_length"]):
            raise ValueError("Ensemble checkpoints use incompatible detection configurations")
        scaler = QuantileScaler.from_dict(config["scaler"])
        with torch.inference_mode():
            for index, item in enumerate(records):
                inputs = tokenizer(item["text"], truncation=True,
                                   max_length=config["max_length"], return_tensors="pt").to(device)
                emotion = torch.tensor(scaler.transform(item)[None, :], device=device)
                votes[index] += int(model(**inputs, emotions=emotion).sigmoid().item() >= 0.5)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    output = [{"_id": item["_id"],
               "conspiracy": "Yes" if count > len(paths) / 2 else "No"}
              for item, count in zip(records, votes)]
    write_jsonl(args.output, output)


def prepare_emotions(args) -> None:
    records = read_jsonl(args.input)
    write_jsonl(args.output, extract_emotions(records, model_name=args.model,
                                               batch_size=args.batch_size, device=args.device))


def combine_predictions(args) -> None:
    spans = read_jsonl(args.spans, require_text=False)
    detection = read_jsonl(args.detection, require_text=False)
    labels = {item["_id"]: item.get("conspiracy") for item in detection}
    span_ids = {item["_id"] for item in spans}
    if span_ids != labels.keys():
        raise ValueError("Span and detection files must contain exactly the same IDs")
    if any(label not in ("Yes", "No") for label in labels.values()):
        raise ValueError("Detection predictions must be Yes or No")
    write_jsonl(args.output, [{"_id": item["_id"], "conspiracy": labels[item["_id"]],
                               "markers": item["markers"]} for item in spans])


def merge_labels(args) -> None:
    """Join public labels to rehydrated text without relying on row order."""
    text_rows = read_jsonl(args.text)
    label_rows = {item["_id"]: item for item in read_jsonl(args.labels, require_text=False)}
    if {item["_id"] for item in text_rows} != label_rows.keys():
        raise ValueError("Text and label files must contain exactly the same IDs")
    merged = []
    for item in text_rows:
        labeled = label_rows[item["_id"]]
        if not isinstance(labeled.get("markers"), list) or labeled.get("conspiracy") is None:
            raise ValueError(f"{item['_id']}: missing public labels")
        if item.get("text") != labeled.get("text", item["text"]):
            raise ValueError(f"{item['_id']}: public and rehydrated text differ")
        combined = {**item, "conspiracy": labeled["conspiracy"],
                    "markers": labeled["markers"]}
        validate_markers(combined)
        merged.append(combined)
    write_jsonl(args.output, merged)
