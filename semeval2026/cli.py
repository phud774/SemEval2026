"""Command line interface. Run ``python -m semeval2026 --help``."""

from __future__ import annotations

import argparse

from . import runner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="semeval2026")
    sub = parser.add_subparsers(dest="command", required=True)

    spans = sub.add_parser("train-spans", help="Train the span extractor")
    spans.add_argument("--data", nargs="+", required=True, help="Rehydrated train and dev JSONL")
    spans.add_argument("--output-dir", required=True)
    spans.add_argument("--encoder", default="FacebookAI/roberta-large")
    spans.add_argument("--chunk-length", type=int, default=64)
    spans.add_argument("--stride", type=int, default=32)
    spans.add_argument("--max-span-width", type=int, default=20)
    spans.add_argument("--width-embedding-dim", type=int, default=25)
    spans.add_argument("--batch-size", type=int, default=32)
    spans.add_argument("--learning-rate", type=float, default=2e-5)
    spans.add_argument("--epochs", type=int, default=5)
    spans.add_argument("--seeds", nargs="+", type=int, default=[42])
    spans.add_argument("--split-seed", type=int, default=42)
    spans.add_argument("--device", choices=["cpu", "cuda"])
    spans.set_defaults(func=runner.train_spans)

    predict_spans = sub.add_parser("predict-spans", help="Predict and ensemble marker spans")
    predict_spans.add_argument("--input", required=True)
    predict_spans.add_argument("--output", required=True)
    predict_spans.add_argument("--checkpoints", nargs="+", required=True)
    predict_spans.add_argument("--threshold", type=float, default=0.45)
    predict_spans.add_argument("--device", choices=["cpu", "cuda"])
    predict_spans.set_defaults(func=runner.predict_spans)

    emotions = sub.add_parser("extract-emotions", help="Add frozen GoEmotions scores to JSONL")
    emotions.add_argument("--input", required=True)
    emotions.add_argument("--output", required=True)
    emotions.add_argument("--model", default="SamLowe/roberta-base-go_emotions")
    emotions.add_argument("--batch-size", type=int, default=16)
    emotions.add_argument("--device", choices=["cpu", "cuda"])
    emotions.set_defaults(func=runner.prepare_emotions)

    detection = sub.add_parser("train-detection", help="Train the emotion gated classifier")
    detection.add_argument("--data", nargs="+", required=True, help="JSONL with emotion_scores")
    detection.add_argument("--augmentation", nargs="*", default=[],
                           help="Optional generated examples, added after train/validation split")
    detection.add_argument("--output-dir", required=True)
    detection.add_argument("--encoder", default="FacebookAI/roberta-large")
    detection.add_argument("--max-length", type=int, default=512)
    detection.add_argument("--batch-size", type=int, default=16)
    detection.add_argument("--learning-rate", type=float, default=2e-6)
    detection.add_argument("--epochs", type=int, default=3)
    detection.add_argument("--seeds", nargs="+", type=int, default=[42])
    detection.add_argument("--split-seed", type=int, default=42)
    detection.add_argument("--device", choices=["cpu", "cuda"])
    detection.set_defaults(func=runner.train_detection)

    predict_detection = sub.add_parser("predict-detection", help="Predict by majority vote")
    predict_detection.add_argument("--input", required=True, help="JSONL with emotion_scores")
    predict_detection.add_argument("--output", required=True)
    predict_detection.add_argument("--checkpoints", nargs="+", required=True)
    predict_detection.add_argument("--device", choices=["cpu", "cuda"])
    predict_detection.set_defaults(func=runner.predict_detection)

    combine = sub.add_parser("combine", help="Join the two subtasks by document ID")
    combine.add_argument("--spans", required=True)
    combine.add_argument("--detection", required=True)
    combine.add_argument("--output", required=True)
    combine.set_defaults(func=runner.combine_predictions)

    merge = sub.add_parser("merge-labels", help="Join public labels to rehydrated text by ID")
    merge.add_argument("--text", required=True)
    merge.add_argument("--labels", required=True)
    merge.add_argument("--output", required=True)
    merge.set_defaults(func=runner.merge_labels)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
