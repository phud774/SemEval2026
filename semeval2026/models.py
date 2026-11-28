"""Paper-aligned PyTorch architectures and focal objective."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel

from .data import MARKER_TYPES
from .emotions import SELECTED_EMOTIONS


class SpanModel(nn.Module):
    def __init__(self, encoder_name: str, max_span_width: int = 20,
                 width_embedding_dim: int = 25, *, pretrained: bool = True):
        super().__init__()
        self.encoder = (AutoModel.from_pretrained(encoder_name) if pretrained else
                        AutoModel.from_config(AutoConfig.from_pretrained(encoder_name)))
        hidden = self.encoder.config.hidden_size
        self.width_embedding = nn.Embedding(max_span_width, width_embedding_dim)
        self.classifier = nn.Linear(3 * hidden + width_embedding_dim, len(MARKER_TYPES))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                spans: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        batch = torch.arange(hidden.size(0), device=hidden.device)[:, None]
        start, end = spans[..., 0], spans[..., 1]
        width = (end - start).clamp(min=0, max=self.width_embedding.num_embeddings - 1)
        representation = torch.cat((hidden[batch, start], hidden[batch, end],
                                    hidden[:, :1].expand(-1, spans.size(1), -1),
                                    self.width_embedding(width)), dim=-1)
        return self.classifier(representation)


def focal_loss(logits: torch.Tensor, targets: torch.Tensor,
               mask: torch.Tensor, alpha: float = 0.8, gamma: float = 2.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probability = torch.sigmoid(logits)
    pt = torch.where(targets > 0.5, probability, 1 - probability)
    weight = torch.where(targets > 0.5, alpha, 1 - alpha)
    valid = mask.unsqueeze(-1).to(logits.dtype)
    return (weight * (1 - pt).pow(gamma) * bce * valid).sum() / (
        valid.sum().clamp_min(1) * logits.size(-1))


class EmotionGatedClassifier(nn.Module):
    def __init__(self, encoder_name: str, *, pretrained: bool = True):
        super().__init__()
        self.encoder = (AutoModel.from_pretrained(encoder_name) if pretrained else
                        AutoModel.from_config(AutoConfig.from_pretrained(encoder_name)))
        hidden = self.encoder.config.hidden_size
        self.emotion_projection = nn.Linear(len(SELECTED_EMOTIONS), hidden)
        self.gate = nn.Linear(2 * hidden, 1)
        self.classifier = nn.Linear(hidden, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                emotions: torch.Tensor) -> torch.Tensor:
        semantic = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        emotional = F.relu(self.emotion_projection(emotions))
        z = torch.sigmoid(self.gate(torch.cat((semantic, emotional), dim=-1)))
        return self.classifier(z * semantic + (1 - z) * emotional).squeeze(-1)
