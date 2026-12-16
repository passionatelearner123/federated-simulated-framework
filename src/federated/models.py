"""Neural network architectures for baseline and Federated BERT sentiment analysis."""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import BertForSequenceClassification


class TextCNN(nn.Module):
    """1D-CNN text classifier baseline."""

    def __init__(self, vocab_size: int = 30522, emb_dim: int = 64, num_classes: int = 3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, 64, k) for k in (3, 4, 5)])
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(64 * 3, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(input_ids).transpose(1, 2)
        pools = [torch.relu(conv(x)).max(dim=2).values for conv in self.convs]
        h = self.drop(torch.cat(pools, dim=1))
        return self.fc(h)


class TextBiLSTM(nn.Module):
    """Bidirectional LSTM text classifier baseline with masked mean pooling."""

    def __init__(
        self,
        vocab_size: int = 30522,
        emb_dim: int = 64,
        hidden: int = 64,
        num_classes: int = 3,
    ):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.emb(input_ids)
        out, _ = self.lstm(x)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.fc(self.drop(pooled))


def build_bert_classifier(
    model_name: str = "google/bert_uncased_L-2_H-128_A-2",
    num_labels: int = 3,
) -> BertForSequenceClassification:
    """Load pretrained BERT sequence classifier (use_kernels=False for Windows stability)."""
    return BertForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        use_kernels=False,
    )
