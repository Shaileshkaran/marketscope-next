"""Lightweight iTransformer classifier treating each feature/contract channel as a token."""

from __future__ import annotations

from typing import Dict

import torch  # type: ignore[import-not-found]
import torch.nn as nn  # type: ignore[import-not-found]


class ITransformerClassifier(nn.Module):
    """Learns cross-asset lead/lag between NIFTY spot, ATM CE/PE, FUT, spread, and vol velocity."""

    def __init__(
        self,
        n_features: int,
        seq_len: int = 64,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.15,
        n_classes: int = 3,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.channel_proj = nn.Linear(seq_len, d_model)
        self.channel_embed = nn.Parameter(torch.randn(1, n_features, d_model) * 0.02)
        self.drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.cls_head = nn.Linear(d_model, n_classes)
        self.ret_head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # x: [B, T, F] -> transpose to [B, F, T] so each channel is one token
        xc = x.transpose(1, 2)
        h = self.channel_proj(xc) + self.channel_embed[:, : xc.size(1), :]
        h = self.encoder(self.drop(h))
        h = self.norm(h)
        pooled = h.mean(dim=1)
        return {
            "logits": self.cls_head(pooled),
            "pred_ret": self.ret_head(pooled).squeeze(-1),
            "embedding": pooled,
        }
