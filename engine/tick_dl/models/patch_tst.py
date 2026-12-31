"""Lightweight PatchTST classifier for noisy tick/volume bar sequences."""

from __future__ import annotations

from typing import Dict

import torch  # type: ignore[import-not-found]
import torch.nn as nn  # type: ignore[import-not-found]


class PatchTSTClassifier(nn.Module):
    """Groups consecutive bars into overlapping patches before Transformer attention."""

    def __init__(
        self,
        n_features: int,
        seq_len: int = 64,
        patch_len: int = 8,
        patch_stride: int = 4,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.15,
        n_classes: int = 3,
    ) -> None:
        super().__init__()
        self.patch_len = max(2, min(patch_len, seq_len))
        self.patch_stride = max(1, min(patch_stride, self.patch_len))
        n_patches = ((seq_len - self.patch_len) // self.patch_stride) + 1

        self.patch_embed = nn.Linear(self.patch_len * n_features, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, max(1, n_patches), d_model) * 0.02)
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
        # x: [B, T, F]
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.patch_stride)  # [B, P, F, L]
        bsz, n_p, _, _ = patches.shape
        tokens = patches.reshape(bsz, n_p, -1)
        h = self.patch_embed(tokens)
        pos = self.pos_embed[:, :n_p, :]
        h = self.drop(h + pos)
        h = self.encoder(h)
        h = self.norm(h)
        pooled = 0.5 * h[:, -1, :] + 0.5 * h.mean(dim=1)
        return {
            "logits": self.cls_head(pooled),
            "pred_ret": self.ret_head(pooled).squeeze(-1),
            "embedding": pooled,
        }
