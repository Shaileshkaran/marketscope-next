"""Causal dilated TCN + Multi-Head Self-Attention classifier for tick windows."""

from __future__ import annotations

from typing import Dict

import torch  # type: ignore[import-not-found]
import torch.nn as nn  # type: ignore[import-not-found]
import torch.nn.functional as F  # type: ignore[import-not-found]


class CausalTCNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=self.pad, dilation=dilation)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=self.pad, dilation=dilation)
        self.norm1 = nn.LayerNorm(out_ch)
        self.norm2 = nn.LayerNorm(out_ch)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        seq_len = x.size(2)
        h = self.conv1(x)[:, :, :seq_len]
        h = self.norm1(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop(F.gelu(h))
        h = self.conv2(h)[:, :, :seq_len]
        h = self.norm2(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop(F.gelu(h))
        return h + self.skip(x)


class TCNAttentionClassifier(nn.Module):
    """Recommended first supervised model: fast, low-variance, catches multi-scale motifs."""

    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        n_layers: int = 3,
        n_heads: int = 4,
        dropout: float = 0.15,
        n_classes: int = 3,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(n_features, d_model)
        self.tcn = nn.ModuleList([
            CausalTCNBlock(d_model, d_model, kernel_size=3, dilation=2 ** i, dropout=dropout)
            for i in range(n_layers)
        ])
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(d_model)
        self.head_norm = nn.LayerNorm(d_model * 2)
        self.cls_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )
        self.ret_head = nn.Linear(d_model * 2, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # x: [B, T, F]
        h = self.in_proj(x).transpose(1, 2)  # [B, D, T]
        for blk in self.tcn:
            h = blk(h)
        seq = h.transpose(1, 2)  # [B, T, D]
        seq_len = seq.size(1)
        # Strictly causal attention mask
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        attn_out, _ = self.attn(seq, seq, seq, attn_mask=causal_mask, need_weights=False)
        seq = self.attn_norm(seq + attn_out)
        # Combine latest step + average context
        pooled = self.head_norm(torch.cat([seq[:, -1, :], seq.mean(dim=1)], dim=-1))
        return {
            "logits": self.cls_head(pooled),
            "pred_ret": self.ret_head(pooled).squeeze(-1),
            "embedding": pooled,
        }
