"""TS2Vec-style contrastive encoder and TS-CP2 change-point detector."""

from __future__ import annotations

from typing import Dict

import torch  # type: ignore[import-not-found]
import torch.nn as nn  # type: ignore[import-not-found]
import torch.nn.functional as F  # type: ignore[import-not-found]


class _CausalDilatedBlock(nn.Module):
    def __init__(self, d_model: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.pad = 2 * dilation
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=self.pad, dilation=dilation)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=self.pad, dilation=dilation)
        self.norm = nn.GroupNorm(num_groups=min(8, d_model), num_channels=d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(2)
        h = self.conv1(x)[:, :, :seq_len]
        h = F.gelu(h)
        h = self.drop(h)
        h = self.conv2(h)[:, :, :seq_len]
        return self.norm(F.gelu(h + x))


class TS2VecEncoder(nn.Module):
    """Self-supervised tick-window encoder trained with temporal/augmentation InfoNCE."""

    def __init__(self, n_features: int, d_model: int = 64, n_layers: int = 3, dropout: float = 0.15) -> None:
        super().__init__()
        self.input_proj = nn.Conv1d(n_features, d_model, kernel_size=1)
        self.blocks = nn.ModuleList([_CausalDilatedBlock(d_model, dilation=2 ** i, dropout=dropout) for i in range(n_layers)])
        self.proj_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def encode_sequence(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F] -> [B, T, D]
        h = self.input_proj(x.transpose(1, 2))
        for blk in self.blocks:
            h = blk(h)
        return h.transpose(1, 2)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        seq_emb = self.encode_sequence(x)
        pooled = seq_emb.mean(dim=1)
        z = F.normalize(self.proj_head(pooled), dim=-1)
        return {"embedding": z, "seq_embedding": seq_emb}


def _augment_tick_window(x: torch.Tensor, noise_std: float = 0.05, mask_prob: float = 0.1) -> torch.Tensor:
    """Create a weakly perturbed view preserving intraday shape & direction."""
    noise = torch.randn_like(x) * noise_std
    mask = (torch.rand(x.shape[0], x.shape[1], 1, device=x.device) > mask_prob).to(x.dtype)
    return (x + noise) * mask


def info_nce_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Symmetric NT-Xent / InfoNCE contrastive loss over normalized embeddings."""
    bsz = z1.size(0)
    logits = (z1 @ z2.t()) / max(1e-3, temperature)
    labels = torch.arange(bsz, device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def contrastive_step(model: TS2VecEncoder, x: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    v1 = _augment_tick_window(x)
    v2 = _augment_tick_window(x)
    z1 = model(v1)["embedding"]
    z2 = model(v2)["embedding"]
    return info_nce_loss(z1, z2, temperature=temperature)


@torch.no_grad()
def compute_change_point_scores(
    model: TS2VecEncoder,
    windows: torch.Tensor,
    batch_size: int = 128,
) -> torch.Tensor:
    """TS-CP2 style regime-shift score: `1 - cos_sim(emb_prev_half, emb_curr_half)`."""
    model.eval()
    device = next(model.parameters()).device
    scores = []
    for start in range(0, windows.size(0), batch_size):
        xb = windows[start : start + batch_size].to(device)
        mid = xb.size(1) // 2
        z_prev = model(xb[:, :mid, :])["embedding"]
        z_curr = model(xb[:, mid:, :])["embedding"]
        sim = (z_prev * z_curr).sum(dim=-1).clamp(-1.0, 1.0)
        scores.append((1.0 - sim).cpu())
    return torch.cat(scores, dim=0)
