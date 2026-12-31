"""1D-Conv VQ-VAE for unsupervised discovery of repeating intraday tick motifs."""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch  # type: ignore[import-not-found]
import torch.nn as nn  # type: ignore[import-not-found]
import torch.nn.functional as F  # type: ignore[import-not-found]


class VectorQuantizerEMA(nn.Module):
    """Exponential-moving-average vector quantizer with straight-through estimator."""

    def __init__(self, num_embeddings: int, embedding_dim: int, beta: float = 0.25, decay: float = 0.99, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.beta = beta
        self.decay = decay
        self.eps = eps

        embed = torch.randn(embedding_dim, num_embeddings) * 0.1
        self.register_buffer("embedding", embed)
        self.register_buffer("cluster_size", torch.zeros(num_embeddings))
        self.register_buffer("embed_avg", embed.clone())

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # z: [B, D]
        flat = z.float()
        dists = (
            flat.pow(2).sum(dim=1, keepdim=True)
            - 2.0 * flat @ self.embedding
            + self.embedding.pow(2).sum(dim=0, keepdim=True)
        )
        indices = torch.argmin(dists, dim=1)  # [B]
        encodings = F.one_hot(indices, self.num_embeddings).float()  # [B, K]
        quantized = encodings @ self.embedding.t()  # [B, D]

        if self.training:
            with torch.no_grad():
                batch_counts = encodings.sum(dim=0)
                self.cluster_size.mul_(self.decay).add_(batch_counts, alpha=1.0 - self.decay)
                dw = flat.t() @ encodings
                self.embed_avg.mul_(self.decay).add_(dw, alpha=1.0 - self.decay)
                n = self.cluster_size.sum()
                smoothed = (self.cluster_size + self.eps) / (n + self.num_embeddings * self.eps) * n
                self.embedding.copy_(self.embed_avg / smoothed.unsqueeze(0).clamp_min(self.eps))

        commit_loss = self.beta * F.mse_loss(flat, quantized.detach())
        quantized_st = flat + (quantized - flat).detach()
        return quantized_st.to(z.dtype), indices, commit_loss


class TickVQVAE(nn.Module):
    """Encodes a window `[B, T, F]` into a discrete motif ID `0..K-1` and reconstructs it."""

    def __init__(self, n_features: int, d_model: int = 64, num_motifs: int = 32, vq_beta: float = 0.25, dropout: float = 0.15) -> None:
        super().__init__()
        self.num_motifs = num_motifs
        self.d_model = d_model

        self.encoder = nn.Sequential(
            nn.Conv1d(n_features, d_model, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.to_latent = nn.Linear(d_model, d_model)
        self.quantizer = VectorQuantizerEMA(num_motifs, d_model, beta=vq_beta)
        self.from_latent = nn.Linear(d_model, d_model)

        self.decoder = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_model, n_features, kernel_size=3, padding=1),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [B, T, F]
        h = self.encoder(x.transpose(1, 2))  # [B, D, T/4]
        pooled = h.mean(dim=2)  # [B, D]
        z = self.to_latent(pooled)
        q, motif_ids, commit_loss = self.quantizer(z)
        return q, motif_ids, commit_loss

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # x: [B, T, F]
        bsz, seq_len, _ = x.shape
        q, motif_ids, commit_loss = self.encode(x)
        dec_seed = self.from_latent(q).unsqueeze(2).expand(bsz, self.d_model, max(1, seq_len // 4))
        upsampled = F.interpolate(dec_seed, size=seq_len, mode="linear", align_corners=False)
        recon = self.decoder(upsampled).transpose(1, 2)  # [B, T, F]
        recon_loss = F.mse_loss(recon, x)
        return {
            "recon": recon,
            "motif_ids": motif_ids,
            "embedding": q,
            "recon_loss": recon_loss,
            "commit_loss": commit_loss,
            "loss": recon_loss + commit_loss,
        }


def score_motifs(
    motif_ids: Sequence[int],
    labels: Sequence[int],
    barrier_rets: Sequence[float],
    mfes: Sequence[float],
    maes: Sequence[float],
    fee_bps: float = 1.5,
) -> List[Dict[str, object]]:
    """Measure forward win-rate, MFE/MAE, and post-fee expectancy for each discovered motif."""
    buckets: Dict[int, List[int]] = {}
    for idx, mid in enumerate(motif_ids):
        buckets.setdefault(int(mid), []).append(idx)

    fee_ret = fee_bps / 10_000.0
    table: List[Dict[str, object]] = []
    for mid, idxs in sorted(buckets.items()):
        n = len(idxs)
        n_up = sum(1 for i in idxs if labels[i] == 1)
        n_dn = sum(1 for i in idxs if labels[i] == 2)
        n_ch = n - n_up - n_dn
        avg_ret_bps = (sum(barrier_rets[i] for i in idxs) / n) * 10_000.0
        # Best directional bias expectancy net of fees
        long_exp = (sum(barrier_rets[i] - fee_ret for i in idxs) / n) * 10_000.0
        short_exp = (sum(-barrier_rets[i] - fee_ret for i in idxs) / n) * 10_000.0
        bias = "LONG_CE" if long_exp >= short_exp else "SHORT_PE"
        best_exp = max(long_exp, short_exp)
        table.append({
            "motif_id": mid,
            "count": n,
            "up_ce_pct": round(100.0 * n_up / n, 1),
            "down_pe_pct": round(100.0 * n_dn / n, 1),
            "chop_pct": round(100.0 * n_ch / n, 1),
            "avg_ret_bps": round(avg_ret_bps, 2),
            "avg_mfe_bps": round((sum(mfes[i] for i in idxs) / n) * 10_000.0, 2),
            "avg_mae_bps": round((sum(maes[i] for i in idxs) / n) * 10_000.0, 2),
            "preferred_bias": bias if best_exp > 0 else "SKIP",
            "best_net_exp_bps": round(best_exp, 2),
        })
    table.sort(key=lambda r: float(r["best_net_exp_bps"]), reverse=True)
    return table
