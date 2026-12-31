"""Differentiable Neural Switching State-Space / HMM for intraday regime detection."""

from __future__ import annotations

import math
from typing import Dict

import torch  # type: ignore[import-not-found]
import torch.nn as nn  # type: ignore[import-not-found]
import torch.nn.functional as F  # type: ignore[import-not-found]


class NeuralRegimeHMM(nn.Module):
    """Input-conditioned HMM trained end-to-end by causal negative log-likelihood.

    Learns K latent regimes (e.g. CHOP / TREND_UP / TREND_DOWN) whose transition
    probabilities depend on volatility, time-of-day, and option-flow features.
    """

    def __init__(self, n_features: int, num_regimes: int = 3, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.num_regimes = num_regimes
        self.init_logits = nn.Parameter(torch.zeros(num_regimes))
        self.trans_net = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_regimes * num_regimes),
        )
        # Per-regime diagonal Gaussian emission parameters over standardized return/features
        self.emit_mean = nn.Parameter(torch.randn(num_regimes, n_features) * 0.2)
        self.emit_log_var = nn.Parameter(torch.zeros(num_regimes, n_features))

    def _emission_log_prob(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F] -> [B, T, K]
        var = F.softplus(self.emit_log_var) + 1e-3  # [K, F]
        diff = x.unsqueeze(2) - self.emit_mean.unsqueeze(0).unsqueeze(0)  # [B, T, K, F]
        log_det = torch.log(var).sum(dim=-1)  # [K]
        quad = (diff.pow(2) / var.unsqueeze(0).unsqueeze(0)).sum(dim=-1)  # [B, T, K]
        const = x.size(-1) * math.log(2.0 * math.pi)
        return -0.5 * (const + log_det.unsqueeze(0).unsqueeze(0) + quad)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Strictly causal forward algorithm in log space: [B, T, F]
        bsz, seq_len, _ = x.shape
        emit_lp = self._emission_log_prob(x)  # [B, T, K]

        log_alpha = F.log_softmax(self.init_logits, dim=0).unsqueeze(0).expand(bsz, -1) + emit_lp[:, 0, :]
        alphas = [log_alpha]
        log_norm = torch.logsumexp(log_alpha, dim=-1)
        log_alpha = log_alpha - log_norm.unsqueeze(-1)
        total_ll = log_norm

        for t in range(1, seq_len):
            raw_a = self.trans_net(x[:, t - 1, :]).view(bsz, self.num_regimes, self.num_regimes)
            log_a = F.log_softmax(raw_a, dim=-1)  # [B, K_prev, K_next]
            trans_lp = torch.logsumexp(log_alpha.unsqueeze(-1) + log_a, dim=1)  # [B, K_next]
            next_alpha = trans_lp + emit_lp[:, t, :]
            step_ll = torch.logsumexp(next_alpha, dim=-1)
            log_alpha = next_alpha - step_ll.unsqueeze(-1)
            alphas.append(log_alpha)
            total_ll = total_ll + step_ll

        posteriors = torch.softmax(torch.stack(alphas, dim=1), dim=-1)  # [B, T, K]
        nll = -(total_ll / max(1, seq_len)).mean()
        return {
            "loss": nll,
            "regime_probs": posteriors,  # [B, T, K]
            "latest_regime_probs": posteriors[:, -1, :],  # [B, K]
            "regime_ids": posteriors[:, -1, :].argmax(dim=-1),
        }
