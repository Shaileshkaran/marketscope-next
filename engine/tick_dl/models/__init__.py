"""Lazy PyTorch model registry with Apple Silicon (MPS), CUDA, and CPU support."""

from __future__ import annotations

from typing import Any

from engine.tick_dl.config import ModelConfig


def require_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for deep-learning training/inference. "
            "Install optional dependencies with: pip install -r engine/tick_dl/requirements-dl.txt"
        ) from exc
    return torch


def select_device(pref: str = "auto") -> Any:
    torch = require_torch()
    mode = (pref or "auto").lower()
    if mode == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if mode == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if mode == "cpu":
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(arch: str, n_features: int, seq_len: int, cfg: ModelConfig) -> Any:
    """Instantiate a PyTorch model by architecture name."""
    key = arch.lower().strip()
    if key == "tcn_attn":
        from engine.tick_dl.models.tcn_attn import TCNAttentionClassifier
        return TCNAttentionClassifier(
            n_features=n_features,
            d_model=cfg.d_model,
            n_layers=cfg.n_layers,
            n_heads=cfg.n_heads,
            dropout=cfg.dropout,
        )
    if key == "patch_tst":
        from engine.tick_dl.models.patch_tst import PatchTSTClassifier
        return PatchTSTClassifier(
            n_features=n_features,
            seq_len=seq_len,
            patch_len=cfg.patch_len,
            patch_stride=cfg.patch_stride,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            dropout=cfg.dropout,
        )
    if key == "itransformer":
        from engine.tick_dl.models.itransformer import ITransformerClassifier
        return ITransformerClassifier(
            n_features=n_features,
            seq_len=seq_len,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            dropout=cfg.dropout,
        )
    if key == "vq_vae":
        from engine.tick_dl.models.vq_vae import TickVQVAE
        return TickVQVAE(
            n_features=n_features,
            d_model=cfg.d_model,
            num_motifs=cfg.num_motifs,
            vq_beta=cfg.vq_beta,
            dropout=cfg.dropout,
        )
    if key == "contrastive":
        from engine.tick_dl.models.contrastive import TS2VecEncoder
        return TS2VecEncoder(
            n_features=n_features,
            d_model=cfg.d_model,
            n_layers=cfg.n_layers,
            dropout=cfg.dropout,
        )
    if key == "neural_regime":
        from engine.tick_dl.models.neural_regime import NeuralRegimeHMM
        return NeuralRegimeHMM(
            n_features=n_features,
            num_regimes=cfg.num_regimes,
            hidden_dim=cfg.d_model,
            dropout=cfg.dropout,
        )
    raise ValueError(
        f"Unknown model arch '{arch}'. Expected one of: "
        "tcn_attn, patch_tst, itransformer, vq_vae, contrastive, neural_regime."
    )


__all__ = ["require_torch", "select_device", "build_model"]
