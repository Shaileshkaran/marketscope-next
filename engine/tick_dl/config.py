"""Configuration dataclasses for the 5paisa tick deep-learning pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class BarConfig:
    """Activity-based bar construction settings."""

    bar_type: str = "tick"  # "tick" | "volume" | "range" | "time"
    ticks_per_bar: int = 25
    volume_per_bar: float = 25_000.0
    range_pts: float = 2.0
    time_sec: int = 10
    min_bars_per_day: int = 40
    # Cross-asset matching tolerance when aligning CE/PE/FUT to spot ticks
    asof_tolerance_ms: int = 5_000


@dataclass
class FeatureConfig:
    """Stationary feature engineering settings."""

    ema_fast: int = 9
    ema_slow: int = 20
    vol_window: int = 20
    z_window: int = 40
    include_cross_asset: bool = True
    clip_z: float = 6.0


@dataclass
class LabelConfig:
    """Triple-barrier labeling settings aligned with SL/TGT/time-stop trading."""

    seq_len: int = 64
    horizon_bars: int = 24
    stride: int = 2
    up_pct: float = 0.0012  # ~0.12% (~30 pts on NIFTY 25,000)
    dn_pct: float = 0.0012
    use_vol_barriers: bool = True
    vol_mult_up: float = 1.8
    vol_mult_dn: float = 1.8
    vol_floor_pct: float = 0.0005
    vol_cap_pct: float = 0.0060
    ambiguous_label: int = 0  # conservative tie-break when both barriers hit same bar


@dataclass
class ValidationConfig:
    """Purged & embargoed day-based walk-forward validation settings."""

    min_train_days: int = 10
    val_days: int = 3
    test_days: int = 3
    embargo_days: int = 1
    embargo_bars: int = 4
    round_trip_fee_bps: float = 1.5  # approx brokerage + STT/taxes/slippage proxy on spot-equiv
    prob_threshold: float = 0.48


@dataclass
class ModelConfig:
    """Hyperparameters shared across PyTorch architectures."""

    arch: str = "tcn_attn"  # "tcn_attn" | "patch_tst" | "itransformer" | "vq_vae" | "contrastive" | "neural_regime"
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 3
    dropout: float = 0.15
    patch_len: int = 8
    patch_stride: int = 4
    num_motifs: int = 32  # VQ-VAE codebook size K
    num_regimes: int = 3  # Neural HMM states (e.g., CHOP / TREND_UP / TREND_DOWN)
    vq_beta: float = 0.25
    temperature: float = 0.1
    batch_size: int = 64
    epochs: int = 25
    lr: float = 1e-3
    weight_decay: float = 1e-4
    early_stop_patience: int = 6
    seed: int = 42
    device: str = "auto"  # "auto" | "mps" | "cuda" | "cpu"


@dataclass
class TickDLConfig:
    """Top-level configuration bundle for engine.tick_dl."""

    ticks_root: str = "data/ticks"
    artifacts_dir: str = "data/tick_dl_artifacts"
    spot_symbol: str = "NSEI"
    ce_pattern: Optional[str] = "CE"
    pe_pattern: Optional[str] = "PE"
    fut_pattern: Optional[str] = "FUT"
    bars: BarConfig = field(default_factory=BarConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TickDLConfig":
        return cls(
            ticks_root=str(data.get("ticks_root", "data/ticks")),
            artifacts_dir=str(data.get("artifacts_dir", "data/tick_dl_artifacts")),
            spot_symbol=str(data.get("spot_symbol", "NSEI")),
            ce_pattern=data.get("ce_pattern", "CE"),
            pe_pattern=data.get("pe_pattern", "PE"),
            fut_pattern=data.get("fut_pattern", "FUT"),
            bars=BarConfig(**(data.get("bars") or {})),
            features=FeatureConfig(**(data.get("features") or {})),
            labels=LabelConfig(**(data.get("labels") or {})),
            validation=ValidationConfig(**(data.get("validation") or {})),
            model=ModelConfig(**(data.get("model") or {})),
        )

    def resolve_ticks_root(self, base_dir: Optional[Path] = None) -> Path:
        p = Path(self.ticks_root)
        return p if p.is_absolute() or base_dir is None else base_dir / p

    def resolve_artifacts_dir(self, base_dir: Optional[Path] = None) -> Path:
        p = Path(self.artifacts_dir)
        return p if p.is_absolute() or base_dir is None else base_dir / p


def default_feature_names(include_cross_asset: bool = True) -> List[str]:
    names = [
        "log_ret",
        "log_dt",
        "range_pct",
        "body_pct",
        "spread_bps",
        "micro_skew",
        "vol_vel_z",
        "rv_z",
        "vwap_z",
        "ema_spread_z",
        "tod_sin",
        "tod_cos",
    ]
    if include_cross_asset:
        names.extend([
            "ce_log_ret",
            "pe_log_ret",
            "fut_log_ret",
            "ce_spread_bps",
            "pe_spread_bps",
            "opt_skew_ret",
            "fut_basis_z",
            "opt_vol_ratio_z",
        ])
    return names
