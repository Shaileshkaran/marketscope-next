"""Modular deep-learning pattern discovery pipeline for 5paisa tick-by-tick data."""

from engine.tick_dl.bars import Bar, build_bars_by_day, build_bars_for_day
from engine.tick_dl.config import (
    BarConfig,
    FeatureConfig,
    LabelConfig,
    ModelConfig,
    TickDLConfig,
    ValidationConfig,
)
from engine.tick_dl.dataset_5paisa import (
    TickRow,
    generate_synthetic_5paisa_sessions,
    load_5paisa_sessions,
    read_5paisa_tick_csv,
)
from engine.tick_dl.features import FeatureScaler, FeatureTable, extract_features_by_day, extract_features_for_day
from engine.tick_dl.labeling import WindowSample, build_labeled_windows, summarize_labels, triple_barrier_label
from engine.tick_dl.validation import WalkForwardFold, evaluate_predictions, make_purged_walk_forward_folds

__all__ = [
    "Bar",
    "BarConfig",
    "FeatureConfig",
    "FeatureScaler",
    "FeatureTable",
    "LabelConfig",
    "ModelConfig",
    "TickDLConfig",
    "TickRow",
    "ValidationConfig",
    "WalkForwardFold",
    "WindowSample",
    "build_bars_by_day",
    "build_bars_for_day",
    "build_labeled_windows",
    "evaluate_predictions",
    "extract_features_by_day",
    "extract_features_for_day",
    "generate_synthetic_5paisa_sessions",
    "load_5paisa_sessions",
    "make_purged_walk_forward_folds",
    "read_5paisa_tick_csv",
    "summarize_labels",
    "triple_barrier_label",
]
