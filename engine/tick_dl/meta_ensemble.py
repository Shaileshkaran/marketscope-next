"""Hybrid stacking meta-model combining DL outputs with regime & indicator features.

Uses LightGBM when installed, otherwise falls back to scikit-learn LogisticRegression.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def build_meta_features(
    dl_probs: Sequence[Sequence[float]],
    pred_rets: Optional[Sequence[float]] = None,
    motif_expectancies: Optional[Sequence[float]] = None,
    change_point_scores: Optional[Sequence[float]] = None,
    regime_probs: Optional[Sequence[Sequence[float]]] = None,
    last_bar_features: Optional[Sequence[Sequence[float]]] = None,
) -> List[List[float]]:
    """Fuse deep-learning signals and latest-bar stationary context into tabular rows."""
    n = len(dl_probs)
    rows: List[List[float]] = []
    for i in range(n):
        p = dl_probs[i]
        row = [float(p[0]), float(p[1]), float(p[2]), float(p[1]) - float(p[2])]
        row.append(float(pred_rets[i]) if pred_rets is not None else 0.0)
        row.append(float(motif_expectancies[i]) if motif_expectancies is not None else 0.0)
        row.append(float(change_point_scores[i]) if change_point_scores is not None else 0.0)
        if regime_probs is not None:
            row.extend(float(v) for v in regime_probs[i])
        if last_bar_features is not None:
            row.extend(float(v) for v in last_bar_features[i])
        rows.append(row)
    return rows


class HybridMetaEnsemble:
    """Calibrated 3-class meta-learner (CHOP=0, UP/CE=1, DOWN/PE=2)."""

    def __init__(self) -> None:
        self.backend: str = "unfitted"
        self.model: Any = None

    def fit(self, x_train: Sequence[Sequence[float]], y_train: Sequence[int], seed: int = 42) -> str:
        try:
            import lightgbm as lgb  # type: ignore[import-not-found]
            import numpy as np  # type: ignore[import-not-found]

            clf = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=3,
                n_estimators=200,
                learning_rate=0.04,
                num_leaves=15,
                min_child_samples=25,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=seed,
                verbosity=-1,
            )
            clf.fit(np.asarray(x_train, dtype=np.float32), np.asarray(y_train, dtype=np.int64))
            self.model = clf
            self.backend = "lightgbm"
            return self.backend
        except ImportError:
            pass

        try:
            import numpy as np  # type: ignore[import-not-found]
            from sklearn.linear_model import LogisticRegression  # type: ignore[import-not-found]
            from sklearn.pipeline import Pipeline  # type: ignore[import-not-found]
            from sklearn.preprocessing import StandardScaler  # type: ignore[import-not-found]

            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, C=0.5, random_state=seed)),
            ])
            pipe.fit(np.asarray(x_train, dtype=np.float32), np.asarray(y_train, dtype=np.int64))
            self.model = pipe
            self.backend = "sklearn_logreg"
            return self.backend
        except ImportError as exc:
            raise ImportError(
                "Install lightgbm or scikit-learn to train HybridMetaEnsemble: "
                "pip install -r engine/tick_dl/requirements-dl.txt"
            ) from exc

    def predict_proba(self, x_rows: Sequence[Sequence[float]]) -> List[List[float]]:
        if self.model is None:
            raise RuntimeError("HybridMetaEnsemble must be fitted or loaded before predict_proba().")
        import numpy as np  # type: ignore[import-not-found]

        probs = self.model.predict_proba(np.asarray(x_rows, dtype=np.float32))
        return [[float(v) for v in row] for row in probs]

    def save(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as fh:
            pickle.dump({"backend": self.backend, "model": self.model}, fh)
        meta_path = out_path.with_suffix(".meta.json")
        meta_path.write_text(json.dumps({"backend": self.backend}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "HybridMetaEnsemble":
        inst = cls()
        with path.open("rb") as fh:
            payload = pickle.load(fh)
        inst.backend = str(payload["backend"])
        inst.model = payload["model"]
        return inst
