"""Lightweight live/replay scorer loading ONNX (preferred) or PyTorch checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from engine.tick_dl.config import TickDLConfig
from engine.tick_dl.features import FeatureScaler


class TickDLRuntime:
    """Fast runtime predictor for `[seq_len, n_features]` stationary tick bar windows."""

    def __init__(self, model_path: Path, meta_path: Optional[Path] = None) -> None:
        self.model_path = Path(model_path)
        self.backend = "none"
        self.session: Any = None
        self.torch_model: Any = None
        self.meta: Dict[str, Any] = {}
        self.scaler: Optional[FeatureScaler] = None
        self.seq_len = 64
        self.prob_threshold = 0.48
        self._load(meta_path)

    def _load(self, meta_path: Optional[Path]) -> None:
        if self.model_path.suffix.lower() == ".onnx":
            import onnxruntime as ort  # type: ignore[import-not-found]

            mp = meta_path or self.model_path.with_suffix(".meta.json")
            self.meta = json.loads(mp.read_text(encoding="utf-8"))
            self.scaler = FeatureScaler.from_dict(self.meta["scaler"])
            self.seq_len = int(self.meta["seq_len"])
            self.prob_threshold = float((self.meta.get("config") or {}).get("validation", {}).get("prob_threshold", 0.48))
            self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
            self.backend = "onnx"
            return

        import torch  # type: ignore[import-not-found]

        from engine.tick_dl.models import build_model, select_device

        ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
        cfg = TickDLConfig.from_dict(ckpt["config"])
        self.meta = {
            "arch": ckpt["arch"],
            "seq_len": int(ckpt["seq_len"]),
            "feature_names": list(ckpt["feature_names"]),
        }
        self.scaler = FeatureScaler.from_dict(ckpt["scaler"])
        self.seq_len = int(ckpt["seq_len"])
        self.prob_threshold = float(cfg.validation.prob_threshold)
        device = select_device("cpu")
        model = build_model(ckpt["arch"], len(ckpt["feature_names"]), self.seq_len, cfg.model).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self.torch_model = model
        self.backend = "pytorch"

    def predict_window(self, raw_window: Sequence[Sequence[float]]) -> Dict[str, Any]:
        """Score one unscaled `[seq_len, n_features]` window into trading probabilities."""
        if self.scaler is None:
            raise RuntimeError("Scaler not loaded.")
        if len(raw_window) < self.seq_len:
            return {"ok": False, "error": f"Need {self.seq_len} bars, received {len(raw_window)}."}

        trimmed = raw_window[-self.seq_len :]
        scaled = self.scaler.transform_sequence(trimmed)

        if self.backend == "onnx":
            import numpy as np  # type: ignore[import-not-found]

            arr = np.asarray([scaled], dtype=np.float32)
            outs = self.session.run(None, {"windows": arr})
            probs = [float(v) for v in outs[0][0]]
            pred_ret_pct = float(outs[1][0]) if len(outs) > 1 else 0.0
        else:
            import torch  # type: ignore[import-not-found]
            import torch.nn.functional as F  # type: ignore[import-not-found]

            with torch.no_grad():
                xt = torch.tensor([scaled], dtype=torch.float32)
                out = self.torch_model(xt)
                probs = [float(v) for v in F.softmax(out["logits"], dim=-1)[0].tolist()]
                pred_ret_pct = float(out["pred_ret"][0].item())

        p_chop, p_up, p_dn = probs[0], probs[1], probs[2]
        if p_up >= self.prob_threshold and p_up > p_dn and p_up > p_chop:
            signal = "BUY_CE"
        elif p_dn >= self.prob_threshold and p_dn > p_up and p_dn > p_chop:
            signal = "BUY_PE"
        else:
            signal = "HOLD"

        return {
            "ok": True,
            "backend": self.backend,
            "arch": self.meta.get("arch"),
            "signal": signal,
            "probs": {"chop": round(p_chop, 4), "up_ce": round(p_up, 4), "down_pe": round(p_dn, 4)},
            "pred_ret_pct": round(pred_ret_pct, 4),
            "threshold": self.prob_threshold,
        }


def load_motif_lookup(motif_table_path: Path) -> Dict[int, Dict[str, Any]]:
    if not motif_table_path.exists():
        return {}
    rows: List[Dict[str, Any]] = json.loads(motif_table_path.read_text(encoding="utf-8"))
    return {int(r["motif_id"]): r for r in rows}
