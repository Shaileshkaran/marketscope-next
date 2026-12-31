"""Export trained PyTorch tick_dl checkpoints to ONNX for low-latency live inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from engine.tick_dl.config import TickDLConfig
from engine.tick_dl.models import build_model


def export_checkpoint_to_onnx(
    checkpoint_path: Path,
    onnx_path: Path,
    opset: int = 17,
) -> Dict[str, object]:
    """Export a supervised classifier (`tcn_attn`, `patch_tst`, `itransformer`) to ONNX."""
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    arch = str(ckpt["arch"])
    feature_names = list(ckpt["feature_names"])
    seq_len = int(ckpt["seq_len"])
    cfg = TickDLConfig.from_dict(ckpt["config"])

    core = build_model(arch, n_features=len(feature_names), seq_len=seq_len, cfg=cfg.model)
    core.load_state_dict(ckpt["state_dict"])
    core.eval()

    class _ProbWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out = self.inner(x)
            return F.softmax(out["logits"], dim=-1), out["pred_ret"]

    class _EmbWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.inner(x)
            return out["embedding"]

    if arch in {"tcn_attn", "patch_tst", "itransformer"}:
        wrapper: nn.Module = _ProbWrapper(core)
        output_names = ["probs", "pred_ret"]
        dynamic_axes = {
            "windows": {0: "batch"},
            "probs": {0: "batch"},
            "pred_ret": {0: "batch"},
        }
    elif arch in {"contrastive", "vq_vae"}:
        wrapper = _EmbWrapper(core)
        output_names = ["embedding"]
        dynamic_axes = {"windows": {0: "batch"}, "embedding": {0: "batch"}}
    else:
        raise ValueError(f"ONNX export is not implemented for architecture '{arch}'.")

    dummy = torch.zeros(1, seq_len, len(feature_names), dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["windows"],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )

    meta_path = onnx_path.with_suffix(".meta.json")
    meta = {
        "arch": arch,
        "seq_len": seq_len,
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "scaler": ckpt["scaler"],
        "config": ckpt["config"],
        "output_names": output_names,
        "class_map": {"0": "CHOP", "1": "UP_CE", "2": "DOWN_PE"},
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"ok": True, "arch": arch, "onnx_path": str(onnx_path), "meta_path": str(meta_path)}
