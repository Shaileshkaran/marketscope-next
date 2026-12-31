#!/usr/bin/env python3
"""Subcommand CLI for the modular 5paisa deep-learning tick pattern pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.tick_dl.config import TickDLConfig
from engine.tick_dl.dataset_5paisa import generate_synthetic_5paisa_sessions
from engine.tick_dl.trainer import prepare_pipeline_data


def _load_cfg(config_path: str | None, args: argparse.Namespace) -> TickDLConfig:
    if config_path:
        data = json.loads(Path(config_path).read_text(encoding="utf-8"))
        cfg = TickDLConfig.from_dict(data)
    else:
        cfg = TickDLConfig()
    if getattr(args, "ticks_root", None):
        cfg.ticks_root = args.ticks_root
    if getattr(args, "artifacts_dir", None):
        cfg.artifacts_dir = args.artifacts_dir
    if getattr(args, "bar_type", None):
        cfg.bars.bar_type = args.bar_type
    if getattr(args, "arch", None):
        cfg.model.arch = args.arch
    if getattr(args, "epochs", None):
        cfg.model.epochs = int(args.epochs)
    if getattr(args, "seq_len", None):
        cfg.labels.seq_len = int(args.seq_len)
    if getattr(args, "device", None):
        cfg.model.device = args.device
    return cfg


def _emit(obj: Dict[str, Any]) -> int:
    sys.stdout.write(json.dumps(obj, indent=2) + "\n")
    return 0 if obj.get("ok", True) else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="5paisa tick-by-tick deep learning pattern pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--config", default=None, help="Optional JSON TickDLConfig file")
        sp.add_argument("--ticks-root", default=None, help="Root directory containing YYYY-MM-DD CSV folders")
        sp.add_argument("--artifacts-dir", default=None, help="Output directory for checkpoints, ONNX, reports")
        sp.add_argument("--bar-type", choices=["tick", "volume", "range", "time"], default=None)
        sp.add_argument("--arch", choices=["tcn_attn", "patch_tst", "itransformer"], default=None)
        sp.add_argument("--epochs", type=int, default=None)
        sp.add_argument("--seq-len", type=int, default=None)
        sp.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default=None)

    sp_demo = sub.add_parser("generate-demo", help="Generate synthetic 5paisa multi-day CSVs for offline testing")
    sp_demo.add_argument("--output-root", required=True)
    sp_demo.add_argument("--days", type=int, default=18)
    sp_demo.add_argument("--ticks-per-day", type=int, default=1200)
    sp_demo.add_argument("--seed", type=int, default=42)

    sp_build = sub.add_parser("build-dataset", help="Inspect bars, features, triple-barrier labels, and CV folds")
    add_common(sp_build)

    sp_train = sub.add_parser("train", help="Train final supervised model (tcn_attn / patch_tst / itransformer)")
    add_common(sp_train)

    sp_wf = sub.add_parser("eval-wf", help="Run purged & embargoed walk-forward CV")
    add_common(sp_wf)

    sp_vq = sub.add_parser("discover-motifs", help="Train VQ-VAE and score discovered intraday motifs")
    add_common(sp_vq)

    sp_cp = sub.add_parser("detect-shifts", help="Train TS2Vec contrastive encoder and detect TS-CP2 change points")
    add_common(sp_cp)
    sp_cp.add_argument("--top-k", type=int, default=15)

    sp_rg = sub.add_parser("train-regime", help="Train differentiable NeuralRegimeHMM")
    add_common(sp_rg)

    sp_ox = sub.add_parser("export-onnx", help="Export trained PyTorch checkpoint to ONNX + metadata JSON")
    sp_ox.add_argument("--checkpoint", required=True)
    sp_ox.add_argument("--output", required=True)
    sp_ox.add_argument("--opset", type=int, default=17)

    sp_pr = sub.add_parser("predict", help="Score latest window from 5paisa CSVs using ONNX or PyTorch checkpoint")
    add_common(sp_pr)
    sp_pr.add_argument("--model", required=True)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "generate-demo":
        days = generate_synthetic_5paisa_sessions(
            Path(args.output_root),
            num_days=args.days,
            ticks_per_day=args.ticks_per_day,
            seed=args.seed,
        )
        return _emit({"ok": True, "output_root": args.output_root, "days_created": len(days), "first": days[0], "last": days[-1]})

    if args.cmd == "export-onnx":
        from engine.tick_dl.export_onnx import export_checkpoint_to_onnx
        return _emit(export_checkpoint_to_onnx(Path(args.checkpoint), Path(args.output), opset=args.opset))

    cfg = _load_cfg(args.config, args)

    if args.cmd == "build-dataset":
        prep = prepare_pipeline_data(cfg, ROOT_DIR)
        if not prep["ok"]:
            return _emit(prep)
        return _emit({
            "ok": True,
            "ticks_root": prep["ticks_root"],
            "days_loaded": len(prep["days"]),
            "feature_count": len(prep["feature_names"]),
            "feature_names": prep["feature_names"],
            "label_summary": prep["label_summary"],
            "walk_forward_folds": prep["folds_count"],
        })

    if args.cmd == "train":
        from engine.tick_dl.trainer import train_and_save_supervised
        return _emit(train_and_save_supervised(cfg, ROOT_DIR, arch=args.arch))

    if args.cmd == "eval-wf":
        from engine.tick_dl.trainer import run_purged_walk_forward
        return _emit(run_purged_walk_forward(cfg, ROOT_DIR, arch=args.arch))

    if args.cmd == "discover-motifs":
        from engine.tick_dl.trainer import train_vqvae_motifs
        return _emit(train_vqvae_motifs(cfg, ROOT_DIR))

    if args.cmd == "detect-shifts":
        from engine.tick_dl.trainer import train_contrastive_and_detect_shifts
        return _emit(train_contrastive_and_detect_shifts(cfg, ROOT_DIR, top_k=args.top_k))

    if args.cmd == "train-regime":
        from engine.tick_dl.trainer import train_neural_regime
        return _emit(train_neural_regime(cfg, ROOT_DIR))

    if args.cmd == "predict":
        from engine.tick_dl.inference import TickDLRuntime
        prep = prepare_pipeline_data(cfg, ROOT_DIR)
        if not prep["ok"]:
            return _emit(prep)
        rt = TickDLRuntime(Path(args.model))
        latest = prep["samples"][-1]
        res = rt.predict_window(latest.features)
        res["day_key"] = latest.day_key
        res["bar_idx"] = latest.end_idx
        return _emit(res)

    return _emit({"ok": False, "error": f"Unknown command: {args.cmd}"})


if __name__ == "__main__":
    raise SystemExit(main())
