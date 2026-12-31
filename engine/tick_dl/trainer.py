"""Offline training & purged walk-forward evaluation pipelines for engine.tick_dl."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from engine.tick_dl.bars import build_bars_by_day
from engine.tick_dl.config import TickDLConfig
from engine.tick_dl.dataset_5paisa import load_5paisa_sessions
from engine.tick_dl.features import FeatureScaler, extract_features_by_day
from engine.tick_dl.labeling import WindowSample, build_labeled_windows, summarize_labels
from engine.tick_dl.validation import evaluate_predictions, make_purged_walk_forward_folds


def prepare_pipeline_data(
    cfg: TickDLConfig,
    base_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Pure-stdlib end-to-end data preparation from 5paisa CSVs to labeled windows."""
    ticks_root = cfg.resolve_ticks_root(base_dir)
    sessions = load_5paisa_sessions(
        ticks_root=ticks_root,
        spot_symbol=cfg.spot_symbol,
        ce_pattern=cfg.ce_pattern,
        pe_pattern=cfg.pe_pattern,
        fut_pattern=cfg.fut_pattern,
        asof_tolerance_ms=cfg.bars.asof_tolerance_ms,
    )
    if not sessions:
        return {"ok": False, "error": f"No 5paisa tick sessions found under {ticks_root}."}

    bars_by_day = build_bars_by_day(sessions, cfg.bars)
    if not bars_by_day:
        return {"ok": False, "error": "Loaded ticks did not produce enough bars per day."}

    tables_by_day = extract_features_by_day(bars_by_day, cfg.features)
    samples = build_labeled_windows(tables_by_day, cfg.labels)
    if not samples:
        return {"ok": False, "error": "Insufficient bars per day to construct seq_len + horizon windows."}

    first_day = sorted(tables_by_day.keys())[0]
    feature_names = tables_by_day[first_day].names
    folds = make_purged_walk_forward_folds(samples, cfg.validation)

    return {
        "ok": True,
        "ticks_root": str(ticks_root),
        "days": sorted(bars_by_day.keys()),
        "bar_counts": {d: len(b) for d, b in sorted(bars_by_day.items())},
        "feature_names": feature_names,
        "samples": samples,
        "label_summary": summarize_labels(samples),
        "folds_count": len(folds),
        "folds": folds,
    }


def _seed_everything(seed: int) -> None:
    import torch  # type: ignore[import-not-found]

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _scale_samples_to_tensors(
    samples: Sequence[WindowSample],
    scaler: FeatureScaler,
) -> Tuple[Any, Any, Any]:
    import torch  # type: ignore[import-not-found]

    x_list = [scaler.transform_sequence(s.features) for s in samples]
    y_list = [s.label for s in samples]
    r_list = [s.barrier_ret for s in samples]
    return (
        torch.tensor(x_list, dtype=torch.float32),
        torch.tensor(y_list, dtype=torch.long),
        torch.tensor(r_list, dtype=torch.float32),
    )


def _compute_class_weights(labels: Sequence[int]) -> Any:
    import torch  # type: ignore[import-not-found]

    counts = [0, 0, 0]
    for y in labels:
        counts[int(y)] += 1
    total = max(1, sum(counts))
    weights = [total / (3.0 * max(1, c)) for c in counts]
    return torch.tensor(weights, dtype=torch.float32)


def _predict_classifier(model: Any, x_tensor: Any, device: Any, batch_size: int = 128) -> Tuple[List[List[float]], List[float]]:
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    model.eval()
    probs_out: List[List[float]] = []
    rets_out: List[float] = []
    with torch.no_grad():
        for start in range(0, x_tensor.size(0), batch_size):
            xb = x_tensor[start : start + batch_size].to(device)
            out = model(xb)
            probs = F.softmax(out["logits"], dim=-1).cpu().tolist()
            rets = out["pred_ret"].cpu().tolist()
            probs_out.extend(probs)
            rets_out.extend(rets)
    return probs_out, rets_out


def train_supervised_split(
    train_samples: Sequence[WindowSample],
    val_samples: Sequence[WindowSample],
    feature_names: List[str],
    cfg: TickDLConfig,
    arch: Optional[str] = None,
) -> Dict[str, Any]:
    """Train one supervised classifier fold with day-safe scaling & early stopping."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from torch.utils.data import DataLoader, TensorDataset  # type: ignore[import-not-found]

    from engine.tick_dl.models import build_model, select_device

    mcfg = cfg.model
    model_arch = (arch or mcfg.arch).lower().strip()
    _seed_everything(mcfg.seed)
    device = select_device(mcfg.device)

    scaler = FeatureScaler.fit([s.features for s in train_samples], feature_names, clip_z=cfg.features.clip_z)
    x_tr, y_tr, r_tr = _scale_samples_to_tensors(train_samples, scaler)
    x_va, y_va, r_va = _scale_samples_to_tensors(val_samples, scaler)

    model = build_model(model_arch, n_features=len(feature_names), seq_len=cfg.labels.seq_len, cfg=mcfg).to(device)
    class_weights = _compute_class_weights([s.label for s in train_samples]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=mcfg.lr, weight_decay=mcfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, mcfg.epochs))

    loader = DataLoader(TensorDataset(x_tr, y_tr, r_tr), batch_size=mcfg.batch_size, shuffle=True)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    bad_epochs = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, mcfg.epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        n_batches = 0
        for xb, yb, rb in loader:
            xb, yb, rb = xb.to(device), yb.to(device), rb.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            ce = F.cross_entropy(out["logits"], yb, weight=class_weights)
            aux = F.smooth_l1_loss(out["pred_ret"], rb * 100.0)
            loss = ce + 0.1 * aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_loss_sum += float(loss.item())
            n_batches += 1
        scheduler.step()

        model.eval()
        with torch.no_grad():
            vo = model(x_va.to(device))
            val_ce = float(F.cross_entropy(vo["logits"], y_va.to(device)).item())
        history.append({"epoch": float(epoch), "train_loss": round(tr_loss_sum / max(1, n_batches), 5), "val_logloss": round(val_ce, 5)})

        if val_ce < best_val_loss - 1e-4:
            best_val_loss = val_ce
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= mcfg.early_stop_patience:
                break

    model.load_state_dict(best_state)
    val_probs, val_rets = _predict_classifier(model, x_va, device)
    val_metrics = evaluate_predictions(
        val_samples,
        val_probs,
        prob_threshold=cfg.validation.prob_threshold,
        round_trip_fee_bps=cfg.validation.round_trip_fee_bps,
    )
    return {
        "arch": model_arch,
        "device": str(device),
        "model": model,
        "scaler": scaler,
        "history": history,
        "best_val_logloss": round(best_val_loss, 5),
        "val_metrics": val_metrics,
        "val_probs": val_probs,
        "val_rets": val_rets,
    }


def _save_checkpoint(path: Path, model: Any, scaler: FeatureScaler, cfg: TickDLConfig, arch: str, feature_names: List[str], extra: Optional[Dict[str, Any]] = None) -> None:
    import torch  # type: ignore[import-not-found]

    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "arch": arch,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "scaler": scaler.to_dict(),
        "feature_names": feature_names,
        "seq_len": cfg.labels.seq_len,
        "config": cfg.to_dict(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def train_and_save_supervised(cfg: TickDLConfig, base_dir: Optional[Path] = None, arch: Optional[str] = None) -> Dict[str, Any]:
    """Train final supervised model on latest chronological train/val split and save checkpoint."""
    prep = prepare_pipeline_data(cfg, base_dir)
    if not prep["ok"]:
        return prep

    samples: List[WindowSample] = prep["samples"]
    days: List[str] = prep["days"]
    split_day = max(1, int(len(days) * 0.8))
    train_days = set(days[:split_day])
    val_days = set(days[split_day:])
    tr_s = [s for s in samples if s.day_key in train_days]
    va_s = [s for s in samples if s.day_key in val_days]
    if not tr_s or not va_s:
        cut = max(1, int(len(samples) * 0.8))
        tr_s, va_s = samples[:cut], samples[cut:]

    res = train_supervised_split(tr_s, va_s, prep["feature_names"], cfg, arch=arch)
    art_dir = cfg.resolve_artifacts_dir(base_dir)
    ckpt_path = art_dir / f"{res['arch']}.pt"
    _save_checkpoint(ckpt_path, res["model"], res["scaler"], cfg, res["arch"], prep["feature_names"])

    report = {
        "ok": True,
        "arch": res["arch"],
        "device": res["device"],
        "checkpoint": str(ckpt_path),
        "days": len(days),
        "train_windows": len(tr_s),
        "val_windows": len(va_s),
        "best_val_logloss": res["best_val_logloss"],
        "val_metrics": res["val_metrics"],
        "history_tail": res["history"][-5:],
    }
    (art_dir / f"{res['arch']}_train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_purged_walk_forward(cfg: TickDLConfig, base_dir: Optional[Path] = None, arch: Optional[str] = None) -> Dict[str, Any]:
    """Run full expanding purged & embargoed walk-forward CV and aggregate OOF results."""
    from engine.tick_dl.models import select_device

    prep = prepare_pipeline_data(cfg, base_dir)
    if not prep["ok"]:
        return prep
    folds = prep["folds"]
    if not folds:
        return {"ok": False, "error": "Not enough trading days for walk-forward CV (need >= 4 days)."}

    samples: List[WindowSample] = prep["samples"]
    feature_names: List[str] = prep["feature_names"]
    device = select_device(cfg.model.device)
    fold_reports: List[Dict[str, Any]] = []
    oof_samples: List[WindowSample] = []
    oof_probs: List[List[float]] = []

    for fold in folds:
        tr_s = [samples[i] for i in fold.train_idx]
        va_s = [samples[i] for i in fold.val_idx]
        te_s = [samples[i] for i in fold.test_idx]
        res = train_supervised_split(tr_s, va_s, feature_names, cfg, arch=arch)
        x_te, _, _ = _scale_samples_to_tensors(te_s, res["scaler"])
        te_probs, _ = _predict_classifier(res["model"], x_te, device)
        te_metrics = evaluate_predictions(
            te_s,
            te_probs,
            prob_threshold=cfg.validation.prob_threshold,
            round_trip_fee_bps=cfg.validation.round_trip_fee_bps,
        )
        fold_reports.append({
            "fold_id": fold.fold_id,
            "train_days": [fold.train_days[0], fold.train_days[-1]],
            "val_days": fold.val_days,
            "test_days": fold.test_days,
            "train_windows": len(tr_s),
            "test_windows": len(te_s),
            "val_metrics": res["val_metrics"],
            "test_metrics": te_metrics,
        })
        oof_samples.extend(te_s)
        oof_probs.extend(te_probs)

    oof_metrics = evaluate_predictions(
        oof_samples,
        oof_probs,
        prob_threshold=cfg.validation.prob_threshold,
        round_trip_fee_bps=cfg.validation.round_trip_fee_bps,
    )
    out = {
        "ok": True,
        "arch": (arch or cfg.model.arch).lower().strip(),
        "folds_run": len(fold_reports),
        "oof_metrics": oof_metrics,
        "folds": fold_reports,
    }
    art_dir = cfg.resolve_artifacts_dir(base_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / f"{out['arch']}_wf_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def train_vqvae_motifs(cfg: TickDLConfig, base_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Train VQ-VAE unsupervisedly and rank discovered tick motifs by forward expectancy."""
    import torch  # type: ignore[import-not-found]
    from torch.utils.data import DataLoader, TensorDataset  # type: ignore[import-not-found]

    from engine.tick_dl.models import build_model, select_device
    from engine.tick_dl.models.vq_vae import score_motifs

    prep = prepare_pipeline_data(cfg, base_dir)
    if not prep["ok"]:
        return prep
    samples: List[WindowSample] = prep["samples"]
    feature_names: List[str] = prep["feature_names"]
    mcfg = cfg.model
    _seed_everything(mcfg.seed)
    device = select_device(mcfg.device)

    scaler = FeatureScaler.fit([s.features for s in samples], feature_names, clip_z=cfg.features.clip_z)
    x_all, _, _ = _scale_samples_to_tensors(samples, scaler)
    model = build_model("vq_vae", n_features=len(feature_names), seq_len=cfg.labels.seq_len, cfg=mcfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=mcfg.lr, weight_decay=mcfg.weight_decay)
    loader = DataLoader(TensorDataset(x_all), batch_size=mcfg.batch_size, shuffle=True)

    last_loss = 0.0
    for _ in range(mcfg.epochs):
        model.train()
        loss_sum = 0.0
        nb = 0
        for (xb,) in loader:
            xb = xb.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            loss_sum += float(out["loss"].item())
            nb += 1
        last_loss = loss_sum / max(1, nb)

    model.eval()
    motif_ids: List[int] = []
    with torch.no_grad():
        for start in range(0, x_all.size(0), 128):
            out = model(x_all[start : start + 128].to(device))
            motif_ids.extend(out["motif_ids"].cpu().tolist())

    motif_table = score_motifs(
        motif_ids=motif_ids,
        labels=[s.label for s in samples],
        barrier_rets=[s.barrier_ret for s in samples],
        mfes=[s.mfe for s in samples],
        maes=[s.mae for s in samples],
        fee_bps=cfg.validation.round_trip_fee_bps,
    )
    art_dir = cfg.resolve_artifacts_dir(base_dir)
    ckpt = art_dir / "vq_vae.pt"
    _save_checkpoint(ckpt, model, scaler, cfg, "vq_vae", feature_names, extra={"motif_table": motif_table})
    (art_dir / "motif_table.json").write_text(json.dumps(motif_table, indent=2), encoding="utf-8")
    return {
        "ok": True,
        "device": str(device),
        "checkpoint": str(ckpt),
        "final_loss": round(last_loss, 5),
        "active_motifs": len(motif_table),
        "top_motifs": motif_table[:10],
    }


def train_contrastive_and_detect_shifts(cfg: TickDLConfig, base_dir: Optional[Path] = None, top_k: int = 15) -> Dict[str, Any]:
    """Train TS2Vec contrastive encoder and score adjacent-window TS-CP2 change points."""
    import torch  # type: ignore[import-not-found]
    from torch.utils.data import DataLoader, TensorDataset  # type: ignore[import-not-found]

    from engine.tick_dl.models import build_model, select_device
    from engine.tick_dl.models.contrastive import compute_change_point_scores, contrastive_step

    prep = prepare_pipeline_data(cfg, base_dir)
    if not prep["ok"]:
        return prep
    samples: List[WindowSample] = prep["samples"]
    feature_names: List[str] = prep["feature_names"]
    mcfg = cfg.model
    _seed_everything(mcfg.seed)
    device = select_device(mcfg.device)

    scaler = FeatureScaler.fit([s.features for s in samples], feature_names, clip_z=cfg.features.clip_z)
    x_all, _, _ = _scale_samples_to_tensors(samples, scaler)
    model = build_model("contrastive", n_features=len(feature_names), seq_len=cfg.labels.seq_len, cfg=mcfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=mcfg.lr, weight_decay=mcfg.weight_decay)
    loader = DataLoader(TensorDataset(x_all), batch_size=max(8, mcfg.batch_size), shuffle=True, drop_last=len(samples) > mcfg.batch_size)

    last_loss = 0.0
    for _ in range(mcfg.epochs):
        model.train()
        ls = 0.0
        nb = 0
        for (xb,) in loader:
            opt.zero_grad(set_to_none=True)
            loss = contrastive_step(model, xb.to(device), temperature=mcfg.temperature)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            ls += float(loss.item())
            nb += 1
        last_loss = ls / max(1, nb)

    cp_scores = compute_change_point_scores(model, x_all).tolist()
    ranked = sorted(
        [
            {"day_key": s.day_key, "bar_idx": s.end_idx, "ts_end_ms": s.ts_end_ms, "cp_score": round(float(sc), 4)}
            for s, sc in zip(samples, cp_scores)
        ],
        key=lambda r: float(r["cp_score"]),
        reverse=True,
    )
    art_dir = cfg.resolve_artifacts_dir(base_dir)
    ckpt = art_dir / "contrastive.pt"
    _save_checkpoint(ckpt, model, scaler, cfg, "contrastive", feature_names)
    return {
        "ok": True,
        "device": str(device),
        "checkpoint": str(ckpt),
        "final_loss": round(last_loss, 5),
        "top_change_points": ranked[:top_k],
    }


def train_neural_regime(cfg: TickDLConfig, base_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Train differentiable NeuralRegimeHMM via causal log-likelihood."""
    import torch  # type: ignore[import-not-found]
    from torch.utils.data import DataLoader, TensorDataset  # type: ignore[import-not-found]

    from engine.tick_dl.models import build_model, select_device

    prep = prepare_pipeline_data(cfg, base_dir)
    if not prep["ok"]:
        return prep
    samples: List[WindowSample] = prep["samples"]
    feature_names: List[str] = prep["feature_names"]
    mcfg = cfg.model
    _seed_everything(mcfg.seed)
    device = select_device(mcfg.device)

    scaler = FeatureScaler.fit([s.features for s in samples], feature_names, clip_z=cfg.features.clip_z)
    x_all, _, _ = _scale_samples_to_tensors(samples, scaler)
    model = build_model("neural_regime", n_features=len(feature_names), seq_len=cfg.labels.seq_len, cfg=mcfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=mcfg.lr, weight_decay=mcfg.weight_decay)
    loader = DataLoader(TensorDataset(x_all), batch_size=mcfg.batch_size, shuffle=True)

    last_nll = 0.0
    for _ in range(mcfg.epochs):
        model.train()
        ls = 0.0
        nb = 0
        for (xb,) in loader:
            opt.zero_grad(set_to_none=True)
            out = model(xb.to(device))
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            ls += float(out["loss"].item())
            nb += 1
        last_nll = ls / max(1, nb)

    model.eval()
    counts = [0] * mcfg.num_regimes
    with torch.no_grad():
        for start in range(0, x_all.size(0), 128):
            out = model(x_all[start : start + 128].to(device))
            for rid in out["regime_ids"].cpu().tolist():
                counts[int(rid)] += 1

    art_dir = cfg.resolve_artifacts_dir(base_dir)
    ckpt = art_dir / "neural_regime.pt"
    _save_checkpoint(ckpt, model, scaler, cfg, "neural_regime", feature_names)
    return {
        "ok": True,
        "device": str(device),
        "checkpoint": str(ckpt),
        "final_nll": round(last_nll, 5),
        "regime_window_counts": counts,
    }
