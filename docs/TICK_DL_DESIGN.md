# Deep Learning Tick Pattern Pipeline (`engine/tick_dl/`)

Modular offline training and low-latency inference pipeline designed specifically for **5paisa live tick CSVs** recorded by `server/tickRecorder.js` (`data/ticks/YYYY-MM-DD/<SYMBOL>.csv`).

## 1. Architecture Overview

```text
data/ticks/YYYY-MM-DD/*.csv   (5paisa TickRecorder: ts_iso,ts_ms,exch,exch_type,token,symbol,ltp,bid,ask,volume,chg_pct,tick_dt)
            │
            ▼
  dataset_5paisa.py           Load spot + backward as-of join ATM CE/PE/FUT (zero look-ahead) & dedupe reconnect replays
            │
            ▼
        bars.py               Activity-based bars: tick | volume | range | time (OHLCV, VWAP, Δt_ms, spread, micro-skew)
            │
            ▼
      features.py             Strictly causal stationary features (12 spot + 8 cross-asset) + day-safe FeatureScaler
            │
            ▼
      labeling.py             Triple-barrier labels {0: CHOP, 1: UP/CE, 2: DOWN/PE} inside single trading day (MFE/MAE)
            │
            ▼
     validation.py            Purged & embargoed expanding walk-forward CV + post-fee/slippage trading expectancy
            │
     ┌──────┴──────────────────────────────────────────────────┐
     ▼                                                         ▼
models/ (PyTorch, Apple MPS / CUDA / CPU)               meta_ensemble.py
  ├── vq_vae.py          Discrete motif dictionary K     LightGBM / LogReg stacker
  ├── contrastive.py     TS2Vec + TS-CP2 shift score     (DL probs + motif + CP + regime)
  ├── tcn_attn.py        Causal TCN + Self-Attention
  ├── patch_tst.py       Patched Transformer
  ├── itransformer.py    Channel-tokenized cross-asset
  └── neural_regime.py   Causal Neural Switching HMM
            │
            ▼
     export_onnx.py           ONNX + *.meta.json (scaler, feature_names, bar & label config)
            │
            ▼
      inference.py            TickDLRuntime (onnxruntime CPU <5ms or PyTorch fallback)
```

## 2. Module Map & Tensor Contracts

| Module | Responsibility | Key Input → Output |
| :--- | :--- | :--- |
| `config.py` | Typed config dataclasses (`BarConfig`, `FeatureConfig`, `LabelConfig`, `ValidationConfig`, `ModelConfig`, `TickDLConfig`) | JSON dict → `TickDLConfig` |
| `dataset_5paisa.py` | Reads 12-col 5paisa CSVs, deduplicates exact replays, performs backward `as-of` join (`sec.ts_ms <= spot.ts_ms`) | CSV files → `Dict[day, List[TickRow]]` |
| `bars.py` | Tick, volume, range, or time bars with reconnect-safe volume deltas & option-book spread fallback | `List[TickRow]` → `List[Bar]` |
| `features.py` | 12 core + 8 cross-asset stationary features + `FeatureScaler` fit **strictly** on training split | `List[Bar]` → `[T, F]` |
| `labeling.py` | Volatility-scaled or fixed triple-barrier labeling (`ambiguous_label=0` tie-break) + non-day-crossing windows | `FeatureTable` → `WindowSample` (`[seq_len, F]`) |
| `validation.py` | Expanding day-based walk-forward folds with day embargo & intra-day horizon purging + non-overlapping fee-adjusted trade sim | `List[WindowSample]` → `WalkForwardFold` & metrics |
| `models/vq_vae.py` | 1D-Conv VQ-VAE (EMA codebook) + `score_motifs()` expectancy table | `[B, T, F]` → motif IDs `0..K-1` + recon |
| `models/contrastive.py` | TS2Vec-style dilated encoder (InfoNCE) + TS-CP2 cosine-drop shift scorer | `[B, T, F]` → normalized `[B, D]` + shift score |
| `models/tcn_attn.py` | Causal dilated TCN + masked causal Multi-Head Attention (**recommended first supervised model**) | `[B, T, F]` → `logits [B, 3]`, `pred_ret [B]` |
| `models/patch_tst.py` | Overlapping patch projection + TransformerEncoder | `[B, T, F]` → `logits [B, 3]`, `pred_ret [B]` |
| `models/itransformer.py` | Channel-tokenized attention across spot, ATM CE, PE, FUT, spread, vol velocity | `[B, T, F]` → `logits [B, 3]`, `pred_ret [B]` |
| `models/neural_regime.py` | Input-conditioned HMM trained by causal log-space forward NLL | `[B, T, F]` → `regime_probs [B, T, K]` |
| `meta_ensemble.py` | Stacks DL probabilities, motif expectancy, change-point score, regime probs, and bar context (LightGBM → sklearn fallback) | Tabular rows → calibrated `[N, 3]` |
| `trainer.py` | Training loops with cosine LR, grad clipping, early stopping, checkpoints, JSON reports | `TickDLConfig` → `*.pt` + `*_report.json` |
| `export_onnx.py` | Exports supervised (`probs`, `pred_ret`) or encoder (`embedding`) models to ONNX + `.meta.json` | `*.pt` → `*.onnx` + `*.meta.json` |
| `inference.py` | Live/replay window scorer (`TickDLRuntime`) using `onnxruntime` (or PyTorch fallback) | `[seq_len, F]` → `BUY_CE / BUY_PE / HOLD` |
| `cli.py` | Subcommand entrypoint for offline research and smoke testing | CLI args → JSON output |

## 3. Anti-Leakage Safeguards

1. **Backward `as-of` join only:** `dataset_5paisa.py` never attaches an option/futures tick whose timestamp is later than the spot tick.
2. **Causal features only:** EMAs, session VWAP, rolling volatility, and z-scores are updated bar-by-bar with zero future peeking.
3. **Day-isolated windows & barriers:** Neither sliding windows nor triple-barrier horizons cross overnight gaps.
4. **Conservative same-bar tie-break:** If both `+TGT` and `-SL` are touched within the same bar, `ambiguous_label=0` (CHOP) is assigned.
5. **Purged & embargoed walk-forward CV:** `validation.py` drops training windows overlapping validation/test label horizons and enforces `embargo_days`.
6. **Train-only scaling:** `FeatureScaler` is fitted strictly inside each fold's training split.
7. **Non-overlapping trade evaluation:** `evaluate_predictions()` locks entries per day until `horizon_end_idx` and deducts `round_trip_fee_bps`.

## 4. Mac M4 (Apple Silicon) Quickstart

Keep core MarketScope lightweight — install DL dependencies only in your research venv:

```bash
python3 -m venv .venv-dl
source .venv-dl/bin/activate
pip install -r engine/tick_dl/requirements-dl.txt
```

### A. Smoke test with synthetic 5paisa CSVs
```bash
python3 engine/tick_dl/cli.py generate-demo --output-root data/ticks_demo --days 18 --ticks-per-day 1200
python3 engine/tick_dl/cli.py build-dataset --ticks-root data/ticks_demo --bar-type tick
python3 engine/tick_dl/cli.py discover-motifs --ticks-root data/ticks_demo --epochs 15
python3 engine/tick_dl/cli.py eval-wf --ticks-root data/ticks_demo --arch tcn_attn --epochs 12
```

### B. Train on your real 5paisa live recordings (`data/ticks/`)
```bash
# 1. Inspect bars, labels, and CV folds
python3 engine/tick_dl/cli.py build-dataset --ticks-root data/ticks --bar-type tick

# 2. Discover repeating intraday motifs (aim for 20-30+ trading days)
python3 engine/tick_dl/cli.py discover-motifs --ticks-root data/ticks --epochs 30

# 3. Detect regime change points (TS-CP2)
python3 engine/tick_dl/cli.py detect-shifts --ticks-root data/ticks --epochs 25

# 4. Run purged walk-forward CV (aim for 60+ trading days before trusting live)
python3 engine/tick_dl/cli.py eval-wf --ticks-root data/ticks --arch tcn_attn --epochs 25

# 5. Train final model & export ONNX for <5ms live scoring
python3 engine/tick_dl/cli.py train --ticks-root data/ticks --arch tcn_attn --epochs 25
python3 engine/tick_dl/cli.py export-onnx --checkpoint data/tick_dl_artifacts/tcn_attn.pt --output data/tick_dl_artifacts/tcn_attn.onnx

# 6. Score latest recorded window
python3 engine/tick_dl/cli.py predict --ticks-root data/ticks --model data/tick_dl_artifacts/tcn_attn.onnx
```
