#!/usr/bin/env python3
"""Replay all MarketScope-Next strategies on a saved single-day tick CSV/JSONL.

100% pure Python stdlib (no numpy/pandas required). Reuses the repo's exact
Black-Scholes pricing, strike/lot sizing, and fee model from
``engine/trading_pricing.py`` and auto-discovers files saved by
``server/tickRecorder.js`` under ``data/ticks/YYYY-MM-DD/*.csv``.

Key features:
  - Evaluates ALL 8 MarketScope-Next strategies side-by-side (zero look-ahead):
      AUTO_SWITCH_CE_PE (CONSERVATIVE / NEUTRAL / AGGRESSIVE),
      BREAKOUT_BUY_CE, REJECTION_BUY_PE, REGIME_ADAPTIVE, ML_META_STRATEGY,
      CREDIT_SPREAD, IRON_CONDOR_RANGE, FIRST_BREAKOUT_30M.
  - Prints a Strategy Leaderboard AND per-trade log showing WHERE, WHEN, and
    WHY each position opened and closed (Gross PnL, Fees, Net PnL, MFE/MAE).
  - Supports overriding any strategy parameter via CLI flags or ``--config``
    JSON, plus parameter grid sweeps (``--grid-sl``, ``--grid-tgt``,
    ``--grid-bo``, ``--grid-profit-lock``) to compare PnL sensitivity.
  - Supports ``--simulate`` (realistic grinding bull / chop / reversal day) so
    you can test instantly even before recording a full market session.

Examples:
  python3 engine/replay_strategies.py --simulate --scenario staircase
  python3 engine/replay_strategies.py --file data/ticks/2026-12-31/NSEI.csv
  python3 engine/replay_strategies.py --date 2026-12-31 --symbol NSEI --sl-pct 15 --tgt-pct 30 --bo-pts 8 --profit-lock-drop-pct 25
  python3 engine/replay_strategies.py --file data/ticks/2026-12-31/NSEI.csv --strategy AUTO_SWITCH_CE_PE --grid-sl 12,18,25 --grid-tgt 25,40,60 --grid-bo 6,12,18
  python3 engine/replay_strategies.py --file data/ticks/2026-12-31/NSEI.csv --export-csv trades.csv --export-json summary.json
"""

from __future__ import annotations

import argparse
import csv
import datetime
import itertools
import json
import math
import random
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.trading_pricing import (
    black_scholes_price,
    estimate_fees,
    infer_lot_size,
    infer_strike_step,
    select_strike,
)

IST_OFFSET = datetime.timedelta(hours=5, minutes=30)
TICKS_ROOT = ROOT_DIR / "data" / "ticks"

# Mirrors engine/trading_decision.py AUTO_SWITCH_PROFILES
AUTO_SWITCH_PROFILES: dict[str, dict[str, float | int]] = {
    "CONSERVATIVE": {
        "slope_thresh": 0.30,
        "min_score_delta": 1,
        "min_score_floor": 2,
        "atr_buf_mult": 1.35,
        "res_buf_mult": 1.35,
        "rsi_bounce_max": 36.0,
        "breakdown_score_req": -2,
        "meta_prob_shift": 0.05,
    },
    "NEUTRAL": {
        "slope_thresh": 0.15,
        "min_score_delta": 0,
        "min_score_floor": 0,
        "atr_buf_mult": 1.00,
        "res_buf_mult": 1.00,
        "rsi_bounce_max": 44.0,
        "breakdown_score_req": -1,
        "meta_prob_shift": 0.0,
    },
    "AGGRESSIVE": {
        "slope_thresh": 0.05,
        "min_score_delta": -1,
        "min_score_floor": 0,
        "atr_buf_mult": 0.70,
        "res_buf_mult": 0.65,
        "rsi_bounce_max": 52.0,
        "breakdown_score_req": 0,
        "meta_prob_shift": -0.05,
    },
}

ALL_STRATEGY_RUNS: list[tuple[str, str]] = [
    ("AUTO_SWITCH_CE_PE", "CONSERVATIVE"),
    ("AUTO_SWITCH_CE_PE", "NEUTRAL"),
    ("AUTO_SWITCH_CE_PE", "AGGRESSIVE"),
    ("BREAKOUT_BUY_CE", "NEUTRAL"),
    ("REJECTION_BUY_PE", "NEUTRAL"),
    ("REGIME_ADAPTIVE", "NEUTRAL"),
    ("ML_META_STRATEGY", "NEUTRAL"),
    ("CREDIT_SPREAD", "NEUTRAL"),
    ("IRON_CONDOR_RANGE", "NEUTRAL"),
    ("FIRST_BREAKOUT_30M", "FIXED"),
]


@dataclass
class Tick:
    ts_ms: float
    ist_dt: datetime.datetime
    price: float
    volume: float = 0.0


@dataclass
class Bar:
    idx: int
    start_ms: float
    end_ms: float
    time_ist: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    ticks: list[Tick] = field(default_factory=list)


@dataclass
class ReplayParams:
    symbol: str = "^NSEI"
    bar_minutes: int = 5
    lots: int = 1
    strike_mode: str = "ATM"
    iv: float = 0.16
    dte: float = 4.0
    sl_pct: float = 20.0
    tgt_pct: float = 35.0
    trail_pct: float = 12.0
    profit_lock_arm_pct: float = 5.0
    profit_lock_drop_pct: float = 15.0
    bo_pts: float = 12.0
    rej_pts: float = 18.0
    res_buf_pct: float = 0.35
    min_score: int = 1
    max_trades: int = 8
    min_hold_sec: int = 45
    meta_min_prob: float = 0.55
    wing_width: float = 200.0
    spread_tgt_pct: float = 50.0
    spread_sl_mult: float = 2.0
    square_off_hhmm: str = "15:15"
    entry_start_hhmm: str = "09:30"
    entry_end_hhmm: str = "15:05"
    enable_direction_flip: bool = False
    use_regime_filter: bool = False
    slippage_bps: float = 5.0
    # FIRST_BREAKOUT_30M fixed defaults (matching server/firstBreakout.js)
    fb_lookback_bars: int = 6
    fb_stop_pts: float = 20.0
    fb_trail_pts: float = 30.0
    fb_max_daily_loss: float = 1500.0


@dataclass
class TradeRecord:
    strategy: str
    profile: str
    signal_kind: str
    structure: str
    direction: str
    entry_time: str
    exit_time: str
    entry_spot: float
    exit_spot: float
    strike_desc: str
    entry_px: float
    exit_px: float
    qty: int
    gross_pnl: float
    fees: float
    net_pnl: float
    mfe_pct: float
    mae_pct: float
    entry_reason: str
    exit_reason: str


@dataclass
class StrategySummary:
    strategy: str
    profile: str
    trades: int
    wins: int
    losses: int
    win_rate_pct: float
    gross_pnl: float
    fees: float
    net_pnl: float
    profit_factor: float
    max_drawdown: float
    avg_pnl: float
    best_trade: float
    worst_trade: float
    trade_log: list[TradeRecord] = field(default_factory=list)
    params_tag: str = ""


def _to_ist(ts_ms: float) -> datetime.datetime:
    return datetime.datetime.fromtimestamp(ts_ms / 1000.0, tz=datetime.timezone.utc).replace(tzinfo=None) + IST_OFFSET


def _parse_hhmm(text: str, fallback: int) -> int:
    try:
        h, m = str(text).strip().split(":")[:2]
        return int(h) * 60 + int(m)
    except Exception:
        return fallback


def _minutes_of_day(dt: datetime.datetime) -> int:
    return dt.hour * 60 + dt.minute


def find_latest_tick_file(date_filter: Optional[str] = None, symbol_filter: Optional[str] = None) -> Optional[Path]:
    if not TICKS_ROOT.exists():
        return None
    dates = sorted([d for d in TICKS_ROOT.iterdir() if d.is_dir()], reverse=True)
    if date_filter:
        dates = [d for d in dates if d.name == date_filter]
    sym_key = symbol_filter.upper().lstrip("^") if symbol_filter else None
    for d in dates:
        files = sorted(d.glob("*.csv"), key=lambda p: p.stat().st_size, reverse=True)
        for f in files:
            if sym_key and sym_key not in f.stem.upper():
                continue
            return f
    return None


def load_ticks(file_path: Path, market_hours_only: bool = True) -> list[Tick]:
    """Load ticks from MarketScope CSV (v1/v2) or JSONL without external deps."""
    rows: list[Tick] = []
    if file_path.suffix.lower() == ".jsonl":
        raw_iter: Any = (json.loads(line) for line in file_path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip())
    else:
        fh = file_path.open("r", encoding="utf-8", errors="replace", newline="")
        raw_iter = list(csv.DictReader(fh))
        fh.close()

    for r in raw_iter:
        try:
            ltp = float(r.get("ltp") or r.get("price") or r.get("close") or 0.0)
            if not math.isfinite(ltp) or ltp <= 0:
                continue
            if r.get("ts_ms"):
                ts_ms = float(r["ts_ms"])
            else:
                iso = str(r.get("ts_iso") or r.get("timestamp") or "").strip().replace("Z", "+00:00")
                dt = datetime.datetime.fromisoformat(iso)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=datetime.timezone.utc)
                ts_ms = dt.timestamp() * 1000.0
            vol = float(r.get("volume") or r.get("last_qty") or 0.0)
            if not math.isfinite(vol) or vol < 0:
                vol = 0.0
            ist_dt = _to_ist(ts_ms)
            if market_hours_only:
                m = _minutes_of_day(ist_dt)
                if m < 9 * 60 + 15 or m > 15 * 60 + 30:
                    continue
            rows.append(Tick(ts_ms=ts_ms, ist_dt=ist_dt, price=ltp, volume=vol))
        except Exception:
            continue

    rows.sort(key=lambda t: t.ts_ms)
    return rows


def simulate_session_ticks(
    scenario: str = "staircase",
    base_price: float = 25200.0,
    seed: int = 20261231,
    step_sec: int = 10,
) -> list[Tick]:
    """Generate a full 09:15–15:30 IST synthetic tick session for testing."""
    rng = random.Random(seed)
    ist_start = datetime.datetime(2026, 12, 31, 9, 15, 0)
    total_sec = (6 * 60 + 15) * 60  # 375 min
    n = total_sec // step_sec
    ticks: list[Tick] = []
    px = base_price
    cum_vol = 100_000.0

    for i in range(n):
        frac = i / max(1, n - 1)
        if scenario == "staircase":
            # Early dip -> impulsive breakout -> shallow pullbacks -> slow grind higher (~+0.8% to +1.3%)
            if frac < 0.08:
                drift, sigma = -0.000018, 0.000085
            elif frac < 0.18:
                drift, sigma = 0.000042, 0.000090
            elif frac < 0.30:
                drift, sigma = -0.000008, 0.000075
            elif frac < 0.65:
                drift, sigma = 0.000008 + 0.000012 * math.sin(frac * 28.0), 0.000072
            else:
                drift, sigma = 0.000004 + 0.000014 * math.cos(frac * 32.0), 0.000076
        elif scenario == "range":
            target = base_price + 35.0 * math.sin(frac * 18.0)
            drift, sigma = (target - px) / px * 0.06, 0.000055
        elif scenario == "reversal":
            if frac < 0.35:
                drift, sigma = 0.000020, 0.000082
            elif frac < 0.48:
                drift, sigma = 0.0, 0.000072
            else:
                drift, sigma = -0.000024, 0.000090
        else:  # trend_down
            drift, sigma = -0.000015, 0.000085

        px = max(100.0, px * math.exp(drift + sigma * rng.gauss(0.0, 1.0)))
        cum_vol += rng.randint(50, 450)
        ist_dt = ist_start + datetime.timedelta(seconds=i * step_sec)
        utc_dt = ist_dt - IST_OFFSET
        ts_ms = utc_dt.replace(tzinfo=datetime.timezone.utc).timestamp() * 1000.0
        ticks.append(Tick(ts_ms=ts_ms, ist_dt=ist_dt, price=round(px, 2), volume=cum_vol))
    return ticks


def build_bars(ticks: list[Tick], bar_minutes: int = 5) -> list[Bar]:
    if not ticks:
        return []
    bucket_ms = max(1, bar_minutes) * 60_000.0
    buckets: dict[int, list[Tick]] = {}
    for t in ticks:
        key = int(t.ts_ms // bucket_ms)
        buckets.setdefault(key, []).append(t)

    bars: list[Bar] = []
    for idx, key in enumerate(sorted(buckets.keys())):
        grp = buckets[key]
        start_ms = key * bucket_ms
        end_ms = start_ms + bucket_ms
        ist_dt = _to_ist(start_ms)
        prices = [t.price for t in grp]
        vol_delta = max(0.0, grp[-1].volume - grp[0].volume) if len(grp) > 1 else 0.0
        bars.append(
            Bar(
                idx=idx,
                start_ms=start_ms,
                end_ms=end_ms,
                time_ist=ist_dt.strftime("%H:%M"),
                open=prices[0],
                high=max(prices),
                low=min(prices),
                close=prices[-1],
                volume=vol_delta,
                ticks=grp,
            )
        )
    return bars


def _ema(values: list[float], period: int) -> float:
    if not values:
        return 0.0
    k = 2.0 / (period + 1.0)
    val = values[0]
    for v in values[1:]:
        val = v * k + val * (1.0 - k)
    return val


def _rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) < 2:
        return 50.0
    window = closes[-(period + 1):]
    gains = 0.0
    losses = 0.0
    for i in range(1, len(window)):
        diff = window[i] - window[i - 1]
        if diff >= 0:
            gains += diff
        else:
            losses -= diff
    if losses <= 1e-12:
        return 100.0 if gains > 0 else 50.0
    rs = gains / losses
    return 100.0 - (100.0 / (1.0 + rs))


def _atr(bars: list[Bar], period: int = 14) -> float:
    if len(bars) < 2:
        return max(1.0, bars[-1].high - bars[-1].low) if bars else 10.0
    trs: list[float] = []
    start = max(1, len(bars) - period)
    for i in range(start, len(bars)):
        b = bars[i]
        pc = bars[i - 1].close
        trs.append(max(b.high - b.low, abs(b.high - pc), abs(b.low - pc)))
    return max(0.5, sum(trs) / len(trs))


def _slope_z(closes: list[float], lookback: int = 8) -> float:
    win = closes[-lookback:]
    if len(win) < 4:
        return 0.0
    n = len(win)
    mx = (n - 1) / 2.0
    my = sum(win) / n
    num = sum((i - mx) * (win[i] - my) for i in range(n))
    den = sum((i - mx) ** 2 for i in range(n))
    slope = num / max(1e-9, den)
    diffs = [abs(win[i] - win[i - 1]) for i in range(1, n)]
    step_std = max(0.5, sum(diffs) / len(diffs))
    return slope / step_std


def _compute_snapshot(bars_so_far: list[Bar], tested_res_prev: bool, params: ReplayParams) -> dict[str, Any]:
    """Build causal (zero look-ahead) intraday market snapshot at the close of bar i."""
    cur = bars_so_far[-1]
    prev = bars_so_far[-2] if len(bars_so_far) >= 2 else cur
    closes = [b.close for b in bars_so_far]
    spot = cur.close
    session_open = bars_so_far[0].open
    chg_pct = ((spot - session_open) / session_open) * 100.0 if session_open > 0 else 0.0

    ema9 = _ema(closes, 9)
    ema20 = _ema(closes, 20)
    rsi = _rsi(closes, 14)
    atr = _atr(bars_so_far, 14)
    atr_pct = (atr / spot) * 100.0 if spot > 0 else 0.0
    kf_z = _slope_z(closes, 8)
    kf_dir = "UP" if kf_z >= 0.25 else ("DOWN" if kf_z <= -0.25 else "WAIT")

    # Session VWAP (falls back to TWAP if volume is missing/flat)
    total_vol = sum(b.volume for b in bars_so_far)
    if total_vol > 0:
        vwap = sum(((b.high + b.low + b.close) / 3.0) * b.volume for b in bars_so_far) / total_vol
        vwap_mode = "VWAP"
    else:
        vwap = sum((b.high + b.low + b.close) / 3.0 for b in bars_so_far) / len(bars_so_far)
        vwap_mode = "TWAP"

    prev_bars = bars_so_far[:-1]
    prev_tot_vol = sum(b.volume for b in prev_bars)
    if prev_bars:
        if prev_tot_vol > 0:
            prev_vwap = sum(((b.high + b.low + b.close) / 3.0) * b.volume for b in prev_bars) / prev_tot_vol
        else:
            prev_vwap = sum((b.high + b.low + b.close) / 3.0 for b in prev_bars) / len(prev_bars)
    else:
        prev_vwap = vwap

    orb_bars_needed = max(1, round(15 / max(1, params.bar_minutes)))
    orb_ready = len(bars_so_far) > orb_bars_needed
    orb_slice = bars_so_far[:orb_bars_needed]
    orb_high = max(b.high for b in orb_slice)
    orb_low = min(b.low for b in orb_slice)
    orb_width_pct = ((orb_high - orb_low) / spot) * 100.0 if spot > 0 else 0.0
    post_orb = bars_so_far[orb_bars_needed:] if orb_ready else []
    post_orb_high = max((b.high for b in post_orb), default=0.0)
    post_orb_low = min((b.low for b in post_orb), default=0.0)

    # Prior resistance / support levels (excluding current bar for clean breakout check)
    prior_window = bars_so_far[-13:-1] if len(bars_so_far) > 2 else bars_so_far
    smoothed_res = max(b.high for b in prior_window)
    sup_price = min(b.low for b in prior_window)
    recent_3 = bars_so_far[-3:]
    recent_6 = bars_so_far[-6:]
    recent_high_3 = max(b.high for b in recent_3)
    recent_low_3 = min(b.low for b in recent_3)
    recent_high_6 = max(b.high for b in recent_6)
    recent_low_6 = min(b.low for b in recent_6)

    tested_res = tested_res_prev or (cur.high >= smoothed_res - max(5.0, params.bo_pts * 0.5))

    # Trend score (-3..+3) matching MarketScope direction style
    score = 0
    if spot > ema9:
        score += 1
    elif spot < ema9:
        score -= 1
    if ema9 > ema20:
        score += 1
    elif ema9 < ema20:
        score -= 1
    if spot > vwap:
        score += 1
    elif spot < vwap:
        score -= 1

    direction = "BULLISH" if score >= 2 else ("BEARISH" if score <= -2 else "FLAT")

    # Market regime classification
    if atr_pct >= 0.45:
        regime = "HIGH_VOL_SHOCK"
    elif ema9 > ema20 and spot > vwap and kf_z >= 0.15:
        regime = "TRENDING_BULL"
    elif ema9 < ema20 and spot < vwap and kf_z <= -0.15:
        regime = "TRENDING_BEAR"
    else:
        regime = "RANGE_BOUND"

    recent_below_vwap_2 = any(b.close <= prev_vwap for b in bars_so_far[-3:-1]) if len(bars_so_far) >= 3 else (prev.close <= prev_vwap)
    recent_above_vwap_2 = any(b.close >= prev_vwap for b in bars_so_far[-3:-1]) if len(bars_so_far) >= 3 else (prev.close >= prev_vwap)

    return {
        "spot": spot,
        "last_open": cur.open,
        "prev_close": session_open,
        "prev_bar_close": prev.close,
        "chg_pct": chg_pct,
        "ema9": ema9,
        "ema20": ema20,
        "rsi": rsi,
        "atr": atr,
        "atr_pct": atr_pct,
        "kf_z": kf_z,
        "kf_dir": kf_dir,
        "vwap": vwap,
        "vwap_mode": vwap_mode,
        "orb_ready": orb_ready,
        "orb_high": orb_high,
        "orb_low": orb_low,
        "orb_width_pct": orb_width_pct,
        "post_orb_high": post_orb_high,
        "post_orb_low": post_orb_low,
        "smoothed_res": smoothed_res,
        "sup_price": sup_price,
        "recent_high_3": recent_high_3,
        "recent_low_3": recent_low_3,
        "recent_high_6": recent_high_6,
        "recent_low_6": recent_low_6,
        "tested_res": tested_res,
        "score": score,
        "direction": direction,
        "regime": regime,
        "recent_below_vwap_2": recent_below_vwap_2,
        "recent_above_vwap_2": recent_above_vwap_2,
    }


def _evaluate_entry(
    strategy: str,
    profile: str,
    snap: dict[str, Any],
    bars_so_far: list[Bar],
    params: ReplayParams,
) -> tuple[Optional[str], str, str]:
    """Return (action, signal_kind, reason) for a single bar close."""
    cur = bars_so_far[-1]
    spot = snap["spot"]
    ema9, ema20, vwap = snap["ema9"], snap["ema20"], snap["vwap"]
    rsi, atr = snap["rsi"], snap["atr"]
    orb_high, orb_low, orb_ready = snap["orb_high"], snap["orb_low"], snap["orb_ready"]
    res, sup = snap["smoothed_res"], snap["sup_price"]
    score, direction, regime = snap["score"], snap["direction"], snap["regime"]
    vwap_lbl = snap["vwap_mode"]

    # Fixed strategy: FIRST_BREAKOUT_30M (server/firstBreakout.js)
    if strategy == "FIRST_BREAKOUT_30M":
        if cur.time_ist < "09:45" or cur.time_ist >= "15:00":
            return None, "NONE", "Outside 09:45-15:00 IST entry window"
        if len(bars_so_far) <= params.fb_lookback_bars:
            return None, "NONE", "Building 30m range"
        prior = bars_so_far[-1 - params.fb_lookback_bars:-1]
        hi30 = max(b.high for b in prior)
        lo30 = min(b.low for b in prior)
        if spot > hi30:
            return "BUY_CE", "FIRST_BREAKOUT_30M_CE", f"{cur.time_ist} close {spot:.2f} > 30m high {hi30:.2f}"
        if spot < lo30:
            return "BUY_PE", "FIRST_BREAKOUT_30M_PE", f"{cur.time_ist} close {spot:.2f} < 30m low {lo30:.2f}"
        return None, "NONE", f"Inside 30m range {lo30:.2f}-{hi30:.2f}"

    prof = AUTO_SWITCH_PROFILES[profile] if strategy == "AUTO_SWITCH_CE_PE" else AUTO_SWITCH_PROFILES["NEUTRAL"]
    bo_buf = params.bo_pts * float(prof["atr_buf_mult"])
    rej_drop = params.rej_pts * float(prof["atr_buf_mult"])
    min_score = max(int(prof["min_score_floor"]), min(3, params.min_score + int(prof["min_score_delta"])))
    rsi_bounce_max = float(prof["rsi_bounce_max"])
    breakdown_score_req = int(prof["breakdown_score_req"])

    # Option Selling strategies
    if strategy == "CREDIT_SPREAD":
        if regime == "HIGH_VOL_SHOCK":
            return None, "NONE", "Blocked in HIGH_VOL_SHOCK"
        if not orb_ready:
            return None, "NONE", "Waiting for 15m ORB"
        if direction == "BEARISH" or (spot < vwap and ema9 < ema20):
            return "SELL_CALL_SPREAD", "BEAR_CALL_SPREAD", f"Bearish {vwap_lbl}/EMA9<EMA20 (spot {spot:.2f} < {vwap:.2f}, score {score})"
        if direction == "BULLISH" or (spot > vwap and ema9 > ema20):
            return "SELL_PUT_SPREAD", "BULL_PUT_SPREAD", f"Bullish {vwap_lbl}/EMA9>EMA20 (spot {spot:.2f} > {vwap:.2f}, score {score})"
        return None, "NONE", "Neutral — no directional credit spread edge"

    if strategy == "IRON_CONDOR_RANGE":
        if regime == "RANGE_BOUND" and snap["kf_dir"] == "WAIT" and orb_ready and snap["orb_width_pct"] <= 0.85:
            return "SELL_IRON_CONDOR", "IRON_CONDOR_RANGE", f"RANGE_BOUND + KF WAIT + calm ORB ({snap['orb_width_pct']:.2f}%)"
        return None, "NONE", f"Skipped (regime={regime}, KF={snap['kf_dir']}, ORB%={snap['orb_width_pct']:.2f}%)"

    # Directional option buying strategies
    can_ce = strategy in ("AUTO_SWITCH_CE_PE", "BREAKOUT_BUY_CE", "REGIME_ADAPTIVE", "ML_META_STRATEGY")
    can_pe = strategy in ("AUTO_SWITCH_CE_PE", "REJECTION_BUY_PE", "REGIME_ADAPTIVE", "ML_META_STRATEGY")

    if (params.use_regime_filter or strategy == "REGIME_ADAPTIVE") and regime == "HIGH_VOL_SHOCK":
        return None, "NONE", "Blocked by HIGH_VOL_SHOCK regime gate"

    # Candidate triggers mirroring engine/trading_decision.py
    breakout_triggered = spot >= (res + bo_buf)
    rejection_triggered = snap["tested_res"] and spot <= (res - rej_drop)
    recent_peak = max(v for v in (snap["post_orb_high"], snap["recent_high_6"], snap["recent_high_3"]) if v > 0)
    peak_drop = max(0.0, recent_peak - spot)
    sharp_top_rej_pe = (
        (snap["tested_res"] or (orb_high > 0 and recent_peak >= orb_high))
        and peak_drop >= max(25.0, rej_drop * 1.5, atr * 1.5)
        and spot < ema9
        and spot < cur.open
        and 28.0 <= rsi <= 62.0
    )

    bull_trend_day = orb_ready and orb_high > 0 and spot > orb_high and spot > vwap
    bear_trend_day = orb_ready and orb_low > 0 and spot < orb_low and spot < vwap
    max_orb_ext = min(65.0, max(35.0, atr * 1.8))
    orb_bo_ce = orb_ready and orb_high > orb_low and spot >= orb_high + bo_buf and (spot - orb_high) <= max_orb_ext and ema9 >= ema20 and spot >= vwap
    orb_bd_pe = orb_ready and orb_high > orb_low and spot <= orb_low - bo_buf and (orb_low - spot) <= max_orb_ext and ema9 <= ema20 and spot <= vwap

    failed_bo_pe = (
        orb_ready
        and snap["post_orb_high"] >= orb_high + bo_buf * 0.75
        and spot <= orb_high - max(3.0, bo_buf * 0.4)
        and spot < ema9
        and spot < cur.open
        and 28.0 <= rsi <= 58.0
    )
    failed_bd_ce = (
        orb_ready
        and snap["post_orb_low"] > 0
        and snap["post_orb_low"] <= orb_low - bo_buf * 0.75
        and spot >= orb_low + max(3.0, bo_buf * 0.4)
        and spot > ema9
        and spot > cur.open
        and 42.0 <= rsi <= 72.0
    )

    max_vwap_ext = min(22.0, max(12.0, atr * 1.1))
    vwap_rec_ce = snap["recent_below_vwap_2"] and spot > vwap and (spot - vwap) <= max_vwap_ext and spot >= ema9 and (spot > cur.open or spot > snap["prev_bar_close"]) and 40.0 <= rsi <= 74.0
    vwap_rej_pe = snap["recent_above_vwap_2"] and spot < vwap and (vwap - spot) <= max_vwap_ext and spot <= ema9 and (spot < cur.open or spot < snap["prev_bar_close"]) and 26.0 <= rsi <= 60.0

    pb_tol = max(4.0, atr * 0.30)
    pb_max_ext = max(25.0, atr * 1.8)
    pullback_ce = bull_trend_day and ema9 > ema20 and snap["recent_low_3"] <= (ema9 + pb_tol) and spot > ema9 and (spot - ema9) <= pb_max_ext and (spot > cur.open or spot > snap["prev_bar_close"]) and 42.0 <= rsi <= 72.0
    pullback_pe = bear_trend_day and ema9 < ema20 and snap["recent_high_3"] >= (ema9 - pb_tol) and spot < ema9 and (ema9 - spot) <= pb_max_ext and (spot < cur.open or spot < snap["prev_bar_close"]) and 28.0 <= rsi <= 58.0
    near_sup = (spot - sup) <= max(6.0, bo_buf * 0.9) and spot >= sup - 3.0

    action: Optional[str] = None
    kind = "NONE"
    reason = "Waiting for clean trigger"

    if can_ce and direction == "BULLISH" and breakout_triggered and score >= min_score:
        action, kind, reason = "BUY_CE", "BREAKOUT", f"Breakout >= {res + bo_buf:.2f} (Res {res:.2f} + {bo_buf:.1f}, score {score})"
    elif can_pe and direction in ("BEARISH", "FLAT") and rejection_triggered:
        action, kind, reason = "BUY_PE", "REJECTION", f"Rejection <= {res - rej_drop:.2f} (tested Res {res:.2f}, drop {rej_drop:.1f})"
    elif can_pe and direction == "BULLISH" and sharp_top_rej_pe:
        action, kind, reason = "BUY_PE", "SHARP_REJECTION_PE", f"Sharp top drop {peak_drop:.1f} pts off {recent_peak:.2f} below EMA9 {ema9:.2f}"
    elif can_ce and orb_bo_ce:
        action, kind, reason = "BUY_CE", "ORB_BREAKOUT_CE", f"15m ORB breakout >= {orb_high + bo_buf:.2f} (above {vwap_lbl} {vwap:.2f})"
    elif can_pe and orb_bd_pe:
        action, kind, reason = "BUY_PE", "ORB_BREAKDOWN_PE", f"15m ORB breakdown <= {orb_low - bo_buf:.2f} (below {vwap_lbl} {vwap:.2f})"
    elif can_pe and failed_bo_pe:
        action, kind, reason = "BUY_PE", "FAILED_BREAKOUT_PE", f"Failed ORB breakout back below {orb_high:.2f} & EMA9"
    elif can_ce and failed_bd_ce:
        action, kind, reason = "BUY_CE", "FAILED_BREAKDOWN_CE", f"Failed ORB breakdown reclaiming {orb_low:.2f} & EMA9"
    elif can_ce and vwap_rec_ce:
        action, kind, reason = "BUY_CE", "VWAP_RECLAIM_CE", f"Reclaimed {vwap_lbl} {vwap:.2f} & EMA9 (RSI {rsi:.1f})"
    elif can_pe and vwap_rej_pe:
        action, kind, reason = "BUY_PE", "VWAP_REJECT_PE", f"Rejected below {vwap_lbl} {vwap:.2f} & EMA9 (RSI {rsi:.1f})"
    elif can_pe and pullback_pe:
        action, kind, reason = "BUY_PE", "PULLBACK_PE", f"Bear-trend pullback rejection at EMA9 {ema9:.2f}"
    elif can_ce and pullback_ce:
        action, kind, reason = "BUY_CE", "PULLBACK_CE", f"Bull-trend pullback bounce at EMA9 {ema9:.2f}"
    elif can_ce and direction == "BULLISH" and score >= min_score and rsi <= 72.0 and spot >= snap["prev_close"] and (spot - ema9) <= max(35.0, atr * 2.5):
        action, kind, reason = "BUY_CE", "TREND_CE", f"Bullish trend (score {score}, {snap['chg_pct']:+.2f}%, RSI {rsi:.1f})"
    elif can_pe and direction == "BEARISH" and score <= -min_score and rsi >= 28.0 and spot < snap["prev_close"] and (ema9 - spot) <= max(35.0, atr * 2.5):
        action, kind, reason = "BUY_PE", "TREND_PE", f"Bearish trend (score {score}, {snap['chg_pct']:+.2f}%, RSI {rsi:.1f})"
    elif can_pe and spot < sup - bo_buf and score <= breakdown_score_req:
        action, kind, reason = "BUY_PE", "BREAKDOWN", f"Support breakdown < {sup - bo_buf:.2f} (score {score})"
    elif can_ce and near_sup and snap["chg_pct"] >= -0.05 and rsi <= rsi_bounce_max:
        action, kind, reason = "BUY_CE", "SUPPORT_BOUNCE", f"Support bounce near {sup:.2f} (RSI {rsi:.1f})"

    if not action:
        return None, "NONE", reason

    # Dead-cat bounce / counter-trend guard matching trading_decision.py
    if action == "BUY_CE" and bear_trend_day and snap["kf_dir"] == "DOWN" and kind not in ("BREAKOUT", "ORB_BREAKOUT_CE", "VWAP_RECLAIM_CE", "FAILED_BREAKDOWN_CE"):
        return None, "NONE", "Blocked counter-trend CE on confirmed bear trend"
    if action == "BUY_PE" and bull_trend_day and snap["kf_dir"] == "UP" and kind not in ("BREAKDOWN", "ORB_BREAKDOWN_PE", "VWAP_REJECT_PE", "FAILED_BREAKOUT_PE", "SHARP_REJECTION_PE"):
        return None, "NONE", "Blocked counter-trend PE on confirmed bull trend"

    # Offline ML meta-label probability proxy for ML_META_STRATEGY (clearly labeled proxy)
    if strategy == "ML_META_STRATEGY":
        z = (
            0.35 * (abs(score) - 1.0)
            + 0.40 * (1.0 if (action == "BUY_CE" and snap["kf_dir"] == "UP") or (action == "BUY_PE" and snap["kf_dir"] == "DOWN") else -0.3)
            + 0.25 * (1.0 if kind in ("PULLBACK_CE", "PULLBACK_PE", "ORB_BREAKOUT_CE", "ORB_BREAKDOWN_PE", "BREAKOUT", "REJECTION") else 0.0)
            - 0.20 * (1.0 if regime == "RANGE_BOUND" else 0.0)
        )
        prob = 1.0 / (1.0 + math.exp(-z))
        if prob < params.meta_min_prob:
            return None, "NONE", f"Blocked by ML meta proxy (p={prob:.2f} < {params.meta_min_prob:.2f})"
        reason = f"{reason} [meta_p≈{prob:.2f}]"

    return action, kind, reason


def _price_structure(action: str, spot: float, params: ReplayParams, strike_step: float) -> tuple[str, str, list[tuple[float, str, int]]]:
    """Return (structure_label, strike_desc, [(strike, 'CE'|'PE', +1 buy / -1 sell)])."""
    if action == "BUY_CE":
        k = select_strike(spot, strike_step, "CE", params.strike_mode)
        return "LONG_CE", f"{int(k)} CE", [(k, "CE", 1)]
    if action == "BUY_PE":
        k = select_strike(spot, strike_step, "PE", params.strike_mode)
        return "LONG_PE", f"{int(k)} PE", [(k, "PE", 1)]
    if action == "SELL_CALL_SPREAD":
        short_k = round((spot + strike_step) / strike_step) * strike_step
        long_k = short_k + params.wing_width
        return "BEAR_CALL_SPREAD", f"-{int(short_k)}CE / +{int(long_k)}CE", [(short_k, "CE", -1), (long_k, "CE", 1)]
    if action == "SELL_PUT_SPREAD":
        short_k = round((spot - strike_step) / strike_step) * strike_step
        long_k = short_k - params.wing_width
        return "BULL_PUT_SPREAD", f"-{int(short_k)}PE / +{int(long_k)}PE", [(short_k, "PE", -1), (long_k, "PE", 1)]
    # SELL_IRON_CONDOR
    sc = round((spot + strike_step * 2) / strike_step) * strike_step
    lc = sc + params.wing_width
    sp = round((spot - strike_step * 2) / strike_step) * strike_step
    lp = sp - params.wing_width
    return "IRON_CONDOR", f"-{int(sp)}/{int(lp)}PE -{int(sc)}/{int(lc)}CE", [(sc, "CE", -1), (lc, "CE", 1), (sp, "PE", -1), (lp, "PE", 1)]


def _mtm_value(legs: list[tuple[float, str, int]], spot: float, dte: float, iv: float) -> float:
    """Per-unit mark-to-market value (+ for debit buyers, - for credit sellers -> net credit)."""
    return sum(side * black_scholes_price(spot, k, opt, days_to_expiry=dte, iv=iv) for k, opt, side in legs)


def _apply_slippage(val: float, is_entry: bool, is_credit: bool, bps: float) -> float:
    s = bps / 10_000.0
    if not is_credit:
        return round(max(0.05, val * (1.0 + s if is_entry else 1.0 - s)), 2)
    return round(val * (1.0 - s if is_entry else 1.0 + s), 2)


def replay_strategy(
    bars: list[Bar],
    strategy: str,
    profile: str,
    params: ReplayParams,
) -> StrategySummary:
    """Replay a single strategy chronologically over bars with tick-level conservative exits."""
    lot_size = infer_lot_size(params.symbol)
    strike_step = infer_strike_step(bars[0].open if bars else 25000.0, params.symbol)
    qty = lot_size * max(1, params.lots)
    sq_min = _parse_hhmm(params.square_off_hhmm, 15 * 60 + 15)
    ent_start = _parse_hhmm(params.entry_start_hhmm, 9 * 60 + 30)
    ent_end = _parse_hhmm(params.entry_end_hhmm, 15 * 60 + 5)

    trades: list[TradeRecord] = []
    pos: Optional[dict[str, Any]] = None
    tested_res = False
    daily_pnl = 0.0

    def close_pos(tick: Tick, exit_reason: str) -> None:
        nonlocal pos, daily_pnl
        if not pos:
            return
        dte_now = max(0.25, params.dte - (tick.ts_ms - bars[0].start_ms) / 86_400_000.0)
        raw_val = _mtm_value(pos["legs"], tick.price, dte_now, params.iv)
        if pos["is_credit"]:
            # Credit spread / iron condor: entry received net credit, exit pays cost to buy back
            exit_cost = _apply_slippage(-raw_val, is_entry=False, is_credit=True, bps=params.slippage_bps)
            unit_pnl = pos["entry_px"] - exit_cost
            exit_px = round(exit_cost, 2)
        else:
            exit_px = _apply_slippage(raw_val, is_entry=False, is_credit=False, bps=params.slippage_bps)
            unit_pnl = exit_px - pos["entry_px"]
        gross = round(unit_pnl * qty, 2)
        leg_count = len(pos["legs"])
        fees = round(
            estimate_fees(max(0.5, abs(pos["entry_px"])), qty) * leg_count
            + estimate_fees(max(0.5, abs(exit_px)), qty) * leg_count,
            2,
        )
        net = round(gross - fees, 2)
        daily_pnl += net
        trades.append(
            TradeRecord(
                strategy=strategy,
                profile=profile,
                signal_kind=pos["signal_kind"],
                structure=pos["structure"],
                direction=pos["direction"],
                entry_time=pos["entry_time"],
                exit_time=tick.ist_dt.strftime("%H:%M:%S"),
                entry_spot=round(pos["entry_spot"], 2),
                exit_spot=round(tick.price, 2),
                strike_desc=pos["strike_desc"],
                entry_px=round(pos["entry_px"], 2),
                exit_px=exit_px,
                qty=qty,
                gross_pnl=gross,
                fees=fees,
                net_pnl=net,
                mfe_pct=round(pos["mfe_pct"], 2),
                mae_pct=round(pos["mae_pct"], 2),
                entry_reason=pos["entry_reason"],
                exit_reason=exit_reason,
            )
        )
        pos = None

    for i, bar in enumerate(bars):
        # 1. Tick-by-tick exit checks inside current bar (conservative: SL before Target!)
        if pos is not None:
            for tick in bar.ticks:
                if pos is None:
                    break
                held_sec = (tick.ts_ms - pos["entry_ms"]) / 1000.0
                dte_now = max(0.25, params.dte - (tick.ts_ms - bars[0].start_ms) / 86_400_000.0)
                raw_val = _mtm_value(pos["legs"], tick.price, dte_now, params.iv)
                if pos["is_credit"]:
                    buyback = -raw_val
                    unit_pnl = pos["entry_px"] - buyback
                    pnl_pct = (unit_pnl / max(1.0, pos["entry_px"])) * 100.0
                else:
                    unit_pnl = raw_val - pos["entry_px"]
                    pnl_pct = (unit_pnl / max(0.5, pos["entry_px"])) * 100.0

                pos["mfe_pct"] = max(pos["mfe_pct"], pnl_pct)
                pos["mae_pct"] = min(pos["mae_pct"], pnl_pct)
                pos["peak_spot"] = max(pos["peak_spot"], tick.price)
                pos["trough_spot"] = min(pos["trough_spot"], tick.price)
                pos["peak_unit_pnl"] = max(pos["peak_unit_pnl"], unit_pnl)

                # Hard square-off
                if _minutes_of_day(tick.ist_dt) >= sq_min:
                    close_pos(tick, f"EOD Square-Off ({params.square_off_hhmm} IST)")
                    break

                if strategy == "FIRST_BREAKOUT_30M":
                    # Fixed spot-point SL & trail from server/firstBreakout.js
                    if pos["direction"] == "CE":
                        stop_lvl = max(pos["entry_spot"] - params.fb_stop_pts, pos["peak_spot"] - params.fb_trail_pts)
                        if tick.price <= stop_lvl:
                            tag = "Trail SL" if stop_lvl > pos["entry_spot"] - params.fb_stop_pts else "Fixed 20pt SL"
                            close_pos(tick, f"{tag} (spot {tick.price:.2f} <= {stop_lvl:.2f})")
                    else:
                        stop_lvl = min(pos["entry_spot"] + params.fb_stop_pts, pos["trough_spot"] + params.fb_trail_pts)
                        if tick.price >= stop_lvl:
                            tag = "Trail SL" if stop_lvl < pos["entry_spot"] + params.fb_stop_pts else "Fixed 20pt SL"
                            close_pos(tick, f"{tag} (spot {tick.price:.2f} >= {stop_lvl:.2f})")
                elif pos["is_credit"]:
                    max_loss_pct = -(params.spread_sl_mult - 1.0) * 100.0
                    if pnl_pct <= max_loss_pct:
                        close_pos(tick, f"Spread SL hit ({pnl_pct:.1f}% <= {max_loss_pct:.0f}%)")
                    elif pnl_pct >= params.spread_tgt_pct:
                        close_pos(tick, f"Spread profit target ({pnl_pct:.1f}% >= {params.spread_tgt_pct:.0f}%)")
                else:
                    # Buyer SL -> Profit-Lock -> Trailing SL -> Target
                    if pnl_pct <= -params.sl_pct:
                        close_pos(tick, f"Hard SL ({pnl_pct:.1f}% <= -{params.sl_pct:.0f}%)")
                    elif (
                        params.profit_lock_drop_pct > 0
                        and pos["mfe_pct"] >= params.profit_lock_arm_pct
                        and pos["peak_unit_pnl"] > 0
                        and unit_pnl <= pos["peak_unit_pnl"] * (1.0 - params.profit_lock_drop_pct / 100.0)
                        and unit_pnl > 0
                        and held_sec >= params.min_hold_sec
                    ):
                        drop_pct = (1.0 - unit_pnl / pos["peak_unit_pnl"]) * 100.0
                        close_pos(tick, f"Profit-lock (dropped {drop_pct:.1f}% from peak +{pos['mfe_pct']:.1f}%)")
                    elif (
                        params.trail_pct > 0
                        and pos["mfe_pct"] >= max(params.trail_pct, 10.0)
                        and raw_val <= pos["entry_px"] * (1.0 + pos["mfe_pct"] / 100.0) * (1.0 - params.trail_pct / 100.0)
                        and held_sec >= params.min_hold_sec
                    ):
                        close_pos(tick, f"Trailing SL ({params.trail_pct:.0f}% off peak +{pos['mfe_pct']:.1f}%)")
                    elif pnl_pct >= params.tgt_pct:
                        close_pos(tick, f"Target hit ({pnl_pct:.1f}% >= +{params.tgt_pct:.0f}%)")

        # 2. Causal signal evaluation at completed bar close
        snap = _compute_snapshot(bars[: i + 1], tested_res, params)
        tested_res = bool(snap["tested_res"])
        bar_min = _minutes_of_day(bar.ticks[-1].ist_dt)

        if pos is not None:
            continue
        if bar_min < ent_start or bar_min >= ent_end or bar_min >= sq_min:
            continue
        if len(trades) >= params.max_trades:
            continue
        if strategy == "FIRST_BREAKOUT_30M" and daily_pnl <= -params.fb_max_daily_loss:
            continue

        action, sig_kind, reason = _evaluate_entry(strategy, profile, snap, bars[: i + 1], params)
        if not action:
            continue

        structure, strike_desc, legs = _price_structure(action, bar.close, params, strike_step)
        is_credit = action.startswith("SELL_")
        dte_now = max(0.25, params.dte - (bar.ticks[-1].ts_ms - bars[0].start_ms) / 86_400_000.0)
        raw_val = _mtm_value(legs, bar.close, dte_now, params.iv)
        entry_px = _apply_slippage(-raw_val if is_credit else raw_val, is_entry=True, is_credit=is_credit, bps=params.slippage_bps)
        direction = "CE" if "CE" in action else ("PE" if "PE" in action else ("CALL_SPREAD" if action == "SELL_CALL_SPREAD" else ("PUT_SPREAD" if action == "SELL_PUT_SPREAD" else "NEUTRAL")))

        pos = {
            "signal_kind": sig_kind,
            "structure": structure,
            "direction": direction,
            "legs": legs,
            "is_credit": is_credit,
            "strike_desc": strike_desc,
            "entry_px": entry_px,
            "entry_spot": bar.close,
            "entry_ms": bar.ticks[-1].ts_ms,
            "entry_time": bar.ticks[-1].ist_dt.strftime("%H:%M:%S"),
            "entry_reason": reason,
            "mfe_pct": 0.0,
            "mae_pct": 0.0,
            "peak_spot": bar.close,
            "trough_spot": bar.close,
            "peak_unit_pnl": 0.0,
        }

    # Force close any open position at session end
    if pos is not None and bars and bars[-1].ticks:
        close_pos(bars[-1].ticks[-1], "Session End Close")

    wins = [t for t in trades if t.net_pnl > 0]
    losses = [t for t in trades if t.net_pnl <= 0]
    gross_total = round(sum(t.gross_pnl for t in trades), 2)
    fees_total = round(sum(t.fees for t in trades), 2)
    net_total = round(sum(t.net_pnl for t in trades), 2)
    win_sum = sum(t.net_pnl for t in wins)
    loss_sum = abs(sum(t.net_pnl for t in losses))
    pf = round(win_sum / loss_sum, 2) if loss_sum > 1e-9 else (99.9 if win_sum > 0 else 0.0)

    equity = 0.0
    peak_eq = 0.0
    max_dd = 0.0
    for t in trades:
        equity += t.net_pnl
        peak_eq = max(peak_eq, equity)
        max_dd = max(max_dd, peak_eq - equity)

    return StrategySummary(
        strategy=strategy,
        profile=profile,
        trades=len(trades),
        wins=len(wins),
        losses=len(losses),
        win_rate_pct=round((len(wins) / len(trades)) * 100.0, 1) if trades else 0.0,
        gross_pnl=gross_total,
        fees=fees_total,
        net_pnl=net_total,
        profit_factor=pf,
        max_drawdown=round(max_dd, 2),
        avg_pnl=round(net_total / len(trades), 2) if trades else 0.0,
        best_trade=round(max((t.net_pnl for t in trades), default=0.0), 2),
        worst_trade=round(min((t.net_pnl for t in trades), default=0.0), 2),
        trade_log=trades,
    )


def _parse_float_grid(raw: Optional[str], fallback: float) -> list[float]:
    if not raw:
        return [fallback]
    vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    return vals or [fallback]


def _print_leaderboard(summaries: list[StrategySummary], title: str) -> None:
    print(f"\n=== {title} ===")
    hdr = f"{'Strategy':<22} {'Profile':<13} {'Trades':>6} {'Win%':>6} {'Gross':>10} {'Fees':>8} {'Net PnL':>10} {'PF':>6} {'MaxDD':>9}"
    print(hdr)
    print("-" * len(hdr))
    for s in sorted(summaries, key=lambda x: x.net_pnl, reverse=True):
        print(
            f"{s.strategy:<22} {s.profile:<13} {s.trades:>6} {s.win_rate_pct:>5.1f}% "
            f"{s.gross_pnl:>10.2f} {s.fees:>8.2f} {s.net_pnl:>10.2f} {s.profit_factor:>6.2f} {s.max_drawdown:>9.2f}"
        )


def _print_trades(summaries: list[StrategySummary]) -> None:
    any_trade = any(s.trade_log for s in summaries)
    if not any_trade:
        print("\nNo trades triggered under the current parameters.")
        return
    print("\n=== Trade-by-Trade Entry / Exit Attribution ===")
    for s in summaries:
        if not s.trade_log:
            continue
        print(f"\n[{s.strategy} · {s.profile}] ({s.trades} trades | Net ₹{s.net_pnl:+.2f})")
        for idx, t in enumerate(s.trade_log, start=1):
            print(
                f"  #{idx} {t.entry_time}->{t.exit_time} | {t.structure} ({t.strike_desc}) | "
                f"Spot {t.entry_spot:.2f}->{t.exit_spot:.2f} | Opt {t.entry_px:.2f}->{t.exit_px:.2f} | "
                f"Net ₹{t.net_pnl:+.2f} (Gross {t.gross_pnl:+.2f}, Fees {t.fees:.2f}) | "
                f"MFE {t.mfe_pct:+.1f}% / MAE {t.mae_pct:+.1f}%"
            )
            print(f"     IN : [{t.signal_kind}] {t.entry_reason}")
            print(f"     OUT: {t.exit_reason}")


def _export_csv(summaries: list[StrategySummary], path: Path) -> None:
    rows = [asdict(t) for s in summaries for t in s.trade_log]
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(TradeRecord.__dataclass_fields__.keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"\nExported {len(rows)} trade rows to {path}")


def _export_json(summaries: list[StrategySummary], meta: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta, "summaries": [asdict(s) for s in summaries]}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Exported JSON report to {path}")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Replay all MarketScope-Next strategies on a saved day tick CSV/JSONL.")
    p.add_argument("--file", type=str, default=None, help="Path to tick CSV/JSONL (defaults to latest file under data/ticks/).")
    p.add_argument("--date", type=str, default=None, help="Date folder under data/ticks/ (YYYY-MM-DD).")
    p.add_argument("--symbol", type=str, default="^NSEI", help="Symbol ticker for lot/strike sizing (default ^NSEI).")
    p.add_argument("--simulate", action="store_true", help="Run on a synthetic 09:15–15:30 IST session instead of a CSV file.")
    p.add_argument("--scenario", default="staircase", choices=["staircase", "range", "reversal", "trend_down"])
    p.add_argument("--bar-min", type=int, default=5, help="Signal bar size in minutes (default 5).")
    p.add_argument("--strategy", default="ALL", help="ALL or comma-separated strategy names.")
    p.add_argument("--profile", default="ALL", help="ALL, CONSERVATIVE, NEUTRAL, or AGGRESSIVE (for AUTO_SWITCH_CE_PE).")
    p.add_argument("--config", type=str, default=None, help="Optional JSON file with ReplayParams overrides.")
    # Tunable parameters
    p.add_argument("--lots", type=int, default=None)
    p.add_argument("--strike-mode", choices=["ATM", "ITM1", "OTM1", "OTM2"], default=None)
    p.add_argument("--iv", type=float, default=None)
    p.add_argument("--dte", type=float, default=None)
    p.add_argument("--sl-pct", type=float, default=None)
    p.add_argument("--tgt-pct", type=float, default=None)
    p.add_argument("--trail-pct", type=float, default=None)
    p.add_argument("--profit-lock-arm-pct", type=float, default=None)
    p.add_argument("--profit-lock-drop-pct", type=float, default=None)
    p.add_argument("--bo-pts", type=float, default=None)
    p.add_argument("--rej-pts", type=float, default=None)
    p.add_argument("--min-score", type=int, default=None)
    p.add_argument("--max-trades", type=int, default=None)
    p.add_argument("--meta-min-prob", type=float, default=None)
    p.add_argument("--wing-width", type=float, default=None)
    p.add_argument("--spread-tgt-pct", type=float, default=None)
    p.add_argument("--spread-sl-mult", type=float, default=None)
    p.add_argument("--slippage-bps", type=float, default=None)
    p.add_argument("--square-off", type=str, default=None)
    p.add_argument("--entry-start", type=str, default=None)
    p.add_argument("--entry-end", type=str, default=None)
    # Parameter sweep grids
    p.add_argument("--grid-sl", type=str, default=None, help="Comma-separated SL%% values for sweep (e.g. 12,18,25).")
    p.add_argument("--grid-tgt", type=str, default=None, help="Comma-separated Target%% values for sweep.")
    p.add_argument("--grid-bo", type=str, default=None, help="Comma-separated breakout buffer pts for sweep.")
    p.add_argument("--grid-profit-lock", type=str, default=None, help="Comma-separated profit-lock drop%% values for sweep.")
    p.add_argument("--top", type=int, default=10, help="Top N rows to display for grid sweep.")
    p.add_argument("--no-trades", action="store_true", help="Hide individual trade log (leaderboard only).")
    p.add_argument("--export-csv", type=str, default=None)
    p.add_argument("--export-json", type=str, default=None)
    p.add_argument("--json-stdout", action="store_true", help="Emit JSON result directly to stdout (for API integration).")
    return p.parse_args(argv)


def _build_params(args: argparse.Namespace) -> ReplayParams:
    params = ReplayParams(symbol=args.symbol.upper().strip(), bar_minutes=max(1, args.bar_min))
    if args.config:
        overrides = json.loads(Path(args.config).read_text(encoding="utf-8"))
        for k, v in overrides.items():
            if hasattr(params, k):
                setattr(params, k, v)
    arg_map = {
        "lots": "lots",
        "strike_mode": "strike_mode",
        "iv": "iv",
        "dte": "dte",
        "sl_pct": "sl_pct",
        "tgt_pct": "tgt_pct",
        "trail_pct": "trail_pct",
        "profit_lock_arm_pct": "profit_lock_arm_pct",
        "profit_lock_drop_pct": "profit_lock_drop_pct",
        "bo_pts": "bo_pts",
        "rej_pts": "rej_pts",
        "min_score": "min_score",
        "max_trades": "max_trades",
        "meta_min_prob": "meta_min_prob",
        "wing_width": "wing_width",
        "spread_tgt_pct": "spread_tgt_pct",
        "spread_sl_mult": "spread_sl_mult",
        "slippage_bps": "slippage_bps",
        "square_off": "square_off_hhmm",
        "entry_start": "entry_start_hhmm",
        "entry_end": "entry_end_hhmm",
    }
    for cli_key, field_key in arg_map.items():
        val = getattr(args, cli_key, None)
        if val is not None:
            setattr(params, field_key, val)
    return params


def _select_runs(strategy_arg: str, profile_arg: str) -> list[tuple[str, str]]:
    want_strats = None if strategy_arg.upper() == "ALL" else {s.strip().upper() for s in strategy_arg.split(",") if s.strip()}
    want_prof = profile_arg.upper().strip()
    runs = []
    for s, p in ALL_STRATEGY_RUNS:
        if want_strats is not None and s not in want_strats:
            continue
        if s == "AUTO_SWITCH_CE_PE" and want_prof != "ALL" and p != want_prof:
            continue
        runs.append((s, p))
    return runs


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    params = _build_params(args)

    def _fail(msg: str) -> int:
        if args.json_stdout:
            print(json.dumps({"ok": False, "error": msg}))
        else:
            print(msg, file=sys.stderr)
        return 1

    if args.simulate:
        ticks = simulate_session_ticks(scenario=args.scenario)
        source_label = f"SIMULATED ({args.scenario})"
    else:
        fp = Path(args.file) if args.file else find_latest_tick_file(args.date, args.symbol)
        if not fp or not fp.exists():
            return _fail("No tick CSV found. Pass --file <path> or --simulate to run on a synthetic session.")
        ticks = load_ticks(fp, market_hours_only=True)
        if not ticks:
            ticks = load_ticks(fp, market_hours_only=False)
        source_label = fp.name

    bars = build_bars(ticks, params.bar_minutes)
    if len(bars) < 3:
        return _fail(f"Not enough bars ({len(bars)}) from {source_label} to replay strategies.")

    runs = _select_runs(args.strategy, args.profile)
    if not runs:
        return _fail("No matching strategies selected.")

    meta = {
        "source": source_label,
        "ticks": len(ticks),
        "bars": len(bars),
        "bar_minutes": params.bar_minutes,
        "start_ist": bars[0].time_ist,
        "end_ist": bars[-1].time_ist,
        "open": round(bars[0].open, 2),
        "close": round(bars[-1].close, 2),
        "high": round(max(b.high for b in bars), 2),
        "low": round(min(b.low for b in bars), 2),
        "params": asdict(params),
    }

    is_sweep = any([args.grid_sl, args.grid_tgt, args.grid_bo, args.grid_profit_lock])
    if is_sweep:
        sls = _parse_float_grid(args.grid_sl, params.sl_pct)
        tgts = _parse_float_grid(args.grid_tgt, params.tgt_pct)
        bos = _parse_float_grid(args.grid_bo, params.bo_pts)
        pls = _parse_float_grid(args.grid_profit_lock, params.profit_lock_drop_pct)
        combos = list(itertools.product(sls, tgts, bos, pls))
        if len(combos) * len(runs) > 300:
            return _fail(f"Parameter grid too large ({len(combos) * len(runs)} runs). Keep total runs <= 300.")
        sweep_results: list[tuple[StrategySummary, str]] = []
        for sl, tgt, bo, pl in combos:
            p = ReplayParams(**asdict(params))
            p.sl_pct, p.tgt_pct, p.bo_pts, p.profit_lock_drop_pct = sl, tgt, bo, pl
            tag = f"SL={sl:g}% TGT={tgt:g}% BO={bo:g} PL={pl:g}%"
            for s_name, prof in runs:
                res = replay_strategy(bars, s_name, prof, p)
                res.params_tag = tag
                sweep_results.append((res, tag))
        sweep_results.sort(key=lambda x: x[0].net_pnl, reverse=True)
        top_n = max(1, min(50, int(args.top or 10)))
        top_items = [r for r, _ in sweep_results[:top_n]]
        if args.json_stdout:
            print(json.dumps({
                "ok": True,
                "mode": "sweep",
                "total_runs": len(sweep_results),
                "meta": meta,
                "summaries": [asdict(r) for r in top_items],
            }))
            return 0
        print(f"Source : {source_label} ({len(ticks)} ticks)")
        print(
            f"Session: {bars[0].time_ist} -> {bars[-1].time_ist} IST ({len(bars)} x {params.bar_minutes}m bars) | "
            f"Spot {bars[0].open:.2f} -> {bars[-1].close:.2f} (H {max(b.high for b in bars):.2f} / L {min(b.low for b in bars):.2f})"
        )
        print(f"\n=== Parameter Sweep Top {top_n} (of {len(sweep_results)} runs) ===")
        hdr = f"{'Strategy':<20} {'Profile':<12} {'Params':<32} {'Tr':>3} {'Win%':>6} {'Net PnL':>10} {'PF':>6} {'MaxDD':>9}"
        print(hdr)
        print("-" * len(hdr))
        for res in top_items:
            print(
                f"{res.strategy:<20} {res.profile:<12} {res.params_tag:<32} {res.trades:>3} "
                f"{res.win_rate_pct:>5.1f}% {res.net_pnl:>10.2f} {res.profit_factor:>6.2f} {res.max_drawdown:>9.2f}"
            )
        if args.export_json:
            _export_json(top_items, {**meta, "sweep": True}, Path(args.export_json))
        return 0

    summaries = [replay_strategy(bars, s_name, prof, params) for s_name, prof in runs]
    if args.json_stdout:
        print(json.dumps({
            "ok": True,
            "mode": "compare",
            "meta": meta,
            "summaries": [asdict(s) for s in summaries],
        }))
        return 0

    print(f"Source : {source_label} ({len(ticks)} ticks)")
    print(
        f"Session: {bars[0].time_ist} -> {bars[-1].time_ist} IST ({len(bars)} x {params.bar_minutes}m bars) | "
        f"Spot {bars[0].open:.2f} -> {bars[-1].close:.2f} (H {max(b.high for b in bars):.2f} / L {min(b.low for b in bars):.2f})"
    )
    print(
        f"Params : SL={params.sl_pct}% TGT={params.tgt_pct}% Trail={params.trail_pct}% "
        f"ProfitLock={params.profit_lock_drop_pct}%@{params.profit_lock_arm_pct}% "
        f"BO={params.bo_pts}pts Rej={params.rej_pts}pts Strike={params.strike_mode} Lots={params.lots} IV={params.iv*100:.1f}%"
    )
    _print_leaderboard(summaries, f"Strategy Comparison ({params.symbol} · {len(bars)} x {params.bar_minutes}m bars)")
    if not args.no_trades:
        _print_trades(summaries)
    if args.export_csv:
        _export_csv(summaries, Path(args.export_csv))
    if args.export_json:
        _export_json(summaries, meta, Path(args.export_json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
