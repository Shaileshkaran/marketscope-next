#!/usr/bin/env python3
"""Pre-Entry Intraday Time Machine for NSE F&O (pure stdlib, deterministic).

Inspired by day-trader-skill's trader-timemachine, adapted for Indian NSE
sessions (09:15–15:30 IST, 75 × 5-minute bars), both CE (long spot) and PE
(short spot) option buyer setups, NSE holiday filtering, and intraday theta/chop
risk warnings.

Data resolution order:
  1. Explicit `bars_5m` array in input JSON
  2. Explicit `offline_path` (.json or .json.gz Yahoo v8 chart JSON)
  3. Live Yahoo Finance v8 chart fetch (`range=60d&interval=5m`, query2/query1)
  4. Calibrated synthetic fallback from `engine/labs_baseline_snapshot.json`
     (clearly flagged `data_source="snapshot_fallback"`)

Always checks STOP before TARGET inside every 5m bar (conservative ordering).
Pure advisory/shadow analytics — never places or blocks orders.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import json
import math
import os
import random
import statistics
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from engine.nse_calendar import is_nse_trading_day as nse_is_trading_day
except Exception:  # pragma: no cover - fallback if invoked standalone
    def nse_is_trading_day(d: datetime.date) -> bool:
        return d.weekday() < 5

IST_OFFSET = datetime.timedelta(hours=5, minutes=30)
OPEN_MIN = 9 * 60 + 15     # 09:15 IST
CLOSE_MIN = 15 * 60 + 30   # 15:30 IST
INTERVAL_SEC = 300         # 5-minute bars
SESSION_BARS = 75          # (15:30 - 09:15) / 5m = 75 bars
MIN_SESSIONS = 10
DEFAULT_FLAT_BY_MIN = 15 * 60 + 15  # 15:15 IST square-off
DEFAULT_ENTRY_MIN = 10 * 60 + 15    # 10:15 IST
BAND_Q = (0.05, 0.25, 0.50, 0.75, 0.95)
HOSTS = ("query2", "query1")
UA = "Mozilla/5.0 (compatible; MarketScope-TimeMachine/1.0)"
COIN_FLIP_PTS = 5.0
STRONG_PTS = 15.0
MANY_NEITHER_PCT = 40.0
MIN_NOISE_RISK_PCT = 0.05


def _utc_to_ist(ts_sec: int) -> datetime.datetime:
    return datetime.datetime.fromtimestamp(int(ts_sec), tz=datetime.timezone.utc).replace(tzinfo=None) + IST_OFFSET


def _parse_hhmm(text: Optional[str], fallback_min: int) -> int:
    if not text:
        return fallback_min
    parts = str(text).strip().split(":")
    if len(parts) < 2:
        return fallback_min
    try:
        h, m = int(parts[0]), int(parts[1])
        if 0 <= h <= 23 and 0 <= m <= 59:
            return h * 60 + m
    except ValueError:
        pass
    return fallback_min


def _fmt_hhmm(minutes: int) -> str:
    h, m = divmod(max(0, min(24 * 60 - 1, int(minutes))), 60)
    return f"{h:02d}:{m:02d}"


def _slot_from_minutes(minutes: int) -> Optional[int]:
    if minutes < OPEN_MIN or minutes >= CLOSE_MIN:
        return None
    diff = minutes - OPEN_MIN
    if diff % 5 != 0:
        return None
    slot = diff // 5
    return slot if 0 <= slot < SESSION_BARS else None


def _percentile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(max(0, min(len(sorted_vals) - 1, math.floor(q * len(sorted_vals)))))
    return sorted_vals[idx]


def _load_baseline_sigma_pct() -> float:
    snap_path = ROOT_DIR / "engine" / "labs_baseline_snapshot.json"
    if snap_path.exists():
        try:
            data = json.loads(snap_path.read_text(encoding="utf-8"))
            states = data.get("states") or data.get("hmm", {}).get("states") or []
            sigmas = []
            for s in states:
                val = s.get("sigma_5m_pct")
                if val is not None and float(val) > 0:
                    sigmas.append(float(val))
            if sigmas:
                return max(0.03, min(0.50, statistics.median(sigmas)))
            calm = data.get("calm_sigma_5m_pct")
            hv = data.get("high_vol_sigma_5m_pct")
            if calm and hv:
                return max(0.03, min(0.50, 0.5 * (float(calm) + float(hv))))
        except Exception:
            pass
    return 0.088


def _generate_fallback_sessions(base_spot: float, n_sessions: int = 30, seed: int = 19) -> List[List[Tuple[float, float, float, float]]]:
    """Build deterministic regime-calibrated synthetic 75-bar sessions (clearly labeled)."""
    rng = random.Random(seed + 1009)
    sigma_pct = _load_baseline_sigma_pct() / 100.0
    sessions: List[List[Tuple[float, float, float, float]]] = []
    # Mild U-shaped intraday volatility profile typical of NSE NIFTY
    u_shape = [
        1.45 if s < 6 else (1.25 if s >= 66 else (0.78 if 24 <= s <= 50 else 0.96))
        for s in range(SESSION_BARS)
    ]
    px = max(100.0, float(base_spot or 25000.0))
    for _ in range(n_sessions):
        bars: List[Tuple[float, float, float, float]] = []
        cur = px
        for s in range(SESSION_BARS):
            sig = sigma_pct * u_shape[s]
            ret = rng.gauss(0.0, sig)
            o = cur
            c = max(1.0, o * (1.0 + ret))
            wick_up = abs(rng.gauss(0.0, sig * 0.55))
            wick_dn = abs(rng.gauss(0.0, sig * 0.55))
            h = max(o, c) * (1.0 + wick_up)
            l = min(o, c) * max(0.95, 1.0 - wick_dn)
            bars.append((o, h, l, c))
            cur = c
        sessions.append(bars)
        px = max(100.0, cur * (1.0 + rng.gauss(0.0, sigma_pct * 2.0)))
    return sessions


def _parse_yahoo_chart(payload: Dict[str, Any], as_of_date: Optional[str] = None) -> List[Dict[str, Any]]:
    chart = payload.get("chart") or {}
    results = chart.get("result") or []
    if not results:
        return []
    res = results[0] or {}
    ts_list = res.get("timestamp") or []
    quotes = ((res.get("indicators") or {}).get("quote") or [{}])[0] or {}
    opens = quotes.get("open") or []
    highs = quotes.get("high") or []
    lows = quotes.get("low") or []
    closes = quotes.get("close") or []
    out: List[Dict[str, Any]] = []
    for i, ts in enumerate(ts_list):
        if ts is None or i >= len(closes):
            continue
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        if None in (o, h, l, c):
            continue
        if o <= 0 or h <= 0 or l <= 0 or c <= 0:
            continue
        ist_dt = _utc_to_ist(int(ts))
        if as_of_date and ist_dt.date().isoformat() >= as_of_date:
            continue
        out.append({
            "ts": int(ts),
            "date": ist_dt.date().isoformat(),
            "minute": ist_dt.hour * 60 + ist_dt.minute,
            "open": float(o),
            "high": float(h),
            "low": float(l),
            "close": float(c),
        })
    return out


def _normalize_bars_list(raw_bars: List[Dict[str, Any]], as_of_date: Optional[str] = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for b in raw_bars:
        try:
            o = float(b.get("open", b.get("o", 0)))
            h = float(b.get("high", b.get("h", 0)))
            l = float(b.get("low", b.get("l", 0)))
            c = float(b.get("close", b.get("c", 0)))
            if min(o, h, l, c) <= 0:
                continue
            if "ts" in b and b["ts"] is not None:
                ist_dt = _utc_to_ist(int(b["ts"]))
                d_str = ist_dt.date().isoformat()
                minute = ist_dt.hour * 60 + ist_dt.minute
            elif "datetime" in b or "date" in b:
                txt = str(b.get("datetime") or b.get("date")).strip().replace("Z", "+00:00")
                dt = datetime.datetime.fromisoformat(txt)
                if dt.tzinfo is not None:
                    dt = (dt - dt.utcoffset()).replace(tzinfo=None) + IST_OFFSET
                d_str = dt.date().isoformat()
                minute = dt.hour * 60 + dt.minute
            else:
                continue
            if as_of_date and d_str >= as_of_date:
                continue
            out.append({"date": d_str, "minute": minute, "open": o, "high": h, "low": l, "close": c})
        except Exception:
            continue
    return out


def _fetch_yahoo_chart(symbol: str, timeout: int = 8) -> Optional[Dict[str, Any]]:
    enc = urllib.parse.quote(symbol.upper())
    for host in HOSTS:
        url = f"https://{host}.finance.yahoo.com/v8/finance/chart/{enc}?range=60d&interval=5m"
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", "replace")
                return json.loads(raw)
        except Exception:
            continue
    return None


def _group_full_sessions(bars: List[Dict[str, Any]]) -> List[List[Tuple[float, float, float, float]]]:
    by_day: Dict[str, Dict[int, Tuple[float, float, float, float]]] = {}
    for b in bars:
        slot = _slot_from_minutes(b["minute"])
        if slot is None:
            continue
        d_str = b["date"]
        try:
            d_obj = datetime.date.fromisoformat(d_str)
            if not nse_is_trading_day(d_obj):
                continue
        except ValueError:
            continue
        by_day.setdefault(d_str, {})[slot] = (b["open"], b["high"], b["low"], b["close"])
    sessions: List[List[Tuple[float, float, float, float]]] = []
    for d_str in sorted(by_day.keys()):
        day_map = by_day[d_str]
        if len(day_map) < SESSION_BARS:
            continue
        sessions.append([day_map[s] for s in range(SESSION_BARS)])
    return sessions


def _build_ratio_pool(sessions: List[List[Tuple[float, float, float, float]]]) -> List[List[Tuple[float, float, float, float]]]:
    pool: List[List[Tuple[float, float, float, float]]] = [[] for _ in range(SESSION_BARS)]
    for sess in sessions:
        for slot in range(1, SESSION_BARS):
            prev_close = sess[slot - 1][3]
            if prev_close <= 0:
                continue
            o, h, l, c = sess[slot]
            pool[slot].append((o / prev_close, h / prev_close, l / prev_close, c / prev_close))
    return pool


def _derive_plan_spots(inp: Dict[str, Any]) -> Tuple[str, float, float, float, str]:
    opt_type = str(inp.get("option_type") or "CE").upper()
    if opt_type not in ("CE", "PE"):
        opt_type = "CE"
    entry_spot = float(inp.get("entry_spot") or 0)
    if entry_spot <= 0:
        entry_spot = 25000.0
    sign = 1.0 if opt_type == "CE" else -1.0

    stop_raw = inp.get("stop_spot")
    target_raw = inp.get("target_spot")
    derived_from = "explicit_spot_levels"

    if stop_raw is not None and target_raw is not None:
        stop_spot = float(stop_raw)
        target_spot = float(target_raw)
    else:
        # Derive spot SL/TGT from option SL%/TGT%, premium & |delta|
        delta = max(0.15, min(0.95, abs(float(inp.get("delta") or 0.50))))
        entry_prem = float(inp.get("entry_premium") or 0)
        sl_pct = max(2.0, min(80.0, float(inp.get("stop_loss_pct") or 12.0)))
        tgt_pct = max(5.0, min(200.0, float(inp.get("target_pct") or 24.0)))
        if entry_prem > 0:
            sl_prem_pts = entry_prem * (sl_pct / 100.0)
            tgt_prem_pts = entry_prem * (tgt_pct / 100.0)
            risk_spot = sl_prem_pts / delta
            reward_spot = tgt_prem_pts / delta
            derived_from = "option_delta_mapping"
        else:
            # Default NIFTY 5m intraday risk ~0.22% spot, reward 2R
            risk_spot = entry_spot * 0.0022
            reward_spot = risk_spot * (tgt_pct / sl_pct)
            derived_from = "default_spot_pct"
        stop_spot = entry_spot - sign * risk_spot
        target_spot = entry_spot + sign * reward_spot

    return opt_type, round(entry_spot, 2), round(stop_spot, 2), round(target_spot, 2), derived_from


def _replay_historical_rule(
    sessions: List[List[Tuple[float, float, float, float]]],
    opt_type: str,
    or_bars: int,
    risk_pct: float,
    target_r: float,
    flat_slot: int,
) -> Dict[str, Any]:
    """Re-run an Opening-Range breakout (CE) / breakdown (PE) on past full sessions."""
    is_ce = opt_type == "CE"
    fired = 0
    hits_tgt = 0
    hits_stop = 0
    hits_neither = 0
    r_values: List[float] = []
    for sess in sessions:
        or_slice = sess[:or_bars]
        or_high = max(b[1] for b in or_slice)
        or_low = min(b[2] for b in or_slice)
        entry_slot = None
        entry_px = 0.0
        for s in range(or_bars, flat_slot):
            c = sess[s][3]
            if (is_ce and c > or_high) or ((not is_ce) and c < or_low):
                entry_slot = s
                entry_px = c
                break
        if entry_slot is None or entry_px <= 0:
            continue
        fired += 1
        risk = max(entry_px * 0.0005, entry_px * risk_pct)
        stop_px = entry_px - risk if is_ce else entry_px + risk
        tgt_px = entry_px + risk * target_r if is_ce else entry_px - risk * target_r
        outcome = "neither"
        end_px = sess[min(flat_slot, SESSION_BARS - 1)][3]
        for s in range(entry_slot + 1, min(flat_slot + 1, SESSION_BARS)):
            _, hi, lo, cl = sess[s]
            end_px = cl
            if is_ce:
                if lo <= stop_px:
                    outcome = "stop"
                    break
                if hi >= tgt_px:
                    outcome = "target"
                    break
            else:
                if hi >= stop_px:
                    outcome = "stop"
                    break
                if lo <= tgt_px:
                    outcome = "target"
                    break
        if outcome == "target":
            hits_tgt += 1
            r_values.append(target_r)
        elif outcome == "stop":
            hits_stop += 1
            r_values.append(-1.0)
        else:
            hits_neither += 1
            mv = (end_px - entry_px) if is_ce else (entry_px - end_px)
            r_values.append(mv / risk)

    return {
        "sessions_tested": len(sessions),
        "fired": fired,
        "target_hits": hits_tgt,
        "stop_hits": hits_stop,
        "neither": hits_neither,
        "win_rate_resolved_pct": round(100.0 * hits_tgt / max(1, hits_tgt + hits_stop), 1) if (hits_tgt + hits_stop) > 0 else 0.0,
        "avg_r": round(sum(r_values) / len(r_values), 3) if r_values else 0.0,
    }


def _build_verdict(target_hits: int, stop_hits: int, neither_hits: int, total: int, target_r: float, avg_r: float) -> Dict[str, Any]:
    resolved = target_hits + stop_hits
    breakeven_pct = 100.0 / (1.0 + max(0.01, target_r))
    target_share_pct = (100.0 * target_hits / resolved) if resolved > 0 else 0.0
    gap_pts = target_share_pct - breakeven_pct
    neither_pct = 100.0 * neither_hits / max(1, total)

    if resolved == 0:
        label = "Insufficient resolved paths"
        tone = "neutral"
    elif abs(gap_pts) < COIN_FLIP_PTS:
        label = "Close to a coin flip" if abs(target_r - 1.0) < 0.05 else "Close to break-even"
        tone = "neutral"
    elif gap_pts >= STRONG_PTS:
        label = "Strongly toward the target"
        tone = "bull"
    elif gap_pts >= COIN_FLIP_PTS:
        label = "Leans toward the target"
        tone = "bull"
    elif gap_pts <= -STRONG_PTS:
        label = "Strongly toward the stop"
        tone = "bear"
    else:
        label = "Leans toward the stop"
        tone = "bear"

    notes: List[str] = []
    theta_chop_warning = neither_pct > MANY_NEITHER_PCT
    if theta_chop_warning:
        notes.append(
            f"{neither_pct:.1f}% of replays hit neither SL nor TGT before flat-by — high theta/chop risk for option buyers."
        )
    if avg_r < 0 and gap_pts >= COIN_FLIP_PTS:
        notes.append(f"Average R ({avg_r:+.2f}R) is negative despite target-side lean.")
    elif avg_r > 0 and gap_pts <= -COIN_FLIP_PTS:
        notes.append(f"Average R ({avg_r:+.2f}R) is positive despite stop-side lean.")

    return {
        "label": label,
        "tone": tone,
        "target_share_resolved_pct": round(target_share_pct, 1),
        "breakeven_pct": round(breakeven_pct, 1),
        "edge_pts": round(gap_pts, 1),
        "theta_chop_warning": theta_chop_warning,
        "notes": notes,
    }


def run_time_machine(inp: Dict[str, Any]) -> Dict[str, Any]:
    symbol = str(inp.get("symbol") or "^NSEI").strip().upper()
    opt_type, entry_spot, stop_spot, target_spot, derived_from = _derive_plan_spots(inp)
    is_ce = opt_type == "CE"

    risk_spot = (entry_spot - stop_spot) if is_ce else (stop_spot - entry_spot)
    reward_spot = (target_spot - entry_spot) if is_ce else (entry_spot - target_spot)
    if risk_spot <= 0:
        return {"ok": False, "error": f"Invalid {opt_type} stop_spot ({stop_spot}) relative to entry_spot ({entry_spot})."}
    if reward_spot <= 0:
        return {"ok": False, "error": f"Invalid {opt_type} target_spot ({target_spot}) relative to entry_spot ({entry_spot})."}

    risk_pct_of_spot = (risk_spot / entry_spot) * 100.0
    noise_risk_warning = risk_pct_of_spot < MIN_NOISE_RISK_PCT
    target_r = reward_spot / risk_spot

    replays = max(500, min(20000, int(inp.get("replays") or 5000)))
    window = max(0, min(6, int(inp.get("window") if inp.get("window") is not None else 2)))
    seed = int(inp.get("seed") if inp.get("seed") is not None else 19)
    entry_min = _parse_hhmm(inp.get("entry_time_ist"), DEFAULT_ENTRY_MIN)
    flat_min = _parse_hhmm(inp.get("flat_by_ist"), DEFAULT_FLAT_BY_MIN)
    entry_slot = max(0, min(SESSION_BARS - 3, (max(OPEN_MIN, entry_min) - OPEN_MIN) // 5))
    flat_slot = max(entry_slot + 1, min(SESSION_BARS - 1, (min(CLOSE_MIN - 5, flat_min) - OPEN_MIN) // 5))
    as_of_date = inp.get("as_of_date") or None

    data_source = "yahoo_60d_5m"
    sessions: List[List[Tuple[float, float, float, float]]] = []
    if isinstance(inp.get("bars_5m"), list) and inp["bars_5m"]:
        sessions = _group_full_sessions(_normalize_bars_list(inp["bars_5m"], as_of_date))
        data_source = str(inp.get("bars_source") or "provided_5m")
    elif inp.get("offline_path"):
        p = Path(str(inp["offline_path"]))
        if not p.exists():
            return {"ok": False, "error": f"Offline fixture not found: {p}"}
        opener = gzip.open if p.name.endswith(".gz") else open
        with opener(p, "rt", encoding="utf-8") as fh:
            raw_json = json.load(fh)
        sessions = _group_full_sessions(_parse_yahoo_chart(raw_json, as_of_date))
        data_source = "offline_fixture"
    elif not inp.get("disable_network", False):
        fetched = _fetch_yahoo_chart(symbol)
        if fetched:
            sessions = _group_full_sessions(_parse_yahoo_chart(fetched, as_of_date))
            data_source = "yahoo_60d_5m"

    is_simulated_fallback = False
    if len(sessions) < MIN_SESSIONS:
        sessions = _generate_fallback_sessions(entry_spot, n_sessions=30, seed=seed)
        data_source = "snapshot_fallback"
        is_simulated_fallback = True

    pool = _build_ratio_pool(sessions)
    # Fallback safeguard for any empty bar slot
    all_ratios = [r for slot_list in pool for r in slot_list]
    if not all_ratios:
        return {"ok": False, "error": "Insufficient intraday 5m bar ratios to run Time Machine."}

    rng = random.Random(seed)
    steps = flat_slot - entry_slot
    sample_stride = max(1, math.ceil(steps / 18))
    sample_indices = list(range(sample_stride, steps + 1, sample_stride))
    if not sample_indices or sample_indices[-1] != steps:
        sample_indices.append(steps)

    # Record subset of paths for fan chart bands (keeps runtime fast & memory small)
    band_limit = min(replays, 1500)
    band_cols: Dict[int, List[float]] = {idx: [] for idx in sample_indices}

    target_hits = 0
    stop_hits = 0
    neither_hits = 0
    green_hits = 0
    r_sum = 0.0
    end_spots: List[float] = []

    for r_idx in range(replays):
        cur = entry_spot
        outcome = "neither"
        record_band = r_idx < band_limit
        sample_ptr = 0
        for step in range(1, steps + 1):
            slot = entry_slot + step
            j_lo = max(1, slot - window)
            j_hi = min(SESSION_BARS - 1, slot + window)
            j = rng.randint(j_lo, j_hi)
            slot_pool = pool[j] if pool[j] else all_ratios
            _, h_r, l_r, c_r = rng.choice(slot_pool)
            hi = cur * h_r
            lo = cur * l_r
            cur = cur * c_r
            if outcome == "neither":
                # Conservative rule: always test STOP before TARGET inside the same bar
                if is_ce:
                    if lo <= stop_spot:
                        outcome = "stop"
                    elif hi >= target_spot:
                        outcome = "target"
                else:
                    if hi >= stop_spot:
                        outcome = "stop"
                    elif lo <= target_spot:
                        outcome = "target"
            if record_band and sample_ptr < len(sample_indices) and step == sample_indices[sample_ptr]:
                band_cols[step].append(cur)
                sample_ptr += 1

        if outcome == "target":
            target_hits += 1
            green_hits += 1
            r_sum += target_r
        elif outcome == "stop":
            stop_hits += 1
            r_sum -= 1.0
        else:
            neither_hits += 1
            mv = (cur - entry_spot) if is_ce else (entry_spot - cur)
            if mv > 0:
                green_hits += 1
            r_sum += mv / risk_spot
        end_spots.append(cur)

    end_spots.sort()
    avg_r = r_sum / replays
    verdict = _build_verdict(target_hits, stop_hits, neither_hits, replays, target_r, avg_r)

    fan_chart: List[Dict[str, Any]] = [{
        "time_ist": _fmt_hhmm(OPEN_MIN + entry_slot * 5),
        "p05": round(entry_spot, 2),
        "p25": round(entry_spot, 2),
        "p50": round(entry_spot, 2),
        "p75": round(entry_spot, 2),
        "p95": round(entry_spot, 2),
    }]
    for step in sample_indices:
        col = sorted(band_cols[step])
        fan_chart.append({
            "time_ist": _fmt_hhmm(OPEN_MIN + (entry_slot + step) * 5),
            "p05": round(_percentile(col, BAND_Q[0]), 2),
            "p25": round(_percentile(col, BAND_Q[1]), 2),
            "p50": round(_percentile(col, BAND_Q[2]), 2),
            "p75": round(_percentile(col, BAND_Q[3]), 2),
            "p95": round(_percentile(col, BAND_Q[4]), 2),
        })

    theta_drag_rs = 0.0
    if inp.get("theta_per_day"):
        hrs_left = max(0.0, (flat_slot - entry_slot) * 5.0 / 60.0)
        theta_drag_rs = round(abs(float(inp["theta_per_day"])) * (hrs_left / 6.25), 2)

    hist = _replay_historical_rule(
        sessions,
        opt_type=opt_type,
        or_bars=max(1, min(6, int(inp.get("or_bars") or 3))),
        risk_pct=risk_spot / entry_spot,
        target_r=target_r,
        flat_slot=flat_slot,
    )

    return {
        "ok": True,
        "shadow_only": True,
        "symbol": symbol,
        "option_type": opt_type,
        "data_source": data_source,
        "is_simulated_fallback": is_simulated_fallback,
        "sessions_used": len(sessions),
        "replays": replays,
        "window_slots": window,
        "seed": seed,
        "plan": {
            "entry_spot": entry_spot,
            "stop_spot": stop_spot,
            "target_spot": target_spot,
            "risk_spot_pts": round(risk_spot, 2),
            "reward_spot_pts": round(reward_spot, 2),
            "risk_pct_of_spot": round(risk_pct_of_spot, 3),
            "target_r": round(target_r, 2),
            "derived_from": derived_from,
            "entry_time_ist": _fmt_hhmm(OPEN_MIN + entry_slot * 5),
            "flat_by_ist": _fmt_hhmm(OPEN_MIN + flat_slot * 5),
            "est_theta_drag_pts": theta_drag_rs,
            "noise_risk_warning": noise_risk_warning,
        },
        "outcomes": {
            "target_first_pct": round(100.0 * target_hits / replays, 1),
            "stop_first_pct": round(100.0 * stop_hits / replays, 1),
            "neither_pct": round(100.0 * neither_hits / replays, 1),
            "green_pct": round(100.0 * green_hits / replays, 1),
            "avg_r": round(avg_r, 3),
            "median_end_spot": round(_percentile(end_spots, 0.50), 2),
            "p05_end_spot": round(_percentile(end_spots, 0.05), 2),
            "p95_end_spot": round(_percentile(end_spots, 0.95), 2),
        },
        "verdict": verdict,
        "historical_orb_replay": hist,
        "fan_chart": fan_chart,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-Entry NSE 5m Time Machine (JSON I/O)")
    parser.add_argument("--stdin", action="store_true", help="Read JSON payload from stdin")
    parser.add_argument("--symbol", default="^NSEI")
    parser.add_argument("--option-type", default="CE")
    parser.add_argument("--entry-spot", type=float, default=25000.0)
    parser.add_argument("--stop-spot", type=float, default=None)
    parser.add_argument("--target-spot", type=float, default=None)
    parser.add_argument("--replays", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--offline", default=None)
    parser.add_argument("--disable-network", action="store_true")
    args = parser.parse_args(argv)

    if args.stdin:
        raw = sys.stdin.read().strip()
        inp = json.loads(raw) if raw else {}
    else:
        inp = {
            "symbol": args.symbol,
            "option_type": args.option_type,
            "entry_spot": args.entry_spot,
            "stop_spot": args.stop_spot,
            "target_spot": args.target_spot,
            "replays": args.replays,
            "seed": args.seed,
            "offline_path": args.offline,
            "disable_network": args.disable_network,
        }
    out = run_time_machine(inp)
    print(json.dumps(out))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
