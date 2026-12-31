"""Activity-based bar builders (tick, volume, range, time) for 5paisa tick streams."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from engine.tick_dl.config import BarConfig
from engine.tick_dl.dataset_5paisa import TickRow


@dataclass
class Bar:
    ts_start_ms: float
    ts_end_ms: float
    day_key: str
    open: float
    high: float
    low: float
    close: float
    volume_delta: float
    vwap: float
    tick_count: int
    duration_ms: float
    avg_spread: float
    micro_skew: float
    last_bid: float
    last_ask: float
    aux: Dict[str, float] = field(default_factory=dict)


def _effective_volume_delta(prev_vol: Optional[float], cur_vol: float) -> float:
    if prev_vol is None:
        return 0.0
    if cur_vol >= prev_vol:
        return cur_vol - prev_vol
    # Counter reset (e.g., feed reconnect) — never emit negative volume
    return max(0.0, cur_vol)


def _spread_and_skew(row: TickRow) -> tuple[float, float]:
    bid, ask, ltp = row.bid, row.ask, row.ltp
    if bid > 0 and ask > bid:
        spr = ask - bid
        mid = 0.5 * (bid + ask)
        skew = max(-1.0, min(1.0, (ltp - mid) / (0.5 * spr)))
        return spr, skew
    # Fall back to ATM CE/PE combined spread when spot index has no live order book
    ce_b, ce_a = row.aux.get("ce_bid", 0.0), row.aux.get("ce_ask", 0.0)
    pe_b, pe_a = row.aux.get("pe_bid", 0.0), row.aux.get("pe_ask", 0.0)
    if ce_b > 0 and ce_a > ce_b and pe_b > 0 and pe_a > pe_b:
        spr = 0.5 * ((ce_a - ce_b) + (pe_a - pe_b))
        ce_mid = 0.5 * (ce_b + ce_a)
        pe_mid = 0.5 * (pe_b + pe_a)
        ce_sk = (row.aux.get("ce_ltp", ce_mid) - ce_mid) / max(1e-6, 0.5 * (ce_a - ce_b))
        pe_sk = (row.aux.get("pe_ltp", pe_mid) - pe_mid) / max(1e-6, 0.5 * (pe_a - pe_b))
        return spr, max(-1.0, min(1.0, 0.5 * (ce_sk - pe_sk)))
    return 0.0, 0.0


def _finalize_bar(
    buf: List[TickRow],
    vol_deltas: List[float],
    spreads: List[float],
    skews: List[float],
) -> Bar:
    first, last = buf[0], buf[-1]
    prices = [t.ltp for t in buf]
    total_vd = sum(vol_deltas)
    if total_vd > 0.0:
        vwap = sum(t.ltp * vd for t, vd in zip(buf, vol_deltas)) / total_vd
    else:
        vwap = sum(prices) / len(prices)

    n = len(buf)
    return Bar(
        ts_start_ms=first.ts_ms,
        ts_end_ms=last.ts_ms,
        day_key=last.day_key,
        open=first.ltp,
        high=max(prices),
        low=min(prices),
        close=last.ltp,
        volume_delta=total_vd,
        vwap=vwap,
        tick_count=n,
        duration_ms=max(1.0, last.ts_ms - first.ts_ms),
        avg_spread=sum(spreads) / n,
        micro_skew=sum(skews) / n,
        last_bid=last.bid,
        last_ask=last.ask,
        aux=dict(last.aux),
    )


def build_bars_for_day(ticks: Sequence[TickRow], cfg: BarConfig) -> List[Bar]:
    """Aggregate one trading day's ticks into activity- or clock-based bars."""
    if not ticks:
        return []

    bar_type = cfg.bar_type.lower().strip()
    bars: List[Bar] = []

    buf: List[TickRow] = []
    vol_deltas: List[float] = []
    spreads: List[float] = []
    skews: List[float] = []
    bar_hi = 0.0
    bar_lo = 0.0
    cum_bar_vol = 0.0
    prev_vol: Optional[float] = None
    time_bucket: Optional[int] = None
    time_ms = max(1, cfg.time_sec) * 1000.0

    for row in ticks:
        # Use futures volume delta when spot volume is absent
        raw_vol = row.volume if row.volume > 0 else row.aux.get("fut_vol", 0.0)
        vd = _effective_volume_delta(prev_vol, raw_vol)
        prev_vol = raw_vol
        spr, sk = _spread_and_skew(row)

        if bar_type == "time":
            bk = int(row.ts_ms // time_ms)
            if time_bucket is not None and bk != time_bucket and buf:
                bars.append(_finalize_bar(buf, vol_deltas, spreads, skews))
                buf, vol_deltas, spreads, skews = [], [], [], []
                cum_bar_vol = 0.0
            time_bucket = bk

        buf.append(row)
        vol_deltas.append(vd)
        spreads.append(spr)
        skews.append(sk)
        cum_bar_vol += vd

        if len(buf) == 1:
            bar_hi = row.ltp
            bar_lo = row.ltp
        else:
            if row.ltp > bar_hi:
                bar_hi = row.ltp
            if row.ltp < bar_lo:
                bar_lo = row.ltp

        should_close = False
        if bar_type == "tick" and len(buf) >= max(2, cfg.ticks_per_bar):
            should_close = True
        elif bar_type == "volume" and cum_bar_vol >= max(1.0, cfg.volume_per_bar):
            should_close = True
        elif bar_type == "range" and (bar_hi - bar_lo) >= max(0.05, cfg.range_pts):
            should_close = True

        if should_close:
            bars.append(_finalize_bar(buf, vol_deltas, spreads, skews))
            buf, vol_deltas, spreads, skews = [], [], [], []
            cum_bar_vol = 0.0

    if buf and len(buf) >= 2:
        bars.append(_finalize_bar(buf, vol_deltas, spreads, skews))
    return bars


def build_bars_by_day(
    sessions: Dict[str, List[TickRow]],
    cfg: BarConfig,
) -> Dict[str, List[Bar]]:
    """Build bars for every trading day, skipping days with too few bars."""
    out: Dict[str, List[Bar]] = {}
    for day_key in sorted(sessions.keys()):
        day_bars = build_bars_for_day(sessions[day_key], cfg)
        if len(day_bars) >= cfg.min_bars_per_day:
            out[day_key] = day_bars
    return out
