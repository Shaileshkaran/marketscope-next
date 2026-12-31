#!/usr/bin/env python3
"""Adapter converting 5paisa TickRecorder CSVs to the 8-column microstructure CSV schema.

Reads either legacy 12-column or extended 17-column CSVs written by `server/tickRecorder.js`:
    ts_iso,ts_ms,exch,exch_type,token,symbol,ltp,bid,ask,volume,chg_pct,tick_dt
    [,bid_size,ask_size,last_qty,total_bid_qty,total_ask_qty]

Writes the standardized 8-column CSV expected by `engine/microstructure_acd_hawkes.py`:
    timestamp,price,size,bid,ask,bid_size,ask_size,side

Key transformations (pure Python stdlib, strictly causal):
- Deduplicates exact WebSocket reconnect replay rows.
- Computes incremental trade `size`: prefers positive `last_qty`, else reconnect-safe
  `delta_volume = vol - prev_vol` (resets safely when cumulative volume drops).
- Resolves `bid_size` / `ask_size`: prefers top-of-book `bid_size`/`ask_size`, falls back
  to `total_bid_qty`/`total_ask_qty`, and finally neutral `1.0` (tracked in summary stats).
- Infers aggressor `side` (`buy` / `sell`) via the **Lee-Ready algorithm**:
  1. Quote rule: compare `ltp` to `mid = 0.5 * (bid + ask)` when `bid > 0` and `ask > bid`.
  2. Tick rule fallback: compare `ltp` to prior distinct `ltp` (carry forward last direction).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

OUTPUT_HEADER = ["timestamp", "price", "size", "bid", "ask", "bid_size", "ask_size", "side"]


def _opt_float(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        x = float(s)
        return x if math.isfinite(x) else None
    except ValueError:
        return None


def _parse_ts_ms(row: Dict[str, str]) -> Optional[float]:
    ms = _opt_float(row.get("ts_ms"))
    if ms is not None and ms > 0:
        return ms
    iso = str(row.get("ts_iso") or row.get("timestamp") or "").strip().replace("Z", "+00:00")
    if not iso:
        return None
    try:
        dt = datetime.datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp() * 1000.0
    except ValueError:
        return None


def _ms_to_iso(ts_ms: float) -> str:
    return datetime.datetime.fromtimestamp(ts_ms / 1000.0, tz=datetime.timezone.utc).isoformat().replace("+00:00", "Z")


def infer_lee_ready_side(
    ltp: float,
    bid: Optional[float],
    ask: Optional[float],
    prev_distinct_ltp: Optional[float],
    last_side: str,
) -> Tuple[str, str]:
    """Return `(side, rule)` where `side` is 'buy'/'sell' and `rule` is 'quote'/'tick'/'carry'."""
    if bid is not None and ask is not None and bid > 0.0 and ask > bid:
        mid = 0.5 * (bid + ask)
        tol = 1e-9 * max(1.0, mid)
        if ltp > mid + tol:
            return "buy", "quote"
        if ltp < mid - tol:
            return "sell", "quote"
    if prev_distinct_ltp is not None:
        if ltp > prev_distinct_ltp:
            return "buy", "tick"
        if ltp < prev_distinct_ltp:
            return "sell", "tick"
    return last_side, "carry"


def convert_5paisa_csv(
    input_path: Path,
    output_path: Path,
    drop_zero_size: bool = False,
    synthetic_spread_bps: float = 0.0,
) -> Dict[str, Any]:
    """Convert one 5paisa TickRecorder CSV into the 8-column microstructure CSV format."""
    if not input_path.exists():
        return {"ok": False, "error": f"Input file not found: {input_path}"}

    parsed: List[Dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            ltp = _opt_float(r.get("ltp") or r.get("price") or r.get("close"))
            ts_ms = _parse_ts_ms(r)
            if ltp is None or ltp <= 0.0 or ts_ms is None:
                continue
            parsed.append({
                "ts_ms": ts_ms,
                "ts_iso": (r.get("ts_iso") or "").strip() or _ms_to_iso(ts_ms),
                "ltp": ltp,
                "bid": _opt_float(r.get("bid")),
                "ask": _opt_float(r.get("ask")),
                "volume": _opt_float(r.get("volume")),
                "bid_size": _opt_float(r.get("bid_size")),
                "ask_size": _opt_float(r.get("ask_size")),
                "last_qty": _opt_float(r.get("last_qty")),
                "total_bid_qty": _opt_float(r.get("total_bid_qty")),
                "total_ask_qty": _opt_float(r.get("total_ask_qty")),
            })

    if not parsed:
        return {"ok": False, "error": f"No valid ticks found in {input_path.name}."}

    parsed.sort(key=lambda row: row["ts_ms"])

    out_rows: List[List[object]] = []
    prev_sig: Optional[Tuple[Any, ...]] = None
    prev_vol: Optional[float] = None
    prev_ltp: Optional[float] = None
    prev_distinct_ltp: Optional[float] = None
    last_side = "buy"

    dupes_dropped = 0
    zero_size_dropped = 0
    volume_resets = 0
    quote_rule_n = 0
    tick_rule_n = 0
    carry_rule_n = 0
    real_depth_n = 0
    total_depth_n = 0
    neutral_depth_n = 0
    last_qty_used_n = 0

    for row in parsed:
        sig = (row["ts_ms"], row["ltp"], row["bid"], row["ask"], row["volume"], row["bid_size"], row["ask_size"])
        if sig == prev_sig:
            dupes_dropped += 1
            continue
        prev_sig = sig

        ltp = float(row["ltp"])
        bid = row["bid"]
        ask = row["ask"]
        if (bid is None or ask is None or bid <= 0.0 or ask < bid) and synthetic_spread_bps > 0.0:
            half = ltp * (synthetic_spread_bps / 20_000.0)
            bid = round(max(0.05, ltp - half), 2)
            ask = round(ltp + half, 2)
        if bid is None or bid <= 0.0 or ask is None or ask < bid:
            bid = ltp
            ask = ltp

        # Trade size: prefer positive last_qty, else reconnect-safe delta cumulative volume
        vol = row["volume"]
        last_qty = row["last_qty"]
        delta_vol = 0.0
        if vol is not None and vol >= 0.0:
            if prev_vol is None:
                delta_vol = 0.0
            elif vol >= prev_vol:
                delta_vol = vol - prev_vol
            else:
                volume_resets += 1
                delta_vol = vol
            prev_vol = vol

        if last_qty is not None and last_qty > 0.0:
            size = float(last_qty)
            last_qty_used_n += 1
        else:
            size = float(max(0.0, delta_vol))

        if drop_zero_size and size <= 0.0:
            zero_size_dropped += 1
            if prev_ltp is not None and ltp != prev_ltp:
                prev_distinct_ltp = prev_ltp
            prev_ltp = ltp
            continue

        # Quote depth: prefer top-of-book bid_size/ask_size, then total book qty, then neutral 1.0
        bsz = row["bid_size"]
        asz = row["ask_size"]
        if bsz is not None and asz is not None and bsz >= 0.0 and asz >= 0.0 and (bsz + asz) > 0.0:
            out_bsz, out_asz = bsz, asz
            real_depth_n += 1
        else:
            tbsz = row["total_bid_qty"]
            tasz = row["total_ask_qty"]
            if tbsz is not None and tasz is not None and tbsz >= 0.0 and tasz >= 0.0 and (tbsz + tasz) > 0.0:
                out_bsz, out_asz = tbsz, tasz
                total_depth_n += 1
            else:
                out_bsz, out_asz = 1.0, 1.0
                neutral_depth_n += 1

        side, rule = infer_lee_ready_side(ltp, row["bid"], row["ask"], prev_distinct_ltp, last_side)
        if rule == "quote":
            quote_rule_n += 1
        elif rule == "tick":
            tick_rule_n += 1
        else:
            carry_rule_n += 1
        last_side = side

        out_rows.append([
            row["ts_iso"],
            round(ltp, 4),
            round(size, 4),
            round(float(bid), 4),
            round(float(ask), 4),
            round(float(out_bsz), 4),
            round(float(out_asz), 4),
            side,
        ])

        if prev_ltp is not None and ltp != prev_ltp:
            prev_distinct_ltp = prev_ltp
        prev_ltp = ltp

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(OUTPUT_HEADER)
        writer.writerows(out_rows)

    n_out = len(out_rows)
    pct = lambda k: round(100.0 * k / n_out, 2) if n_out else 0.0
    return {
        "ok": True,
        "input_path": str(input_path),
        "output_path": str(output_path),
        "rows_in": len(parsed),
        "rows_out": n_out,
        "dupes_dropped": dupes_dropped,
        "zero_size_dropped": zero_size_dropped,
        "volume_resets": volume_resets,
        "last_qty_used": last_qty_used_n,
        "side_rule_pct": {
            "quote": pct(quote_rule_n),
            "tick": pct(tick_rule_n),
            "carry": pct(carry_rule_n),
        },
        "depth_source_pct": {
            "top_of_book": pct(real_depth_n),
            "total_book": pct(total_depth_n),
            "neutral_fallback": pct(neutral_depth_n),
        },
        "warning": (
            "No bid_size/ask_size present in input CSV; OBI defaults to 0.0 (neutral fallback)."
            if n_out > 0 and real_depth_n == 0 and total_depth_n == 0
            else None
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Convert 5paisa TickRecorder CSV to 8-column microstructure CSV.")
    p.add_argument("--input", required=True, help="Path to 5paisa TickRecorder CSV (12-col or 17-col)")
    p.add_argument("--output", required=True, help="Output path for 8-column CSV")
    p.add_argument("--drop-zero-size", action="store_true", help="Drop zero-delta quote-refresh rows")
    p.add_argument(
        "--synthetic-spread-bps",
        type=float,
        default=0.0,
        help="Optional symmetric spread (bps) only when bid/ask are absent (e.g. cash index spot)",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    res = convert_5paisa_csv(
        input_path=Path(args.input),
        output_path=Path(args.output),
        drop_zero_size=bool(args.drop_zero_size),
        synthetic_spread_bps=float(args.synthetic_spread_bps),
    )
    sys.stdout.write(json.dumps(res, indent=2) + "\n")
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
