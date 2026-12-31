"""5paisa tick CSV dataset loader, cross-asset as-of join, and demo generator.

Matches the exact 12-column schema emitted by `server/tickRecorder.js`:
    ts_iso,ts_ms,exch,exch_type,token,symbol,ltp,bid,ask,volume,chg_pct,tick_dt
"""

from __future__ import annotations

import csv
import datetime
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

IST_OFFSET = datetime.timedelta(hours=5, minutes=30)
CSV_HEADER = [
    "ts_iso",
    "ts_ms",
    "exch",
    "exch_type",
    "token",
    "symbol",
    "ltp",
    "bid",
    "ask",
    "volume",
    "chg_pct",
    "tick_dt",
]


@dataclass
class TickRow:
    ts_ms: float
    symbol: str
    ltp: float
    day_key: str
    bid: float = 0.0
    ask: float = 0.0
    volume: float = 0.0
    chg_pct: float = 0.0
    tick_dt: float = 0.0
    exch: str = "N"
    exch_type: str = "D"
    token: str = ""
    aux: Dict[str, float] = field(default_factory=dict)


def _safe_float(val: object, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        x = float(val)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _parse_ts_ms(row: Dict[str, str]) -> Optional[float]:
    raw_ms = row.get("ts_ms")
    if raw_ms not in (None, ""):
        v = _safe_float(raw_ms, -1.0)
        if v > 0:
            return v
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


def read_5paisa_tick_csv(path: Path, day_key: Optional[str] = None) -> List[TickRow]:
    """Read a single 5paisa TickRecorder CSV file sorted by timestamp."""
    if not path.exists():
        return []
    inferred_day = day_key or path.parent.name
    rows: List[TickRow] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            ltp = _safe_float(r.get("ltp") or r.get("price") or r.get("close"), 0.0)
            if ltp <= 0.0:
                continue
            ts_ms = _parse_ts_ms(r)
            if ts_ms is None:
                continue
            rows.append(
                TickRow(
                    ts_ms=ts_ms,
                    symbol=str(r.get("symbol") or path.stem),
                    ltp=ltp,
                    day_key=inferred_day,
                    bid=_safe_float(r.get("bid"), 0.0),
                    ask=_safe_float(r.get("ask"), 0.0),
                    volume=_safe_float(r.get("volume"), 0.0),
                    chg_pct=_safe_float(r.get("chg_pct"), 0.0),
                    tick_dt=_safe_float(r.get("tick_dt"), 0.0),
                    exch=str(r.get("exch") or "N"),
                    exch_type=str(r.get("exch_type") or "D"),
                    token=str(r.get("token") or ""),
                )
            )
    rows.sort(key=lambda t: t.ts_ms)
    # Deduplicate exact (ts_ms, ltp, volume) replays emitted during WS reconnects
    deduped: List[TickRow] = []
    prev_sig: Optional[Tuple[float, float, float]] = None
    for t in rows:
        sig = (t.ts_ms, t.ltp, t.volume)
        if sig != prev_sig:
            deduped.append(t)
            prev_sig = sig
    return deduped


def _pick_symbol_file(day_dir: Path, spot_symbol: str, pattern: Optional[str]) -> Optional[Path]:
    if not pattern:
        return None
    target = pattern.upper()
    candidates = sorted(
        p for p in day_dir.glob("*.csv") if p.stem.upper() != spot_symbol.upper() and target in p.stem.upper()
    )
    return candidates[0] if candidates else None


def _asof_join(
    primary: List[TickRow],
    secondary: Sequence[TickRow],
    prefix: str,
    tolerance_ms: int,
) -> None:
    """In-place backward as-of join (zero look-ahead: only uses ticks with ts <= primary.ts)."""
    if not secondary:
        return
    j = 0
    n_sec = len(secondary)
    for row in primary:
        while j + 1 < n_sec and secondary[j + 1].ts_ms <= row.ts_ms:
            j += 1
        sec = secondary[j]
        if sec.ts_ms <= row.ts_ms and (row.ts_ms - sec.ts_ms) <= tolerance_ms:
            row.aux[f"{prefix}_ltp"] = sec.ltp
            row.aux[f"{prefix}_bid"] = sec.bid
            row.aux[f"{prefix}_ask"] = sec.ask
            row.aux[f"{prefix}_vol"] = sec.volume


def load_5paisa_sessions(
    ticks_root: Path,
    spot_symbol: str = "NSEI",
    ce_pattern: Optional[str] = "CE",
    pe_pattern: Optional[str] = "PE",
    fut_pattern: Optional[str] = "FUT",
    asof_tolerance_ms: int = 5_000,
    days: Optional[Sequence[str]] = None,
) -> Dict[str, List[TickRow]]:
    """Load daily IST session folders under `data/ticks/YYYY-MM-DD/`."""
    sessions: Dict[str, List[TickRow]] = {}
    if not ticks_root.exists():
        return sessions

    day_filter = set(days) if days else None
    for day_dir in sorted(p for p in ticks_root.iterdir() if p.is_dir()):
        day_key = day_dir.name
        if day_filter is not None and day_key not in day_filter:
            continue

        spot_file = day_dir / f"{spot_symbol}.csv"
        if not spot_file.exists():
            # Fallback to fuzzy match (e.g., NIFTY_50.csv or ^NSEI stripped name)
            matches = [
                p for p in sorted(day_dir.glob("*.csv")) if spot_symbol.upper() in p.stem.upper()
            ]
            if not matches:
                continue
            spot_file = matches[0]

        spot_rows = read_5paisa_tick_csv(spot_file, day_key=day_key)
        if not spot_rows:
            continue

        ce_file = _pick_symbol_file(day_dir, spot_file.stem, ce_pattern)
        pe_file = _pick_symbol_file(day_dir, spot_file.stem, pe_pattern)
        fut_file = _pick_symbol_file(day_dir, spot_file.stem, fut_pattern)

        if ce_file:
            _asof_join(spot_rows, read_5paisa_tick_csv(ce_file, day_key), "ce", asof_tolerance_ms)
        if pe_file:
            _asof_join(spot_rows, read_5paisa_tick_csv(pe_file, day_key), "pe", asof_tolerance_ms)
        if fut_file:
            _asof_join(spot_rows, read_5paisa_tick_csv(fut_file, day_key), "fut", asof_tolerance_ms)

        sessions[day_key] = spot_rows
    return sessions


def _write_csv(path: Path, rows: List[List[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_HEADER)
        w.writerows(rows)


def generate_synthetic_5paisa_sessions(
    output_root: Path,
    num_days: int = 18,
    ticks_per_day: int = 1_200,
    seed: int = 42,
    start_date: str = "2026-11-02",
) -> List[str]:
    """Generate realistic multi-day 5paisa CSVs (spot + ATM CE/PE + FUT) for offline testing."""
    rng = random.Random(seed)
    base_date = datetime.date.fromisoformat(start_date)
    spot = 24_800.0
    created_days: List[str] = []

    cur_date = base_date
    while len(created_days) < num_days:
        if cur_date.weekday() >= 5:
            cur_date += datetime.timedelta(days=1)
            continue
        day_key = cur_date.isoformat()
        created_days.append(day_key)
        day_dir = output_root / day_key

        # 09:15:00 IST == 03:45:00 UTC
        start_utc = datetime.datetime(cur_date.year, cur_date.month, cur_date.day, 3, 45, 0, tzinfo=datetime.timezone.utc)
        ts_ms = start_utc.timestamp() * 1000.0

        day_open = spot
        atm_strike = round(day_open / 50.0) * 50
        ce_ltp = 155.0 + rng.uniform(-12.0, 12.0)
        pe_ltp = 150.0 + rng.uniform(-12.0, 12.0)
        fut_basis = rng.uniform(25.0, 65.0)
        ce_vol = 50_000.0
        pe_vol = 48_000.0
        fut_vol = 12_000.0
        spot_vol = 0.0

        spot_rows: List[List[object]] = []
        ce_rows: List[List[object]] = []
        pe_rows: List[List[object]] = []
        fut_rows: List[List[object]] = []

        # Piecewise intraday regime schedule: open drive -> chop -> trend/reversal -> close
        trend_sign = rng.choice([-1.0, 1.0])
        for i in range(ticks_per_day):
            frac = i / max(1, ticks_per_day - 1)
            if frac < 0.2:
                drift = 0.000018 * trend_sign
                sigma = 0.00028
                dt_ms = rng.uniform(1_200, 3_500)
                v_mult = 2.1
            elif frac < 0.6:
                drift = -0.000004 * (spot - day_open) / max(1.0, day_open)
                sigma = 0.00014
                dt_ms = rng.uniform(3_000, 8_000)
                v_mult = 0.8
            elif frac < 0.85:
                drift = -0.000020 * trend_sign if (i // 300) % 2 == 0 else 0.000022 * trend_sign
                sigma = 0.00026
                dt_ms = rng.uniform(1_500, 4_500)
                v_mult = 1.7
            else:
                drift = 0.000010 * trend_sign
                sigma = 0.00032
                dt_ms = rng.uniform(1_000, 3_000)
                v_mult = 2.4

            ret = drift + rng.gauss(0.0, sigma)
            d_spot = spot * (math.exp(ret) - 1.0)
            spot += d_spot
            ts_ms += dt_ms
            iso = datetime.datetime.fromtimestamp(ts_ms / 1000.0, tz=datetime.timezone.utc).isoformat().replace("+00:00", "Z")
            chg_pct = ((spot - day_open) / day_open) * 100.0

            # Option deltas + slight lead-lag noise + realistic bid/ask spread
            ce_ltp = max(5.0, ce_ltp + 0.52 * d_spot - 0.004 + rng.gauss(0.0, 0.22))
            pe_ltp = max(5.0, pe_ltp - 0.48 * d_spot - 0.004 + rng.gauss(0.0, 0.22))
            fut_basis += rng.gauss(0.0, 0.35) - 0.01 * (fut_basis - 45.0)
            fut_ltp = spot + fut_basis

            ce_spr = rng.uniform(0.10, 0.45)
            pe_spr = rng.uniform(0.10, 0.45)
            fut_spr = rng.uniform(0.50, 1.50)

            ce_vol += rng.uniform(120, 900) * v_mult
            pe_vol += rng.uniform(120, 900) * v_mult
            fut_vol += rng.uniform(50, 420) * v_mult
            spot_vol += rng.uniform(200, 1100) * v_mult

            spot_rows.append([iso, int(ts_ms), "N", "C", "999920000", "NSEI", round(spot, 2), "", "", int(spot_vol), round(chg_pct, 3), round(dt_ms / 1000.0, 3)])
            ce_rows.append([iso, int(ts_ms), "N", "D", "51001", f"NIFTY_{atm_strike}_CE", round(ce_ltp, 2), round(max(0.05, ce_ltp - ce_spr / 2), 2), round(ce_ltp + ce_spr / 2, 2), int(ce_vol), round(chg_pct * 2.1, 3), round(dt_ms / 1000.0, 3)])
            pe_rows.append([iso, int(ts_ms), "N", "D", "51002", f"NIFTY_{atm_strike}_PE", round(pe_ltp, 2), round(max(0.05, pe_ltp - pe_spr / 2), 2), round(pe_ltp + pe_spr / 2, 2), int(pe_vol), round(-chg_pct * 2.0, 3), round(dt_ms / 1000.0, 3)])
            fut_rows.append([iso, int(ts_ms), "N", "D", "51000", "NIFTY_FUT", round(fut_ltp, 2), round(fut_ltp - fut_spr / 2, 2), round(fut_ltp + fut_spr / 2, 2), int(fut_vol), round(chg_pct, 3), round(dt_ms / 1000.0, 3)])

        _write_csv(day_dir / "NSEI.csv", spot_rows)
        _write_csv(day_dir / f"NIFTY_{atm_strike}_CE.csv", ce_rows)
        _write_csv(day_dir / f"NIFTY_{atm_strike}_PE.csv", pe_rows)
        _write_csv(day_dir / "NIFTY_FUT.csv", fut_rows)
        cur_date += datetime.timedelta(days=1)

    return created_days
