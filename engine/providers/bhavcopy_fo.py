#!/usr/bin/env python3
"""Official NSE UDiFF F&O Bhavcopy downloader, parser & local Black-Scholes IV calculator.

Downloads the daily NSE F&O Bhavcopy archive once per trading day into
`data/bhavcopy/fo_YYYYMMDD.csv.gz` (retaining the last 30 trading days) and
builds normalized EOD option chains for NIFTY, BANKNIFTY, and NSE F&O stocks
at ₹0/month with zero broker tokens required.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import os
import re
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BHAVCOPY_DIR = ROOT_DIR / "data" / "bhavcopy"
MAX_CACHED_DAYS = 30
RISK_FREE_RATE = 0.065  # Approximate 91-day Indian T-Bill yield

try:
    IST: Any = ZoneInfo("Asia/Kolkata")
except Exception:
    IST = timezone(timedelta(hours=5, minutes=30))

NSE_UDIFF_FO_URL = "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"

_SYMBOL_TO_NSE_UNDERLYING: dict[str, str] = {
    "^NSEI": "NIFTY",
    "NIFTY": "NIFTY",
    "NIFTY50": "NIFTY",
    "NIFTY 50": "NIFTY",
    "^NSEBANK": "BANKNIFTY",
    "BANKNIFTY": "BANKNIFTY",
    "BANK NIFTY": "BANKNIFTY",
    "FINNIFTY": "FINNIFTY",
    "MIDCPNIFTY": "MIDCPNIFTY",
}

_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/zip,application/octet-stream,*/*",
    "Accept-Language": "en-IN,en;q=0.9",
    "Referer": "https://www.nseindia.com/all-reports-derivatives",
}


def normalize_nse_underlying(symbol: str) -> str:
    sym = str(symbol or "").upper().strip()
    if sym in _SYMBOL_TO_NSE_UNDERLYING:
        return _SYMBOL_TO_NSE_UNDERLYING[sym]
    if sym.endswith(".NS") or sym.endswith(".BO"):
        return sym.rsplit(".", 1)[0]
    return sym.lstrip("^")


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs_price(spot: float, strike: float, t_years: float, r: float, sigma: float, opt_type: str) -> float:
    if spot <= 0 or strike <= 0:
        return 0.0
    intrinsic = max(0.0, spot - strike) if opt_type == "CE" else max(0.0, strike - spot)
    if t_years <= 1e-6 or sigma <= 1e-6:
        return intrinsic
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc = math.exp(-r * t_years)
    if opt_type == "CE":
        return max(0.0, spot * _norm_cdf(d1) - strike * disc * _norm_cdf(d2))
    return max(0.0, strike * disc * _norm_cdf(-d2) - spot * _norm_cdf(-d1))


def infer_implied_volatility(
    price: float,
    spot: float,
    strike: float,
    dte_days: float,
    opt_type: str,
    r: float = RISK_FREE_RATE,
) -> float:
    """Invert Black-Scholes option price into annualized IV (%) via bisection."""
    if price <= 0.05 or spot <= 0 or strike <= 0 or dte_days <= 0:
        return 0.0
    t_years = max(dte_days, 0.25) / 365.0
    disc = math.exp(-r * t_years)
    intrinsic = max(0.0, spot - strike * disc) if opt_type == "CE" else max(0.0, strike * disc - spot)
    if price <= intrinsic + 1e-4:
        return 0.0

    lo, hi = 0.02, 2.50
    p_lo = _bs_price(spot, strike, t_years, r, lo, opt_type)
    p_hi = _bs_price(spot, strike, t_years, r, hi, opt_type)
    if price <= p_lo:
        return round(lo * 100.0, 2)
    if price >= p_hi:
        return round(hi * 100.0, 2)

    for _ in range(28):
        mid = 0.5 * (lo + hi)
        p_mid = _bs_price(spot, strike, t_years, r, mid, opt_type)
        if abs(p_mid - price) < 1e-3:
            return round(mid * 100.0, 2)
        if p_mid < price:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi) * 100.0, 2)


def _cached_file_for_date(trade_dt: date) -> Path:
    return BHAVCOPY_DIR / f"fo_{trade_dt.strftime('%Y%m%d')}.csv.gz"


def list_cached_bhavcopy_files() -> list[Path]:
    if not BHAVCOPY_DIR.exists():
        return []
    files = [p for p in BHAVCOPY_DIR.glob("fo_*.csv.gz") if re.match(r"^fo_\d{8}\.csv\.gz$", p.name)]
    return sorted(files, key=lambda p: p.name, reverse=True)


def _extract_date_from_filename(path: Path) -> str:
    m = re.search(r"fo_(\d{4})(\d{2})(\d{2})\.csv\.gz$", path.name)
    if not m:
        return ""
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"


def _prune_old_files(max_files: int = MAX_CACHED_DAYS) -> None:
    files = list_cached_bhavcopy_files()
    for old in files[max_files:]:
        try:
            old.unlink()
        except OSError:
            pass


def _download_single_day_bhavcopy(trade_dt: date, timeout: float = 12.0) -> Optional[Path]:
    """Download NSE UDiFF F&O Bhavcopy for a specific date and save compact .csv.gz."""
    target = _cached_file_for_date(trade_dt)
    if target.exists() and target.stat().st_size > 1024:
        return target

    ymd = trade_dt.strftime("%Y%m%d")
    url = NSE_UDIFF_FO_URL.format(ymd=ymd)
    resp = requests.get(url, headers=_HTTP_HEADERS, timeout=timeout)
    if resp.status_code != 200 or not resp.content:
        return None

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            return None
        raw_csv = zf.read(csv_names[0])

    # Keep only option rows (IDO/STO/OPTIDX/OPTSTK) to shrink disk usage ~4x
    df = pd.read_csv(io.BytesIO(raw_csv), low_memory=False)
    df = _normalize_raw_bhavcopy_df(df, fallback_trade_date=trade_dt.isoformat())
    if df.empty:
        return None

    BHAVCOPY_DIR.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as gz:
        df.to_csv(gz, index=False)
    os.replace(tmp, target)
    _prune_old_files()
    return target


def _normalize_raw_bhavcopy_df(raw: pd.DataFrame, fallback_trade_date: str = "") -> pd.DataFrame:
    """Normalize either NSE UDiFF F&O Bhavcopy or legacy FO Bhavcopy into compact schema."""
    col_map = {str(c).strip().lower(): c for c in raw.columns}

    def pick(*names: str) -> Optional[str]:
        for n in names:
            if n.lower() in col_map:
                return col_map[n.lower()]
        return None

    sym_col = pick("TckrSymb", "SYMBOL")
    inst_col = pick("FinInstrmTp", "INSTRUMENT")
    exp_col = pick("XpryDt", "EXPIRY_DT")
    strike_col = pick("StrkPric", "STRIKE_PR")
    opt_col = pick("OptnTp", "OPTION_TYP")
    cls_col = pick("ClsPric", "CLOSE")
    sttl_col = pick("SttlmPric", "SETTLE_PR")
    oi_col = pick("OpnIntrst", "OPEN_INT")
    chg_oi_col = pick("ChngInOpnIntrst", "CHG_IN_OI")
    dt_col = pick("TradDt", "TIMESTAMP")

    if not all([sym_col, exp_col, strike_col, opt_col, oi_col]):
        return pd.DataFrame()

    opt_series = raw[opt_col].astype(str).str.strip().str.upper()
    mask = opt_series.isin(["CE", "PE"])
    if inst_col:
        inst_vals = raw[inst_col].astype(str).str.strip().str.upper()
        mask = mask & inst_vals.isin(["IDO", "STO", "OPTIDX", "OPTSTK"])

    sub = raw.loc[mask].copy()
    if sub.empty:
        return pd.DataFrame()

    price_series = pd.to_numeric(sub[cls_col], errors="coerce") if cls_col else pd.Series(0.0, index=sub.index)
    if sttl_col:
        sttl = pd.to_numeric(sub[sttl_col], errors="coerce")
        price_series = price_series.where(price_series > 0, sttl)

    out = pd.DataFrame(
        {
            "trade_date": (
                pd.to_datetime(sub[dt_col], errors="coerce").dt.strftime("%Y-%m-%d").fillna(fallback_trade_date)
                if dt_col
                else fallback_trade_date
            ),
            "symbol": sub[sym_col].astype(str).str.strip().str.upper(),
            "expiry": pd.to_datetime(sub[exp_col], errors="coerce").dt.strftime("%Y-%m-%d"),
            "strike": pd.to_numeric(sub[strike_col], errors="coerce"),
            "opt_type": sub[opt_col].astype(str).str.strip().str.upper(),
            "ltp": price_series.fillna(0.0).round(2),
            "oi": pd.to_numeric(sub[oi_col], errors="coerce").fillna(0).astype("int64"),
            "chg_oi": (
                pd.to_numeric(sub[chg_oi_col], errors="coerce").fillna(0).astype("int64")
                if chg_oi_col
                else 0
            ),
        }
    )
    return out.dropna(subset=["expiry", "strike"]).reset_index(drop=True)


def sync_latest_bhavcopy(lookback_days: int = 7, timeout: float = 12.0, force: bool = False) -> dict[str, Any]:
    """Download the most recent available NSE F&O Bhavcopy (skipping weekends/holidays)."""
    now_ist = datetime.now(IST)
    today_ist = now_ist.date()

    # NSE usually publishes today's F&O Bhavcopy around 18:00-18:30 IST
    start_offset = 0 if now_ist.hour >= 18 else 1
    existing = list_cached_bhavcopy_files()
    latest_existing_date = _extract_date_from_filename(existing[0]) if existing else ""

    errors: list[str] = []
    for delta in range(start_offset, start_offset + max(1, lookback_days)):
        cand = today_ist - timedelta(days=delta)
        if cand.weekday() >= 5:  # Saturday / Sunday
            continue
        cand_iso = cand.isoformat()
        if not force and latest_existing_date == cand_iso:
            return {
                "ok": True,
                "synced": False,
                "cached": True,
                "trade_date": cand_iso,
                "path": str(existing[0]),
                "files_cached": len(existing),
                "note": f"Latest NSE F&O Bhavcopy ({cand_iso}) already cached.",
            }
        try:
            saved = _download_single_day_bhavcopy(cand, timeout=timeout)
            if saved is not None:
                return {
                    "ok": True,
                    "synced": True,
                    "cached": False,
                    "trade_date": cand_iso,
                    "path": str(saved),
                    "files_cached": len(list_cached_bhavcopy_files()),
                    "note": f"Downloaded NSE F&O Bhavcopy for {cand_iso}.",
                }
        except Exception as exc:
            errors.append(f"{cand_iso}: {exc}")

    if existing:
        return {
            "ok": True,
            "synced": False,
            "cached": True,
            "trade_date": latest_existing_date,
            "path": str(existing[0]),
            "files_cached": len(existing),
            "note": f"Using most recent cached NSE F&O Bhavcopy ({latest_existing_date}).",
            "warnings": errors[:3],
        }

    return {
        "ok": False,
        "synced": False,
        "cached": False,
        "trade_date": None,
        "path": None,
        "files_cached": 0,
        "note": "No NSE F&O Bhavcopy available online or in local cache.",
        "warnings": errors[:3],
    }


def get_bhavcopy_status() -> dict[str, Any]:
    files = list_cached_bhavcopy_files()
    dates = [_extract_date_from_filename(p) for p in files]
    return {
        "ok": True,
        "available": len(files) > 0,
        "files_cached": len(files),
        "latest_trade_date": dates[0] if dates else None,
        "oldest_trade_date": dates[-1] if dates else None,
        "cache_dir": str(BHAVCOPY_DIR),
    }


def load_eod_option_chain(
    symbol: str,
    spot: float,
    expiry: Optional[str] = None,
    allow_download: bool = False,
    strikes_each_side: int = 15,
) -> tuple[Optional[pd.DataFrame], Optional[str], Optional[str]]:
    """Load real EOD option chain from cached NSE F&O Bhavcopy.

    Returns (chain_df, expiry_iso, trade_date_iso). Returns (None, None, None)
    when no Bhavcopy data exists for the symbol.
    """
    files = list_cached_bhavcopy_files()
    if not files and allow_download:
        sync_latest_bhavcopy(lookback_days=7, timeout=10.0)
        files = list_cached_bhavcopy_files()

    if not files:
        return None, None, None

    latest_file = files[0]
    trade_date_iso = _extract_date_from_filename(latest_file)
    underlying = normalize_nse_underlying(symbol)

    try:
        df = pd.read_csv(latest_file, compression="gzip")
    except Exception:
        return None, None, None

    sym_df = df[df["symbol"] == underlying].copy()
    if sym_df.empty:
        return None, None, None

    # Filter to active expiries on or after trade_date
    expiries = sorted(e for e in sym_df["expiry"].dropna().unique() if str(e) >= trade_date_iso)
    if not expiries:
        expiries = sorted(sym_df["expiry"].dropna().unique())
    if not expiries:
        return None, None, None

    selected_expiry = expiry if (expiry and expiry in expiries) else expiries[0]
    exp_df = sym_df[sym_df["expiry"] == selected_expiry].copy()
    if exp_df.empty:
        return None, None, None

    # Pivot CE and PE rows by strike
    ce = exp_df[exp_df["opt_type"] == "CE"].set_index("strike")
    pe = exp_df[exp_df["opt_type"] == "PE"].set_index("strike")
    all_strikes = sorted(set(ce.index.tolist()) | set(pe.index.tolist()))
    if len(all_strikes) < 3:
        return None, None, None

    # Trim around ATM so charts & JSON payloads stay focused
    if spot > 0 and len(all_strikes) > (strikes_each_side * 2 + 1):
        atm_idx = min(range(len(all_strikes)), key=lambda i: abs(all_strikes[i] - spot))
        lo_i = max(0, atm_idx - strikes_each_side)
        hi_i = min(len(all_strikes), atm_idx + strikes_each_side + 1)
        all_strikes = all_strikes[lo_i:hi_i]

    try:
        dte_days = max(1.0, float((date.fromisoformat(selected_expiry) - date.fromisoformat(trade_date_iso)).days))
    except Exception:
        dte_days = 5.0

    rows = []
    for k in all_strikes:
        c_oi = int(ce.loc[k, "oi"]) if k in ce.index else 0
        c_chg = int(ce.loc[k, "chg_oi"]) if k in ce.index else 0
        c_ltp = float(ce.loc[k, "ltp"]) if k in ce.index else 0.0
        p_oi = int(pe.loc[k, "oi"]) if k in pe.index else 0
        p_chg = int(pe.loc[k, "chg_oi"]) if k in pe.index else 0
        p_ltp = float(pe.loc[k, "ltp"]) if k in pe.index else 0.0

        c_iv = infer_implied_volatility(c_ltp, spot, float(k), dte_days, "CE") if spot > 0 else 0.0
        p_iv = infer_implied_volatility(p_ltp, spot, float(k), dte_days, "PE") if spot > 0 else 0.0

        rows.append(
            {
                "strike": round(float(k), 2),
                "call_oi": c_oi,
                "call_chg_oi": c_chg,
                "call_iv": c_iv,
                "call_ltp": round(c_ltp, 2),
                "put_oi": p_oi,
                "put_chg_oi": p_chg,
                "put_iv": p_iv,
                "put_ltp": round(p_ltp, 2),
            }
        )

    chain_df = pd.DataFrame(rows).sort_values("strike").reset_index(drop=True)
    return chain_df, selected_expiry, trade_date_iso


def main() -> None:
    parser = argparse.ArgumentParser(description="NSE UDiFF F&O Bhavcopy sync & status tool.")
    parser.add_argument("--sync", action="store_true", help="Download latest available NSE F&O Bhavcopy")
    parser.add_argument("--force", action="store_true", help="Force re-download even if latest date is cached")
    parser.add_argument("--status", action="store_true", help="Print local Bhavcopy cache status JSON")
    parser.add_argument("--lookback-days", type=int, default=7)
    parser.add_argument("--timeout", type=float, default=12.0)
    args = parser.parse_args()

    if args.sync:
        out = sync_latest_bhavcopy(lookback_days=args.lookback_days, timeout=args.timeout, force=args.force)
    else:
        out = get_bhavcopy_status()
    print(json.dumps(out))


if __name__ == "__main__":
    main()
