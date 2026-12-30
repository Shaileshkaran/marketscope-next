#!/usr/bin/env python3
"""Bulk historical OHLCV downloader & quick technical scanner for all 50 Nifty 50 stocks (yfinance).

Saves individual CSV files to data/nifty50/<SYMBOL>.csv plus:
  - data/nifty50/_nifty50_snapshot.csv  (latest metrics & resistance proximity for all 50 stocks)
  - data/nifty50/_summary.json          (breadth stats + metadata for dashboard)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
NIFTY50_DIR = ROOT_DIR / "data" / "nifty50"
SNAPSHOT_CSV = NIFTY50_DIR / "_nifty50_snapshot.csv"
SUMMARY_JSON = NIFTY50_DIR / "_summary.json"

# Nifty 50 constituents (verified December 2026) with yfinance NSE tickers
NIFTY50_CONSTITUENTS: list[dict[str, str]] = [
    {"symbol": "ADANIENT.NS", "name": "Adani Enterprises", "sector": "Metal"},
    {"symbol": "ADANIPORTS.NS", "name": "Adani Ports & SEZ", "sector": "Infrastructure"},
    {"symbol": "APOLLOHOSP.NS", "name": "Apollo Hospitals", "sector": "Healthcare"},
    {"symbol": "ASIANPAINT.NS", "name": "Asian Paints", "sector": "Consumer Durables"},
    {"symbol": "AXISBANK.NS", "name": "Axis Bank", "sector": "Private Banks"},
    {"symbol": "BAJAJ-AUTO.NS", "name": "Bajaj Auto", "sector": "Auto"},
    {"symbol": "BAJFINANCE.NS", "name": "Bajaj Finance", "sector": "NBFC"},
    {"symbol": "BAJAJFINSV.NS", "name": "Bajaj Finserv", "sector": "NBFC"},
    {"symbol": "BEL.NS", "name": "Bharat Electronics", "sector": "Capital Goods"},
    {"symbol": "BHARTIARTL.NS", "name": "Bharti Airtel", "sector": "Telecom"},
    {"symbol": "BSE.NS", "name": "BSE Limited", "sector": "Capital Markets"},
    {"symbol": "CIPLA.NS", "name": "Cipla", "sector": "Pharma"},
    {"symbol": "COALINDIA.NS", "name": "Coal India", "sector": "Metal"},
    {"symbol": "DRREDDY.NS", "name": "Dr. Reddy's Labs", "sector": "Pharma"},
    {"symbol": "EICHERMOT.NS", "name": "Eicher Motors", "sector": "Auto"},
    {"symbol": "ETERNAL.NS", "name": "Eternal (Zomato)", "sector": "Consumer Services"},
    {"symbol": "GRASIM.NS", "name": "Grasim Industries", "sector": "Cement"},
    {"symbol": "HCLTECH.NS", "name": "HCL Technologies", "sector": "IT"},
    {"symbol": "HDFCBANK.NS", "name": "HDFC Bank", "sector": "Private Banks"},
    {"symbol": "HDFCLIFE.NS", "name": "HDFC Life Insurance", "sector": "Insurance"},
    {"symbol": "HINDALCO.NS", "name": "Hindalco Industries", "sector": "Metal"},
    {"symbol": "HINDUNILVR.NS", "name": "Hindustan Unilever", "sector": "FMCG"},
    {"symbol": "ICICIBANK.NS", "name": "ICICI Bank", "sector": "Private Banks"},
    {"symbol": "INFY.NS", "name": "Infosys", "sector": "IT"},
    {"symbol": "INDIGO.NS", "name": "InterGlobe Aviation", "sector": "Aviation"},
    {"symbol": "ITC.NS", "name": "ITC", "sector": "FMCG"},
    {"symbol": "JIOFIN.NS", "name": "Jio Financial Services", "sector": "NBFC"},
    {"symbol": "JSWSTEEL.NS", "name": "JSW Steel", "sector": "Metal"},
    {"symbol": "KOTAKBANK.NS", "name": "Kotak Mahindra Bank", "sector": "Private Banks"},
    {"symbol": "LT.NS", "name": "Larsen & Toubro", "sector": "Capital Goods"},
    {"symbol": "M&M.NS", "name": "Mahindra & Mahindra", "sector": "Auto"},
    {"symbol": "MARUTI.NS", "name": "Maruti Suzuki", "sector": "Auto"},
    {"symbol": "MAXHEALTH.NS", "name": "Max Healthcare", "sector": "Healthcare"},
    {"symbol": "NESTLEIND.NS", "name": "Nestle India", "sector": "FMCG"},
    {"symbol": "NTPC.NS", "name": "NTPC", "sector": "Power"},
    {"symbol": "ONGC.NS", "name": "ONGC", "sector": "Oil & Gas"},
    {"symbol": "POWERGRID.NS", "name": "Power Grid Corp", "sector": "Power"},
    {"symbol": "RELIANCE.NS", "name": "Reliance Industries", "sector": "Oil & Gas"},
    {"symbol": "SBILIFE.NS", "name": "SBI Life Insurance", "sector": "Insurance"},
    {"symbol": "SHRIRAMFIN.NS", "name": "Shriram Finance", "sector": "NBFC"},
    {"symbol": "SBIN.NS", "name": "State Bank of India", "sector": "PSU Banks"},
    {"symbol": "SUNPHARMA.NS", "name": "Sun Pharma", "sector": "Pharma"},
    {"symbol": "TCS.NS", "name": "TCS", "sector": "IT"},
    {"symbol": "TATACONSUM.NS", "name": "Tata Consumer", "sector": "FMCG"},
    {"symbol": "TMPV.NS", "name": "Tata Motors PV", "sector": "Auto"},
    {"symbol": "TATASTEEL.NS", "name": "Tata Steel", "sector": "Metal"},
    {"symbol": "TECHM.NS", "name": "Tech Mahindra", "sector": "IT"},
    {"symbol": "TITAN.NS", "name": "Titan Company", "sector": "Consumer Durables"},
    {"symbol": "TRENT.NS", "name": "Trent", "sector": "Consumer Services"},
    {"symbol": "ULTRACEMCO.NS", "name": "UltraTech Cement", "sector": "Cement"},
]

EXTRA_BENCHMARKS = [
    {"symbol": "^NSEI", "name": "NIFTY 50 Index", "sector": "Index"},
    {"symbol": "^INDIAVIX", "name": "India VIX", "sector": "Volatility"},
]


def _normalize_single_df(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy().reset_index()
    date_col = "Date" if "Date" in df.columns else ("Datetime" if "Datetime" in df.columns else df.columns[0])
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d"),
            "open": pd.to_numeric(df["Open"], errors="coerce").round(2),
            "high": pd.to_numeric(df["High"], errors="coerce").round(2),
            "low": pd.to_numeric(df["Low"], errors="coerce").round(2),
            "close": pd.to_numeric(df["Close"], errors="coerce").round(2),
            "volume": pd.to_numeric(df["Volume"], errors="coerce").fillna(0).astype(int),
        }
    )
    return out.dropna(subset=["open", "high", "low", "close"]).sort_values("date").reset_index(drop=True)


def _compute_stock_metrics(df: pd.DataFrame, meta: dict[str, str]) -> dict[str, Any]:
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    vol = df["volume"].astype(float)

    spot = float(close.iloc[-1])
    ret_1d = float((spot / close.iloc[-2] - 1.0) * 100.0) if len(close) >= 2 else 0.0
    ret_5d = float((spot / close.iloc[-6] - 1.0) * 100.0) if len(close) >= 6 else 0.0
    ret_20d = float((spot / close.iloc[-21] - 1.0) * 100.0) if len(close) >= 21 else 0.0

    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    ema200 = float(close.ewm(span=200, adjust=False).mean().iloc[-1])

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = float((100.0 - 100.0 / (1.0 + rs)).fillna(50.0).iloc[-1])

    high_20d = float(high.tail(20).max())
    low_20d = float(low.tail(20).min())
    dist_res_pct = ((high_20d - spot) / spot) * 100.0 if spot > 0 else 0.0

    vol_ma20 = float(vol.rolling(20).mean().iloc[-1]) if len(vol) >= 20 else float(vol.mean())
    vol_ratio = float(vol.iloc[-1] / vol_ma20) if vol_ma20 > 0 else 1.0

    # Daily classic R1 from prior bar
    prev = df.iloc[-2] if len(df) >= 2 else df.iloc[-1]
    pivot = (float(prev["high"]) + float(prev["low"]) + float(prev["close"])) / 3.0
    r1 = 2.0 * pivot - float(prev["low"])

    score = int(spot > ema20) + int(ema20 > ema50) + int(spot > ema200)
    trend = "Bullish" if score >= 3 else ("Bearish" if score == 0 else "Mixed")

    return {
        "symbol": meta["symbol"],
        "name": meta["name"],
        "sector": meta["sector"],
        "bars": int(len(df)),
        "last_date": str(df["date"].iloc[-1]),
        "close": round(spot, 2),
        "ret_1d_pct": round(ret_1d, 2),
        "ret_5d_pct": round(ret_5d, 2),
        "ret_20d_pct": round(ret_20d, 2),
        "rsi_14": round(rsi, 1),
        "ema_50": round(ema50, 2),
        "above_ema50": bool(spot > ema50),
        "pivot_r1": round(r1, 2),
        "high_20d": round(high_20d, 2),
        "low_20d": round(low_20d, 2),
        "dist_to_20d_high_pct": round(dist_res_pct, 2),
        "vol_ratio": round(vol_ratio, 2),
        "trend": trend,
    }


def download_all_nifty50(
    period: str = "2y",
    interval: str = "1d",
    include_benchmarks: bool = True,
) -> dict[str, Any]:
    """Batch-download historical OHLCV data for all 50 Nifty 50 stocks via yfinance."""
    import yfinance as yf

    NIFTY50_DIR.mkdir(parents=True, exist_ok=True)
    targets = list(NIFTY50_CONSTITUENTS)
    if include_benchmarks:
        targets.extend(EXTRA_BENCHMARKS)

    symbols = [t["symbol"] for t in targets]
    downloaded: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []

    # Fast batch download via yfinance
    batch_df: Optional[pd.DataFrame] = None
    try:
        batch_df = yf.download(
            tickers=symbols,
            period=period,
            interval=interval,
            auto_adjust=False,
            group_by="ticker",
            threads=True,
            progress=False,
        )
    except Exception:
        batch_df = None

    for item in targets:
        sym = item["symbol"]
        stock_df: Optional[pd.DataFrame] = None

        # Extract from batch DataFrame first
        if batch_df is not None and not batch_df.empty:
            try:
                if isinstance(batch_df.columns, pd.MultiIndex) and sym in batch_df.columns.get_level_values(0):
                    sub = batch_df[sym].dropna(how="all")
                    if not sub.empty:
                        stock_df = _normalize_single_df(sub)
                elif len(symbols) == 1:
                    stock_df = _normalize_single_df(batch_df)
            except Exception:
                stock_df = None

        # Individual retry fallback if missing in batch
        if stock_df is None or len(stock_df) < 10:
            try:
                single = yf.Ticker(sym).history(period=period, interval=interval, auto_adjust=False)
                if single is not None and not single.empty:
                    stock_df = _normalize_single_df(single)
            except Exception as exc:
                failed.append({"symbol": sym, "error": str(exc)})
                continue

        if stock_df is None or len(stock_df) < 10:
            failed.append({"symbol": sym, "error": "Insufficient or empty data returned by Yahoo Finance."})
            continue

        out_path = NIFTY50_DIR / f"{sym}.csv"
        stock_df.to_csv(out_path, index=False)

        if sym not in ("^NSEI", "^INDIAVIX"):
            downloaded.append(_compute_stock_metrics(stock_df, item))

    # Build snapshot CSV & breadth summary
    if downloaded:
        snap_df = pd.DataFrame(downloaded).sort_values("ret_1d_pct", ascending=False).reset_index(drop=True)
        snap_df.to_csv(SNAPSHOT_CSV, index=False)
        advancers = int((snap_df["ret_1d_pct"] > 0).sum())
        decliners = int((snap_df["ret_1d_pct"] < 0).sum())
        unchanged = int((snap_df["ret_1d_pct"] == 0).sum())
        above_ema50 = int(snap_df["above_ema50"].sum())
        bullish_cnt = int((snap_df["trend"] == "Bullish").sum())
        bearish_cnt = int((snap_df["trend"] == "Bearish").sum())
    else:
        advancers = decliners = unchanged = above_ema50 = bullish_cnt = bearish_cnt = 0

    summary = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "period": period,
        "interval": interval,
        "output_dir": str(NIFTY50_DIR),
        "total_constituents": len(NIFTY50_CONSTITUENTS),
        "downloaded_count": len(downloaded),
        "failed_count": len(failed),
        "failed": failed,
        "breadth": {
            "advancers": advancers,
            "decliners": decliners,
            "unchanged": unchanged,
            "above_ema50": above_ema50,
            "bullish_trend": bullish_cnt,
            "bearish_trend": bearish_cnt,
        },
        "stocks": downloaded,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def get_cached_summary() -> dict[str, Any]:
    """Return last saved Nifty 50 snapshot summary + full constituent roster."""
    if SUMMARY_JSON.exists():
        try:
            data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
            data["cached"] = True
            return data
        except Exception:
            pass
    return {
        "cached": False,
        "updated_at": None,
        "total_constituents": len(NIFTY50_CONSTITUENTS),
        "downloaded_count": 0,
        "failed_count": 0,
        "breadth": {
            "advancers": 0,
            "decliners": 0,
            "unchanged": 0,
            "above_ema50": 0,
            "bullish_trend": 0,
            "bearish_trend": 0,
        },
        "stocks": [],
        "constituents": NIFTY50_CONSTITUENTS,
    }


def load_cached_stock_csv(symbol: str) -> Optional[pd.DataFrame]:
    """Load previously downloaded CSV for a Nifty 50 stock if available."""
    sym = symbol.upper().strip()
    path = NIFTY50_DIR / f"{sym}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if len(df) < 35:
        return None
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Download historical OHLCV data for all 50 Nifty 50 stocks via yfinance.")
    parser.add_argument("--period", default="2y", choices=["6mo", "1y", "2y", "5y"], help="History lookback period")
    parser.add_argument("--interval", default="1d", choices=["1d", "1wk"], help="Bar interval")
    parser.add_argument("--status", action="store_true", help="Print cached Nifty 50 download summary JSON")
    parser.add_argument("--list", action="store_true", help="Print all 50 Nifty 50 tickers and sectors")
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args()

    if args.list:
        print(json.dumps({"constituents": NIFTY50_CONSTITUENTS}, indent=2 if args.pretty else None))
        return

    if args.status:
        print(json.dumps(get_cached_summary(), indent=2 if args.pretty else None))
        return

    summary = download_all_nifty50(period=args.period, interval=args.interval)
    print(json.dumps(summary, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
