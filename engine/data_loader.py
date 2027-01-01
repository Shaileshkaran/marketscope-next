"""Data loaders for Live Yahoo Finance, CSV uploads, and realistic demo data."""

from __future__ import annotations

import hashlib
import io
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


_CATALOG_PATH = Path(__file__).resolve().parent / "instruments_catalog.json"


def _is_india_symbol(symbol: str) -> bool:
    sym = str(symbol or "").upper().strip()
    return sym.endswith((".NS", ".BO")) or sym.startswith(("^NSE", "^BSE"))


def _infer_base_price_seed(symbol: str) -> float:
    sym = symbol.upper().strip()
    digest = hashlib.sha256(sym.encode("utf-8")).hexdigest()
    # Deterministic INR stock fallback between 400 and 4400
    return float(400 + (int(digest[8:14], 16) % 4000))


def _load_preset_config() -> dict[str, dict]:
    defaults: dict[str, dict] = {
        "^NSEI": {
            "name": "NIFTY 50",
            "asset_type": "index",
            "currency": "INR",
            "base_price": 24420.0,
            "daily_vol": 0.0085,
            "round_step": 500,
            "strike_step": 50,
        },
        "^NSEBANK": {
            "name": "BANK NIFTY",
            "asset_type": "index",
            "currency": "INR",
            "base_price": 52180.0,
            "daily_vol": 0.0115,
            "round_step": 1000,
            "strike_step": 100,
        },
        "^BSESN": {
            "name": "BSE SENSEX Index",
            "asset_type": "index",
            "currency": "INR",
            "base_price": 82249.0,
            "daily_vol": 0.0085,
            "round_step": 1000,
            "strike_step": 100,
        },
        "RELIANCE.NS": {
            "name": "Reliance Industries",
            "asset_type": "stock",
            "currency": "INR",
            "base_price": 1295.0,
            "daily_vol": 0.014,
            "round_step": 50,
            "strike_step": 20,
        },
        "HDFCBANK.NS": {
            "name": "HDFC Bank",
            "asset_type": "stock",
            "currency": "INR",
            "base_price": 1765.0,
            "daily_vol": 0.013,
            "round_step": 50,
            "strike_step": 20,
        },
        "TCS.NS": {
            "name": "TCS",
            "asset_type": "stock",
            "currency": "INR",
            "base_price": 4120.0,
            "daily_vol": 0.0125,
            "round_step": 100,
            "strike_step": 50,
        },
        "INFY.NS": {
            "name": "Infosys",
            "asset_type": "stock",
            "currency": "INR",
            "base_price": 1885.0,
            "daily_vol": 0.0145,
            "round_step": 50,
            "strike_step": 20,
        },
        "AAPL": {
            "name": "Apple Inc.",
            "asset_type": "stock",
            "currency": "USD",
            "base_price": 234.0,
            "daily_vol": 0.0135,
            "round_step": 10,
            "strike_step": 5,
        },
    }
    try:
        raw = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
        for section in ("indices", "nifty50", "sensex30", "us"):
            for item in raw.get(section, []):
                sym = str(item.get("symbol") or "").upper().strip()
                if not sym:
                    continue
                existing = defaults.get(sym, {})
                base_price = float(item.get("base_price") or existing.get("base_price") or _infer_base_price_seed(sym))
                if sym in defaults:
                    defaults[sym] = {
                        **existing,
                        "name": existing.get("name") or item.get("name") or sym,
                    }
                else:
                    round_step = 1000 if base_price >= 30000 else 500 if base_price >= 10000 else 100 if base_price >= 2500 else 50 if base_price >= 500 else 10
                    strike_step = 100 if base_price >= 30000 else 50 if base_price >= 2500 else 20 if base_price >= 500 else 5
                    defaults[sym] = {
                        "name": str(item.get("name") or sym),
                        "asset_type": str(item.get("asset_type") or ("index" if sym.startswith("^") else "stock")),
                        "currency": str(item.get("currency") or ("INR" if _is_india_symbol(sym) else "USD")),
                        "base_price": base_price,
                        "daily_vol": float(item.get("daily_vol") or 0.0145),
                        "round_step": int(item.get("round_step") or round_step),
                        "strike_step": int(item.get("strike_step") or strike_step),
                    }
    except Exception:
        pass
    return defaults


PRESET_CONFIG = _load_preset_config()


@dataclass
class MarketMeta:
    symbol: str
    name: str
    source: str
    asset_type: str
    currency: str
    round_step: float
    strike_step: float
    is_demo: bool
    note: str = ""


def _symbol_seed(symbol: str) -> int:
    digest = hashlib.sha256(symbol.upper().encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def infer_round_step(price: float, symbol: str) -> float:
    sym = symbol.upper()
    if sym in PRESET_CONFIG:
        return float(PRESET_CONFIG[sym]["round_step"])
    if price >= 30000:
        return 1000.0
    if price >= 10000:
        return 500.0
    if price >= 2500:
        return 100.0
    if price >= 500:
        return 50.0
    if price >= 100:
        return 10.0
    return 5.0


def infer_strike_step(price: float, symbol: str) -> float:
    sym = symbol.upper()
    if sym in PRESET_CONFIG:
        return float(PRESET_CONFIG[sym]["strike_step"])
    if price >= 30000:
        return 100.0
    if price >= 10000:
        return 50.0
    if price >= 2500:
        return 50.0
    if price >= 500:
        return 20.0
    if price >= 100:
        return 5.0
    return 2.5


def generate_sample_ohlcv(symbol: str = "^NSEI", bars: int = 520) -> tuple[pd.DataFrame, MarketMeta]:
    """Generate realistic OHLCV history with regimes, autocorrelation, and volume spikes."""
    sym = symbol.upper().strip()
    cfg = PRESET_CONFIG.get(
        sym,
        {
            "name": sym,
            "asset_type": "index" if sym.startswith("^") else "stock",
            "currency": "INR" if _is_india_symbol(sym) else "USD",
            "base_price": 1500.0,
            "daily_vol": 0.015,
            "round_step": 50.0,
            "strike_step": 20.0,
        },
    )

    rng = np.random.default_rng(_symbol_seed(sym))
    base_price = float(cfg["base_price"])
    base_vol = float(cfg["daily_vol"])

    # Business day calendar ending at current IST date
    today_ist = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d")
    dates = pd.bdate_range(end=today_ist, periods=bars)

    # Regime-switching returns with slight momentum & mean reversion around waves
    closes = np.zeros(bars)
    opens = np.zeros(bars)
    highs = np.zeros(bars)
    lows = np.zeros(bars)
    volumes = np.zeros(bars)

    # Start slightly below target base_price so ending price lands near realistic levels
    price = base_price * (0.80 + 0.08 * rng.random())
    vol_state = base_vol
    trend_regime = 0.0004
    prev_ret = 0.0

    for i in range(bars):
        # Periodically shift macro regime
        if i % 65 == 0:
            trend_regime = float(rng.choice([0.0009, 0.0003, -0.0006, 0.0006]))

        # Volatility clustering (simple GARCH-like)
        shock = float(rng.standard_normal())
        vol_state = 0.85 * vol_state + 0.15 * base_vol * (0.7 + abs(shock) * 0.6)
        vol_state = float(np.clip(vol_state, base_vol * 0.55, base_vol * 2.2))

        # Slight cyclical wave + momentum + mean reversion
        cycle = 0.0012 * math.sin(2.0 * math.pi * i / 85.0)
        ret = trend_regime + cycle + 0.11 * prev_ret + vol_state * shock

        # Intraday gap and range
        gap = vol_state * 0.25 * float(rng.standard_normal())
        open_p = price * (1.0 + gap)
        close_p = max(1.0, price * (1.0 + ret))

        spread_up = abs(float(rng.standard_normal())) * vol_state * 0.55
        spread_dn = abs(float(rng.standard_normal())) * vol_state * 0.55
        high_p = max(open_p, close_p) * (1.0 + spread_up)
        low_p = max(0.5, min(open_p, close_p) * (1.0 - spread_dn))

        base_volume = 180_000_000 if cfg["asset_type"] == "index" else 6_500_000
        vol_mult = 0.75 + 0.6 * (abs(ret) / base_vol) + 0.25 * abs(float(rng.standard_normal()))
        volume = int(base_volume * np.clip(vol_mult, 0.4, 3.2))

        opens[i] = round(open_p, 2)
        highs[i] = round(high_p, 2)
        lows[i] = round(low_p, 2)
        closes[i] = round(close_p, 2)
        volumes[i] = volume

        prev_ret = ret
        price = close_p

    # Rescale smoothly so the latest close sits nicely near base_price
    scale = base_price / closes[-1]
    opens = np.round(opens * scale, 2)
    highs = np.round(highs * scale, 2)
    lows = np.round(lows * scale, 2)
    closes = np.round(closes * scale, 2)

    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes.astype(int),
        }
    )

    meta = MarketMeta(
        symbol=sym,
        name=cfg["name"],
        source="sample",
        asset_type=cfg["asset_type"],
        currency=cfg["currency"],
        round_step=float(cfg["round_step"]),
        strike_step=float(cfg["strike_step"]),
        is_demo=True,
        note="Synthetic demo OHLCV series for offline exploration and testing. Switch to Live Yahoo Finance or upload your own CSV for real market analysis.",
    )
    return df, meta


def generate_sample_option_chain(spot: float, symbol: str = "^NSEI", strike_step: Optional[float] = None) -> pd.DataFrame:
    """Generate realistic option chain around spot with OI walls & IV smile."""
    sym = symbol.upper().strip()
    step = float(strike_step or infer_strike_step(spot, sym))
    atm = round(spot / step) * step
    rng = np.random.default_rng(_symbol_seed(sym + "_OPT"))

    strikes = [round(atm + i * step, 2) for i in range(-12, 13)]
    rows = []

    # Typical institutional walls: round strikes slightly OTM
    call_wall_1 = round((spot * 1.022) / step) * step
    call_wall_2 = round((spot * 1.040) / step) * step
    put_wall_1 = round((spot * 0.980) / step) * step
    put_wall_2 = round((spot * 0.960) / step) * step

    base_iv = 13.8 if sym.startswith("^") else 24.5
    dte = 6  # days to expiry

    for k in strikes:
        moneyness = (k - spot) / spot
        # Skew: puts slightly higher IV than equidistant calls
        skew = -moneyness * 65.0 + (moneyness ** 2) * 900.0
        call_iv = round(float(np.clip(base_iv + skew + rng.normal(0, 0.35), 7.5, 65.0)), 2)
        put_iv = round(float(np.clip(base_iv + skew + 0.6 + rng.normal(0, 0.35), 7.5, 65.0)), 2)

        # Call OI peaks above spot
        dist_cw1 = abs(k - call_wall_1) / step
        dist_cw2 = abs(k - call_wall_2) / step
        call_oi = int(
            max(
                40_000,
                (1_400_000 * math.exp(-0.18 * (dist_cw1 ** 2)))
                + (1_050_000 * math.exp(-0.22 * (dist_cw2 ** 2)))
                + (520_000 * math.exp(-0.12 * (((k - atm) / step) ** 2)))
                * (1.15 if k >= atm else 0.45)
                + rng.uniform(50_000, 180_000),
            )
        )
        # Put OI peaks below spot
        dist_pw1 = abs(k - put_wall_1) / step
        dist_pw2 = abs(k - put_wall_2) / step
        put_oi = int(
            max(
                40_000,
                (1_550_000 * math.exp(-0.18 * (dist_pw1 ** 2)))
                + (980_000 * math.exp(-0.22 * (dist_pw2 ** 2)))
                + (560_000 * math.exp(-0.12 * (((k - atm) / step) ** 2)))
                * (1.15 if k <= atm else 0.45)
                + rng.uniform(50_000, 180_000),
            )
        )

        # Round-number amplification
        if k % (step * 5) == 0:
            call_oi = int(call_oi * 1.28)
            put_oi = int(put_oi * 1.28)

        # Fresh writing / unwinding bias
        call_chg_oi = int(call_oi * float(rng.uniform(-0.14, 0.28 if k >= atm else 0.08)))
        put_chg_oi = int(put_oi * float(rng.uniform(-0.12, 0.30 if k <= atm else 0.08)))

        # Approximate option premiums (simplified intrinsic + time value)
        time_val = spot * (base_iv / 100.0) * math.sqrt(dte / 365.0) * 0.40 * math.exp(-0.18 * (((k - spot) / step) ** 2))
        call_ltp = round(max(0.5, max(0.0, spot - k) + time_val * (call_iv / base_iv)), 2)
        put_ltp = round(max(0.5, max(0.0, k - spot) + time_val * (put_iv / base_iv)), 2)

        rows.append(
            {
                "strike": k,
                "call_oi": call_oi,
                "call_chg_oi": call_chg_oi,
                "call_iv": call_iv,
                "call_ltp": call_ltp,
                "put_oi": put_oi,
                "put_chg_oi": put_chg_oi,
                "put_iv": put_iv,
                "put_ltp": put_ltp,
            }
        )

    return pd.DataFrame(rows)


def _clean_number_series(series: pd.Series) -> pd.Series:
    if series.dtype == object:
        return pd.to_numeric(
            series.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False).str.strip(),
            errors="coerce",
        )
    return pd.to_numeric(series, errors="coerce")


def load_ohlcv_csv(csv_path_or_text: str, symbol: str = "CUSTOM", is_text: bool = False) -> tuple[pd.DataFrame, MarketMeta]:
    """Load OHLCV data from a CSV file path or raw CSV string."""
    if is_text:
        raw = pd.read_csv(io.StringIO(csv_path_or_text))
    else:
        raw = pd.read_csv(csv_path_or_text)

    col_map = {str(c).strip().lower().replace("_", " ").replace("-", " "): c for c in raw.columns}

    def pick(*candidates: str) -> Optional[str]:
        for cand in candidates:
            if cand in col_map:
                return col_map[cand]
        for cand in candidates:
            for k, orig in col_map.items():
                if cand in k:
                    return orig
        return None

    date_col = pick("date", "timestamp", "time", "datetime")
    open_col = pick("open")
    high_col = pick("high")
    low_col = pick("low")
    close_col = pick("close", "ltp", "adj close", "price")
    vol_col = pick("volume", "vol", "qty", "shares")

    missing = [n for n, c in [("date", date_col), ("open", open_col), ("high", high_col), ("low", low_col), ("close", close_col)] if c is None]
    if missing:
        raise ValueError(f"OHLCV CSV is missing required column(s): {', '.join(missing)}. Found columns: {list(raw.columns)}")

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(raw[date_col], errors="coerce"),
            "open": _clean_number_series(raw[open_col]),
            "high": _clean_number_series(raw[high_col]),
            "low": _clean_number_series(raw[low_col]),
            "close": _clean_number_series(raw[close_col]),
            "volume": _clean_number_series(raw[vol_col]).fillna(0) if vol_col else 1_000_000,
        }
    )
    df = df.dropna(subset=["date", "open", "high", "low", "close"]).sort_values("date").reset_index(drop=True)
    if len(df) < 35:
        raise ValueError(f"Need at least 35 valid OHLCV rows for reliable indicators/backtesting, got {len(df)}.")

    prices = df[["open", "high", "low", "close"]]
    if not np.isfinite(prices.to_numpy(dtype=float)).all() or (prices <= 0).any().any():
        raise ValueError("OHLCV prices must be finite positive numbers.")
    invalid_ohlc = (
        (df["high"] < df[["open", "low", "close"]].max(axis=1))
        | (df["low"] > df[["open", "high", "close"]].min(axis=1))
    )
    if invalid_ohlc.any():
        rows = (invalid_ohlc[invalid_ohlc].index + 2).tolist()
        raise ValueError(f"OHLCV high/low values are inconsistent on data row(s): {rows[:10]}.")
    if df["date"].duplicated().any():
        raise ValueError("OHLCV CSV contains duplicate timestamps.")
    if not np.isfinite(df["volume"].to_numpy(dtype=float)).all() or (df["volume"] < 0).any():
        raise ValueError("OHLCV volume must contain finite non-negative numbers.")

    has_intraday = bool(
        (df["date"].dt.hour != 0).any()
        or (df["date"].dt.minute != 0).any()
        or (df["date"].dt.second != 0).any()
    )
    df["date"] = df["date"].dt.strftime("%Y-%m-%d %H:%M:%S" if has_intraday else "%Y-%m-%d")
    df["volume"] = df["volume"].astype(int)

    spot = float(df["close"].iloc[-1])
    sym = symbol.upper().strip() or "CUSTOM"
    meta = MarketMeta(
        symbol=sym,
        name=f"{sym} (Uploaded CSV)",
        source="csv",
        asset_type="index" if sym.startswith("^") else "stock",
        currency="INR" if _is_india_symbol(sym) else "USD",
        round_step=infer_round_step(spot, sym),
        strike_step=infer_strike_step(spot, sym),
        is_demo=False,
        note=f"Loaded {len(df)} bars from uploaded OHLCV CSV ({df['date'].iloc[0]} to {df['date'].iloc[-1]}).",
    )
    return df, meta


def load_options_csv(csv_path_or_text: str, is_text: bool = False) -> pd.DataFrame:
    """Load option chain CSV with flexible NSE / custom column headers."""
    if is_text:
        raw = pd.read_csv(io.StringIO(csv_path_or_text))
    else:
        raw = pd.read_csv(csv_path_or_text)

    col_map = {str(c).strip().lower().replace("_", " ").replace("-", " "): c for c in raw.columns}

    def pick(*candidates: str) -> Optional[str]:
        for cand in candidates:
            if cand in col_map:
                return col_map[cand]
        for cand in candidates:
            for k, orig in col_map.items():
                if cand in k:
                    return orig
        return None

    strike_col = pick("strike", "strike price")
    call_oi_col = pick("call oi", "ce oi", "c oi")
    put_oi_col = pick("put oi", "pe oi", "p oi")

    if not all([strike_col, call_oi_col, put_oi_col]):
        raise ValueError(
            "Option chain CSV needs at least Strike, Call OI (or CE OI), and Put OI (or PE OI) columns. "
            f"Found: {list(raw.columns)}"
        )

    call_chg_col = pick("call chg oi", "call change oi", "ce chg oi", "ce chng in oi")
    put_chg_col = pick("put chg oi", "put change oi", "pe chg oi", "pe chng in oi")
    call_iv_col = pick("call iv", "ce iv")
    put_iv_col = pick("put iv", "pe iv")
    call_ltp_col = pick("call ltp", "ce ltp", "call price")
    put_ltp_col = pick("put ltp", "pe ltp", "put price")

    df = pd.DataFrame(
        {
            "strike": _clean_number_series(raw[strike_col]),
            "call_oi": _clean_number_series(raw[call_oi_col]).fillna(0),
            "call_chg_oi": _clean_number_series(raw[call_chg_col]).fillna(0) if call_chg_col else 0,
            "call_iv": _clean_number_series(raw[call_iv_col]).fillna(0) if call_iv_col else 0,
            "call_ltp": _clean_number_series(raw[call_ltp_col]).fillna(0) if call_ltp_col else 0,
            "put_oi": _clean_number_series(raw[put_oi_col]).fillna(0),
            "put_chg_oi": _clean_number_series(raw[put_chg_col]).fillna(0) if put_chg_col else 0,
            "put_iv": _clean_number_series(raw[put_iv_col]).fillna(0) if put_iv_col else 0,
            "put_ltp": _clean_number_series(raw[put_ltp_col]).fillna(0) if put_ltp_col else 0,
        }
    )
    df = df.dropna(subset=["strike"]).sort_values("strike").reset_index(drop=True)
    if len(df) < 3:
        raise ValueError("Option chain CSV must contain at least 3 valid strike rows.")
    non_negative_columns = ["strike", "call_oi", "call_iv", "call_ltp", "put_oi", "put_iv", "put_ltp"]
    values = df[non_negative_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Option chain strikes, OI, IV, and premiums must be finite non-negative numbers.")
    if (df["strike"] == 0).any():
        raise ValueError("Option chain strikes must be greater than zero.")
    if df["strike"].duplicated().any():
        raise ValueError("Option chain CSV contains duplicate strikes.")
    return df


def fetch_live_yfinance(symbol: str, period: str = "2y", interval: str = "1d") -> tuple[pd.DataFrame, MarketMeta]:
    """Fetch live OHLCV data using yfinance."""
    import yfinance as yf

    sym = symbol.upper().strip()
    ticker = yf.Ticker(sym)
    hist = ticker.history(period=period, interval=interval, auto_adjust=False)

    if hist is None or hist.empty:
        raise ValueError(f"No live data returned by Yahoo Finance for '{sym}'. Check ticker symbol or internet access.")

    hist = hist.reset_index()
    date_col = "Date" if "Date" in hist.columns else "Datetime"
    dt_fmt = "%Y-%m-%d" if str(interval or "1d").lower() in ("1d", "1wk", "1mo") else "%Y-%m-%d %H:%M:%S"
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(hist[date_col]).dt.strftime(dt_fmt),
            "open": hist["Open"].astype(float).round(2),
            "high": hist["High"].astype(float).round(2),
            "low": hist["Low"].astype(float).round(2),
            "close": hist["Close"].astype(float).round(2),
            "volume": hist["Volume"].fillna(0).astype(int),
        }
    )
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    if len(df) < 40:
        raise ValueError(f"Insufficient live history for '{sym}' ({len(df)} bars).")

    cfg = PRESET_CONFIG.get(sym, {})
    spot = float(df["close"].iloc[-1])
    name = cfg.get("name", sym)
    currency = cfg.get("currency", "INR" if _is_india_symbol(sym) else "USD")

    meta = MarketMeta(
        symbol=sym,
        name=name,
        source="live",
        asset_type=cfg.get("asset_type", "index" if sym.startswith("^") else "stock"),
        currency=currency,
        round_step=infer_round_step(spot, sym),
        strike_step=infer_strike_step(spot, sym),
        is_demo=False,
        note=f"Live Yahoo Finance data ({len(df)} {interval} bars through {df['date'].iloc[-1]}).",
    )
    return df, meta
