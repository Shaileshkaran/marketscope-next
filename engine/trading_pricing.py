"""Trading pricing."""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone

from engine.nse_calendar import adjust_to_prev_trading_day

# Symbol metadata and default fallbacks used throughout the trade engine.
DEFAULT_LOT_SIZES = {
    "^NSEI": 65,
    "NIFTY": 65,
    "NIFTY50": 65,
    "^NSEBANK": 30,
    "BANKNIFTY": 30,
    "^BSESN": 25,
    "SENSEX": 25,
    "BSE.NS": 200,
    "FINNIFTY": 60,
    "MIDCPNIFTY": 120,
    "NIFTYNXT50": 25,
    "RELIANCE.NS": 250,
    "HDFCBANK.NS": 550,
    "TCS.NS": 175,
    "INFY.NS": 400,
    "SBIN.NS": 750,
    "ICICIBANK.NS": 700,
}

WEEKLY_EXPIRY_SYMBOLS = {"^NSEI", "NIFTY", "NIFTY50", "^BSESN", "SENSEX"}

DEFAULT_SPOT_SEEDS = {
    "^NSEI": 24450.0,
    "NIFTY": 24450.0,
    "^NSEBANK": 52100.0,
    "BANKNIFTY": 52100.0,
    "^BSESN": 82249.0,
    "SENSEX": 82249.0,
    "FINNIFTY": 23800.0,
    "RELIANCE.NS": 1280.0,
    "HDFCBANK.NS": 1740.0,
    "TCS.NS": 4120.0,
    "INFY.NS": 1910.0,
    "AAPL": 235.0,
}


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes_price(
    spot: float,
    strike: float,
    option_type: str,
    days_to_expiry: float = 5.0,
    iv: float = 0.16,
    rate: float = 0.065,
) -> float:
    """Black-Scholes-Merton European option price (floored at intrinsic + min tick)."""
    s = max(1.0, float(spot))
    k = max(1.0, float(strike))
    t = max(1.0 / 365.0, float(days_to_expiry) / 365.0)
    sigma = max(0.05, min(1.5, float(iv)))
    opt = option_type.upper()

    d1 = (math.log(s / k) + (rate + 0.5 * sigma * sigma) * t) / (sigma * math.sqrt(t))
    d2 = d1 - sigma * math.sqrt(t)

    if opt == "CE":
        price = s * _norm_cdf(d1) - k * math.exp(-rate * t) * _norm_cdf(d2)
        intrinsic = max(0.0, s - k)
    else:
        price = k * math.exp(-rate * t) * _norm_cdf(-d2) - s * _norm_cdf(-d1)
        intrinsic = max(0.0, k - s)

    return round(max(0.5, intrinsic, price), 2)


def black_scholes_greeks(
    spot: float,
    strike: float,
    option_type: str,
    days_to_expiry: float,
    iv: float,
    rate: float = 0.065,
) -> dict[str, float]:
    """Compute approximate Delta and daily Theta using stdlib math (no external deps)."""
    s = max(1.0, float(spot))
    k = max(1.0, float(strike))
    t = max(1.0 / 365.0, float(days_to_expiry) / 365.0)
    sigma = max(0.05, min(1.5, float(iv)))
    sqrt_t = math.sqrt(t)
    d1 = (math.log(s / k) + (rate + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    pdf_d1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    opt = option_type.upper()
    if opt == "CE":
        delta = _norm_cdf(d1)
        theta_annual = -(s * pdf_d1 * sigma) / (2.0 * sqrt_t) - rate * k * math.exp(-rate * t) * _norm_cdf(d2)
    else:
        delta = _norm_cdf(d1) - 1.0
        theta_annual = -(s * pdf_d1 * sigma) / (2.0 * sqrt_t) + rate * k * math.exp(-rate * t) * _norm_cdf(-d2)
    return {
        "delta": round(delta, 3),
        "theta_per_day": round(theta_annual / 365.0, 2),
    }


def infer_strike_step(spot: float, symbol: str = "") -> float:
    sym = symbol.upper()
    if "BANK" in sym:
        return 100.0
    if "NSEI" in sym or sym == "NIFTY" or "FINNIFTY" in sym:
        return 50.0
    if spot >= 20000:
        return 100.0
    if spot >= 5000:
        return 50.0
    if spot >= 1000:
        return 20.0
    if spot >= 300:
        return 10.0
    return 5.0


def infer_lot_size(symbol: str) -> int:
    sym = symbol.upper().strip()
    if sym in DEFAULT_LOT_SIZES:
        return DEFAULT_LOT_SIZES[sym]
    return 50 if sym.startswith("^") else 100


def _is_weekly_expiry_symbol(symbol: str) -> bool:
    return str(symbol or "^NSEI").upper().strip() in WEEKLY_EXPIRY_SYMBOLS


def _last_tuesday_of_month(year: int, month: int) -> datetime:
    """Return the last Tuesday (weekday=1) of the given year/month."""
    if month == 12:
        next_m = datetime(year + 1, 1, 1)
    else:
        next_m = datetime(year, month + 1, 1)
    last_day = next_m - timedelta(days=1)
    offset = (last_day.weekday() - 1) % 7
    return last_day - timedelta(days=offset)


def next_weekly_expiry(symbol: str = "^NSEI") -> tuple[str, float]:
    """Return nearest upcoming NSE expiry YYYY-MM-DD and DTE (weekly Tuesday for NIFTY, monthly last Tuesday otherwise).

    On expiry day before 15:00 IST, returns today's expiry date (DTE clamped >= 1 for BS pricing consistency).
    """
    now = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
    if _is_weekly_expiry_symbol(symbol):
        target_weekday = 1  # Tue=1 (NSE shifted index/stock expiries to Tuesday)
        days_ahead = (target_weekday - now.weekday()) % 7
        candidate = now.date() + timedelta(days=days_ahead)
        while True:
            expiry = adjust_to_prev_trading_day(candidate)
            if expiry > now.date() or (expiry == now.date() and now.hour < 15):
                break
            candidate += timedelta(days=7)
        dte = max(1, (expiry - now.date()).days)
        return expiry.isoformat(), float(dte)

    # Monthly-only contract (BANKNIFTY, FINNIFTY, MIDCPNIFTY, F&O stocks): last Tuesday of current or next month
    cand = _last_tuesday_of_month(now.year, now.month)
    expiry = adjust_to_prev_trading_day(cand.date())
    if expiry < now.date() or (expiry == now.date() and now.hour >= 15):
        next_year, next_month = (now.year + 1, 1) if now.month == 12 else (now.year, now.month + 1)
        cand = _last_tuesday_of_month(next_year, next_month)
        expiry = adjust_to_prev_trading_day(cand.date())
    dte = max(1, (expiry - now.date()).days)
    return expiry.isoformat(), float(dte)


def select_strike(spot: float, strike_step: float, option_type: str, strike_mode: str = "ATM") -> float:
    atm = round(spot / strike_step) * strike_step
    mode = strike_mode.upper().strip()
    opt = option_type.upper().strip()
    offset = 0
    if mode == "ITM1":
        offset = -1 if opt == "CE" else 1
    elif mode == "OTM1":
        offset = 1 if opt == "CE" else -1
    elif mode == "OTM2":
        offset = 2 if opt == "CE" else -2
    return round(atm + offset * strike_step, 2)


def make_contract_symbol(symbol: str, expiry: str, strike: float, option_type: str) -> str:
    clean = re.sub(r"^\^", "", symbol.upper().strip())
    clean = re.sub(r"\.(NS|BO)$", "", clean)
    if clean == "NSEI":
        clean = "NIFTY"
    elif clean == "NSEBANK":
        clean = "BANKNIFTY"
    exp_compact = expiry.replace("-", "")[2:] if expiry else "NEXT"
    strike_str = str(int(round(strike))) if float(strike).is_integer() else str(round(strike, 1))
    return f"{clean} {exp_compact} {strike_str} {option_type.upper()}"


def estimate_fees(price: float, quantity: int) -> float:
    """Realistic flat brokerage + exchange/STT/GST estimate for NSE options."""
    turnover = max(0.0, float(price) * int(quantity))
    brokerage = 20.0
    taxes = turnover * 0.0008
    return round(brokerage + taxes, 2)
