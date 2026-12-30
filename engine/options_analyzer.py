"""Option chain analyzer: OI walls, PCR, Max Pain, IV skew, and expected expiry move."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _classify_oi_action(chg_oi: float, side: str) -> str:
    if chg_oi > 0:
        return "Fresh Call Writing (Resistance)" if side == "call" else "Fresh Put Writing (Support)"
    if chg_oi < 0:
        return "Call Short Covering (Bullish)" if side == "call" else "Put Unwinding (Bearish)"
    return "Unchanged"


def compute_max_pain(chain: pd.DataFrame) -> float:
    """Find the strike where option buyers suffer minimum intrinsic payout (Max Pain)."""
    strikes = chain["strike"].astype(float).values
    call_oi = chain["call_oi"].astype(float).values
    put_oi = chain["put_oi"].astype(float).values

    min_pain = float("inf")
    max_pain_strike = float(strikes[len(strikes) // 2])

    for expiry_price in strikes:
        call_payout = np.sum(np.maximum(0.0, expiry_price - strikes) * call_oi)
        put_payout = np.sum(np.maximum(0.0, strikes - expiry_price) * put_oi)
        total = float(call_payout + put_payout)
        if total < min_pain:
            min_pain = total
            max_pain_strike = float(expiry_price)

    return round(max_pain_strike, 2)


def analyze_option_chain(chain: pd.DataFrame, spot: float, is_demo: bool = True) -> dict[str, Any]:
    """Extract actionable OI walls, PCR, Max Pain, IV skew, and straddle implied range."""
    df = chain.sort_values("strike").reset_index(drop=True).copy()

    total_call_oi = float(df["call_oi"].sum())
    total_put_oi = float(df["put_oi"].sum())
    pcr_overall = round(total_put_oi / max(total_call_oi, 1.0), 2)

    # Near-ATM PCR (within 3% of spot)
    near_atm = df[(df["strike"] >= spot * 0.97) & (df["strike"] <= spot * 1.03)]
    if near_atm.empty:
        near_atm = df
    pcr_atm = round(float(near_atm["put_oi"].sum()) / max(float(near_atm["call_oi"].sum()), 1.0), 2)

    # ATM strike & Straddle implied move
    atm_idx = int((df["strike"] - spot).abs().idxmin())
    atm_row = df.iloc[atm_idx]
    atm_strike = float(atm_row["strike"])
    atm_straddle = round(float(atm_row["call_ltp"] + atm_row["put_ltp"]), 2)
    implied_move_pct = round((atm_straddle / max(spot, 1e-6)) * 100.0, 2) if atm_straddle > 0 else 0.0

    # Top Call OI walls (resistance candidates) and Put OI walls (support candidates)
    top_calls = df.sort_values("call_oi", ascending=False).head(3)
    top_puts = df.sort_values("put_oi", ascending=False).head(3)

    top_call_walls = [
        {
            "strike": round(float(r["strike"]), 2),
            "oi": int(r["call_oi"]),
            "chg_oi": int(r["call_chg_oi"]),
            "iv": round(float(r["call_iv"]), 2),
            "distance_pct": round(((float(r["strike"]) - spot) / spot) * 100.0, 2),
            "signal": _classify_oi_action(float(r["call_chg_oi"]), "call"),
        }
        for _, r in top_calls.iterrows()
    ]

    top_put_walls = [
        {
            "strike": round(float(r["strike"]), 2),
            "oi": int(r["put_oi"]),
            "chg_oi": int(r["put_chg_oi"]),
            "iv": round(float(r["put_iv"]), 2),
            "distance_pct": round(((float(r["strike"]) - spot) / spot) * 100.0, 2),
            "signal": _classify_oi_action(float(r["put_chg_oi"]), "put"),
        }
        for _, r in top_puts.iterrows()
    ]

    max_pain = compute_max_pain(df)

    # IV skew: average Put IV below ATM vs Call IV above ATM
    otm_puts = df[(df["strike"] < atm_strike) & (df["put_iv"] > 0)].tail(4)
    otm_calls = df[(df["strike"] > atm_strike) & (df["call_iv"] > 0)].head(4)
    put_iv_avg = float(otm_puts["put_iv"].mean()) if not otm_puts.empty else 0.0
    call_iv_avg = float(otm_calls["call_iv"].mean()) if not otm_calls.empty else 0.0
    iv_skew = round(put_iv_avg - call_iv_avg, 2)

    if pcr_overall >= 1.15:
        pcr_bias = "Bullish (strong Put writing base)"
    elif pcr_overall <= 0.82:
        pcr_bias = "Bearish (heavy Call writing overhead)"
    else:
        pcr_bias = "Neutral / Range-bound"

    chain_rows = [
        {
            "strike": round(float(r["strike"]), 2),
            "call_oi": int(r["call_oi"]),
            "call_chg_oi": int(r["call_chg_oi"]),
            "call_iv": round(float(r["call_iv"]), 2),
            "call_ltp": round(float(r["call_ltp"]), 2),
            "put_oi": int(r["put_oi"]),
            "put_chg_oi": int(r["put_chg_oi"]),
            "put_iv": round(float(r["put_iv"]), 2),
            "put_ltp": round(float(r["put_ltp"]), 2),
        }
        for _, r in df.iterrows()
    ]

    return {
        "is_demo": is_demo,
        "spot": round(spot, 2),
        "atm_strike": round(atm_strike, 2),
        "max_pain": max_pain,
        "total_call_oi": int(total_call_oi),
        "total_put_oi": int(total_put_oi),
        "pcr_overall": pcr_overall,
        "pcr_atm": pcr_atm,
        "pcr_bias": pcr_bias,
        "atm_straddle": atm_straddle,
        "implied_move_pct": implied_move_pct,
        "implied_range": {
            "low": round(spot - atm_straddle, 2),
            "high": round(spot + atm_straddle, 2),
        },
        "iv_skew": iv_skew,
        "atm_call_iv": round(float(atm_row["call_iv"]), 2),
        "atm_put_iv": round(float(atm_row["put_iv"]), 2),
        "top_call_walls": top_call_walls,
        "top_put_walls": top_put_walls,
        "chain": chain_rows,
    }
