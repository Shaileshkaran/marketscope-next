"""Technical indicators, Pivot Points, Swing High/Low clusters, and Resistance/Support zones."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add EMA, RSI, MACD, Bollinger Bands, ATR, and VWAP-proxy columns."""
    out = df.copy()
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    vol = out["volume"].astype(float)

    out["ema_20"] = close.ewm(span=20, adjust=False).mean()
    out["ema_50"] = close.ewm(span=50, adjust=False).mean()
    out["ema_200"] = close.ewm(span=200, adjust=False).mean()

    # RSI (14) using Wilder smoothing
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    # Bollinger Bands (20, 2)
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    out["bb_mid"] = bb_mid
    out["bb_upper"] = bb_mid + 2.0 * bb_std
    out["bb_lower"] = bb_mid - 2.0 * bb_std
    out["bb_pctb"] = ((close - out["bb_lower"]) / (out["bb_upper"] - out["bb_lower"]).replace(0.0, np.nan)).fillna(0.5)

    # ATR (14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = tr.ewm(alpha=1 / 14, min_periods=1, adjust=False).mean()
    out["atr_pct"] = (out["atr_14"] / close.replace(0.0, np.nan)) * 100.0

    # Relative Volume (20)
    vol_ma = vol.rolling(20).mean().replace(0.0, np.nan)
    out["vol_ratio"] = (vol / vol_ma).fillna(1.0)

    return out


def compute_pivots(high: float, low: float, close: float) -> dict[str, dict[str, float]]:
    """Compute Classic, Camarilla, and Fibonacci pivot levels from prior session H/L/C."""
    rng = max(0.01, high - low)
    p = (high + low + close) / 3.0

    classic = {
        "R3": round(high + 2.0 * (p - low), 2),
        "R2": round(p + rng, 2),
        "R1": round(2.0 * p - low, 2),
        "P": round(p, 2),
        "S1": round(2.0 * p - high, 2),
        "S2": round(p - rng, 2),
        "S3": round(low - 2.0 * (high - p), 2),
    }

    camarilla = {
        "H4": round(close + rng * 1.1 / 2.0, 2),
        "H3": round(close + rng * 1.1 / 4.0, 2),
        "L3": round(close - rng * 1.1 / 4.0, 2),
        "L4": round(close - rng * 1.1 / 2.0, 2),
    }

    fibonacci = {
        "R3": round(p + 1.000 * rng, 2),
        "R2": round(p + 0.618 * rng, 2),
        "R1": round(p + 0.382 * rng, 2),
        "P": round(p, 2),
        "S1": round(p - 0.382 * rng, 2),
        "S2": round(p - 0.618 * rng, 2),
        "S3": round(p - 1.000 * rng, 2),
    }

    return {"classic": classic, "camarilla": camarilla, "fibonacci": fibonacci}


def _find_swings(df: pd.DataFrame, window: int = 4) -> tuple[list[float], list[float]]:
    """Identify local fractal swing highs and swing lows over recent history."""
    sub = df.tail(180).reset_index(drop=True)
    highs = sub["high"].values
    lows = sub["low"].values
    swing_highs: list[float] = []
    swing_lows: list[float] = []

    for i in range(window, len(sub) - window):
        if highs[i] == max(highs[i - window : i + window + 1]):
            swing_highs.append(float(highs[i]))
        if lows[i] == min(lows[i - window : i + window + 1]):
            swing_lows.append(float(lows[i]))

    return swing_highs, swing_lows


def _cluster_levels(levels: list[float], tolerance_pct: float = 0.0065) -> list[dict[str, Any]]:
    """Cluster nearby swing levels into price zones with touch count."""
    if not levels:
        return []
    sorted_lvls = sorted(levels)
    clusters: list[list[float]] = [[sorted_lvls[0]]]
    for lvl in sorted_lvls[1:]:
        anchor = float(np.mean(clusters[-1]))
        if abs(lvl - anchor) / max(anchor, 1e-6) <= tolerance_pct:
            clusters[-1].append(lvl)
        else:
            clusters.append([lvl])

    zones = []
    for c in clusters:
        zones.append(
            {
                "price": round(float(np.mean(c)), 2),
                "low": round(float(min(c)), 2),
                "high": round(float(max(c)), 2),
                "touches": len(c),
            }
        )
    return zones


def compute_fib_extensions(df: pd.DataFrame, spot: float) -> dict[str, float]:
    """Compute Fibonacci retracement/extension levels from the recent 60-bar swing range."""
    recent = df.tail(60)
    swing_high = float(recent["high"].max())
    swing_low = float(recent["low"].min())
    diff = max(0.01, swing_high - swing_low)

    return {
        "swing_high_60d": round(swing_high, 2),
        "swing_low_60d": round(swing_low, 2),
        "ret_382": round(swing_high - 0.382 * diff, 2),
        "ret_500": round(swing_high - 0.500 * diff, 2),
        "ret_618": round(swing_high - 0.618 * diff, 2),
        "ext_1272": round(swing_low + 1.272 * diff, 2),
        "ext_1618": round(swing_low + 1.618 * diff, 2),
    }


def analyze_levels(df_ind: pd.DataFrame, round_step: float = 500.0, option_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    """Aggregate all support/resistance methods and score confluence resistance zones."""
    latest = df_ind.iloc[-1]
    prev = df_ind.iloc[-2]
    spot = float(latest["close"])
    atr = float(latest["atr_14"])

    # Daily pivots from previous bar + Weekly pivots from last 5 bars
    daily_pivots = compute_pivots(float(prev["high"]), float(prev["low"]), float(prev["close"]))
    last_5 = df_ind.iloc[-6:-1] if len(df_ind) >= 7 else df_ind.iloc[:-1]
    weekly_pivots = compute_pivots(float(last_5["high"].max()), float(last_5["low"].min()), float(last_5["close"].iloc[-1]))

    swing_highs, swing_lows = _find_swings(df_ind, window=4)
    res_clusters = _cluster_levels([x for x in swing_highs if x > spot * 0.998], tolerance_pct=0.007)
    sup_clusters = _cluster_levels([x for x in swing_lows if x < spot * 1.002], tolerance_pct=0.007)
    fibs = compute_fib_extensions(df_ind, spot)

    # Psychological round levels above & below spot
    round_above = round((np.floor(spot / round_step) + 1) * round_step, 2)
    round_below = round((np.ceil(spot / round_step) - 1) * round_step, 2)
    if round_above <= spot:
        round_above += round_step
    if round_below >= spot:
        round_below -= round_step

    # Collect candidate resistance & support signals for confluence scoring
    res_candidates: list[dict[str, Any]] = []
    sup_candidates: list[dict[str, Any]] = []

    def add_candidate(target_list: list[dict[str, Any]], price: float, label: str, weight: float, kind: str) -> None:
        if price <= 0:
            return
        dist_pct = ((price - spot) / spot) * 100.0
        target_list.append(
            {
                "price": round(float(price), 2),
                "label": label,
                "weight": float(weight),
                "kind": kind,
                "distance_pct": round(dist_pct, 2),
            }
        )

    # Add Classic & Weekly pivots above/below
    for name, val in [
        ("Daily R1", daily_pivots["classic"]["R1"]),
        ("Daily R2", daily_pivots["classic"]["R2"]),
        ("Daily Cam H3", daily_pivots["camarilla"]["H3"]),
        ("Daily Cam H4", daily_pivots["camarilla"]["H4"]),
        ("Weekly R1", weekly_pivots["classic"]["R1"]),
        ("Weekly R2", weekly_pivots["classic"]["R2"]),
        ("Fib 1.272 Ext", fibs["ext_1272"]),
        ("60d Swing High", fibs["swing_high_60d"]),
        ("BB Upper (20,2)", float(latest["bb_upper"])),
        ("Round Level", round_above),
        ("Round Level +1", round_above + round_step),
    ]:
        if val > spot * 1.001:
            w = 1.6 if "Weekly" in name or "Swing" in name else (1.3 if "Daily R1" in name or "BB" in name else 1.0)
            add_candidate(res_candidates, val, name, w, "technical")

    for name, val in [
        ("Daily S1", daily_pivots["classic"]["S1"]),
        ("Daily S2", daily_pivots["classic"]["S2"]),
        ("Daily Cam L3", daily_pivots["camarilla"]["L3"]),
        ("Daily Cam L4", daily_pivots["camarilla"]["L4"]),
        ("Weekly S1", weekly_pivots["classic"]["S1"]),
        ("Weekly S2", weekly_pivots["classic"]["S2"]),
        ("60d Swing Low", fibs["swing_low_60d"]),
        ("BB Lower (20,2)", float(latest["bb_lower"])),
        ("Round Level", round_below),
        ("Round Level -1", round_below - round_step),
    ]:
        if val < spot * 0.999:
            w = 1.6 if "Weekly" in name or "Swing" in name else (1.3 if "Daily S1" in name or "BB" in name else 1.0)
            add_candidate(sup_candidates, val, name, w, "technical")

    # Dynamic EMAs
    for period, label in [(20, "EMA 20"), (50, "EMA 50"), (200, "EMA 200")]:
        ema_val = float(latest[f"ema_{period}"])
        if ema_val > spot * 1.001:
            add_candidate(res_candidates, ema_val, label, 1.4 if period >= 50 else 1.1, "moving_avg")
        elif ema_val < spot * 0.999:
            add_candidate(sup_candidates, ema_val, label, 1.4 if period >= 50 else 1.1, "moving_avg")

    # Swing clusters
    for z in res_clusters:
        add_candidate(res_candidates, z["price"], f"Swing High ({z['touches']}x)", 1.2 + 0.5 * z["touches"], "swing")
    for z in sup_clusters:
        add_candidate(sup_candidates, z["price"], f"Swing Low ({z['touches']}x)", 1.2 + 0.5 * z["touches"], "swing")

    # Option OI Walls (if available)
    if option_summary:
        for idx, wall in enumerate(option_summary.get("top_call_walls", [])[:3]):
            strike = float(wall["strike"])
            if strike > spot * 0.999:
                add_candidate(res_candidates, strike, f"Call OI Wall #{idx + 1}", 2.2 - idx * 0.35, "options_oi")
        for idx, wall in enumerate(option_summary.get("top_put_walls", [])[:3]):
            strike = float(wall["strike"])
            if strike < spot * 1.001:
                add_candidate(sup_candidates, strike, f"Put OI Wall #{idx + 1}", 2.2 - idx * 0.35, "options_oi")

    def build_confluence_zones(candidates: list[dict[str, Any]], ascending: bool = True) -> list[dict[str, Any]]:
        if not candidates:
            return []
        ordered = sorted(candidates, key=lambda x: x["price"], reverse=not ascending)
        grouped: list[list[dict[str, Any]]] = []
        tol = min(spot * 0.0075, max(spot * 0.0032, atr * 0.42))
        for item in ordered:
            if not grouped:
                grouped.append([item])
                continue
            anchor = grouped[-1][0]["price"]
            if abs(item["price"] - anchor) <= tol:
                grouped[-1].append(item)
            else:
                grouped.append([item])

        zones = []
        for grp in grouped:
            prices = [g["price"] for g in grp]
            weights = [g["weight"] for g in grp]
            w_price = float(np.average(prices, weights=weights))
            score = round(sum(weights), 2)
            dist_pct = ((w_price - spot) / spot) * 100.0
            # Deduplicate source labels preserving highest-weight order
            ordered_sources = [g["label"] for g in sorted(grp, key=lambda x: -x["weight"])]
            zones.append(
                {
                    "price": round(w_price, 2),
                    "zone_low": round(min(prices), 2),
                    "zone_high": round(max(prices), 2),
                    "distance_pct": round(dist_pct, 2),
                    "score": score,
                    "strength": "Strong" if score >= 3.8 else ("Moderate" if score >= 2.2 else "Minor"),
                    "sources": ordered_sources[:6],
                    "has_options_oi": any(g["kind"] == "options_oi" for g in grp),
                }
            )
        return zones[:5]

    resistance_zones = build_confluence_zones(res_candidates, ascending=True)
    support_zones = build_confluence_zones(sup_candidates, ascending=False)

    # Trend summary from indicators
    ema20 = float(latest["ema_20"])
    ema50 = float(latest["ema_50"])
    ema200 = float(latest["ema_200"])
    rsi = float(latest["rsi_14"])
    macd_hist = float(latest["macd_hist"])

    trend_score = 0
    trend_notes = []
    if spot > ema20:
        trend_score += 1
        trend_notes.append("Price above EMA 20")
    else:
        trend_score -= 1
        trend_notes.append("Price below EMA 20")

    if ema20 > ema50:
        trend_score += 1
        trend_notes.append("EMA 20 above EMA 50 (bullish stack)")
    else:
        trend_score -= 1
        trend_notes.append("EMA 20 below EMA 50 (bearish stack)")

    if spot > ema200:
        trend_score += 1
        trend_notes.append("Price above EMA 200 (long-term uptrend)")
    else:
        trend_score -= 1
        trend_notes.append("Price below EMA 200 (long-term downtrend)")

    if macd_hist > 0:
        trend_score += 1
        trend_notes.append("MACD histogram positive")
    else:
        trend_score -= 1
        trend_notes.append("MACD histogram negative")

    if trend_score >= 2:
        tech_bias = "Bullish"
    elif trend_score <= -2:
        tech_bias = "Bearish"
    else:
        tech_bias = "Neutral / Sideways"

    day_chg = float(latest["close"] - prev["close"])
    day_chg_pct = (day_chg / float(prev["close"])) * 100.0

    return {
        "spot": round(spot, 2),
        "prev_close": round(float(prev["close"]), 2),
        "change": round(day_chg, 2),
        "change_pct": round(day_chg_pct, 2),
        "date": str(latest["date"]),
        "atr_14": round(atr, 2),
        "atr_pct": round(float(latest["atr_pct"]), 2),
        "expected_1d_range": {
            "low": round(spot - atr, 2),
            "high": round(spot + atr, 2),
        },
        "indicators": {
            "ema_20": round(ema20, 2),
            "ema_50": round(ema50, 2),
            "ema_200": round(ema200, 2),
            "rsi_14": round(rsi, 2),
            "macd_hist": round(macd_hist, 4),
            "bb_upper": round(float(latest["bb_upper"]), 2),
            "bb_lower": round(float(latest["bb_lower"]), 2),
            "bb_pctb": round(float(latest["bb_pctb"]), 3),
            "vol_ratio": round(float(latest["vol_ratio"]), 2),
        },
        "technical_bias": tech_bias,
        "trend_score": trend_score,
        "trend_notes": trend_notes,
        "pivots_daily": daily_pivots,
        "pivots_weekly": weekly_pivots,
        "fibonacci": fibs,
        "next_resistance": resistance_zones[0] if resistance_zones else None,
        "next_support": support_zones[0] if support_zones else None,
        "resistance_zones": resistance_zones,
        "support_zones": support_zones,
    }
