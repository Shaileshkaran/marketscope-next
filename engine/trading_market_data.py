"""Trading market data."""

from __future__ import annotations

import math
import random
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from engine.trading_pricing import DEFAULT_SPOT_SEEDS


def _stdlib_market_snapshot(symbol: str, seed_spot: Optional[float] = None) -> dict[str, Any]:
    """Pure-stdlib technical snapshot fallback when pandas/numpy/network are unavailable."""
    sym = symbol.upper().strip()
    base = float(seed_spot) if seed_spot and seed_spot > 0 else DEFAULT_SPOT_SEEDS.get(sym, 24450.0)
    # Deterministic gentle intraday wave plus small drift
    minute_bucket = int(datetime.now(timezone.utc).timestamp() // 30)
    rng = random.Random(f"{sym}:{minute_bucket}")
    drift_pct = math.sin(minute_bucket / 6.0) * 0.0045 + rng.uniform(-0.0022, 0.0022)
    spot = round(base * (1.0 + drift_pct), 2)
    prev_close = round(base, 2)
    chg_pct = round(((spot - prev_close) / max(prev_close, 1e-6)) * 100.0, 2)

    atr = round(base * (0.0095 if sym.startswith("^") else 0.0175), 2)
    r1 = round(prev_close + atr * 0.65, 2)
    r2 = round(prev_close + atr * 1.25, 2)
    s1 = round(prev_close - atr * 0.65, 2)
    s2 = round(prev_close - atr * 1.25, 2)
    ema20 = round(prev_close * (1.0 - 0.0012 if drift_pct > 0 else 1.0 + 0.0012), 2)
    ema50 = round(prev_close * 0.9985, 2)

    trend_score = 0
    if spot > ema20:
        trend_score += 1
    else:
        trend_score -= 1
    if ema20 >= ema50:
        trend_score += 1
    else:
        trend_score -= 1
    if chg_pct > 0.15:
        trend_score += 1
    elif chg_pct < -0.15:
        trend_score -= 1

    rsi = round(max(22.0, min(78.0, 50.0 + drift_pct * 3200.0)), 2)
    return {
        "spot": spot,
        "prev_close": prev_close,
        "change_pct": chg_pct,
        "atr_14": atr,
        "rsi_14": rsi,
        "ema_20": ema20,
        "ema_50": ema50,
        "trend_score": trend_score,
        "iv": 0.16 if sym.startswith("^") else 0.24,
        "next_resistance": {"price": r1, "distance_pct": round(((r1 - spot) / spot) * 100.0, 2), "strength": "Moderate"},
        "resistance_zones": [
            {"price": r1, "distance_pct": round(((r1 - spot) / spot) * 100.0, 2), "strength": "Moderate"},
            {"price": r2, "distance_pct": round(((r2 - spot) / spot) * 100.0, 2), "strength": "Strong"},
        ],
        "next_support": {"price": s1, "distance_pct": round(((s1 - spot) / spot) * 100.0, 2), "strength": "Moderate"},
        "support_zones": [
            {"price": s1, "distance_pct": round(((s1 - spot) / spot) * 100.0, 2), "strength": "Moderate"},
            {"price": s2, "distance_pct": round(((s2 - spot) / spot) * 100.0, 2), "strength": "Strong"},
        ],
        "pcr_overall": 1.08 if chg_pct >= 0 else 0.86,
        "engine_mode": "stdlib_sim",
        "is_simulated": True,
        "options_is_demo": True,
        "note": "Running stdlib simulation model (install engine/requirements.txt in .venv for live Yahoo/5paisa/ML analysis).",
    }


def _full_market_snapshot(
    symbol: str,
    source: str = "sample",
    broker_creds: Optional[dict[str, Any]] = None,
    include_ml: bool = False,
    selected_expiry: str = "",
) -> dict[str, Any]:
    """Use MarketScope's real Python analysis modules when installed; fallback cleanly to stdlib."""
    try:
        import engine.analyze as analyze_mod
    except Exception as exc:
        fb = _stdlib_market_snapshot(symbol)
        fb["fallback_notice"] = f"Analysis engine unavailable ({exc}); using simulated stdlib snapshot."
        return fb

    if source == "5paisa" and broker_creds:
        try:
            client = _build_user_5paisa_client(broker_creds)
            snap = _snapshot_from_user_5paisa(client, symbol, selected_expiry=selected_expiry)
            if snap:
                return snap
        except Exception as exc:
            fallback = _stdlib_market_snapshot(symbol)
            fallback["option_chain_error"] = str(exc)
            fallback["fallback_notice"] = f"5paisa snapshot failed ({exc}); fell back to simulated stdlib snapshot."
            fallback["note"] = f"5paisa snapshot fallback: {exc}"
            return fallback

    try:
        effective_source = source if source in ("sample", "eod_free", "live", "5paisa", "mofsl", "nifty50_cache") else "sample"
        res = analyze_mod.run_analysis(
            symbol=symbol,
            source=effective_source,
            horizon=1,
            allow_live_news=False,
            fast=not include_ml,
        )
        levels = res["levels"]
        opts = res["options"]
        atm_iv = float(opts.get("atm_call_iv") or opts.get("atm_put_iv") or 16.0) / 100.0
        meta_obj = res.get("meta", {}) or {}
        meta_src = str(meta_obj.get("source") or "")
        is_demo = bool(meta_obj.get("is_demo", False))
        options_is_demo = bool(meta_obj.get("options_is_demo", False))
        fallback_notice = meta_obj.get("fallback_notice") or None
        is_5paisa_live = meta_src == "5paisa" and not is_demo
        is_mofsl_live = meta_src == "mofsl" and not is_demo
        if is_5paisa_live:
            engine_mode = "5paisa_live"
        elif is_mofsl_live:
            engine_mode = "mofsl_live"
        elif is_demo and effective_source != "sample":
            engine_mode = "sample_fallback"
        else:
            engine_mode = "full_engine"
        snap_out = {
            "spot": float(levels["spot"]),
            "prev_close": float(levels["prev_close"]),
            "change_pct": float(levels["change_pct"]),
            "atr_14": float(levels["atr_14"]),
            "daily_atr_14": float(levels["atr_14"]),
            "rsi_14": float(levels["indicators"]["rsi_14"]),
            "ema_20": float(levels["indicators"]["ema_20"]),
            "ema_50": float(levels["indicators"]["ema_50"]),
            "trend_score": int(res["summary"]["signal_score"]),
            "iv": max(0.08, min(1.2, atm_iv)),
            "next_resistance": levels.get("next_resistance"),
            "resistance_zones": levels.get("resistance_zones", []),
            "next_support": levels.get("next_support"),
            "support_zones": levels.get("support_zones", []),
            "pcr_overall": float(opts.get("pcr_overall", 1.0)),
            "option_chain": opts.get("chain", []),
            "history_bars": res.get("chart_bars", []),
            "ml_summary": res.get("ml"),
            "signal_timeframe": "1d",
            "engine_mode": engine_mode,
            "is_simulated": is_demo,
            "options_is_demo": options_is_demo,
            "fallback_notice": fallback_notice,
            "note": meta_obj.get("note", ""),
        }
        if effective_source == "live":
            snap_out = _enrich_snapshot_yfinance_5m(symbol, snap_out)
        return snap_out
    except Exception as exc:
        fb = _stdlib_market_snapshot(symbol)
        fb["fallback_notice"] = f"Analysis engine failed ({exc}); fell back to simulated stdlib snapshot."
        fb["note"] = f"Used stdlib fallback ({exc})."
        return fb


def _build_user_5paisa_client(creds: dict[str, Any]):
    """Build an authenticated FivePaisaClient using per-user decrypted credentials (never global .env)."""
    try:
        from engine.broker_5paisa import _configure_ipv4_if_enabled
        _configure_ipv4_if_enabled()
    except Exception:
        pass
    from py5paisa import FivePaisaClient

    try:
        from loguru import logger as _py5_logger

        _py5_logger.remove()
        _py5_logger.add(sys.stderr, level="WARNING", format="py5paisa | {message}")
    except Exception:
        pass

    cred_map = {
        "APP_NAME": creds.get("app_name", ""),
        "APP_SOURCE": creds.get("app_source", ""),
        "USER_ID": creds.get("user_id", ""),
        "PASSWORD": creds.get("password", ""),
        "USER_KEY": creds.get("user_key", ""),
        "ENCRYPTION_KEY": creds.get("encryption_key", ""),
    }
    client = FivePaisaClient(cred=cred_map)
    from engine.broker_5paisa import (
        IST,
        _apply_access_token,
        _decode_jwt_payload,
        _exchange_request_token,
        _is_jwt_expired,
        _is_request_token_jwt,
        _load_cached_access_token,
    )

    def _expiry_detail(tok: str, label: str) -> str:
        exp_val = _decode_jwt_payload(tok).get("exp")
        try:
            exp_dt = datetime.fromtimestamp(float(exp_val), tz=IST).strftime("%Y-%m-%d %H:%M IST")
            now_dt = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
            return f"Configured 5paisa {label} expired at {exp_dt} (now {now_dt})."
        except Exception:
            return f"Configured 5paisa {label} is expired."

    client_code = str(creds.get("client_code") or "").strip()
    access_token = str(creds.get("access_token") or "").strip()
    response_token = str(creds.get("response_token") or "").strip()
    pin = str(creds.get("pin") or "").strip()
    totp = str(creds.get("totp") or "").strip()
    totp_secret = str(creds.get("totp_secret") or "").strip()
    saw_token = False
    last_token_err = None

    for var_label, candidate in (("AccessToken", access_token), ("RequestToken", response_token)):
        if not candidate:
            continue
        saw_token = True
        claims = _decode_jwt_payload(candidate)
        jwt_code = str(claims.get("unique_name") or "").strip()
        eff_code = client_code or jwt_code
        if _is_request_token_jwt(candidate):
            # A 60-min RequestToken can still be active all day via its cached exchanged AccessToken
            cached_tok, cached_code = _load_cached_access_token(candidate)
            if cached_tok:
                _apply_access_token(client, cached_tok, cached_code or eff_code)
                return client
            if _is_jwt_expired(candidate):
                last_token_err = _expiry_detail(candidate, "RequestToken")
                continue
            try:
                access_tok, exchanged_code = _exchange_request_token(client, cred_map, candidate)
                _apply_access_token(client, access_tok, exchanged_code or eff_code)
                return client
            except Exception as exc:
                last_token_err = f"5paisa RequestToken exchange failed: {exc}"
                continue
        if not _is_jwt_expired(candidate):
            _apply_access_token(client, candidate, eff_code)
            return client
        last_token_err = _expiry_detail(candidate, var_label)

    if pin and (totp or totp_secret) and client_code:
        if not totp:
            import pyotp
            totp = pyotp.TOTP(totp_secret).now()
        client.get_totp_session(client_code, totp, pin)
        tok = str(getattr(client, "access_token", "") or getattr(client, "Jwt_token", "") or "").strip()
        if not tok:
            raise RuntimeError("5paisa TOTP login did not return an access token.")
        return client

    if saw_token:
        raise RuntimeError(
            (last_token_err or "All configured 5paisa tokens are expired.")
            + " Refresh it in Admin Console or .env (or enable TOTP auto-login)."
        )

    raise RuntimeError("No valid 5paisa token or TOTP credentials found for this user.")


def _compute_intraday_5m_context(
    raw_df_5m: Any,
    fallback_prev_close: Optional[float] = None,
    macro_res: Optional[dict[str, Any]] = None,
    macro_sup: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Build responsive 5m intraday indicators, session VWAP/TWAP, 15m ORB, and swing S/R."""
    if raw_df_5m is None:
        return None
    try:
        import pandas as pd
        from engine.broker_5paisa import IST
    except Exception:
        return None

    if getattr(raw_df_5m, "empty", True) or len(raw_df_5m) < 20:
        return None

    col_map = {str(c).strip().lower(): c for c in raw_df_5m.columns}
    dt_col = col_map.get("datetime") or col_map.get("date") or col_map.get("index")
    o_col = col_map.get("open")
    h_col = col_map.get("high")
    l_col = col_map.get("low")
    c_col = col_map.get("close")
    v_col = col_map.get("volume")
    if not (o_col and h_col and l_col and c_col):
        return None

    dt_series = pd.to_datetime(raw_df_5m[dt_col] if dt_col else raw_df_5m.index, errors="coerce")
    try:
        if getattr(dt_series.dt, "tz", None) is not None:
            dt_series = dt_series.dt.tz_convert(IST)
    except Exception:
        pass

    df = pd.DataFrame(
        {
            "dt": dt_series,
            "open": pd.to_numeric(raw_df_5m[o_col], errors="coerce"),
            "high": pd.to_numeric(raw_df_5m[h_col], errors="coerce"),
            "low": pd.to_numeric(raw_df_5m[l_col], errors="coerce"),
            "close": pd.to_numeric(raw_df_5m[c_col], errors="coerce"),
            "volume": pd.to_numeric(raw_df_5m[v_col], errors="coerce").fillna(0) if v_col else 0.0,
        }
    ).dropna(subset=["dt", "open", "high", "low", "close"])
    if len(df) < 20:
        return None

    df = df.sort_values("dt").reset_index(drop=True)
    df["session_date"] = df["dt"].dt.strftime("%Y-%m-%d")

    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_c = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_c).abs(),
            (low - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = float(tr.ewm(alpha=1 / 14, adjust=False, min_periods=1).mean().iloc[-1])

    ema_9_s = close.ewm(span=9, adjust=False).mean()
    ema_20_s = close.ewm(span=20, adjust=False).mean()
    ema_50_s = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False, min_periods=1).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False, min_periods=1).mean()
    rs = gain / loss.replace(0.0, float("nan"))
    rsi_s = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    latest_date = str(df["session_date"].iloc[-1])
    today_df = df[df["session_date"] == latest_date].copy()
    if len(today_df) == 0:
        return None

    # Session VWAP (gracefully falls back to typical-price TWAP when index volume is 0)
    tp = (today_df["high"] + today_df["low"] + today_df["close"]) / 3.0
    vol = today_df["volume"].clip(lower=0.0)
    cum_vol = vol.cumsum()
    if float(vol.sum()) > 0:
        vwap_s = (tp * vol).cumsum() / cum_vol.replace(0.0, float("nan"))
        vwap_s = vwap_s.fillna(tp.expanding().mean())
    else:
        vwap_s = tp.expanding().mean()

    spot = float(close.iloc[-1])
    last_open = float(df["open"].iloc[-1])
    prev_bar_close = float(close.iloc[-2]) if len(df) >= 2 else spot
    prev_vwap = float(vwap_s.iloc[-2]) if len(vwap_s) >= 2 else float(vwap_s.iloc[-1])
    vwap_val = float(vwap_s.iloc[-1])
    ema_9 = float(ema_9_s.iloc[-1])
    ema_20 = float(ema_20_s.iloc[-1])
    ema_50 = float(ema_50_s.iloc[-1])
    rsi_14 = float(rsi_s.iloc[-1])

    # Previous trading session close (prefer 1d prev_close when supplied)
    prev_sessions = df[df["session_date"] < latest_date]
    prev_close_5m = float(prev_sessions["close"].iloc[-1]) if len(prev_sessions) > 0 else float(today_df["open"].iloc[0])
    prev_close = float(fallback_prev_close) if (fallback_prev_close and float(fallback_prev_close) > 0) else prev_close_5m
    chg_pct = ((spot - prev_close) / max(prev_close, 1e-6)) * 100.0

    # 15-min Opening Range Breakout (first 3 completed 5m bars)
    bars_today = int(len(today_df))
    orb_df = today_df.head(3)
    orb_high = round(float(orb_df["high"].max()), 2)
    orb_low = round(float(orb_df["low"].min()), 2)
    orb_ready = bars_today >= 4
    post_orb_df = today_df.iloc[3:] if bars_today >= 4 else today_df.iloc[0:0]
    post_orb_high = round(float(post_orb_df["high"].max()), 2) if len(post_orb_df) > 0 else 0.0
    post_orb_low = round(float(post_orb_df["low"].min()), 2) if len(post_orb_df) > 0 else 0.0

    # Intraday swing S/R (use today's session once >= 6 bars, otherwise recent 24x5m = ~2h window)
    swing_df = today_df if bars_today >= 6 else df.tail(24)
    intraday_high = round(float(swing_df["high"].max()), 2)
    intraday_low = round(float(swing_df["low"].min()), 2)
    # Exclude the latest bar when computing breakout reference so a live breakout bar can clear it
    prior_swing = swing_df.iloc[:-1] if len(swing_df) >= 4 else swing_df
    swing_res_price = round(float(prior_swing["high"].max()), 2)
    swing_sup_price = round(float(prior_swing["low"].min()), 2)
    if swing_res_price <= swing_sup_price:
        swing_res_price = round(float((macro_res or {}).get("price") or spot * 1.004), 2)
        swing_sup_price = round(float((macro_sup or {}).get("price") or spot * 0.996), 2)

    # Recent 6-bar (30m) extremes so resistance tests never suffer amnesia after restarts/pullbacks
    recent_window = today_df.tail(6) if len(today_df) >= 2 else df.tail(6)
    recent_high_6 = round(float(recent_window["high"].max()), 2)
    recent_low_6 = round(float(recent_window["low"].min()), 2)
    # Recent 3-bar (15m) extremes for trend-day EMA9/EMA20 pullback continuation re-entries
    recent_window_3 = today_df.tail(3) if len(today_df) >= 2 else df.tail(3)
    recent_high_3 = round(float(recent_window_3["high"].max()), 2)
    recent_low_3 = round(float(recent_window_3["low"].min()), 2)

    # 2-bar VWAP/TWAP cross memory so 2-confirmation checks don't miss a cross at bar boundary
    prev_bars_count = min(2, max(0, len(today_df) - 1))
    recent_above_vwap_2 = False
    recent_below_vwap_2 = False
    if prev_bars_count > 0:
        for idx_back in range(1, prev_bars_count + 1):
            c_i = float(today_df["close"].iloc[-1 - idx_back])
            v_i = float(vwap_s.iloc[-1 - idx_back])
            if c_i >= v_i:
                recent_above_vwap_2 = True
            if c_i <= v_i:
                recent_below_vwap_2 = True
    else:
        recent_above_vwap_2 = prev_bar_close >= prev_vwap
        recent_below_vwap_2 = prev_bar_close <= prev_vwap

    # Responsive intraday trend score (-3 to +3)
    score = 0
    if spot > ema_9 and ema_9 >= ema_20:
        score += 1
    elif spot < ema_9 and ema_9 <= ema_20:
        score -= 1
    if spot > vwap_val:
        score += 1
    elif spot < vwap_val:
        score -= 1
    if rsi_14 >= 56.0:
        score += 1
    elif rsi_14 <= 44.0:
        score -= 1
    score = max(-3, min(3, int(score)))

    # Keep 5m intraday bar history with indicators for timeframe-matched Meta-Labeling ML
    df["ema_20"] = ema_20_s
    df["ema_50"] = ema_50_s
    df["rsi_14"] = rsi_s
    meta_5m = df.tail(180)
    meta_bars = [
        {
            "date": r["dt"].strftime("%Y-%m-%d %H:%M"),
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "volume": int(max(0.0, float(r["volume"]))),
            "ema_20": float(r["ema_20"]),
            "ema_50": float(r["ema_50"]),
            "rsi_14": float(r["rsi_14"]),
        }
        for _, r in meta_5m.iterrows()
    ]
    return {
        "signal_timeframe": "5m",
        "spot": round(spot, 2),
        "prev_close": round(prev_close, 2),
        "change_pct": round(chg_pct, 3),
        "atr_14": round(max(atr_14, 0.5), 2),
        "rsi_14": round(rsi_14, 2),
        "ema_9": round(ema_9, 2),
        "ema_20": round(ema_20, 2),
        "ema_50": round(ema_50, 2),
        "trend_score": score,
        "next_resistance": {
            "price": swing_res_price,
            "distance_pct": round(((swing_res_price - spot) / max(spot, 1e-6)) * 100.0, 2),
            "source": "5m_swing",
        },
        "next_support": {
            "price": swing_sup_price,
            "distance_pct": round(((spot - swing_sup_price) / max(spot, 1e-6)) * 100.0, 2),
            "source": "5m_swing",
        },
        "intraday": {
            "timeframe": "5m",
            "session_date": latest_date,
            "bars_today": bars_today,
            "vwap": round(vwap_val, 2),
            "prev_vwap": round(prev_vwap, 2),
            "prev_bar_close": round(prev_bar_close, 2),
            "recent_above_vwap_2": recent_above_vwap_2,
            "recent_below_vwap_2": recent_below_vwap_2,
            "last_open": round(last_open, 2),
            "last_close": round(spot, 2),
            "ema_9": round(ema_9, 2),
            "orb_high": orb_high,
            "orb_low": orb_low,
            "orb_ready": orb_ready,
            "post_orb_high": post_orb_high,
            "post_orb_low": post_orb_low,
            "intraday_high": intraday_high,
            "intraday_low": intraday_low,
            "recent_high_6": recent_high_6,
            "recent_low_6": recent_low_6,
            "recent_high_3": recent_high_3,
            "recent_low_3": recent_low_3,
            "macro_resistance": round(float((macro_res or {}).get("price") or 0), 2) if macro_res else None,
            "macro_support": round(float((macro_sup or {}).get("price") or 0), 2) if macro_sup else None,
            "vwap_mode": "VWAP" if float(vol.sum()) > 0 else "TWAP",
        },
        "meta_bars": meta_bars,
        "recent_5m_count": int(len(meta_bars)),
    }


def _enrich_snapshot_yfinance_5m(symbol: str, snap: dict[str, Any]) -> dict[str, Any]:
    """Automatically enrich Yahoo Live snapshots with 5m intraday triggers (falls back cleanly to 1d)."""
    try:
        import yfinance as yf

        hist_5m = yf.Ticker(symbol).history(period="5d", interval="5m", auto_adjust=False)
        if hist_5m is None or hist_5m.empty:
            return snap
        hist_5m = hist_5m.reset_index()
        ctx_5m = _compute_intraday_5m_context(
            hist_5m,
            fallback_prev_close=snap.get("prev_close"),
            macro_res=snap.get("next_resistance"),
            macro_sup=snap.get("next_support"),
        )
        if not ctx_5m:
            return snap
        out = dict(snap)
        out["daily_atr_14"] = float(snap.get("atr_14") or 0.0)
        out["macro_resistance"] = snap.get("next_resistance")
        out["macro_support"] = snap.get("next_support")
        for key in ("spot", "prev_close", "change_pct", "atr_14", "rsi_14", "ema_20", "ema_50", "trend_score", "next_resistance", "next_support", "signal_timeframe", "intraday", "meta_bars"):
            out[key] = ctx_5m[key]
        out["note"] = f"{snap.get('note', '')} | 5m intraday active (VWAP {ctx_5m['intraday']['vwap']:.2f})".strip(" |")
        return out
    except Exception:
        return snap


def _snapshot_from_user_5paisa(client: Any, symbol: str, selected_expiry: str = "") -> Optional[dict[str, Any]]:
    from engine.broker_5paisa import _resolve_scrip, _fetch_historical_http, _response_is_session_error, IST
    from engine.levels import compute_indicators, analyze_levels
    from engine.data_loader import infer_round_step
    import pandas as pd

    info = _resolve_scrip(client, symbol)
    end_dt = datetime.now(IST)
    start_dt = end_dt - timedelta(days=180)
    client, raw_df = _fetch_historical_http(
        client,
        info["exch"],
        info["seg"],
        int(info["scrip_code"]),
        "1d",
        start_dt.strftime("%Y-%m-%d"),
        end_dt.strftime("%Y-%m-%d"),
    )
    if raw_df is None or raw_df.empty or len(raw_df) < 25:
        return None
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(raw_df["Datetime"], errors="coerce").dt.strftime("%Y-%m-%d"),
            "open": pd.to_numeric(raw_df["Open"], errors="coerce"),
            "high": pd.to_numeric(raw_df["High"], errors="coerce"),
            "low": pd.to_numeric(raw_df["Low"], errors="coerce"),
            "close": pd.to_numeric(raw_df["Close"], errors="coerce"),
            "volume": pd.to_numeric(raw_df["Volume"], errors="coerce").fillna(0).astype(int),
        }
    ).dropna()
    df_ind = compute_indicators(df)
    spot = float(df_ind["close"].iloc[-1])
    levels = analyze_levels(df_ind, round_step=infer_round_step(spot, symbol))

    # Fetch live 5paisa option chain so Auto-Switch analyzes real LTP, OI, IV, PCR & walls
    option_chain: list[dict[str, Any]] = []
    live_expiries: list[dict[str, Any]] = []
    pcr_overall = 1.0
    atm_iv = 0.16
    option_chain_error = None
    try:
        live_expiries = get_live_expiries_5paisa(client, symbol)
        if not live_expiries:
            option_chain_error = "No active 5paisa option expiries returned."
        else:
            target_exp = str(selected_expiry or "").strip()
            chosen_entry = next((e for e in live_expiries if e["date"] == target_exp), None) if target_exp else live_expiries[0]
            if chosen_entry is None:
                chosen_entry = live_expiries[0]
            oc_resp = client.get_option_chain(info["exch"], info["opt_symbol"], chosen_entry["ms"])
            if _response_is_session_error(oc_resp):
                raise RuntimeError("5paisa session invalid while fetching option chain.")
            options_raw = (oc_resp or {}).get("Options") or (oc_resp or {}).get("body", {}).get("Options") or []
            grouped: dict[float, dict[str, Any]] = {}
            total_call_oi = 0
            total_put_oi = 0
            for item in options_raw:
                strike_v = float(item.get("StrikeRate", 0) or 0)
                if strike_v <= 0:
                    continue
                cp = str(item.get("CPType", "")).upper()
                row = grouped.setdefault(
                    strike_v,
                    {
                        "strike": strike_v,
                        "call_oi": 0,
                        "call_chg_oi": 0,
                        "call_iv": 0.0,
                        "call_ltp": 0.0,
                        "call_volume": 0,
                        "call_scrip_code": None,
                        "put_oi": 0,
                        "put_chg_oi": 0,
                        "put_iv": 0.0,
                        "put_ltp": 0.0,
                        "put_volume": 0,
                        "put_scrip_code": None,
                    },
                )
                prefix = "call" if cp == "CE" else ("put" if cp == "PE" else None)
                if prefix:
                    oi_val = int(item.get("OpenInterest", 0) or 0)
                    row[f"{prefix}_oi"] = oi_val
                    row[f"{prefix}_chg_oi"] = int(item.get("ChangeInOI", 0) or 0)
                    row[f"{prefix}_ltp"] = float(item.get("LastRate", 0) or 0)
                    row[f"{prefix}_iv"] = float(item.get("IV", 0) or 0)
                    row[f"{prefix}_volume"] = int(item.get("Volume", 0) or 0)
                    sc_val = item.get("ScripCode")
                    if sc_val:
                        try:
                            row[f"{prefix}_scrip_code"] = int(sc_val)
                        except (TypeError, ValueError):
                            pass
                    if prefix == "call":
                        total_call_oi += oi_val
                    else:
                        total_put_oi += oi_val
            if grouped:
                option_chain = sorted(grouped.values(), key=lambda x: x["strike"])
                if total_call_oi > 0:
                    pcr_overall = round(total_put_oi / float(total_call_oi), 3)
                atm_row = min(option_chain, key=lambda r: abs(float(r["strike"]) - spot))
                raw_ivs = [v for v in (float(atm_row.get("call_iv") or 0), float(atm_row.get("put_iv") or 0)) if v > 0]
                if raw_ivs:
                    mean_iv = sum(raw_ivs) / len(raw_ivs)
                    atm_iv = max(0.08, min(1.20, mean_iv / 100.0 if mean_iv > 1.5 else mean_iv))
            else:
                option_chain_error = "5paisa returned an empty option chain."
    except Exception as exc:
        option_chain_error = str(exc)

    # Automatically overlay 5m intraday signals (VWAP/TWAP, 15m ORB, EMA9/20, RSI, intraday swing S/R)
    # while keeping 1d candles for macro S/R pivots and daily ATR scaling. Fails open cleanly to 1d.
    ctx_5m = None
    try:
        start_5m = (end_dt - timedelta(days=10)).strftime("%Y-%m-%d")
        end_5m = end_dt.strftime("%Y-%m-%d")
        client, raw_5m = _fetch_historical_http(
            client,
            info["exch"],
            info["seg"],
            int(info["scrip_code"]),
            "5m",
            start_5m,
            end_5m,
        )
        ctx_5m = _compute_intraday_5m_context(
            raw_5m,
            fallback_prev_close=float(levels["prev_close"]),
            macro_res=levels.get("next_resistance"),
            macro_sup=levels.get("next_support"),
        )
    except Exception:
        ctx_5m = None

    chain_note = f"{len(option_chain)} strikes, PCR {pcr_overall:.2f}, IV {atm_iv * 100:.1f}%" if option_chain else f"option chain unavailable ({option_chain_error})"
    tf_label = "5m intraday" if ctx_5m else "1d daily"
    vwap_note = f", {ctx_5m['intraday']['vwap_mode']} {ctx_5m['intraday']['vwap']:.2f}" if ctx_5m else ""
    return {
        "spot": float(ctx_5m["spot"]) if ctx_5m else float(levels["spot"]),
        "prev_close": float(ctx_5m["prev_close"]) if ctx_5m else float(levels["prev_close"]),
        "change_pct": float(ctx_5m["change_pct"]) if ctx_5m else float(levels["change_pct"]),
        "atr_14": float(ctx_5m["atr_14"]) if ctx_5m else float(levels["atr_14"]),
        "daily_atr_14": float(levels["atr_14"]),
        "rsi_14": float(ctx_5m["rsi_14"]) if ctx_5m else float(levels["indicators"]["rsi_14"]),
        "ema_20": float(ctx_5m["ema_20"]) if ctx_5m else float(levels["indicators"]["ema_20"]),
        "ema_50": float(ctx_5m["ema_50"]) if ctx_5m else float(levels["indicators"]["ema_50"]),
        "trend_score": int(ctx_5m["trend_score"]) if ctx_5m else int(levels["trend_score"]),
        "iv": round(atm_iv, 4),
        "next_resistance": ctx_5m["next_resistance"] if ctx_5m else levels.get("next_resistance"),
        "macro_resistance": levels.get("next_resistance"),
        "resistance_zones": levels.get("resistance_zones", []),
        "next_support": ctx_5m["next_support"] if ctx_5m else levels.get("next_support"),
        "macro_support": levels.get("next_support"),
        "support_zones": levels.get("support_zones", []),
        "signal_timeframe": "5m" if ctx_5m else "1d",
        "intraday": ctx_5m["intraday"] if ctx_5m else None,
        "meta_bars": ctx_5m["meta_bars"] if ctx_5m else None,
        "pcr_overall": pcr_overall,
        "option_chain": option_chain,
        "option_chain_error": option_chain_error,
        "live_expiries": live_expiries,
        "history_bars": [
            {
                "date": str(r["date"]),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": int(r["volume"]),
                "ema_20": float(r["ema_20"]),
                "ema_50": float(r["ema_50"]),
                "rsi_14": float(r["rsi_14"]),
            }
            for _, r in df_ind.tail(120).iterrows()
        ],
        "engine_mode": "5paisa_live",
        "is_simulated": False,
        "options_is_demo": len(option_chain) == 0,
        "fallback_notice": None,
        "note": f"Live 5paisa snapshot ({tf_label}{vwap_note} · {len(df)}d macro · {chain_note}).",
    }


def get_live_expiries_5paisa(client: Any, symbol: str) -> list[dict[str, Any]]:
    """Return sorted active exchange expiries from 5paisa in IST (skipping past dates)."""
    from engine.broker_5paisa import _resolve_scrip, _extract_expiry_ms, _response_is_session_error, IST

    info = _resolve_scrip(client, symbol)
    expiry_resp = client.get_expiry(info["exch"], info["opt_symbol"])
    if _response_is_session_error(expiry_resp):
        raise RuntimeError("5paisa session invalid while fetching option expiries.")
    expiry_list = (expiry_resp or {}).get("Expiry") or (expiry_resp or {}).get("body", {}).get("Expiry") or []
    today_ist = datetime.now(IST).date()
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for entry in expiry_list:
        ms = _extract_expiry_ms(entry.get("ExpiryDate", ""))
        if not ms:
            continue
        dt_ist = datetime.fromtimestamp(ms / 1000.0, tz=IST)
        if dt_ist.date() < today_ist:
            continue
        date_str = dt_ist.strftime("%Y-%m-%d")
        if date_str in seen:
            continue
        seen.add(date_str)
        dte = float(max(1, (dt_ist.date() - today_ist).days))
        out.append({
            "date": date_str,
            "label": dt_ist.strftime("%d %b %Y"),
            "dte": dte,
            "ms": int(ms),
        })
    out.sort(key=lambda e: e["date"])
    return out


def _resolve_option_item_5paisa(
    client: Any,
    symbol: str,
    strike: float,
    option_type: str,
    expiry_date: str = "",
) -> Optional[dict[str, Any]]:
    """Lookup NSE Derivative option row (ScripCode + LastRate) on 5paisa matching expiry & strike."""
    from engine.broker_5paisa import _resolve_scrip, _response_is_session_error

    info = _resolve_scrip(client, symbol)
    expiries = get_live_expiries_5paisa(client, symbol)
    if not expiries:
        return None

    target_exp = str(expiry_date or "").strip()
    chosen_ms = None
    if target_exp:
        for entry in expiries:
            if entry["date"] == target_exp:
                chosen_ms = entry["ms"]
                break
        if chosen_ms is None:
            avail = ", ".join(e["date"] for e in expiries[:5])
            raise RuntimeError(
                f"Requested expiry {target_exp} not found in active 5paisa expiries for {info['opt_symbol']}."
                + (f" Available: {avail}" if avail else "")
            )
    else:
        chosen_ms = expiries[0]["ms"]

    oc_resp = client.get_option_chain(info["exch"], info["opt_symbol"], chosen_ms)
    if _response_is_session_error(oc_resp):
        raise RuntimeError("5paisa session invalid while fetching option chain.")
    options_raw = (oc_resp or {}).get("Options") or (oc_resp or {}).get("body", {}).get("Options") or []
    target_cp = option_type.upper()
    best_item = None
    best_diff = float("inf")
    for item in options_raw:
        if str(item.get("CPType", "")).upper() != target_cp:
            continue
        item_strike = float(item.get("StrikeRate", 0) or 0)
        diff = abs(item_strike - float(strike))
        if diff < best_diff and item.get("ScripCode"):
            best_diff = diff
            best_item = item
    return best_item


def _resolve_option_scrip_5paisa(client: Any, symbol: str, strike: float, option_type: str, expiry_date: str) -> Optional[int]:
    """Lookup NSE Derivative scrip code on 5paisa option chain matching expiry & strike."""
    item = _resolve_option_item_5paisa(client, symbol, strike, option_type, expiry_date)
    return int(item["ScripCode"]) if item and item.get("ScripCode") else None
