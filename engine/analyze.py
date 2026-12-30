#!/usr/bin/env python3
"""CLI & Node.js bridge entry point returning structured JSON decision-support analysis."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any

# Allow running both as `python engine/analyze.py` and `python -m engine.analyze`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.broker_5paisa import get_credential_status
from engine.data_loader import (
    generate_sample_option_chain,
    load_options_csv,
)
from engine.disk_cache import ml_cache_key, news_cache_key, ohlcv_fingerprint, read_cache
from engine.levels import analyze_levels, compute_indicators
from engine.options_analyzer import analyze_option_chain
from engine.providers import VALID_SOURCES, get_provider, list_providers, resolve_provider_name


def run_analysis(
    symbol: str = "^NSEI",
    source: str = "sample",
    horizon: int = 1,
    cost_bps: float = 5.0,
    threshold: float = 0.54,
    period: str = "2y",
    ohlcv_csv_path: str | None = None,
    options_csv_path: str | None = None,
    use_finbert: bool = False,
    allow_live_news: bool = True,
    fast: bool = False,
) -> dict[str, Any]:
    """Run complete technical + options + news sentiment + ML walk-forward backtest pipeline."""
    fallback_notice = None
    sym_upper = symbol.upper().strip()
    canonical_source = resolve_provider_name(source)
    provider = get_provider(
        canonical_source,
        ohlcv_csv_path=ohlcv_csv_path,
        options_csv_path=options_csv_path,
        allow_bhavcopy_download=False,
    )

    try:
        bundle = provider.get_bundle(sym_upper, period=period, interval="1d")
    except Exception as exc:
        if canonical_source == "csv":
            raise
        bundle = get_provider("sample").get_bundle(sym_upper, period=period, interval="1d")
        fallback_notice = f"{canonical_source} fetch failed ({exc}). Showing synthetic demo data instead."

    df = bundle.ohlcv
    meta = bundle.meta
    df_ind = compute_indicators(df)
    spot = float(df_ind["close"].iloc[-1])

    # Option chain analysis (user CSV override > provider chain > labeled demo chain)
    if options_csv_path and canonical_source != "csv":
        opt_df = load_options_csv(options_csv_path, is_text=False)
        opt_is_demo = False
        opt_source = "csv"
        opt_expiry = None
    elif bundle.option_chain is not None and not bundle.option_chain.empty:
        opt_df = bundle.option_chain
        opt_is_demo = bool(bundle.option_chain_is_demo)
        opt_source = bundle.option_chain_source
        opt_expiry = bundle.option_expiry
    else:
        opt_df = generate_sample_option_chain(spot, symbol=meta.symbol, strike_step=meta.strike_step)
        opt_is_demo = True
        opt_source = "sample"
        opt_expiry = None

    options_summary = analyze_option_chain(opt_df, spot=spot, is_demo=opt_is_demo)
    levels_summary = analyze_levels(df_ind, round_step=meta.round_step, option_summary=options_summary)
    ml_scope = f"{meta.source}:{meta.symbol}"
    ml_key = ml_cache_key(
        symbol=ml_scope,
        last_date=str(df_ind["date"].iloc[-1]),
        bars_len=len(df_ind),
        last_close=spot,
        horizon=horizon,
        cost_bps=cost_bps,
        threshold=threshold,
        data_fingerprint=ohlcv_fingerprint(df_ind),
    )
    news_key = news_cache_key(meta.symbol, max_items=14, use_finbert=use_finbert, allow_live=allow_live_news)

    if fast:
        cached_ml = read_cache("ml", ml_key, 21600)
        ml_summary = (
            {**cached_ml, "cache_hit": True}
            if cached_ml is not None
            else {"available": False, "pending": True, "reason": "Computing ML walk-forward model in background…"}
        )
        cached_news = read_cache("news", news_key, 600)
        news_summary = (
            {**cached_news, "cache_hit": True}
            if cached_news is not None
            else {
                "symbol": meta.symbol,
                "is_demo": True,
                "pending": True,
                "overall_score": 0.0,
                "catalyst_score": 0.0,
                "catalyst_label": "Neutral",
                "label": "Neutral",
                "confidence_pct": 0.0,
                "article_count": 0,
                "recap_count": 0,
                "counts": {"bullish": 0, "neutral": 0, "bearish": 0},
                "source_note": "Loading live news sentiment in background…",
                "articles": [],
            }
        )
    else:
        from engine.ml_backtest import run_ml_and_backtest
        from engine.news_sentiment import analyze_news_sentiment

        ml_summary = run_ml_and_backtest(
            df_ind,
            horizon=horizon,
            cost_bps=cost_bps,
            threshold=threshold,
            symbol=ml_scope,
        )
        news_summary = analyze_news_sentiment(
            symbol=meta.symbol,
            max_items=14,
            use_finbert=use_finbert,
            allow_live=allow_live_news,
        )

    # Combined decision-support synthesis (transparent weighted rule, NOT investment advice)
    signals = []
    if levels_summary["trend_score"] >= 2:
        signals.append(("Technical Trend", "Bullish", 1))
    elif levels_summary["trend_score"] <= -2:
        signals.append(("Technical Trend", "Bearish", -1))
    else:
        signals.append(("Technical Trend", "Neutral", 0))

    if options_summary["pcr_overall"] >= 1.15:
        signals.append(("Options PCR", "Bullish", 1))
    elif options_summary["pcr_overall"] <= 0.82:
        signals.append(("Options PCR", "Bearish", -1))
    else:
        signals.append(("Options PCR", "Neutral", 0))

    if ml_summary.get("available"):
        ens = ml_summary.get("ensemble") or {}
        p_up = ens.get("live_prob_up_pct")
        if ens.get("roc_auc") is not None:
            ml_summary["best_auc"] = float(ens["roc_auc"])
        if p_up is not None:
            ml_summary["next_day_prob_up"] = round(float(p_up) / 100.0, 4)
            if p_up >= threshold * 100.0:
                signals.append(("ML Ensemble", "Bullish", 1))
            elif p_up <= (1.0 - threshold) * 100.0:
                signals.append(("ML Ensemble", "Bearish", -1))
            else:
                signals.append(("ML Ensemble", "Neutral", 0))

    news_lbl = news_summary["label"]
    news_vote = 1 if news_lbl == "Bullish" else (-1 if news_lbl == "Bearish" else 0)
    signals.append(("News Sentiment", news_lbl, news_vote))

    total_dir = sum(s[2] for s in signals)
    if total_dir >= 2:
        overall_bias = "Bullish Bias"
    elif total_dir <= -2:
        overall_bias = "Bearish Bias"
    else:
        overall_bias = "Mixed / Neutral"

    # Send last 90 bars for interactive chart rendering
    chart_bars = []
    for _, r in df_ind.tail(90).iterrows():
        chart_bars.append(
            {
                "date": str(r["date"]),
                "open": round(float(r["open"]), 2),
                "high": round(float(r["high"]), 2),
                "low": round(float(r["low"]), 2),
                "close": round(float(r["close"]), 2),
                "volume": int(r["volume"]),
                "ema_20": round(float(r["ema_20"]), 2),
                "ema_50": round(float(r["ema_50"]), 2),
                "rsi_14": round(float(r["rsi_14"]), 2),
            }
        )

    return {
        "meta": {
            "symbol": meta.symbol,
            "name": meta.name,
            "source": meta.source,
            "asset_type": meta.asset_type,
            "currency": meta.currency,
            "is_demo": meta.is_demo,
            "options_is_demo": opt_is_demo,
            "option_chain_source": opt_source,
            "option_expiry": opt_expiry,
            "data_freshness": bundle.data_freshness,
            "as_of_iso": bundle.as_of_iso or str(df_ind["date"].iloc[-1]),
            "news_is_demo": news_summary["is_demo"],
            "fast_mode": bool(fast),
            "needs_full_refresh": bool(ml_summary.get("pending") or news_summary.get("pending")),
            "note": meta.note,
            "fallback_notice": fallback_notice,
            "bars_loaded": int(len(df_ind)),
            "start_date": str(df_ind["date"].iloc[0]),
            "end_date": str(df_ind["date"].iloc[-1]),
        },
        "summary": {
            "overall_bias": overall_bias,
            "signal_score": total_dir,
            "max_score": len(signals),
            "signals": [{"name": n, "state": st, "vote": v} for n, st, v in signals],
        },
        "levels": levels_summary,
        "options": options_summary,
        "ml": ml_summary,
        "sentiment": news_summary,
        "chart_bars": chart_bars,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stocks / Nifty / Options decision-support engine.")
    parser.add_argument("--symbol", default="^NSEI", help="Ticker symbol (e.g., ^NSEI, RELIANCE.NS, AAPL)")
    parser.add_argument("--source", choices=list(VALID_SOURCES), default="sample")
    parser.add_argument("--horizon", type=int, default=1, help="Prediction horizon in trading days (1-10)")
    parser.add_argument("--cost-bps", type=float, default=5.0, help="Transaction cost + slippage in bps per trade")
    parser.add_argument("--threshold", type=float, default=0.54, help="ML probability threshold for directional signal")
    parser.add_argument("--period", default="2y", help="Lookback period (e.g., 1y, 2y, 5y)")
    parser.add_argument("--csv", default=None, help="Path to uploaded OHLCV CSV file")
    parser.add_argument("--options-csv", default=None, help="Path to uploaded Option Chain CSV file")
    parser.add_argument("--finbert", action="store_true", help="Use ProsusAI/finbert for news sentiment if installed")
    parser.add_argument("--offline-news", action="store_true", help="Use offline demo headlines instead of live feeds")
    parser.add_argument("--fast", action="store_true", help="Fast chart-only mode (uses cached ML/news if present)")
    parser.add_argument("--check-5paisa", action="store_true", help="Print boolean 5paisa credential status JSON")
    parser.add_argument("--list-providers", action="store_true", help="Print registered MarketDataProvider health JSON")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    args = parser.parse_args()

    if args.list_providers:
        with contextlib.redirect_stdout(sys.stderr):
            providers = list_providers()
        print(json.dumps({"ok": True, "providers": providers}, indent=2 if args.pretty else None))
        return

    if args.check_5paisa:
        with contextlib.redirect_stdout(sys.stderr):
            status = get_credential_status()
        print(json.dumps(status, indent=2 if args.pretty else None))
        return

    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = run_analysis(
                symbol=args.symbol,
                source=args.source,
                horizon=args.horizon,
                cost_bps=args.cost_bps,
                threshold=args.threshold,
                period=args.period,
                ohlcv_csv_path=args.csv,
                options_csv_path=args.options_csv,
                use_finbert=args.finbert,
                allow_live_news=not args.offline_news,
                fast=args.fast,
            )
        print(json.dumps(result, indent=2 if args.pretty else None))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
