#!/usr/bin/env python3
"""Financial news sentiment analyzer using VADER + TextBlob + domain lexicon (+ optional FinBERT).

Aggregates multiple reliable source tiers:
  - official_primary: RBI Press Releases RSS, SEBI RSS, NSE/BSE Corporate Announcements RSS
  - financial_press:  Livemint, Economic Times, Business Standard RSS
  - structured_api:   Optional Marketaux (countries=in), Finnhub, Alpha Vantage via env vars
  - aggregator:       yfinance & Google News RSS

Also tags each article with `fetched_at` (first-seen UTC timestamp to avoid lookahead bias),
`source_tier`, `event_type`, `is_recap` (filters pure price-recap headlines), and `dedup_hash`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait as futures_wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import feedparser
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from engine.disk_cache import news_cache_key, read_cache, write_cache

NEWS_CACHE_TTL_SEC = 600
NEWS_HTTP_TIMEOUT_SEC = 3.5
NEWS_API_TIMEOUT_SEC = 4.0
NEWS_FETCH_BUDGET_SEC = 5.5


def _fetch_url_bytes(url: str, timeout: float = NEWS_HTTP_TIMEOUT_SEC) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; MarketScope/1.0)",
            "Accept": "application/rss+xml, application/xml, text/xml, */*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


# Curated financial lexicon layered onto VADER (values represent sentiment nudge in [-0.45, +0.45])
FINANCE_LEXICON: dict[str, float] = {
    # Bullish catalysts
    "beat": 0.25,
    "beats": 0.25,
    "outperform": 0.30,
    "upgrade": 0.32,
    "upgraded": 0.32,
    "buy": 0.16,
    "bullish": 0.35,
    "rally": 0.28,
    "rallies": 0.28,
    "surge": 0.32,
    "surges": 0.32,
    "soar": 0.34,
    "soars": 0.34,
    "breakout": 0.28,
    "all-time high": 0.35,
    "record high": 0.34,
    "raises guidance": 0.38,
    "strong earnings": 0.34,
    "order win": 0.28,
    "bags order": 0.28,
    "buyback": 0.22,
    "dividend": 0.14,
    "fii inflow": 0.26,
    "fpi inflow": 0.26,
    "dii inflow": 0.18,
    "rate cut": 0.24,
    "expansion": 0.18,
    "profit jumps": 0.32,
    "margin expansion": 0.28,
    "overweight": 0.25,
    "accumulate": 0.20,
    # Bearish catalysts
    "miss": -0.26,
    "misses": -0.26,
    "underperform": -0.30,
    "downgrade": -0.34,
    "downgraded": -0.34,
    "sell": -0.18,
    "bearish": -0.35,
    "selloff": -0.32,
    "plunge": -0.35,
    "plunges": -0.35,
    "tumble": -0.30,
    "tumbles": -0.30,
    "slump": -0.30,
    "slumps": -0.30,
    "crash": -0.40,
    "breakdown": -0.28,
    "52-week low": -0.32,
    "cuts guidance": -0.38,
    "margin pressure": -0.26,
    "profit falls": -0.30,
    "fii outflow": -0.28,
    "fpi outflow": -0.28,
    "fii selloff": -0.30,
    "rate hike": -0.24,
    "probe": -0.26,
    "penalty": -0.25,
    "fraud": -0.42,
    "default": -0.38,
    "recall": -0.24,
    "stake sale": -0.14,
    "overvalued": -0.20,
    "headwinds": -0.20,
    "underweight": -0.24,
    "tariff": -0.18,
    "warning": -0.22,
}

_SYMBOL_QUERY_MAP = {
    "^NSEI": "NIFTY 50 NSE India stock market",
    "^NSEBANK": "BANK NIFTY NSE India banking stocks",
    "^BSESN": "BSE SENSEX India stock market",
    "BSE.NS": "BSE Limited NSE India stock",
    "RELIANCE.NS": "Reliance Industries NSE stock",
    "HDFCBANK.NS": "HDFC Bank NSE stock",
    "TCS.NS": "TCS Tata Consultancy Services NSE stock",
    "INFY.NS": "Infosys NSE stock",
    "ICICIBANK.NS": "ICICI Bank NSE stock",
    "SBIN.NS": "State Bank of India SBI NSE stock",
    "BHARTIARTL.NS": "Bharti Airtel NSE stock",
    "LT.NS": "Larsen Toubro NSE stock",
    "ITC.NS": "ITC NSE stock",
    "AAPL": "Apple AAPL stock",
}

_SYMBOL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "^NSEI": ("nifty", "sensex", "market", "rbi", "sebi", "fii", "fpi", "dii", "inflation", "gdp", "repo", "rupee", "india"),
    "^NSEBANK": ("bank nifty", "bank", "rbi", "repo", "npa", "credit", "hdfc", "icici", "sbi", "axis", "kotak"),
    "^BSESN": ("sensex", "bse", "nifty", "market", "rbi", "sebi", "fii", "fpi", "dii", "inflation", "gdp", "repo", "india"),
    "BSE.NS": ("bse", "bombay stock exchange"),
    "RELIANCE.NS": ("reliance", "ril", "jio"),
    "HDFCBANK.NS": ("hdfc bank", "hdfcbank"),
    "TCS.NS": ("tcs", "tata consultancy"),
    "INFY.NS": ("infosys", "infy"),
    "ICICIBANK.NS": ("icici bank", "icicibank"),
    "SBIN.NS": ("sbi", "state bank of india"),
    "BHARTIARTL.NS": ("airtel", "bharti"),
    "LT.NS": ("larsen", "l&t"),
    "ITC.NS": ("itc",),
}

OFFICIAL_RSS_FEEDS: list[dict[str, str]] = [
    {"id": "rbi_rss", "publisher": "RBI Press Releases", "url": "https://rbi.org.in/pressreleases_rss.xml", "tier": "official_primary", "event": "macro_rbi"},
    {"id": "sebi_rss", "publisher": "SEBI Official", "url": "https://www.sebi.gov.in/sebirss.xml", "tier": "official_primary", "event": "regulatory_sebi"},
    {"id": "nse_ann_rss", "publisher": "NSE Corporate Filings", "url": "https://nsearchives.nseindia.com/content/RSS/Online_announcements.xml", "tier": "official_primary", "event": "corporate_filing"},
]

PRESS_RSS_FEEDS: list[dict[str, str]] = [
    {"id": "livemint_markets", "publisher": "Livemint", "url": "https://www.livemint.com/rss/markets", "tier": "financial_press", "event": "market_news"},
    {"id": "livemint_companies", "publisher": "Livemint Companies", "url": "https://www.livemint.com/rss/companies", "tier": "financial_press", "event": "market_news"},
    {"id": "et_markets", "publisher": "Economic Times", "url": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms", "tier": "financial_press", "event": "market_news"},
    {"id": "bs_markets", "publisher": "Business Standard", "url": "https://www.business-standard.com/rss/markets-106.rss", "tier": "financial_press", "event": "market_news"},
]

_RECAP_RE = re.compile(
    r"\b(ends?\s+(higher|lower|flat|in\s+(red|green))|closes?\s+(higher|lower|up|down)|"
    r"top\s+(gainers?|losers?)|buzzing\s+stocks|stocks?\s+to\s+watch|"
    r"market\s+wrap|closing\s+bell|opening\s+bell|mid-?day\s+update|"
    r"sensex,?\s*nifty\s+(rally|rallies|surge|tumble|fall|drop|gain|slip|jump|end))\b",
    re.IGNORECASE,
)

_FINBERT_PIPE = None


def _get_finbert():
    global _FINBERT_PIPE
    if _FINBERT_PIPE is not None:
        return _FINBERT_PIPE
    from transformers import pipeline  # optional dependency

    _FINBERT_PIPE = pipeline("sentiment-analysis", model="ProsusAI/finbert")
    return _FINBERT_PIPE


def _dedup_hash(title: str) -> str:
    norm = re.sub(r"[^a-z0-9]", "", str(title or "").lower())[:80]
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16] if norm else ""


def _keywords_for_symbol(symbol: str) -> tuple[str, ...]:
    sym = symbol.upper().strip()
    if sym in _SYMBOL_KEYWORDS:
        return _SYMBOL_KEYWORDS[sym]
    base = re.sub(r"\.(NS|BO)$", "", sym).lstrip("^").lower()
    return (base,) if base else ("nifty",)


def _matches_symbol(title: str, symbol: str, feed_event: str) -> bool:
    low = str(title or "").lower()
    sym = symbol.upper().strip()
    if sym in ("^NSEI", "^NSEBANK", "^BSESN") and feed_event in ("macro_rbi", "regulatory_sebi"):
        return True
    kws = _keywords_for_symbol(sym)
    return any(kw in low for kw in kws)


def _classify_event_and_recap(title: str, default_event: str = "market_news") -> tuple[str, bool]:
    low = str(title or "").lower()
    is_recap = bool(_RECAP_RE.search(low))
    if default_event in ("macro_rbi", "regulatory_sebi", "corporate_filing"):
        return default_event, False
    if any(k in low for k in ("fii", "fpi", "dii", "foreign investor", "institutional flow")):
        return "fii_flow", is_recap
    if any(k in low for k in ("q1", "q2", "q3", "q4", "results", "net profit", "revenue", "earnings", "ebitda", "guidance")):
        return "earnings", is_recap
    if any(k in low for k in ("rbi", "repo rate", "monetary policy", "mpc", "cpi", "inflation", "gdp", "fed ", "us yield")):
        return "macro_rbi", is_recap
    if any(k in low for k in ("sebi", "circular", "penalty", "regulation", "margin rule")):
        return "regulatory_sebi", is_recap
    if is_recap:
        return "recap", True
    return default_event, False


def _finance_lexicon_adjustment(text: str) -> float:
    low = text.lower()
    adj = 0.0
    hits = 0
    for phrase, weight in FINANCE_LEXICON.items():
        if " " in phrase or "-" in phrase:
            if phrase in low:
                adj += weight
                hits += 1
        elif re.search(rf"\b{re.escape(phrase)}\b", low):
            adj += weight
            hits += 1
    if hits == 0:
        return 0.0
    return max(-0.45, min(0.45, adj / (1.0 + 0.35 * (hits - 1))))


def _label_from_score(score: float) -> str:
    if score >= 0.14:
        return "Bullish"
    if score <= -0.14:
        return "Bearish"
    return "Neutral"


def score_headline(
    text: str,
    analyzer: SentimentIntensityAnalyzer,
    use_finbert: bool = False,
) -> dict[str, Any]:
    """Score a single financial headline using VADER + TextBlob + Finance Lexicon (or FinBERT)."""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if not clean:
        return {
            "vader_score": 0.0,
            "textblob_score": 0.0,
            "finance_adj": 0.0,
            "subjectivity": 0.0,
            "compound_score": 0.0,
            "label": "Neutral",
        }

    vader_c = float(analyzer.polarity_scores(clean)["compound"])
    tb = TextBlob(clean).sentiment
    tb_p = float(tb.polarity)
    tb_s = float(tb.subjectivity)
    fin_adj = _finance_lexicon_adjustment(clean)

    if use_finbert:
        try:
            fb = _get_finbert()(clean[:512])[0]
            lbl = str(fb["label"]).lower()
            conf = float(fb["score"])
            fb_score = conf if lbl == "positive" else (-conf if lbl == "negative" else 0.0)
            compound = max(-1.0, min(1.0, 0.75 * fb_score + 0.25 * (vader_c + fin_adj)))
        except Exception:
            compound = max(-1.0, min(1.0, 0.55 * vader_c + 0.20 * tb_p + fin_adj))
    else:
        compound = max(-1.0, min(1.0, 0.55 * vader_c + 0.20 * tb_p + fin_adj))

    return {
        "vader_score": round(vader_c, 3),
        "textblob_score": round(tb_p, 3),
        "finance_adj": round(fin_adj, 3),
        "subjectivity": round(tb_s, 3),
        "compound_score": round(compound, 3),
        "label": _label_from_score(compound),
    }


def _fetch_rss_feed(spec: dict[str, str], symbol: str, max_items: int = 8) -> list[dict[str, Any]]:
    raw = _fetch_url_bytes(spec["url"], timeout=NEWS_HTTP_TIMEOUT_SEC)
    feed = feedparser.parse(raw)
    results: list[dict[str, Any]] = []
    for entry in (feed.entries or [])[: max_items * 3]:
        title = str(getattr(entry, "title", "") or "").strip()
        if not title:
            continue
        if not _matches_symbol(title, symbol, spec["event"]):
            continue
        published_at = str(getattr(entry, "published", "") or "")[:25].strip()
        results.append(
            {
                "title": title,
                "publisher": spec["publisher"],
                "published_at": published_at,
                "link": str(getattr(entry, "link", "") or "").strip(),
                "feed": spec["id"],
                "source_tier": spec["tier"],
                "default_event": spec["event"],
            }
        )
        if len(results) >= max_items:
            break
    return results


def _fetch_yfinance_news(symbol: str, max_items: int = 10) -> list[dict[str, Any]]:
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    raw_items = ticker.news or []
    results: list[dict[str, Any]] = []

    for item in raw_items[:max_items]:
        if not isinstance(item, dict):
            continue
        content = item.get("content") if isinstance(item.get("content"), dict) else item
        title = content.get("title") or item.get("title") or ""
        if not title:
            continue

        pub_obj = content.get("provider") if isinstance(content.get("provider"), dict) else {}
        publisher = pub_obj.get("displayName") or content.get("publisher") or item.get("publisher") or "Yahoo Finance"

        link_obj = content.get("canonicalUrl") if isinstance(content.get("canonicalUrl"), dict) else {}
        link = link_obj.get("url") or content.get("link") or item.get("link") or ""

        pub_time = content.get("pubDate") or item.get("providerPublishTime")
        if isinstance(pub_time, (int, float)):
            published_at = datetime.fromtimestamp(pub_time, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        elif pub_time:
            published_at = str(pub_time)[:16].replace("T", " ")
        else:
            published_at = ""

        results.append(
            {
                "title": str(title).strip(),
                "publisher": str(publisher).strip(),
                "published_at": published_at,
                "link": str(link).strip(),
                "feed": "yfinance",
                "source_tier": "aggregator",
                "default_event": "market_news",
            }
        )
    return results


def _fetch_google_rss_news(symbol: str, max_items: int = 10) -> list[dict[str, Any]]:
    sym = symbol.upper().strip()
    query = _SYMBOL_QUERY_MAP.get(sym)
    if not query:
        base = re.sub(r"\.(NS|BO)$", "", sym).lstrip("^")
        if sym.endswith(".BO"):
            suffix = " BSE India stock"
        elif sym.endswith(".NS") or sym.startswith(("^NSE", "^BSE")):
            suffix = " NSE India stock" if not sym.startswith("^BSE") else " BSE India index"
        else:
            suffix = " stock"
        query = f"{base}{suffix}"

    encoded = urllib.parse.quote_plus(query)
    is_india = sym.endswith((".NS", ".BO")) or sym.startswith(("^NSE", "^BSE"))
    locale = "hl=en-IN&gl=IN&ceid=IN:en" if is_india else "hl=en-US&gl=US&ceid=US:en"
    url = f"https://news.google.com/rss/search?q={encoded}&{locale}"

    raw = _fetch_url_bytes(url, timeout=NEWS_HTTP_TIMEOUT_SEC)
    feed = feedparser.parse(raw)
    results: list[dict[str, Any]] = []
    for entry in (feed.entries or [])[:max_items]:
        title = getattr(entry, "title", "") or ""
        if not title:
            continue
        source_obj = getattr(entry, "source", None)
        publisher = getattr(source_obj, "title", None) if source_obj else None
        if not publisher and " - " in title:
            title, publisher = title.rsplit(" - ", 1)
        published_at = getattr(entry, "published", "") or ""
        if published_at:
            published_at = published_at[:22]
        results.append(
            {
                "title": str(title).strip(),
                "publisher": str(publisher or "Google News").strip(),
                "published_at": published_at,
                "link": str(getattr(entry, "link", "") or "").strip(),
                "feed": "google_rss",
                "source_tier": "aggregator",
                "default_event": "market_news",
            }
        )
    return results


def _fetch_marketaux(symbol: str, max_items: int = 8) -> list[dict[str, Any]]:
    token = os.getenv("MARKETAUX_API_TOKEN", "").strip()
    if not token:
        return []
    base = re.sub(r"\.(NS|BO)$", "", symbol.upper().strip()).lstrip("^")
    params = {
        "api_token": token,
        "countries": "in",
        "language": "en",
        "limit": str(max_items),
    }
    if symbol.upper().strip() not in ("^NSEI", "^NSEBANK", "^BSESN") and base:
        params["search"] = base
    url = f"https://api.marketaux.com/v1/news/all?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=NEWS_API_TIMEOUT_SEC) as resp:
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    results = []
    for item in payload.get("data", []) or []:
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        results.append(
            {
                "title": title,
                "publisher": str(item.get("source") or "Marketaux").strip(),
                "published_at": str(item.get("published_at") or "")[:19].replace("T", " "),
                "link": str(item.get("url") or "").strip(),
                "feed": "marketaux_in",
                "source_tier": "structured_api",
                "default_event": "market_news",
            }
        )
    return results


def _fetch_finnhub_macro(max_items: int = 5) -> list[dict[str, Any]]:
    token = os.getenv("FINNHUB_API_KEY", "").strip()
    if not token:
        return []
    url = f"https://finnhub.io/api/v1/news?category=general&token={urllib.parse.quote_plus(token)}"
    with urllib.request.urlopen(url, timeout=NEWS_API_TIMEOUT_SEC) as resp:
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    results = []
    for item in (payload if isinstance(payload, list) else [])[:max_items]:
        title = str(item.get("headline") or "").strip()
        if not title:
            continue
        dt = item.get("datetime")
        pub = datetime.fromtimestamp(dt, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if isinstance(dt, (int, float)) else ""
        results.append(
            {
                "title": title,
                "publisher": str(item.get("source") or "Finnhub Macro").strip(),
                "published_at": pub,
                "link": str(item.get("url") or "").strip(),
                "feed": "finnhub_macro",
                "source_tier": "structured_api",
                "default_event": "macro_rbi",
            }
        )
    return results


def _fetch_alphavantage_macro(max_items: int = 5) -> list[dict[str, Any]]:
    key = os.getenv("ALPHAVANTAGE_API_KEY", "").strip()
    if not key:
        return []
    url = f"https://www.alphavantage.co/query?function=NEWS_SENTIMENT&topics=economy_macro,financial_markets&limit={max_items}&apikey={urllib.parse.quote_plus(key)}"
    with urllib.request.urlopen(url, timeout=NEWS_API_TIMEOUT_SEC) as resp:
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    results = []
    for item in (payload.get("feed") or [])[:max_items]:
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        results.append(
            {
                "title": title,
                "publisher": str(item.get("source") or "Alpha Vantage").strip(),
                "published_at": str(item.get("time_published") or "")[:13],
                "link": str(item.get("url") or "").strip(),
                "feed": "alphavantage_macro",
                "source_tier": "structured_api",
                "default_event": "macro_rbi",
            }
        )
    return results


def _demo_headlines(symbol: str) -> list[dict[str, Any]]:
    sym_label = re.sub(r"\.(NS|BO)$", "", symbol.upper().strip()).lstrip("^") or "NIFTY 50"
    if sym_label in ("NSEI", "NIFTY"):
        sym_label = "NIFTY 50"
    elif sym_label in ("NSEBANK", "BANKNIFTY"):
        sym_label = "BANK NIFTY"
    return [
        {
            "title": f"RBI keeps liquidity operations steady ahead of fortnightly auction",
            "publisher": "RBI Press Releases",
            "published_at": "Sample",
            "link": "",
            "feed": "rbi_rss",
            "source_tier": "official_primary",
            "default_event": "macro_rbi",
        },
        {
            "title": f"SEBI updates periodic reporting circular for F&O clearing members",
            "publisher": "SEBI Official",
            "published_at": "Sample",
            "link": "",
            "feed": "sebi_rss",
            "source_tier": "official_primary",
            "default_event": "regulatory_sebi",
        },
        {
            "title": f"Global headwinds and mild FII outflow cap intraday rally in {sym_label}",
            "publisher": "Economic Times (Offline)",
            "published_at": "Sample",
            "link": "",
            "feed": "et_markets",
            "source_tier": "financial_press",
            "default_event": "market_news",
        },
        {
            "title": f"Sensex, Nifty end higher in closing bell update led by IT & banks",
            "publisher": "Livemint (Offline)",
            "published_at": "Sample",
            "link": "",
            "feed": "livemint_markets",
            "source_tier": "financial_press",
            "default_event": "market_news",
        },
        {
            "title": f"Strong earnings momentum and order win outlook lift sentiment across large caps",
            "publisher": "Business Standard (Offline)",
            "published_at": "Sample",
            "link": "",
            "feed": "bs_markets",
            "source_tier": "financial_press",
            "default_event": "market_news",
        },
    ]


def analyze_news_sentiment(
    symbol: str = "^NSEI",
    max_items: int = 20,
    use_finbert: bool = False,
    allow_live: bool = True,
    cache_ttl_sec: int = NEWS_CACHE_TTL_SEC,
    bypass_cache: bool = False,
) -> dict[str, Any]:
    """Fetch, tag, deduplicate, and score news across official, press, API, and aggregator tiers."""
    c_key = news_cache_key(symbol, max_items=max_items, use_finbert=use_finbert, allow_live=allow_live)
    if not bypass_cache and cache_ttl_sec > 0:
        cached = read_cache("news", c_key, cache_ttl_sec)
        if cached is not None:
            return {**cached, "cache_hit": True}

    fetched_at = datetime.now(timezone.utc).isoformat()
    headlines: list[dict[str, Any]] = []
    sources_used: list[str] = []
    is_demo = False
    is_india = symbol.upper().strip().endswith((".NS", ".BO")) or symbol.upper().strip().startswith(("^NSE", "^BSE"))

    optional_apis = {
        "marketaux": bool(os.getenv("MARKETAUX_API_TOKEN", "").strip()),
        "finnhub": bool(os.getenv("FINNHUB_API_KEY", "").strip()),
        "alphavantage": bool(os.getenv("ALPHAVANTAGE_API_KEY", "").strip()),
    }

    if allow_live:
        # Build ordered fetch tasks (Tier 1 -> Tier 2 -> Tier 3 -> Tier 4)
        tasks: list[tuple[str, Any]] = []
        if is_india:
            for spec in OFFICIAL_RSS_FEEDS:
                tasks.append((spec["publisher"], lambda s=spec: _fetch_rss_feed(s, symbol, max_items=5)))
        if optional_apis["marketaux"]:
            tasks.append(("Marketaux IN", lambda: _fetch_marketaux(symbol, max_items=6)))
        if optional_apis["finnhub"]:
            tasks.append(("Finnhub Macro", lambda: _fetch_finnhub_macro(max_items=4)))
        if optional_apis["alphavantage"]:
            tasks.append(("Alpha Vantage", lambda: _fetch_alphavantage_macro(max_items=4)))
        if is_india:
            for spec in PRESS_RSS_FEEDS:
                tasks.append((spec["publisher"], lambda s=spec: _fetch_rss_feed(s, symbol, max_items=5)))
        tasks.append(("yfinance", lambda: _fetch_yfinance_news(symbol, max_items=8)))
        tasks.append(("Google News RSS", lambda: _fetch_google_rss_news(symbol, max_items=8)))

        executor = ThreadPoolExecutor(max_workers=min(8, max(1, len(tasks))))
        try:
            future_list = [(label, executor.submit(fn)) for label, fn in tasks]
            futures_wait([f for _, f in future_list], timeout=NEWS_FETCH_BUDGET_SEC)
            for label, fut in future_list:
                if not fut.done() or fut.cancelled():
                    continue
                try:
                    items = fut.result()
                    if items:
                        headlines.extend(items)
                        sources_used.append(label)
                except Exception:
                    pass
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    # Deduplicate by SHA-1 hash of normalized title (preserve Tier 1 -> Tier 4 priority order)
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for item in headlines:
        dh = _dedup_hash(item["title"])
        if dh and dh not in seen:
            seen.add(dh)
            item["dedup_hash"] = dh
            deduped.append(item)
        if len(deduped) >= max_items:
            break

    if not deduped:
        deduped = _demo_headlines(symbol)
        for item in deduped:
            item["dedup_hash"] = _dedup_hash(item["title"])
        is_demo = True
        note = "Offline demo headlines shown (live RSS/API feeds unavailable or returned empty)."
    else:
        uniq_sources = list(dict.fromkeys(sources_used))
        note = f"Live headlines fetched from {' + '.join(uniq_sources)} ({len(deduped)} articles)."

    finbert_active = False
    if use_finbert:
        try:
            _get_finbert()
            finbert_active = True
        except Exception:
            finbert_active = False
            note += " FinBERT not installed; used VADER + TextBlob + Finance Lexicon."

    analyzer = SentimentIntensityAnalyzer()
    scored_articles = []
    counts = {"Bullish": 0, "Neutral": 0, "Bearish": 0}
    tier_counts: dict[str, int] = {}
    event_counts: dict[str, int] = {}
    scores: list[float] = []
    catalyst_scores: list[float] = []
    recap_count = 0

    for item in deduped:
        default_ev = item.pop("default_event", "market_news")
        event_type, is_recap = _classify_event_and_recap(item["title"], default_event=default_ev)
        s = score_headline(item["title"], analyzer, use_finbert=finbert_active)
        counts[s["label"]] += 1
        scores.append(s["compound_score"])
        if is_recap:
            recap_count += 1
        else:
            catalyst_scores.append(s["compound_score"])
        tier = str(item.get("source_tier") or "aggregator")
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        event_counts[event_type] = event_counts.get(event_type, 0) + 1
        scored_articles.append({
            **item,
            **s,
            "event_type": event_type,
            "is_recap": is_recap,
            "fetched_at": fetched_at,
        })

    avg_score = round(sum(scores) / max(len(scores), 1), 3)
    catalyst_score = round(sum(catalyst_scores) / max(len(catalyst_scores), 1), 3) if catalyst_scores else avg_score
    overall_label = _label_from_score(avg_score)
    agreement = counts[overall_label] / max(len(scored_articles), 1)
    confidence = round(min(100.0, (0.45 + 0.55 * agreement) * min(1.0, len(scored_articles) / 8.0) * 100.0), 1)

    result = {
        "symbol": symbol.upper().strip(),
        "is_demo": is_demo,
        "fetched_at": fetched_at,
        "model_used": "FinBERT + VADER Hybrid" if finbert_active else "VADER + TextBlob + Finance Lexicon",
        "overall_score": avg_score,
        "catalyst_score": catalyst_score,
        "catalyst_label": _label_from_score(catalyst_score),
        "label": overall_label,
        "confidence_pct": confidence,
        "article_count": len(scored_articles),
        "recap_count": recap_count,
        "counts": {
            "bullish": counts["Bullish"],
            "neutral": counts["Neutral"],
            "bearish": counts["Bearish"],
        },
        "tier_counts": tier_counts,
        "event_counts": event_counts,
        "optional_apis_configured": optional_apis,
        "source_note": note,
        "articles": scored_articles,
    }
    if cache_ttl_sec > 0 and not (allow_live and is_demo):
        write_cache("news", c_key, result, max_files=120)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Financial news sentiment scorer for stocks & Nifty.")
    parser.add_argument("--symbol", default="^NSEI")
    parser.add_argument("--max-items", type=int, default=20)
    parser.add_argument("--finbert", action="store_true", help="Use ProsusAI/finbert if transformers/torch installed")
    parser.add_argument("--offline", action="store_true", help="Use offline demo headlines only")
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args()

    out = analyze_news_sentiment(
        symbol=args.symbol,
        max_items=args.max_items,
        use_finbert=args.finbert,
        allow_live=not args.offline,
    )
    print(json.dumps(out, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
