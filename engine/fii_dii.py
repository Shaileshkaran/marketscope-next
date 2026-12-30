#!/usr/bin/env python3
"""Official FII/FPI & DII daily institutional cash flow fetcher.

Primary source:
  - NSE provisional daily FII/FPI & DII combined cash market activity
    (https://www.nseindia.com/api/fiidiiTradeReact after cookie warm-up).
Secondary fallback:
  - NSDL daily FPI trends HTML table (https://www.fpi.nsdl.co.in/Reports/Latest.aspx).
Offline fallback:
  - Clearly labeled sample flow row when network/exchange endpoints are unreachable.

Computes net flows, FII-DII divergence, flow regime label, and optional rolling
5D/20D stats when historical rows are passed in.
"""

from __future__ import annotations

import argparse
import html
import http.cookiejar
import json
import re
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any

_IST = timezone(timedelta(hours=5, minutes=30))

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def _to_float(val: Any) -> float:
    if val is None:
        return 0.0
    s = re.sub(r"[,\s₹]", "", str(val)).strip()
    if not s or s in ("-", "—", "NA"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _normalize_date(raw: str) -> str:
    s = str(raw or "").strip()
    for fmt in ("%d-%b-%Y", "%d-%B-%Y", "%Y-%m-%d", "%d/%m/%Y", "%d %b %Y"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return s[:10] if s else datetime.now(_IST).strftime("%Y-%m-%d")


def _classify_flow_regime(fii_net: float, dii_net: float) -> str:
    if fii_net >= 500 and dii_net >= 0:
        return "RISK_ON"
    if fii_net <= -500 and dii_net >= abs(fii_net) * 0.7:
        return "DII_ABSORBING"
    if fii_net <= -500 and dii_net < abs(fii_net) * 0.7:
        return "RISK_OFF"
    if fii_net >= 500 and dii_net < 0:
        return "FII_LEADING"
    return "NEUTRAL"


def fetch_nse_fii_dii(timeout: int = 12) -> list[dict[str, Any]]:
    """Fetch NSE provisional daily combined FII/FPI and DII cash flows."""
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    base_headers = {
        "User-Agent": _UA,
        "Accept": "application/json,text/html,application/xhtml+xml,*/*",
        "Accept-Language": "en-IN,en-US;q=0.9,en;q=0.8",
        "Referer": "https://www.nseindia.com/reports/fii-dii",
    }

    # Warm up session cookies on NSE reports page
    warm_req = urllib.request.Request("https://www.nseindia.com/reports/fii-dii", headers=base_headers)
    with opener.open(warm_req, timeout=timeout):
        pass

    api_req = urllib.request.Request("https://www.nseindia.com/api/fiidiiTradeReact", headers=base_headers)
    with opener.open(api_req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))

    if not isinstance(payload, list) or not payload:
        return []

    by_date: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        cat = str(row.get("category") or "").upper()
        tdate = _normalize_date(str(row.get("date") or ""))
        rec = by_date.setdefault(
            tdate,
            {
                "trade_date": tdate,
                "fii_buy_cr": 0.0,
                "fii_sell_cr": 0.0,
                "fii_net_cr": 0.0,
                "dii_buy_cr": 0.0,
                "dii_sell_cr": 0.0,
                "dii_net_cr": 0.0,
                "source": "NSE Provisional",
                "is_provisional": True,
            },
        )
        if "FII" in cat or "FPI" in cat:
            rec["fii_buy_cr"] = round(_to_float(row.get("buyValue")), 2)
            rec["fii_sell_cr"] = round(_to_float(row.get("sellValue")), 2)
            rec["fii_net_cr"] = round(_to_float(row.get("netValue")), 2)
        elif "DII" in cat:
            rec["dii_buy_cr"] = round(_to_float(row.get("buyValue")), 2)
            rec["dii_sell_cr"] = round(_to_float(row.get("sellValue")), 2)
            rec["dii_net_cr"] = round(_to_float(row.get("netValue")), 2)

    return sorted(by_date.values(), key=lambda r: r["trade_date"], reverse=True)


def fetch_nsdl_fpi_latest(timeout: int = 12) -> list[dict[str, Any]]:
    """Best-effort fallback parser for NSDL Daily Trends in FPI Investments (Equity total)."""
    req = urllib.request.Request(
        "https://www.fpi.nsdl.co.in/Reports/Latest.aspx",
        headers={"User-Agent": _UA, "Accept": "text/html,application/xhtml+xml"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_html = resp.read().decode("utf-8", errors="replace")

    text = html.unescape(re.sub(r"<[^>]+>", " ", raw_html))
    text = re.sub(r"\s+", " ", text)
    date_match = re.search(r"(\d{2}-[A-Za-z]{3}-\d{4})", text)
    tdate = _normalize_date(date_match.group(1)) if date_match else datetime.now(_IST).strftime("%Y-%m-%d")

    eq_match = re.search(
        r"Equity\s+Total[^0-9\-]*(-?[\d,]+\.\d{2})\s+(-?[\d,]+\.\d{2})\s+(-?[\d,]+\.\d{2})",
        text,
        re.IGNORECASE,
    )
    if not eq_match:
        return []

    return [
        {
            "trade_date": tdate,
            "fii_buy_cr": round(_to_float(eq_match.group(1)), 2),
            "fii_sell_cr": round(_to_float(eq_match.group(2)), 2),
            "fii_net_cr": round(_to_float(eq_match.group(3)), 2),
            "dii_buy_cr": 0.0,
            "dii_sell_cr": 0.0,
            "dii_net_cr": 0.0,
            "source": "NSDL FPI (Equity)",
            "is_provisional": False,
        }
    ]


def _demo_records() -> list[dict[str, Any]]:
    today = datetime.now(_IST).strftime("%Y-%m-%d")
    return [
        {
            "trade_date": today,
            "fii_buy_cr": 10240.50,
            "fii_sell_cr": 11425.25,
            "fii_net_cr": -1184.75,
            "dii_buy_cr": 12180.40,
            "dii_sell_cr": 10315.10,
            "dii_net_cr": 1865.30,
            "source": "Offline Sample",
            "is_provisional": True,
        }
    ]


def fetch_fii_dii(allow_live: bool = True, timeout: int = 12, use_cache: bool = True) -> dict[str, Any]:
    """Fetch latest institutional flows with graceful NSE -> NSDL -> offline fallback + 6h disk cache."""
    if allow_live and use_cache:
        try:
            from engine.disk_cache import read_cache

            cached = read_cache("fii_dii", "v1|fii_dii_live", ttl_seconds=21600)
            if cached and not cached.get("is_demo"):
                return {**cached, "cache_hit": True}
        except Exception:
            pass

    fetched_at = datetime.now(timezone.utc).isoformat()
    records: list[dict[str, Any]] = []
    source = "Offline Sample"
    is_demo = True
    note = "Offline sample FII/DII flows shown (live NSE/NSDL endpoints unavailable)."

    if allow_live:
        try:
            records = fetch_nse_fii_dii(timeout=timeout)
            if records:
                source = "NSE Provisional (fiidiiTradeReact)"
                is_demo = False
                note = "Official provisional combined NSE/BSE/MSEI cash-market flows (updated post-close EOD)."
        except Exception:
            records = []

        if not records:
            try:
                records = fetch_nsdl_fpi_latest(timeout=timeout)
                if records:
                    source = "NSDL FPI Depository (Latest)"
                    is_demo = False
                    note = "Official NSDL confirmed FPI equity flows (T-1 custodian-reported; DII not included)."
            except Exception:
                records = []

    if not records:
        records = _demo_records()
        is_demo = True

    latest = records[0]
    fii_net = float(latest["fii_net_cr"])
    dii_net = float(latest["dii_net_cr"])
    result = {
        "ok": True,
        "is_demo": is_demo,
        "source": source,
        "fetched_at": fetched_at,
        "as_of_date": latest["trade_date"],
        "latest": {
            **latest,
            "combined_net_cr": round(fii_net + dii_net, 2),
            "divergence_cr": round(fii_net - dii_net, 2),
            "flow_regime": _classify_flow_regime(fii_net, dii_net),
        },
        "records": records,
        "note": note,
        "references": {
            "nse_fii_dii": "https://www.nseindia.com/reports/fii-dii",
            "nsdl_daily": "https://www.fpi.nsdl.co.in/Reports/Latest.aspx",
            "nsdl_fortnightly_sectors": "https://www.fpi.nsdl.co.in/web/Reports/FPI_Fortnightly_Selection.aspx",
        },
    }
    if allow_live and not is_demo:
        try:
            from engine.disk_cache import write_cache

            write_cache("fii_dii", "v1|fii_dii_live", result, max_files=20)
        except Exception:
            pass
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch official NSE/NSDL FII/FPI & DII daily cash flows.")
    parser.add_argument("--offline", action="store_true", help="Return labeled offline sample data")
    parser.add_argument("--timeout", type=int, default=12)
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args()
    out = fetch_fii_dii(allow_live=not args.offline, timeout=args.timeout)
    print(json.dumps(out, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
