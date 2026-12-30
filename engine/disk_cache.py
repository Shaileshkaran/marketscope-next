"""Lightweight atomic disk cache for ML walk-forward and news sentiment results.

Zero external dependencies so fast chart-only analysis can read cached payloads
without importing scikit-learn, feedparser, textblob, or vaderSentiment.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Optional

CACHE_ROOT = Path(__file__).resolve().parent.parent / "data" / "cache"


def cache_path(namespace: str, key: str) -> Path:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
    return CACHE_ROOT / namespace / f"{digest}.json"


def news_cache_key(symbol: str, max_items: int = 14, use_finbert: bool = False, allow_live: bool = True) -> str:
    return f"v1|{symbol.upper().strip()}|{int(max_items)}|{int(bool(use_finbert))}|{int(bool(allow_live))}"


def ohlcv_fingerprint(frame: Any) -> str:
    columns = ["date", "open", "high", "low", "close", "volume"]
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Cannot fingerprint OHLCV data; missing columns: {', '.join(missing)}.")
    canonical = frame.loc[:, columns].to_csv(index=False, float_format="%.12g")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def ml_cache_key(
    symbol: str,
    last_date: str,
    bars_len: int,
    last_close: float,
    horizon: int = 1,
    cost_bps: float = 5.0,
    threshold: float = 0.54,
    data_fingerprint: str = "",
) -> str:
    return (
        f"v2|{symbol.upper().strip()}|{last_date}|{int(bars_len)}|{round(float(last_close), 2)}"
        f"|{int(horizon)}|{round(float(cost_bps), 2)}|{round(float(threshold), 4)}|{data_fingerprint}"
    )


def read_cache(namespace: str, key: str, ttl_seconds: int) -> Optional[dict[str, Any]]:
    if ttl_seconds <= 0:
        return None
    target = cache_path(namespace, key)
    try:
        st = target.stat()
        if (time.time() - st.st_mtime) > ttl_seconds:
            return None
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def write_cache(namespace: str, key: str, payload: dict[str, Any], max_files: int = 200) -> None:
    target = cache_path(namespace, key)
    ns_dir = target.parent
    tmp = target.with_name(f"{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        ns_dir.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        replaced = False
        for attempt in range(3):
            try:
                os.replace(tmp, target)
                replaced = True
                break
            except OSError:
                if attempt < 2:
                    time.sleep(0.02)
        if not replaced:
            try:
                tmp.unlink()
            except OSError:
                pass
            return
        # Opportunistic pruning to keep cache directory bounded
        files = sorted(ns_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
        if len(files) > max_files:
            for old in files[: len(files) - max_files]:
                try:
                    old.unlink()
                except OSError:
                    pass
    except Exception:
        pass
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
