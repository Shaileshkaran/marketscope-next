"""Tick CSV/JSON loader, IST time-range filter, and fast resampler."""

from __future__ import annotations

import csv
import datetime
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

IST_OFFSET = datetime.timedelta(hours=5, minutes=30)
RESAMPLE_SEC = {
    "raw": 0,
    "1s": 1,
    "5s": 5,
    "15s": 15,
    "30s": 30,
    "1m": 60,
}


def _fmt_ist(ts_ms: float) -> str:
    dt = datetime.datetime.fromtimestamp(ts_ms / 1000.0, tz=datetime.timezone.utc).replace(tzinfo=None) + IST_OFFSET
    return dt.strftime("%H:%M:%S")


def _parse_hhmm_to_sec(text: Optional[str]) -> Optional[int]:
    if not text:
        return None
    parts = str(text).strip().split(":")
    if len(parts) < 2:
        return None
    try:
        h, m = int(parts[0]), int(parts[1])
        s = int(parts[2]) if len(parts) >= 3 else 0
        if 0 <= h <= 23 and 0 <= m <= 59 and 0 <= s <= 59:
            return h * 3600 + m * 60 + s
    except ValueError:
        return None
    return None


def _read_rows_from_csv(path: Path) -> List[Tuple[float, float, float]]:
    rows: List[Tuple[float, float, float]] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            try:
                ltp = float(r.get("ltp") or r.get("price") or r.get("close") or 0)
                if not math.isfinite(ltp) or ltp <= 0:
                    continue
                ts_ms_raw = r.get("ts_ms")
                if ts_ms_raw:
                    ts_ms = float(ts_ms_raw)
                else:
                    iso = str(r.get("ts_iso") or r.get("timestamp") or "").strip().replace("Z", "+00:00")
                    dt = datetime.datetime.fromisoformat(iso)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=datetime.timezone.utc)
                    ts_ms = dt.timestamp() * 1000.0
                vol = float(r.get("volume") or 0)
                rows.append((ts_ms, ltp, vol if math.isfinite(vol) else 0.0))
            except Exception:
                continue
    return rows


def _read_rows_from_list(raw_ticks: List[Dict[str, Any]]) -> List[Tuple[float, float, float]]:
    rows: List[Tuple[float, float, float]] = []
    for r in raw_ticks:
        try:
            ltp = float(r.get("ltp") or r.get("price") or r.get("close") or 0)
            if not math.isfinite(ltp) or ltp <= 0:
                continue
            if r.get("ts_ms") is not None:
                ts_ms = float(r["ts_ms"])
            else:
                iso = str(r.get("ts_iso") or r.get("timestamp") or "").strip().replace("Z", "+00:00")
                dt = datetime.datetime.fromisoformat(iso)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=datetime.timezone.utc)
                ts_ms = dt.timestamp() * 1000.0
            vol = float(r.get("volume") or 0)
            rows.append((ts_ms, ltp, vol if math.isfinite(vol) else 0.0))
        except Exception:
            continue
    return rows


def load_and_prepare_ticks(payload: Dict[str, Any]) -> Dict[str, Any]:
    raw_rows: List[Tuple[float, float, float]] = []
    source_name = "inline"
    if isinstance(payload.get("ticks"), list) and payload["ticks"]:
        raw_rows = _read_rows_from_list(payload["ticks"])
    elif payload.get("file_path"):
        p = Path(str(payload["file_path"]))
        if not p.exists():
            return {"ok": False, "error": f"Tick file not found: {p.name}"}
        source_name = p.name
        if p.suffix.lower() == ".jsonl":
            items = [json.loads(line) for line in p.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
            raw_rows = _read_rows_from_list(items)
        else:
            raw_rows = _read_rows_from_csv(p)
    else:
        return {"ok": False, "error": "Provide file_path or ticks array."}

    if not raw_rows:
        return {"ok": False, "error": "No valid ticks found in file."}

    raw_rows.sort(key=lambda x: x[0])
    total_raw = len(raw_rows)

    # Time range filter: either `last_minutes` or IST `start_time`..`end_time`
    last_min = payload.get("last_minutes")
    if last_min is not None and float(last_min) > 0:
        cutoff = raw_rows[-1][0] - float(last_min) * 60000.0
        raw_rows = [r for r in raw_rows if r[0] >= cutoff]
    else:
        s_sec = _parse_hhmm_to_sec(payload.get("start_time_ist"))
        e_sec = _parse_hhmm_to_sec(payload.get("end_time_ist"))
        if s_sec is not None or e_sec is not None:
            filtered = []
            for r in raw_rows:
                ist_dt = datetime.datetime.fromtimestamp(r[0] / 1000.0, tz=datetime.timezone.utc).replace(tzinfo=None) + IST_OFFSET
                cur_sec = ist_dt.hour * 3600 + ist_dt.minute * 60 + ist_dt.second
                if s_sec is not None and cur_sec < s_sec:
                    continue
                if e_sec is not None and cur_sec > e_sec:
                    continue
                filtered.append(r)
            raw_rows = filtered

    # Optional resampling into time buckets (takes last LTP in each bucket)
    resample_key = str(payload.get("resample") or "raw").lower()
    bucket_sec = RESAMPLE_SEC.get(resample_key, 0)
    if bucket_sec > 0 and len(raw_rows) > 0:
        bucket_ms = bucket_sec * 1000.0
        buckets: Dict[int, Tuple[float, float, float]] = {}
        for r in raw_rows:
            bk = int(r[0] // bucket_ms)
            buckets[bk] = r
        raw_rows = [buckets[k] for k in sorted(buckets.keys())]

    # Cap max points analyzed for predictable <1s interactive response
    max_points = max(100, min(5000, int(payload.get("max_points") or 1200)))
    if len(raw_rows) > max_points:
        stride = math.ceil(len(raw_rows) / max_points)
        sampled = raw_rows[::stride]
        if sampled[-1] != raw_rows[-1]:
            sampled.append(raw_rows[-1])
        raw_rows = sampled

    if len(raw_rows) < 25:
        return {
            "ok": False,
            "error": f"Need at least 25 ticks in the selected range for quantitative models (found {len(raw_rows)}).",
        }

    times_ms = [r[0] for r in raw_rows]
    labels = [_fmt_ist(t) for t in times_ms]
    prices = [r[1] for r in raw_rows]
    volumes = [r[2] for r in raw_rows]
    returns = [math.log(prices[i] / prices[i - 1]) for i in range(1, len(prices))]
    duration_sec = max(0.0, (times_ms[-1] - times_ms[0]) / 1000.0)

    return {
        "ok": True,
        "times_ms": times_ms,
        "labels": labels,
        "prices": prices,
        "volumes": volumes,
        "returns": returns,
        "meta": {
            "source": source_name,
            "total_raw_ticks": total_raw,
            "analyzed_points": len(prices),
            "resample": resample_key if resample_key in RESAMPLE_SEC else "raw",
            "start_ist": labels[0],
            "end_ist": labels[-1],
            "duration_sec": round(duration_sec, 1),
            "duration_min": round(duration_sec / 60.0, 2),
        },
    }
