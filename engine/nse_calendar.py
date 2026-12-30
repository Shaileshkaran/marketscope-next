"""NSE equity and F&O trading calendar helpers."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

_IST = timezone(timedelta(hours=5, minutes=30))
_HOLIDAYS_PATH = Path(__file__).with_name("nse_holidays.json")


def _load_holidays() -> dict[str, str]:
    raw = json.loads(_HOLIDAYS_PATH.read_text(encoding="utf-8"))
    holidays = raw.get("holidays")
    if not isinstance(holidays, dict):
        raise ValueError(f"Invalid NSE holiday calendar format: {_HOLIDAYS_PATH}")
    return {str(key): str(value) for key, value in holidays.items()}


NSE_HOLIDAYS = _load_holidays()


def _to_date(value: date | datetime | str | None = None) -> date:
    if value is None:
        return datetime.now(_IST).date()
    if isinstance(value, datetime):
        return value.astimezone(_IST).date() if value.tzinfo else value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value).strip()[:10])


def get_holiday_name(value: date | datetime | str | None = None) -> str | None:
    return NSE_HOLIDAYS.get(_to_date(value).isoformat())


def is_nse_holiday(value: date | datetime | str | None = None) -> bool:
    return get_holiday_name(value) is not None


def is_nse_trading_day(value: date | datetime | str | None = None) -> bool:
    day = _to_date(value)
    return day.weekday() < 5 and day.isoformat() not in NSE_HOLIDAYS


def adjust_to_prev_trading_day(value: date | datetime | str) -> date:
    day = _to_date(value)
    for _ in range(15):
        if is_nse_trading_day(day):
            return day
        day -= timedelta(days=1)
    raise ValueError(f"No NSE trading day found before {value!s}")


def next_nse_trading_day(value: date | datetime | str | None = None) -> date:
    day = _to_date(value) + timedelta(days=1)
    for _ in range(15):
        if is_nse_trading_day(day):
            return day
        day += timedelta(days=1)
    raise ValueError(f"No NSE trading day found after {value!s}")
