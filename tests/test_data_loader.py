import csv
import io
import unittest
from datetime import date, timedelta

from engine.data_loader import load_ohlcv_csv, load_options_csv
from engine.disk_cache import ml_cache_key, ohlcv_fingerprint


def _ohlcv_csv(high_value=102.0, duplicate_date=False):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["date", "open", "high", "low", "close", "volume"])
    start = date(2024, 1, 1)
    for index in range(35):
        day = start + timedelta(days=index)
        if duplicate_date and index == 34:
            day -= timedelta(days=1)
        high = high_value if index == 20 else 102.0
        writer.writerow([day.isoformat(), 100, high, 99, 101, 1000])
    return output.getvalue()


class DataLoaderTests(unittest.TestCase):
    def test_rejects_inconsistent_ohlc_range(self):
        with self.assertRaisesRegex(ValueError, "high/low"):
            load_ohlcv_csv(_ohlcv_csv(high_value=100.5), is_text=True)

    def test_rejects_duplicate_timestamps(self):
        with self.assertRaisesRegex(ValueError, "duplicate timestamps"):
            load_ohlcv_csv(_ohlcv_csv(duplicate_date=True), is_text=True)

    def test_rejects_negative_option_open_interest(self):
        options = io.StringIO(
            "Strike,CE OI,PE OI\n100,10,20\n110,-1,30\n120,40,50\n"
        )
        with self.assertRaisesRegex(ValueError, "finite non-negative"):
            load_options_csv(options.getvalue(), is_text=True)

    def test_ml_cache_key_changes_when_history_changes(self):
        bars = load_ohlcv_csv(_ohlcv_csv(), is_text=True)[0]
        original_fingerprint = ohlcv_fingerprint(bars)
        changed = bars.copy()
        changed["close"] = changed["close"].astype(float)
        changed.loc[0, "close"] = 100.5
        changed_fingerprint = ohlcv_fingerprint(changed)
        args = {
            "symbol": "live:^NSEI",
            "last_date": str(bars["date"].iloc[-1]),
            "bars_len": len(bars),
            "last_close": float(bars["close"].iloc[-1]),
            "horizon": 1,
            "cost_bps": 5.0,
            "threshold": 0.54,
        }
        self.assertNotEqual(
            ml_cache_key(**args, data_fingerprint=original_fingerprint),
            ml_cache_key(**args, data_fingerprint=changed_fingerprint),
        )


if __name__ == "__main__":
    unittest.main()
