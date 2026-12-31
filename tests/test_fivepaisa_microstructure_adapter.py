import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.fivepaisa_microstructure_adapter import (
    OUTPUT_HEADER,
    convert_5paisa_csv,
    infer_lee_ready_side,
)


class FivePaisaMicrostructureAdapterTests(unittest.TestCase):
    def test_lee_ready_quote_tick_and_carry(self):
        # Quote rule: above mid -> buy, below mid -> sell
        self.assertEqual(infer_lee_ready_side(101.0, 100.0, 101.0, 100.0, "sell"), ("buy", "quote"))
        self.assertEqual(infer_lee_ready_side(100.2, 100.0, 101.0, 101.0, "buy"), ("sell", "quote"))
        # At midpoint -> tick rule fallback
        self.assertEqual(infer_lee_ready_side(100.5, 100.0, 101.0, 100.0, "sell"), ("buy", "tick"))
        self.assertEqual(infer_lee_ready_side(100.5, 100.0, 101.0, 101.0, "buy"), ("sell", "tick"))
        # At midpoint and equal to prev distinct -> carry forward
        self.assertEqual(infer_lee_ready_side(100.5, 100.0, 101.0, 100.5, "sell"), ("sell", "carry"))

    def test_converts_legacy_12_col_csv_with_volume_reset_and_neutral_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "legacy.csv"
            out = Path(tmp) / "out.csv"
            inp.write_text(
                "ts_iso,ts_ms,exch,exch_type,token,symbol,ltp,bid,ask,volume,chg_pct,tick_dt\n"
                "2026-12-31T04:00:00.000Z,1798689600000,N,D,51000,NIFTY_FUT,25200.0,25199.5,25200.5,1000,0.0,0.5\n"
                "2026-12-31T04:00:01.000Z,1798689601000,N,D,51000,NIFTY_FUT,25200.6,25200.0,25200.8,1150,0.01,1.0\n"
                "2026-12-31T04:00:01.000Z,1798689601000,N,D,51000,NIFTY_FUT,25200.6,25200.0,25200.8,1150,0.01,1.0\n"
                "2026-12-31T04:00:02.000Z,1798689602000,N,D,51000,NIFTY_FUT,25200.1,25200.0,25200.8,80,-0.01,1.0\n",
                encoding="utf-8",
            )
            res = convert_5paisa_csv(inp, out)
            self.assertTrue(res["ok"])
            self.assertEqual(res["rows_in"], 4)
            self.assertEqual(res["rows_out"], 3)
            self.assertEqual(res["dupes_dropped"], 1)
            self.assertEqual(res["volume_resets"], 1)
            self.assertEqual(res["depth_source_pct"]["neutral_fallback"], 100.0)
            self.assertIsNotNone(res["warning"])

            with out.open("r", encoding="utf-8") as fh:
                rows = list(csv.reader(fh))
            self.assertEqual(rows[0], OUTPUT_HEADER)
            self.assertEqual(float(rows[1][2]), 0.0)      # first tick has no prior volume delta
            self.assertEqual(float(rows[2][2]), 150.0)    # 1150 - 1000
            self.assertEqual(rows[2][7], "buy")           # 25200.6 > mid 25200.4
            self.assertEqual(float(rows[3][2]), 80.0)     # reconnect reset -> raw volume
            self.assertEqual(rows[3][7], "sell")          # 25200.1 < mid 25200.4

    def test_converts_v2_17_col_csv_prefers_last_qty_and_real_depth_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "v2.csv"
            out = Path(tmp) / "out.csv"
            inp.write_text(
                "ts_iso,ts_ms,exch,exch_type,token,symbol,ltp,bid,ask,volume,chg_pct,tick_dt,bid_size,ask_size,last_qty,total_bid_qty,total_ask_qty\n"
                "2026-12-31T04:00:00.000Z,1798689600000,N,D,51000,NIFTY_FUT,25200.0,25199.5,25200.5,1000,0.0,0.5,300,100,75,5000,3000\n"
                "2026-12-31T04:00:01.000Z,1798689601000,N,D,51000,NIFTY_FUT,25200.0,25199.5,25200.5,1000,0.0,1.0,200,400,,4800,3200\n"
                "2026-12-31T04:00:02.000Z,1798689602000,N,D,51000,NIFTY_FUT,25200.8,25200.0,25201.0,1125,0.01,1.0,,,125,4500,3500\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "engine" / "fivepaisa_microstructure_adapter.py"),
                    "--input",
                    str(inp),
                    "--output",
                    str(out),
                    "--drop-zero-size",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            summary = json.loads(proc.stdout)
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["rows_out"], 2)
            self.assertEqual(summary["zero_size_dropped"], 1)
            self.assertEqual(summary["last_qty_used"], 2)
            self.assertEqual(summary["depth_source_pct"]["top_of_book"], 50.0)
            self.assertEqual(summary["depth_source_pct"]["total_book"], 50.0)
            self.assertIsNone(summary["warning"])

            with out.open("r", encoding="utf-8") as fh:
                rows = list(csv.reader(fh))
            self.assertEqual(float(rows[1][2]), 75.0)
            self.assertEqual(float(rows[1][5]), 300.0)
            self.assertEqual(float(rows[1][6]), 100.0)
            self.assertEqual(float(rows[2][2]), 125.0)
            self.assertEqual(float(rows[2][5]), 4500.0)  # total_bid_qty fallback
            self.assertEqual(float(rows[2][6]), 3500.0)  # total_ask_qty fallback


if __name__ == "__main__":
    unittest.main()
