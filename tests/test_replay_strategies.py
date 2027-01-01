"""Pure-stdlib unit tests for engine/replay_strategies.py."""

from __future__ import annotations

import csv
import datetime
import json
import tempfile
import unittest
from pathlib import Path

from engine.replay_strategies import (
    ALL_STRATEGY_RUNS,
    ReplayParams,
    build_bars,
    load_ticks,
    main,
    replay_strategy,
    simulate_session_ticks,
)


class TestReplayStrategies(unittest.TestCase):
    def test_all_strategies_run_on_simulated_staircase(self) -> None:
        ticks = simulate_session_ticks(scenario="staircase", step_sec=15)
        bars = build_bars(ticks, 5)
        self.assertGreaterEqual(len(bars), 70)
        params = ReplayParams(symbol="^NSEI", lots=1)
        summaries = [replay_strategy(bars, s, p, params) for s, p in ALL_STRATEGY_RUNS]
        self.assertEqual(len(summaries), len(ALL_STRATEGY_RUNS))
        self.assertTrue(any(s.trades > 0 for s in summaries), "Expected at least one strategy to trade on staircase")
        for s in summaries:
            for t in s.trade_log:
                self.assertTrue(t.entry_reason)
                self.assertTrue(t.exit_reason)
                self.assertAlmostEqual(t.net_pnl, round(t.gross_pnl - t.fees, 2), places=2)

    def test_loads_saved_v2_tick_csv_and_exports_reports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "NSEI.csv"
            ticks = simulate_session_ticks(scenario="reversal", step_sec=30)
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["ts_iso", "ts_ms", "exch", "exch_type", "token", "symbol", "ltp", "bid", "ask", "volume", "chg_pct", "tick_dt", "bid_size", "ask_size", "last_qty", "total_bid_qty", "total_ask_qty"])
                for t in ticks:
                    utc_dt = t.ist_dt - datetime.timedelta(hours=5, minutes=30)
                    w.writerow([utc_dt.isoformat() + "Z", int(t.ts_ms), "N", "C", 999920000, "^NSEI", t.price, t.price - 0.5, t.price + 0.5, int(t.volume), 0.1, "", 100, 100, 50, 1000, 1000])
            loaded = load_ticks(csv_path)
            self.assertEqual(len(loaded), len(ticks))

            out_csv = Path(td) / "trades.csv"
            out_json = Path(td) / "report.json"
            rc = main(["--file", str(csv_path), "--no-trades", "--export-csv", str(out_csv), "--export-json", str(out_json)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_csv.exists())
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(data["summaries"]), len(ALL_STRATEGY_RUNS))

    def test_parameter_grid_sweep_runs_cleanly(self) -> None:
        rc = main([
            "--simulate",
            "--scenario", "staircase",
            "--strategy", "AUTO_SWITCH_CE_PE",
            "--profile", "NEUTRAL",
            "--grid-sl", "12,20",
            "--grid-tgt", "25,45",
            "--top", "4",
        ])
        self.assertEqual(rc, 0)

    def test_json_stdout_compare_and_sweep(self) -> None:
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--simulate", "--scenario", "staircase", "--json-stdout"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["mode"], "compare")
        self.assertEqual(len(payload["summaries"]), len(ALL_STRATEGY_RUNS))
        self.assertIn("bars", payload["meta"])

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = main([
                "--simulate", "--scenario", "range",
                "--strategy", "AUTO_SWITCH_CE_PE", "--profile", "NEUTRAL",
                "--grid-sl", "15,25", "--grid-tgt", "25,40",
                "--top", "3", "--json-stdout",
            ])
        self.assertEqual(rc2, 0)
        sweep = json.loads(buf2.getvalue())
        self.assertTrue(sweep["ok"])
        self.assertEqual(sweep["mode"], "sweep")
        self.assertEqual(sweep["total_runs"], 4)
        self.assertEqual(len(sweep["summaries"]), 3)


if __name__ == "__main__":
    unittest.main()
