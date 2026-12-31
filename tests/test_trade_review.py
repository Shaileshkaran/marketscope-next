import unittest
from datetime import date, datetime, time, timedelta, timezone

from engine.trade_review import analyze_strategy_windows, analyze_trades, simulate_trades_mc


class TradeReviewTests(unittest.TestCase):
    def test_empty_review_returns_frontend_contract(self):
        result = analyze_trades([])

        self.assertIsNone(result["summary"])
        self.assertEqual(result["trade_count"], 0)
        self.assertIn("strategy", result["breakdowns"])
        self.assertIn("coaching", result)

    def test_spread_legs_are_grouped_as_one_trade(self):
        rows = [
            {
                "id": "p1",
                "spread_group_id": "spread-1",
                "spread_type": "IRON_CONDOR",
                "realized_pnl": 600,
                "max_loss_cap": 5000,
                "opened_at": "2026-12-01T04:00:00Z",
                "closed_at": "2026-12-01T05:00:00Z",
            },
            {
                "id": "p2",
                "spread_group_id": "spread-1",
                "spread_type": "IRON_CONDOR",
                "realized_pnl": -100,
                "max_loss_cap": 5000,
                "opened_at": "2026-12-01T04:00:00Z",
                "closed_at": "2026-12-01T05:00:00Z",
            },
        ]

        result = analyze_trades(rows)

        self.assertEqual(result["trade_count"], 1)
        self.assertEqual(result["summary"]["net_pnl"], 500)
        self.assertEqual(result["r_multiples"], [0.1])

    def test_monte_carlo_requires_five_r_multiples_and_returns_expected_shape(self):
        self.assertFalse(simulate_trades_mc([1, -1, 0, 0.5])["ok"])
        result = simulate_trades_mc([1, -1, 0.5, 0.25, -0.5], n_sims=200, n_trades=5)

        self.assertTrue(result["ok"])
        self.assertEqual(result["inputs"]["n_sims"], 200)
        self.assertEqual(len(result["sample_paths"]), 30)
        self.assertIn("p95", result["max_drawdown_pct"])

    def test_strategy_window_mcmc_prefers_consistently_positive_strategy(self):
        rows = []
        session_day = date(2026, 1, 5)
        session_count = 0
        while session_count < 20:
            if session_day.weekday() < 5:
                opened = datetime.combine(session_day, time(3, 50), tzinfo=timezone.utc)
                for strategy, r_multiple in (("TREND_FOLLOWING", 0.9 + (session_count % 3) * 0.1), ("MEAN_REVERSION", -0.5 - (session_count % 2) * 0.1)):
                    rows.append({
                        "id": f"{strategy}-{session_count}",
                        "entry_price": 100,
                        "stop_loss_price": 90,
                        "quantity": 1,
                        "realized_pnl": r_multiple * 10,
                        "opened_at": opened.isoformat(),
                        "closed_at": (opened + timedelta(minutes=10)).isoformat(),
                        "entry_context_json": {"strategy_mode": strategy},
                    })
                session_count += 1
            session_day += timedelta(days=1)

        review = analyze_trades(rows)
        model = review["strategy_windows"]
        opening_window = next(window for window in model["windows"] if window["label"] == "09:15-09:45")

        self.assertEqual(model["method"], "Robust Student-t Bayesian MCMC")
        self.assertEqual(opening_window["recommendation"]["strategy"], "TREND_FOLLOWING")
        self.assertGreaterEqual(opening_window["recommendation"]["prob_positive_pct"], 80)
        self.assertGreaterEqual(opening_window["recommendation"]["prob_best_pct"], 70)
        self.assertEqual(model["overall_recommendation"]["strategy"], "TREND_FOLLOWING")

    def test_strategy_window_requires_eight_independent_sessions(self):
        rows = [
            {
                "strategy": "TREND_FOLLOWING",
                "session_date": f"2026-01-0{day}",
                "session_window": "09:15-09:45",
                "r_mult": 1.0,
            }
            for day in range(1, 4)
        ]

        result = analyze_strategy_windows(rows)
        opening_window = next(window for window in result["windows"] if window["label"] == "09:15-09:45")

        self.assertEqual(opening_window["status"], "INSUFFICIENT_DATA")
        self.assertIsNone(opening_window["recommendation"])
        self.assertIsNone(result["overall_recommendation"])


if __name__ == "__main__":
    unittest.main()
