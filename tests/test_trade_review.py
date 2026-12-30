import unittest

from engine.trade_review import analyze_trades, simulate_trades_mc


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


if __name__ == "__main__":
    unittest.main()
