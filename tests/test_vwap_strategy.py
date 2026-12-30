import unittest

from engine.trading_strategy import compute_vwap_reversion_candidate


class VwapReversionCandidateTests(unittest.TestCase):
    def setUp(self):
        self.range_regime = {"state": "RANGE_BOUND", "allow_reversion": True}

    def _context(self, **overrides):
        context = {
            "vwap": 100.0,
            "vwap_mode": "VWAP",
            "last_open": 109.0,
            "prev_bar_close": 109.0,
            "recent_high_3": 110.0,
            "recent_low_3": 102.0,
        }
        context.update(overrides)
        return context

    def test_upper_vwap_stretch_with_bearish_reversal_proposes_shadow_pe(self):
        result = compute_vwap_reversion_candidate(
            self._context(),
            self.range_regime,
            spot=108.0,
            atr=5.0,
            rsi=63.0,
        )

        self.assertTrue(result["candidate"])
        self.assertEqual(result["mode"], "SHADOW")
        self.assertEqual(result["option_type"], "PE")
        self.assertEqual(result["target_spot"], 100.0)
        self.assertGreaterEqual(result["risk_reward"], 1.0)

    def test_lower_vwap_stretch_with_bullish_reversal_proposes_shadow_ce(self):
        result = compute_vwap_reversion_candidate(
            self._context(
                last_open=91.0,
                prev_bar_close=91.0,
                recent_high_3=96.0,
                recent_low_3=90.0,
            ),
            self.range_regime,
            spot=92.0,
            atr=5.0,
            rsi=37.0,
        )

        self.assertTrue(result["candidate"])
        self.assertEqual(result["option_type"], "CE")
        self.assertEqual(result["target_spot"], 100.0)

    def test_candidate_is_suppressed_outside_range_or_on_trend_day(self):
        context = self._context()
        trending = compute_vwap_reversion_candidate(
            context,
            {"state": "TRENDING_BULL", "allow_reversion": False},
            spot=108.0,
            atr=5.0,
            rsi=63.0,
        )
        trend_day = compute_vwap_reversion_candidate(
            context,
            self.range_regime,
            spot=108.0,
            atr=5.0,
            rsi=63.0,
            trend_day=True,
        )

        self.assertFalse(trending["candidate"])
        self.assertIn("RANGE_BOUND", trending["reason"])
        self.assertFalse(trend_day["candidate"])
        self.assertIn("trend day", trend_day["reason"])

    def test_candidate_requires_minimum_reward_to_risk(self):
        result = compute_vwap_reversion_candidate(
            self._context(recent_high_3=115.0),
            self.range_regime,
            spot=104.0,
            atr=5.0,
            rsi=63.0,
        )

        self.assertFalse(result["candidate"])
        self.assertIn("less than 1:1", result["reason"])

    def test_candidate_is_unavailable_without_intraday_context(self):
        result = compute_vwap_reversion_candidate(
            None,
            self.range_regime,
            spot=108.0,
            atr=5.0,
            rsi=63.0,
        )

        self.assertFalse(result["available"])
        self.assertFalse(result["candidate"])


if __name__ == "__main__":
    unittest.main()
