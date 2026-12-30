import sys
import types
import unittest
from unittest.mock import Mock, patch

from engine.auto_trader import _check_news_gate


class NewsGateTests(unittest.TestCase):
    def _news_module(self, analyze):
        module = types.ModuleType("engine.news_sentiment")
        module.analyze_news_sentiment = analyze
        return module

    def test_enabled_news_gate_blocks_when_news_analysis_raises(self):
        module = self._news_module(Mock(side_effect=RuntimeError("feed unavailable")))
        with patch.dict(sys.modules, {"engine.news_sentiment": module}):
            allowed, result = _check_news_gate("^NSEI", "CE", enabled=True)

        self.assertFalse(allowed)
        self.assertEqual(result["signal"], "UNAVAILABLE")
        self.assertIn("feed unavailable", result["error"])

    def test_enabled_news_gate_blocks_demo_data(self):
        module = self._news_module(
            lambda **_kwargs: {
                "is_demo": True,
                "article_count": 0,
                "source_note": "No live feed",
            }
        )
        with patch.dict(sys.modules, {"engine.news_sentiment": module}):
            allowed, result = _check_news_gate("^NSEI", "PE", enabled=True)

        self.assertFalse(allowed)
        self.assertEqual(result["signal"], "UNAVAILABLE")
        self.assertEqual(result["error"], "No live feed")

    def test_disabled_news_gate_remains_non_blocking(self):
        allowed, result = _check_news_gate("^NSEI", "CE", enabled=False)

        self.assertTrue(allowed)
        self.assertEqual(result["signal"], "DISABLED")


if __name__ == "__main__":
    unittest.main()
