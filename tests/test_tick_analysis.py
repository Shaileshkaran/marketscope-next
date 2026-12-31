import math
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.tick_analysis import analyze_ticks


def _make_sample_ticks(n: int = 240):
    ticks = []
    px = 25000.0
    base_ms = 1798690000000
    for i in range(n):
        frac = i / n
        if frac < 0.4:
            px *= math.exp(0.0001 + 0.00015 * math.sin(i * 0.5))
        elif frac < 0.7:
            px *= math.exp(0.0003 + 0.0002 * math.cos(i * 0.7))
        else:
            px *= math.exp(-0.0002 + 0.0005 * math.sin(i * 1.1))
        ticks.append({"ts_ms": base_ms + i * 5000, "ltp": round(px, 2), "volume": 1000 + i * 10})
    return ticks


class TickAnalysisTests(unittest.TestCase):
    def test_full_pipeline_returns_all_models(self):
        res = analyze_ticks({"ticks": _make_sample_ticks(240), "mcmc_draws": 600, "mcmc_burn_in": 150, "seed": 42})
        self.assertTrue(res["ok"])
        self.assertEqual(res["stats"]["count"], 240)
        self.assertIn("hurst_exponent", res["stats"])
        self.assertIn("ols_pts_per_min", res["slopes"]["linear"])
        self.assertIn("theil_sen_pts_per_min", res["slopes"]["linear"])
        self.assertIn("piecewise_2seg", res["slopes"]["nonlinear"])
        self.assertIn("kernel_local_end_pts_per_min", res["slopes"]["nonlinear"])
        self.assertTrue(res["bayesian_mcmc"]["ok"])
        self.assertEqual(len(res["bayesian_mcmc"]["mu_histogram"]), 16)
        self.assertTrue(res["timeseries"]["arima"]["ok"])
        self.assertTrue(res["timeseries"]["garch11"]["ok"])
        self.assertTrue(res["timeseries"]["kalman"]["ok"])
        self.assertTrue(res["timeseries"]["lstm"]["ok"])
        self.assertGreaterEqual(len(res["timeseries"]["dominant_cycles"]), 1)
        self.assertTrue(res["regimes"]["hmm_3state"]["ok"])
        self.assertEqual(len(res["regimes"]["hmm_3state"]["states"]), 3)
        self.assertEqual(len(res["regimes"]["hmm_3state"]["transition_matrix"]), 3)
        self.assertGreaterEqual(len(res["chart_series"]), 20)
        self.assertNotIn("_ols_fit", res["slopes"])
        self.assertNotIn("_kalman_smooth", res["timeseries"])
        self.assertNotIn("_viterbi_path", res["regimes"])

    def test_rejects_too_few_ticks(self):
        res = analyze_ticks({"ticks": _make_sample_ticks(10)})
        self.assertFalse(res["ok"])

    def test_last_minutes_and_resample(self):
        res = analyze_ticks({"ticks": _make_sample_ticks(300), "last_minutes": 15, "resample": "15s", "mcmc_draws": 400, "mcmc_burn_in": 100})
        self.assertTrue(res["ok"])
        self.assertEqual(res["meta"]["resample"], "15s")
        self.assertLess(res["meta"]["analyzed_points"], 100)


if __name__ == "__main__":
    unittest.main()
