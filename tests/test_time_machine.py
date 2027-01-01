import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.time_machine import run_time_machine

FIXTURE = ROOT / "tests" / "fixtures" / "nsei_30d5m_fixture.json.gz"


class TestTimeMachine(unittest.TestCase):
    def test_ce_offline_fixture_deterministic(self):
        base = {
            "symbol": "^NSEI",
            "option_type": "CE",
            "entry_spot": 25200.0,
            "stop_spot": 25140.0,
            "target_spot": 25320.0,
            "entry_time_ist": "10:15",
            "flat_by_ist": "15:15",
            "replays": 1500,
            "seed": 19,
            "offline_path": str(FIXTURE),
        }
        r1 = run_time_machine(base)
        r2 = run_time_machine(base)
        self.assertTrue(r1["ok"])
        self.assertEqual(r1["data_source"], "offline_fixture")
        self.assertFalse(r1["is_simulated_fallback"])
        self.assertEqual(r1["sessions_used"], 30)
        self.assertEqual(r1["outcomes"], r2["outcomes"])
        self.assertEqual(r1["verdict"], r2["verdict"])
        self.assertEqual(r1["plan"]["target_r"], 2.0)
        self.assertEqual(r1["verdict"]["breakeven_pct"], 33.3)
        total_pct = (
            r1["outcomes"]["target_first_pct"]
            + r1["outcomes"]["stop_first_pct"]
            + r1["outcomes"]["neither_pct"]
        )
        self.assertAlmostEqual(total_pct, 100.0, delta=0.3)
        self.assertGreaterEqual(len(r1["fan_chart"]), 5)
        self.assertEqual(r1["historical_orb_replay"]["sessions_tested"], 30)

    def test_pe_direction_and_delta_mapping(self):
        res = run_time_machine({
            "symbol": "^NSEI",
            "option_type": "PE",
            "entry_spot": 25200.0,
            "entry_premium": 180.0,
            "delta": -0.52,
            "stop_loss_pct": 12.0,
            "target_pct": 24.0,
            "theta_per_day": -16.0,
            "entry_time_ist": "10:30",
            "flat_by_ist": "15:15",
            "replays": 1000,
            "seed": 7,
            "offline_path": str(FIXTURE),
        })
        self.assertTrue(res["ok"])
        self.assertEqual(res["option_type"], "PE")
        self.assertEqual(res["plan"]["derived_from"], "option_delta_mapping")
        self.assertGreater(res["plan"]["stop_spot"], res["plan"]["entry_spot"])
        self.assertLess(res["plan"]["target_spot"], res["plan"]["entry_spot"])
        self.assertGreater(res["plan"]["est_theta_drag_pts"], 0)

    def test_noise_guard_and_invalid_levels(self):
        bad = run_time_machine({
            "option_type": "CE",
            "entry_spot": 25000.0,
            "stop_spot": 25050.0,
            "target_spot": 25200.0,
            "disable_network": True,
        })
        self.assertFalse(bad["ok"])

        tight = run_time_machine({
            "option_type": "CE",
            "entry_spot": 25000.0,
            "stop_spot": 24995.0,
            "target_spot": 25015.0,
            "replays": 500,
            "disable_network": True,
        })
        self.assertTrue(tight["ok"])
        self.assertTrue(tight["plan"]["noise_risk_warning"])
        self.assertTrue(tight["is_simulated_fallback"])
        self.assertEqual(tight["data_source"], "snapshot_fallback")


if __name__ == "__main__":
    unittest.main()
