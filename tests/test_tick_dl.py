import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.tick_dl.bars import build_bars_by_day, build_bars_for_day
from engine.tick_dl.config import BarConfig, FeatureConfig, LabelConfig, TickDLConfig, ValidationConfig
from engine.tick_dl.dataset_5paisa import TickRow, _asof_join, generate_synthetic_5paisa_sessions, load_5paisa_sessions
from engine.tick_dl.features import FeatureScaler, extract_features_by_day
from engine.tick_dl.labeling import build_labeled_windows, summarize_labels, triple_barrier_label
from engine.tick_dl.meta_ensemble import build_meta_features
from engine.tick_dl.validation import evaluate_predictions, make_purged_walk_forward_folds


class TickDLPipelineTests(unittest.TestCase):
    def test_asof_join_has_zero_lookahead(self):
        spot = [
            TickRow(ts_ms=1000, symbol="NSEI", ltp=25000.0, day_key="2026-12-01"),
            TickRow(ts_ms=2000, symbol="NSEI", ltp=25005.0, day_key="2026-12-01"),
            TickRow(ts_ms=10000, symbol="NSEI", ltp=25010.0, day_key="2026-12-01"),
        ]
        ce = [
            TickRow(ts_ms=900, symbol="CE", ltp=150.0, bid=149.8, ask=150.2, volume=100, day_key="2026-12-01"),
            TickRow(ts_ms=2500, symbol="CE", ltp=155.0, bid=154.8, ask=155.2, volume=200, day_key="2026-12-01"),
        ]
        _asof_join(spot, ce, "ce", tolerance_ms=5000)
        self.assertEqual(spot[0].aux["ce_ltp"], 150.0)
        # Must NOT peek at ts_ms=2500 when spot is at ts_ms=2000
        self.assertEqual(spot[1].aux["ce_ltp"], 150.0)
        # ts_ms=10000 is 7500ms past 2500 (> tolerance 5000ms)
        self.assertNotIn("ce_ltp", spot[2].aux)

    def test_bar_builders_tick_volume_range_and_reset_safety(self):
        ticks = [
            TickRow(ts_ms=1000 + i * 1000, symbol="NSEI", ltp=25000.0 + i * 0.6, volume=(1000 * i if i < 10 else 100 * (i - 10)), day_key="d1")
            for i in range(40)
        ]
        tick_bars = build_bars_for_day(ticks, BarConfig(bar_type="tick", ticks_per_bar=10))
        self.assertEqual(len(tick_bars), 4)
        self.assertTrue(all(b.volume_delta >= 0.0 for b in tick_bars))

        vol_bars = build_bars_for_day(ticks, BarConfig(bar_type="volume", volume_per_bar=2500))
        self.assertGreaterEqual(len(vol_bars), 3)

        rng_bars = build_bars_for_day(ticks, BarConfig(bar_type="range", range_pts=3.0))
        self.assertGreaterEqual(len(rng_bars), 5)

        time_bars = build_bars_for_day(ticks, BarConfig(bar_type="time", time_sec=10))
        self.assertGreaterEqual(len(time_bars), 3)

    def test_triple_barrier_up_down_timeout_and_ambiguous(self):
        lcfg = LabelConfig(use_vol_barriers=False, up_pct=0.01, dn_pct=0.01, horizon_bars=3, ambiguous_label=0)
        # UP hit first
        lbl, ret, mfe, mae, off = triple_barrier_label([100, 100.5, 101.2, 98.0], [100, 100.6, 101.5, 99.0], [100, 99.8, 100.2, 97.0], 0, lcfg)
        self.assertEqual(lbl, 1)
        self.assertAlmostEqual(ret, 0.01)
        self.assertEqual(off, 2)
        self.assertGreater(mfe, 0.01)

        # DOWN hit first
        lbl2, ret2, _, _, off2 = triple_barrier_label([100, 99.5, 98.5, 102.0], [100, 100.1, 99.6, 103.0], [100, 99.2, 98.0, 98.5], 0, lcfg)
        self.assertEqual(lbl2, 2)
        self.assertAlmostEqual(ret2, -0.01)
        self.assertEqual(off2, 2)

        # Both barriers hit in same bar -> conservative CHOP (0)
        lbl3, _, _, _, _ = triple_barrier_label([100, 100.2], [100, 102.0], [100, 98.0], 0, lcfg)
        self.assertEqual(lbl3, 0)

        # Timeout
        lbl4, _, _, _, off4 = triple_barrier_label([100, 100.1, 100.2, 100.3], [100, 100.2, 100.3, 100.4], [100, 99.9, 99.8, 99.9], 0, lcfg)
        self.assertEqual(lbl4, 0)
        self.assertEqual(off4, 3)

    def test_end_to_end_synthetic_5paisa_and_purged_cv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ticks"
            days = generate_synthetic_5paisa_sessions(root, num_days=14, ticks_per_day=450, seed=7)
            self.assertEqual(len(days), 14)

            sessions = load_5paisa_sessions(root, spot_symbol="NSEI")
            self.assertEqual(len(sessions), 14)
            # Cross-asset join populated CE/PE/FUT
            self.assertIn("ce_ltp", sessions[days[0]][10].aux)
            self.assertIn("pe_ltp", sessions[days[0]][10].aux)
            self.assertIn("fut_ltp", sessions[days[0]][10].aux)

            bars = build_bars_by_day(sessions, BarConfig(bar_type="tick", ticks_per_bar=5, min_bars_per_day=40))
            self.assertEqual(len(bars), 14)

            tables = extract_features_by_day(bars, FeatureConfig(include_cross_asset=True))
            samples = build_labeled_windows(tables, LabelConfig(seq_len=16, horizon_bars=8, stride=2))
            self.assertGreater(len(samples), 200)
            summary = summarize_labels(samples)
            self.assertEqual(summary["days"], 14)

            # Verify purged walk-forward CV has strictly ordered non-overlapping days
            folds = make_purged_walk_forward_folds(
                samples,
                ValidationConfig(min_train_days=6, val_days=2, test_days=2, embargo_days=1),
            )
            self.assertGreaterEqual(len(folds), 2)
            for f in folds:
                self.assertLess(max(f.train_days), min(f.val_days))
                self.assertLess(max(f.val_days), min(f.test_days))
                self.assertTrue(set(f.train_days).isdisjoint(f.val_days))
                self.assertTrue(set(f.val_days).isdisjoint(f.test_days))
                self.assertTrue(set(f.train_days).isdisjoint(f.test_days))

            # Scaler transforms cleanly without NaNs
            tr_seqs = [samples[i].features for i in folds[0].train_idx]
            scaler = FeatureScaler.fit(tr_seqs, tables[days[0]].names)
            scaled = scaler.transform_sequence(samples[folds[0].test_idx[0]].features)
            self.assertEqual(len(scaled), 16)
            self.assertEqual(len(scaled[0]), 20)

            # Evaluation metrics & meta-features
            probs = [[0.2, 0.7, 0.1] if s.label == 1 else [0.7, 0.15, 0.15] for s in samples[:40]]
            metrics = evaluate_predictions(samples[:40], probs, prob_threshold=0.5, round_trip_fee_bps=1.5)
            self.assertIn("net_expectancy_bps", metrics)
            self.assertIn("profit_factor", metrics)
            meta = build_meta_features(probs, pred_rets=[0.01] * 40, motif_expectancies=[2.0] * 40)
            self.assertEqual(len(meta), 40)
            self.assertEqual(len(meta[0]), 7)

            # CLI build-dataset smoke test (also exercises --config JSON loading)
            cfg_path = Path(tmp) / "cfg.json"
            cfg_path.write_text(
                json.dumps({
                    "ticks_root": str(root),
                    "bars": {"bar_type": "tick", "ticks_per_bar": 5, "min_bars_per_day": 40},
                    "labels": {"seq_len": 16, "horizon_bars": 8, "stride": 2},
                    "validation": {"min_train_days": 6, "val_days": 2, "test_days": 2, "embargo_days": 1},
                }),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "engine" / "tick_dl" / "cli.py"),
                    "build-dataset",
                    "--config",
                    str(cfg_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            out = json.loads(proc.stdout)
            self.assertTrue(out["ok"])
            self.assertEqual(out["feature_count"], 20)
            self.assertGreaterEqual(out["walk_forward_folds"], 2)


if __name__ == "__main__":
    unittest.main()
