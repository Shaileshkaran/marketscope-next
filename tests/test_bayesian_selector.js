const assert = require('node:assert/strict');
const {
  calculateBayesianSelector,
  getCompletedWindow,
  posteriorForStrategy,
} = require('../server/bayesianSelector');

const nowMs = Date.parse('2026-12-31T10:35:00+05:30');
const bars = Array.from({ length: 6 }, (_, index) => ({
  date: `2026-12-31 10:${String(index * 5).padStart(2, '0')}`,
  close: 25000 + index * 6,
}));

const window = getCompletedWindow(bars, nowMs);
assert.equal(window.length, 6);

const baseResult = {
  bars,
  artifact: {
    source_kind: 'baseline_snapshot',
    regime: {
      p_high_vol: 0.0658,
      calm_sigma_5m_pct: 0.058,
      high_vol_sigma_5m_pct: 0.1184,
    },
  },
  snapshotRegime: { state: 'RANGE_BOUND' },
  trades: [],
  candidates: [{ key: 'AUTO_SWITCH_CE_PE:NEUTRAL', label: 'Auto Switch · Neutral' }],
  currentStrategy: 'AUTO_SWITCH_CE_PE:NEUTRAL',
  isSimulated: false,
  nowMs,
};
const probabilities = calculateBayesianSelector(baseResult);
assert.equal(probabilities.ok, true);
assert.equal(probabilities.regime.window_source, '5m_30m');
assert.equal(probabilities.regime.window_bars, 6);
assert.equal(probabilities.regime.hmm_params_source, 'labs_baseline');
assert.ok(Math.abs(Object.values(probabilities.regime.probs).reduce((sum, p) => sum + p, 0) - 1) < 1e-9);
assert.equal(probabilities.switch_suggested, false);

const regime = probabilities.regime.dominant_regime;
const closedTrades = [
  ...Array.from({ length: 8 }, (_, index) => ({
    id: `alt-${index}`,
    entry_price: 100,
    stop_loss_price: 90,
    quantity: 1,
    realized_pnl: 4,
    entry_context_json: JSON.stringify({ strategy_mode: 'ALT', regime_state: regime }),
  })),
  ...Array.from({ length: 8 }, (_, index) => ({
    id: `current-${index}`,
    entry_price: 100,
    stop_loss_price: 90,
    quantity: 1,
    realized_pnl: -1,
    entry_context_json: JSON.stringify({ strategy_mode: 'CURRENT', regime_state: regime }),
  })),
];
const switchResult = calculateBayesianSelector({
  ...baseResult,
  trades: closedTrades,
  candidates: [
    { key: 'ALT', label: 'Alternative' },
    { key: 'CURRENT', label: 'Current' },
  ],
  currentStrategy: 'CURRENT',
});
assert.equal(switchResult.switch_suggested, true);
assert.equal(switchResult.recommended_strategy, 'Alternative');

const belowTradeThreshold = calculateBayesianSelector({
  ...baseResult,
  trades: closedTrades.filter((trade) => !trade.id.startsWith('alt-') || Number(trade.id.slice(4)) < 7),
  candidates: [
    { key: 'ALT', label: 'Alternative' },
    { key: 'CURRENT', label: 'Current' },
  ],
  currentStrategy: 'CURRENT',
});
assert.equal(belowTradeThreshold.switch_suggested, false);

const simulatedResult = calculateBayesianSelector({
  ...baseResult,
  trades: closedTrades,
  candidates: [
    { key: 'ALT', label: 'Alternative' },
    { key: 'CURRENT', label: 'Current' },
  ],
  currentStrategy: 'CURRENT',
  isSimulated: true,
});
assert.equal(simulatedResult.switch_suggested, false);

const gapBars = [0, 5, 10, 20, 25, 30].map((minute, index) => ({
  date: `2026-12-31 10:${String(minute).padStart(2, '0')}`,
  close: 25000 + index * 6,
}));
assert.deepEqual(getCompletedWindow(gapBars, Date.parse('2026-12-31T10:40:00+05:30')), []);

const fallback = calculateBayesianSelector({
  bars: [],
  artifact: null,
  snapshotRegime: { state: 'HIGH_VOL_SHOCK' },
  trades: [],
  candidates: [{ key: 'AUTO_SWITCH_CE_PE:NEUTRAL', label: 'Auto Switch · Neutral' }],
  currentStrategy: 'AUTO_SWITCH_CE_PE:NEUTRAL',
  nowMs,
});
assert.equal(fallback.regime.window_source, 'snapshot_fallback');
assert.equal(fallback.regime.dominant_regime, 'HIGH_VOL_SHOCK');
assert.equal(fallback.regime.window_bars, 0);

const priorOnly = posteriorForStrategy([]);
const posterior = posteriorForStrategy([0.4, 0.3, 0.5, 0.2]);
assert.equal(priorOnly.expected_r, 0);
assert.ok(posterior.expected_r > 0);
assert.ok(posterior.ci90_low_r < posterior.expected_r);
assert.ok(posterior.ci90_high_r > posterior.expected_r);

console.log('Bayesian selector tests passed.');
