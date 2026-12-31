const BAR_MS = 5 * 60 * 1000;
const PRIOR_TREND = 0.3;
const PRIOR_MEAN_R = 0;
const PRIOR_VARIANCE_R = 0.25;
const MIN_REGIME_TRADES = 8;

function parseBarTimestamp(value) {
  if (Number.isFinite(Number(value)) && typeof value === 'number') {
    return value < 1e12 ? value * 1000 : value;
  }
  const raw = String(value || '').trim();
  if (!raw) return NaN;
  const normalized = /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$/.test(raw)
    ? `${raw.replace(' ', 'T')}:00+05:30`
    : (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?$/.test(raw) ? `${raw}+05:30` : raw);
  return Date.parse(normalized);
}

function istDateKey(timestamp) {
  return new Intl.DateTimeFormat('en-CA', { timeZone: 'Asia/Kolkata' }).format(new Date(timestamp));
}

function getCompletedWindow(bars, nowMs = Date.now()) {
  const unique = new Map();
  for (const bar of Array.isArray(bars) ? bars : []) {
    const timestamp = parseBarTimestamp(bar?.date ?? bar?.timestamp ?? bar?.datetime);
    const close = Number(bar?.close);
    if (!Number.isFinite(timestamp) || !Number.isFinite(close) || close <= 0 || timestamp + BAR_MS > nowMs) continue;
    unique.set(timestamp, { timestamp, close });
  }
  const completed = Array.from(unique.values()).sort((a, b) => a.timestamp - b.timestamp);
  if (!completed.length) return [];
  const sessionDate = istDateKey(completed[completed.length - 1].timestamp);
  const session = completed.filter((bar) => istDateKey(bar.timestamp) === sessionDate);
  const window = session.slice(-6);
  if (window.length !== 6) return [];
  for (let i = 1; i < window.length; i++) {
    const gap = window[i].timestamp - window[i - 1].timestamp;
    if (gap !== BAR_MS) return [];
  }
  return window;
}

function gaussianLogLikelihood(value, sigma) {
  const safeSigma = Math.max(1e-6, Number(sigma) || 0.1);
  const z = value / safeSigma;
  return -Math.log(safeSigma) - 0.5 * z * z;
}

function normalizeProbabilities(values) {
  const clean = Object.fromEntries(Object.entries(values).map(([key, value]) => [
    key,
    Number.isFinite(value) && value > 0 ? value : 0,
  ]));
  const total = Object.values(clean).reduce((sum, value) => sum + value, 0);
  if (!total) return { CALM_RANGE: 0.7, TRENDING: 0.2, HIGH_VOL_SHOCK: 0.1 };
  return Object.fromEntries(Object.entries(clean).map(([key, value]) => [key, value / total]));
}

function getHmmParams(artifact) {
  const pHigh = Number(artifact?.regime?.p_high_vol);
  const currentVol = artifact?.current_volatility || {};
  const calmSigma = Number(artifact?.regime?.calm_sigma_5m_pct);
  const highSigma = Number(artifact?.regime?.high_vol_sigma_5m_pct);
  const sourceKind = String(artifact?.source_kind || '');
  return {
    pHigh: Number.isFinite(pHigh) ? Math.min(0.98, Math.max(0.02, pHigh)) : 0.1,
    calmSigma: Number.isFinite(calmSigma) && calmSigma > 0
      ? calmSigma
      : Math.max(0.02, Number(currentVol.seas_deseas_std_5m_pct) || 0.08),
    highSigma: Number.isFinite(highSigma) && highSigma > 0 ? highSigma : 0.16,
    source: sourceKind === 'live_trained'
      ? 'intraday_vol_lab'
      : (sourceKind === 'baseline_snapshot' ? 'labs_baseline' : 'default_prior'),
  };
}

function filterHighVolProbability(returnsPct, params) {
  let calm = 1 - params.pHigh;
  let high = params.pHigh;
  const calmSigma = params.calmSigma;
  const highSigma = params.highSigma;
  for (const ret of returnsPct) {
    const predictedCalm = calm * 0.95 + high * 0.1;
    const predictedHigh = calm * 0.05 + high * 0.9;
    const calmWeight = Math.exp(gaussianLogLikelihood(ret, calmSigma)) * predictedCalm;
    const highWeight = Math.exp(gaussianLogLikelihood(ret, highSigma)) * predictedHigh;
    const total = calmWeight + highWeight;
    if (!Number.isFinite(total) || total <= 0) continue;
    calm = calmWeight / total;
    high = highWeight / total;
  }
  return high;
}

function getTrendProbability(returnsPct, calmSigma) {
  const cumulativeReturn = returnsPct.reduce((sum, value) => sum + value, 0);
  const rangeSigma = Math.max(0.02, calmSigma * Math.sqrt(returnsPct.length));
  const trendSigma = rangeSigma * 1.15;
  const trendDrift = rangeSigma * 0.45;
  const rangeLikelihood = Math.exp(gaussianLogLikelihood(cumulativeReturn, rangeSigma));
  const trendLikelihood = 0.5 * (
    Math.exp(gaussianLogLikelihood(cumulativeReturn - trendDrift, trendSigma))
    + Math.exp(gaussianLogLikelihood(cumulativeReturn + trendDrift, trendSigma))
  );
  const weightedTrend = PRIOR_TREND * trendLikelihood;
  const weightedRange = (1 - PRIOR_TREND) * rangeLikelihood;
  return weightedTrend / Math.max(1e-12, weightedTrend + weightedRange);
}

function snapshotProbabilities(snapshotRegime, pHigh) {
  const state = String(snapshotRegime?.state || snapshotRegime || '').toUpperCase();
  if (state.includes('HIGH_VOL') || state.includes('SHOCK')) {
    return normalizeProbabilities({ CALM_RANGE: 0.15, TRENDING: 0.15, HIGH_VOL_SHOCK: Math.max(0.65, pHigh) });
  }
  if (state.includes('TREND')) {
    return normalizeProbabilities({ CALM_RANGE: 0.25, TRENDING: 0.65, HIGH_VOL_SHOCK: Math.min(0.1, pHigh) });
  }
  return normalizeProbabilities({ CALM_RANGE: 0.7, TRENDING: 0.2, HIGH_VOL_SHOCK: Math.min(0.1, pHigh) });
}

function calculateRegime(bars, artifact, snapshotRegime, nowMs = Date.now()) {
  const params = getHmmParams(artifact);
  const window = getCompletedWindow(bars, nowMs);
  let probs;
  let windowSource = 'snapshot_fallback';
  let returnsPct = [];

  if (window.length === 6) {
    returnsPct = window.slice(1).map((bar, index) => Math.log(bar.close / window[index].close) * 100);
    const pHigh = filterHighVolProbability(returnsPct, params);
    const pTrend = getTrendProbability(returnsPct, params.calmSigma);
    probs = normalizeProbabilities({
      CALM_RANGE: (1 - pHigh) * (1 - pTrend),
      TRENDING: (1 - pHigh) * pTrend,
      HIGH_VOL_SHOCK: pHigh,
    });
    windowSource = '5m_30m';
  } else {
    probs = snapshotProbabilities(snapshotRegime, params.pHigh);
  }

  const dominant = Object.entries(probs).sort((a, b) => b[1] - a[1])[0][0];
  return {
    probs,
    dominant_regime: dominant,
    confidence: probs[dominant],
    window_source: windowSource,
    window_bars: window.length,
    hmm_params_source: params.source,
    ...(window.length ? {
      window_start: new Date(window[0].timestamp).toISOString(),
      window_end: new Date(window[window.length - 1].timestamp).toISOString(),
    } : {}),
    returns_pct: returnsPct,
  };
}

function mapTradeRegime(raw) {
  const regime = String(raw || '').toUpperCase();
  if (regime.includes('HIGH_VOL') || regime.includes('SHOCK')) return 'HIGH_VOL_SHOCK';
  if (regime.includes('TREND')) return 'TRENDING';
  if (regime.includes('RANGE') || regime.includes('CALM')) return 'CALM_RANGE';
  return null;
}

function parseEntryContext(row) {
  if (row?.entry_context_json && typeof row.entry_context_json === 'object') return row.entry_context_json;
  try {
    return JSON.parse(row?.entry_context_json || '{}');
  } catch {
    return {};
  }
}

function normalizeClosedTrades(rows, regime) {
  const grouped = new Map();
  for (const row of Array.isArray(rows) ? rows : []) {
    const key = String(row.spread_group_id || row.id || '');
    if (!key) continue;
    const context = parseEntryContext(row);
    const rawMode = String(context.strategy_mode || row.spread_type || 'AUTO_SWITCH_CE_PE').toUpperCase();
    const profile = String(context.auto_switch_profile || 'NEUTRAL').toUpperCase();
    const strategyKey = rawMode === 'AUTO_SWITCH_CE_PE' ? `${rawMode}:${profile}` : rawMode;
    const entryRegime = mapTradeRegime(context.regime_state || context.regime);
    const existing = grouped.get(key);
    if (existing) {
      existing.pnl += Number(row.realized_pnl || 0);
      existing.risk = Math.max(existing.risk, Number(row.max_loss_cap || 0));
      continue;
    }
    const quantity = Math.max(1, Number(row.quantity || 1));
    const entry = Number(row.entry_price || 0);
    const stop = Number(row.stop_loss_price || 0);
    const fallbackRisk = entry > 0
      ? (stop > 0 && stop < entry ? (entry - stop) * quantity : entry * quantity * 0.25)
      : 0;
    const risk = row.spread_group_id
      ? Math.max(0, Number(row.max_loss_cap || 0))
      : fallbackRisk;
    grouped.set(key, {
      strategyKey,
      regime: entryRegime,
      pnl: Number(row.realized_pnl || 0),
      risk,
    });
  }
  return Array.from(grouped.values())
    .filter((trade) => trade.risk > 1)
    .map((trade) => ({
      ...trade,
      r: trade.pnl / trade.risk,
      regimeMatches: trade.regime === regime,
    }))
    .filter((trade) => Number.isFinite(trade.r));
}

function posteriorForStrategy(observations) {
  const n = observations.length;
  if (!n) {
    const sd = Math.sqrt(PRIOR_VARIANCE_R);
    return {
      expected_r: PRIOR_MEAN_R,
      ci90_low_r: PRIOR_MEAN_R - 1.645 * sd,
      ci90_high_r: PRIOR_MEAN_R + 1.645 * sd,
    };
  }
  const mean = observations.reduce((sum, value) => sum + value, 0) / n;
  const sampleVariance = n > 1
    ? observations.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (n - 1)
    : PRIOR_VARIANCE_R;
  const observationVariance = Math.max(0.09, sampleVariance);
  const posteriorVariance = 1 / (1 / PRIOR_VARIANCE_R + n / observationVariance);
  const posteriorMean = posteriorVariance * (PRIOR_MEAN_R / PRIOR_VARIANCE_R + n * mean / observationVariance);
  const interval = 1.645 * Math.sqrt(posteriorVariance);
  return {
    expected_r: posteriorMean,
    ci90_low_r: posteriorMean - interval,
    ci90_high_r: posteriorMean + interval,
  };
}

function rankStrategies({ trades, regime, candidates, currentStrategy }) {
  const rows = normalizeClosedTrades(trades, regime);
  const cleanCandidates = [...(Array.isArray(candidates) ? candidates : [])];
  if (!cleanCandidates.some((candidate) => candidate.key === currentStrategy)) {
    cleanCandidates.push({ key: currentStrategy, label: currentStrategy });
  }
  return cleanCandidates.map((candidate) => {
    const candidateTrades = rows.filter((trade) => trade.strategyKey === candidate.key);
    const matched = candidateTrades.filter((trade) => trade.regimeMatches);
    const observations = (matched.length ? matched : candidateTrades).map((trade) => trade.r);
    const posterior = posteriorForStrategy(observations);
    const calibration = matched.length >= MIN_REGIME_TRADES
      ? 'Calibrated'
      : (observations.length ? 'Low data' : 'Prior only');
    return {
      strategy_key: candidate.key,
      strategy: candidate.label,
      expected_r: Number(posterior.expected_r.toFixed(3)),
      ci90_low_r: Number(posterior.ci90_low_r.toFixed(3)),
      ci90_high_r: Number(posterior.ci90_high_r.toFixed(3)),
      trades_used: observations.length,
      regime_trades_used: matched.length,
      calibration,
      is_current: candidate.key === currentStrategy,
    };
  }).sort((a, b) => b.expected_r - a.expected_r || Number(b.is_current) - Number(a.is_current));
}

function calculateBayesianSelector({
  bars,
  artifact,
  snapshotRegime,
  trades,
  candidates,
  currentStrategy,
  isSimulated = true,
  nowMs = Date.now(),
}) {
  const regime = calculateRegime(bars, artifact, snapshotRegime, nowMs);
  const ranking = rankStrategies({
    trades,
    regime: regime.dominant_regime,
    candidates,
    currentStrategy,
  });
  const current = ranking.find((row) => row.is_current) || ranking[0];
  const best = ranking[0] || current;
  const edge = best && current ? best.expected_r - current.expected_r : 0;
  const switchSuggested = Boolean(
    regime.window_source === '5m_30m'
    && !isSimulated
    && best
    && current
    && best.strategy_key !== current.strategy_key
    && best.regime_trades_used >= MIN_REGIME_TRADES
    && best.ci90_low_r > 0
    && edge >= 0.1
  );

  let rationale;
  if (regime.window_source !== '5m_30m') {
    rationale = 'Six completed 5m bars are unavailable; using the current strategy regime snapshot. No strategy switch is suggested.';
  } else if (isSimulated) {
    rationale = 'Market data is simulated; the regime estimate is informational only. No strategy switch is suggested.';
  } else if (switchSuggested) {
    rationale = `The ${regime.dominant_regime} posterior favors ${best.strategy} by ${edge.toFixed(2)}R with at least ${MIN_REGIME_TRADES} regime-matched closed trades. Shadow advice only.`;
  } else if (!ranking.some((row) => row.regime_trades_used > 0)) {
    rationale = 'No closed trades match this regime yet; strategy ranking remains anchored to the prior. No switch is suggested.';
  } else {
    rationale = 'No alternative has enough positive regime-matched posterior edge to justify a switch. Keep the current strategy.';
  }

  return {
    ok: true,
    regime: {
      probs: regime.probs,
      dominant_regime: regime.dominant_regime,
      confidence: Number(regime.confidence.toFixed(4)),
      window_source: regime.window_source,
      window_bars: regime.window_bars,
      hmm_params_source: regime.hmm_params_source,
      ...(regime.window_start ? { window_start: regime.window_start, window_end: regime.window_end } : {}),
    },
    ranking: ranking.map(({ strategy_key, regime_trades_used, ...row }) => row),
    switch_suggested: switchSuggested,
    recommended_strategy: switchSuggested ? best.strategy : (current?.strategy || 'Current strategy'),
    current_strategy: current?.strategy || 'Current strategy',
    edge_over_current_r: Number(edge.toFixed(3)),
    rationale,
  };
}

module.exports = {
  calculateBayesianSelector,
  getCompletedWindow,
  posteriorForStrategy,
};
