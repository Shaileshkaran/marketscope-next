const path = require('path');
const { spawn } = require('child_process');
const db = require('./db');
const { CONFIG } = require('./config');
const { generateId, sanitizeSymbol } = require('./security');
const nseCalendar = require('./nseCalendar');
const firstBreakout = require('./firstBreakout');
const {
  getDecryptedBrokerCredentials,
  getUserExecutionBroker,
  getUserVerifiedBrokers,
  updateBrokerTestResult,
  setEnv5PaisaTestResult,
  resolveOwner5PaisaCredentials,
  build5PaisaChildEnv,
  buildMofslChildEnv,
  getShared5PaisaState,
  getDefaultDemoOrCachedSource,
} = require('./brokerVault');
const {
  getIstDateKey,
  getEffectiveSubscription,
  hasFeature,
  buildEntitlements,
  getOwnerUser,
  isOwnerAccount,
  canUserLiveTrade,
  validateRequestedDataSource,
} = require('./auth');
const { pythonGate } = require('./concurrency');
const { calculateBayesianSelector, getCompletedWindow } = require('./bayesianSelector');
const {
  fivePaisaWsFeed,
  KNOWN_INDEX_SCRIPS,
  SYMBOL_BY_TOKEN,
} = require('./fivePaisaWsFeed');
const { tickRecorder } = require('./tickRecorder');
const { microstructureEngine } = require('./microstructureLive');

const AUTO_TRADER_SCRIPT = path.join(CONFIG.rootDir, 'engine', 'auto_trader.py');

let schedulerTimer = null;
let tickInProgress = false;
let lastSchedulerTickAt = null;
// Require consecutive matching evaluations before Auto-Switch opens a position (prevents instant single-tick entries)
const pendingSignalByConfig = new Map();
const pendingDirectionFlipByConfig = new Map();
const lastDirectionFlipWaitLogByConfig = new Map();
const DIRECTION_FLIP_BAR_MS = 5 * 60 * 1000;
// Prevent rapid WebSocket ticks or concurrent scheduler cycles from double-closing a position or spread group
const closingPositionIds = new Set();
const lastLoggedTrailSlByPos = new Map();
const closingSpreadGroupIds = new Set();
// Debounce and serialize fast WS-triggered spot breakout/rejection evaluations per config
const fastEvalInFlight = new Set();
const lastFastEvalAtByConfig = new Map();
let wsTickHandlerAttached = false;
let wsPythonBin = null;

function clearPendingSignal(configId) {
  if (configId) {
    pendingSignalByConfig.delete(configId);
    pendingDirectionFlipByConfig.delete(configId);
    lastDirectionFlipWaitLogByConfig.delete(configId);
    lastFastEvalAtByConfig.delete(configId);
  }
}

function confirmDirectionFlip(previous, signalKey, completedBarTimestamp, lastFlipBarTimestamp = null) {
  const barTimestamp = Number(completedBarTimestamp);
  if (!Number.isFinite(barTimestamp)) {
    return { ready: false, state: null, advanced: false, reason: 'NO_COMPLETED_BAR' };
  }
  const lastFlip = Number(lastFlipBarTimestamp);
  if (Number.isFinite(lastFlip) && barTimestamp - lastFlip < DIRECTION_FLIP_BAR_MS) {
    return { ready: false, state: null, advanced: false, reason: 'FLIP_COOLDOWN' };
  }
  if (previous?.signalKey === signalKey && barTimestamp === previous.lastBarTimestamp) {
    return { ready: false, state: previous, advanced: false, reason: 'SAME_BAR' };
  }
  if (
    previous?.signalKey === signalKey
    && barTimestamp - previous.lastBarTimestamp === DIRECTION_FLIP_BAR_MS
  ) {
    const state = {
      signalKey,
      firstBarTimestamp: previous.firstBarTimestamp,
      lastBarTimestamp: barTimestamp,
      confirmations: previous.confirmations + 1,
    };
    return { ready: state.confirmations >= 2, state, advanced: true, reason: 'CONFIRMED' };
  }
  return {
    ready: false,
    state: {
      signalKey,
      firstBarTimestamp: barTimestamp,
      lastBarTimestamp: barTimestamp,
      confirmations: 1,
    },
    advanced: true,
    reason: 'WAITING_FOR_NEXT_BAR',
  };
}

function getLastDirectionFlipBarTimestamp(configId) {
  const event = db.get(
    `SELECT payload_json, created_at FROM trade_events
     WHERE config_id = ? AND event_type = 'FLIP_SWITCH'
     ORDER BY created_at DESC LIMIT 1`,
    [configId]
  );
  if (!event) return null;
  try {
    const payload = JSON.parse(event.payload_json || '{}');
    const timestamp = Number(payload?.directionFlip?.completedBarTimestamp);
    if (Number.isFinite(timestamp)) return timestamp;
  } catch {
    // Older event payloads may be missing or malformed; use the event time as a conservative fallback.
  }
  const eventTimestamp = Date.parse(event.created_at || '');
  return Number.isFinite(eventTimestamp) ? eventTimestamp : null;
}

function formatAutoTraderError(stderr, stdout, code) {
  const raw = String(stderr || stdout || '').trim();
  if (!raw) return `Auto-trader exited with code ${code}`;
  // Drop noisy Python warning blocks so the real exception stays visible within the 500-char log limit
  const lines = raw.split(/\r?\n/);
  const filtered = lines.filter((line) => !/(FutureWarning|DeprecationWarning|UserWarning|warnings\.warn\()/i.test(line));
  const cleaned = (filtered.length > 0 ? filtered.join('\n') : raw).trim();
  return cleaned.length > 480 ? cleaned.slice(-480) : cleaned;
}

function buildPythonEnv(baseEnv = process.env) {
  const existingPyPath = baseEnv.PYTHONPATH || '';
  const pyPath = existingPyPath ? `${CONFIG.rootDir}${path.delimiter}${existingPyPath}` : CONFIG.rootDir;
  return {
    ...baseEnv,
    PYTHONPATH: pyPath,
    PYTHONUTF8: '1',
    PYTHONIOENCODING: 'utf-8',
  };
}

function runAutoTrader(pythonBin, payload, timeoutMs = 45000, options = {}) {
  return pythonGate.run(() => new Promise((resolve, reject) => {
    const spawnOpts = {
      cwd: CONFIG.rootDir,
      stdio: ['pipe', 'pipe', 'pipe'],
      env: buildPythonEnv(options.env ? { ...process.env, ...options.env } : process.env),
    };
    const child = spawn(pythonBin, [AUTO_TRADER_SCRIPT], spawnOpts);

    let stdout = '';
    let stderr = '';
    let finished = false;

    const timer = setTimeout(() => {
      if (!finished) {
        finished = true;
        child.kill('SIGKILL');
        reject(new Error(`Auto-trader timed out after ${timeoutMs / 1000}s`));
      }
    }, timeoutMs);

    child.stdout.on('data', (chunk) => { stdout += chunk.toString(); });
    child.stderr.on('data', (chunk) => { stderr += chunk.toString(); });

    child.on('error', (err) => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      reject(new Error(`Failed to launch auto-trader (${pythonBin}): ${err.message}`));
    });

    child.on('close', (code) => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      try {
        const parsed = JSON.parse(stdout.trim());
        if (code !== 0 && !parsed.error) {
          parsed.error = formatAutoTraderError(stderr, stdout, code);
        }
        resolve(parsed);
      } catch {
        reject(new Error(formatAutoTraderError(stderr, stdout, code)));
      }
    });

    child.stdin.write(JSON.stringify(payload));
    child.stdin.end();
  }));
}

function logTradeEvent(userId, { configId = null, positionId = null, mode = 'paper', eventType, message, payload = null }) {
  db.run(
    `INSERT INTO trade_events (id, user_id, config_id, position_id, mode, event_type, message, payload_json, created_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    [
      generateId('evt'),
      userId,
      configId,
      positionId,
      mode,
      eventType,
      String(message || '').slice(0, 500),
      payload ? JSON.stringify(payload) : null,
      new Date().toISOString(),
    ]
  );
}

function ensureDefaultConfig(userId) {
  let cfg = db.get('SELECT * FROM auto_configs WHERE user_id = ? AND arena_tag IS NULL ORDER BY created_at ASC LIMIT 1', [userId]);
  if (!cfg) {
    cfg = db.get('SELECT * FROM auto_configs WHERE user_id = ? ORDER BY created_at ASC LIMIT 1', [userId]);
  }
  if (!cfg) {
    const now = new Date().toISOString();
    const id = generateId('cfg');
    db.run(
      `INSERT INTO auto_configs (
        id, user_id, name, symbol, mode, option_type, strike_mode, lots, lot_size,
        stop_loss_pct, target_pct, trailing_sl_pct, resistance_buffer_pct,
        min_signal_score, max_open_positions, max_daily_loss, cooldown_minutes,
        data_source, is_enabled, kill_switch, created_at, updated_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      [
        id, userId, 'NIFTY Options Auto', '^NSEI', 'paper', 'AUTO', 'ATM', 1, 65,
        25.0, 45.0, 15.0, 0.35, 1, 2, 10000.0, 15, 'sample', 0, 0, now, now,
      ]
    );
    cfg = db.get('SELECT * FROM auto_configs WHERE id = ?', [id]);
  }
  return cfg;
}

function isPastSquareOffIst(hhmm = '15:20') {
  const parts = String(hhmm || '15:20').split(':');
  const targetH = Number.parseInt(parts[0], 10);
  const targetM = Number.parseInt(parts[1], 10);
  if (!Number.isFinite(targetH) || !Number.isFinite(targetM)) return false;
  const nowIst = new Date(Date.now() + 5.5 * 60 * 60 * 1000);
  const h = nowIst.getUTCHours();
  const m = nowIst.getUTCMinutes();
  return h > targetH || (h === targetH && m >= targetM);
}

function isPastEntryCutoffIst(hhmm = '15:20', cutoffMinutesBefore = 30, nowMs = Date.now()) {
  const parts = String(hhmm || '15:20').split(':');
  const targetH = Number.parseInt(parts[0], 10);
  const targetM = Number.parseInt(parts[1], 10);
  if (!Number.isFinite(targetH) || !Number.isFinite(targetM)) return false;
  const cutoffTotalMin = Math.max(0, targetH * 60 + targetM - Math.max(0, Number(cutoffMinutesBefore) || 0));
  const nowIst = new Date(nowMs + 5.5 * 60 * 60 * 1000);
  const curTotalMin = nowIst.getUTCHours() * 60 + nowIst.getUTCMinutes();
  return curTotalMin >= cutoffTotalMin;
}

function isAfterEodLearningIst(nowMs = Date.now(), hhmm = '15:45') {
  const parts = String(hhmm || '15:45').split(':');
  const targetH = Number.parseInt(parts[0], 10);
  const targetM = Number.parseInt(parts[1], 10);
  if (!Number.isFinite(targetH) || !Number.isFinite(targetM)) return false;
  const nowIst = new Date(nowMs + 5.5 * 60 * 60 * 1000);
  const curTotalMin = nowIst.getUTCHours() * 60 + nowIst.getUTCMinutes();
  return curTotalMin >= (targetH * 60 + targetM);
}

function isInsideMarketHoursIst(nowMs = Date.now()) {
  return nseCalendar.isNseMarketOpen(nowMs);
}

const PRE_OPEN_BLOCK_MSG = 'Risk block: no new positions during the 09:00–09:15 IST pre-open session.';

function assertNotPreOpen(userId, configId, mode, customTs = null) {
  if (!nseCalendar.isPreOpenWindow(customTs ? Date.parse(customTs) : Date.now())) return;
  logTradeEvent(userId, { configId, mode, eventType: 'RISK_BLOCK', message: PRE_OPEN_BLOCK_MSG });
  throw new Error(PRE_OPEN_BLOCK_MSG);
}

function resolveDualProfileForContext(cfg, ctxObj = null) {
  if (!cfg || !cfg.use_dual_profile_routing) {
    return {
      active: false,
      bucket: null,
      target_pct: Number(cfg?.target_pct ?? 25),
      stop_loss_pct: Number(cfg?.stop_loss_pct ?? 20),
      trailing_sl_pct: Number(cfg?.trailing_sl_pct ?? 15),
      pnl_drop_exit_pct: Number(cfg?.pnl_drop_exit_pct ?? 15),
    };
  }
  const explicitBucket = String(ctxObj?.active_profile_bucket || '').toUpperCase();
  const regState = String(ctxObj?.regime_state?.state || ctxObj?.regime_state || '').toUpperCase();
  const intra = ctxObj?.intraday || null;
  const spot = Number(ctxObj?.spot || 0);
  const orbLow = Number(intra?.orb_low || 0);
  const orbHigh = Number(intra?.orb_high || 0);
  const vwap = Number(intra?.vwap || 0);
  const is5mTrendDay = Boolean(
    intra?.orb_ready && spot > 0 && (
      (orbLow > 0 && spot < orbLow && (vwap <= 0 || spot < vwap))
      || (orbHigh > 0 && spot > orbHigh && (vwap <= 0 || spot > vwap))
    )
  );
  const bucket = explicitBucket === 'TRENDING' || explicitBucket === 'RANGE_BOUND'
    ? explicitBucket
    : ((regState === 'TRENDING_BULL' || regState === 'TRENDING_BEAR' || is5mTrendDay) ? 'TRENDING' : 'RANGE_BOUND');

  let learned = null;
  if (cfg.learned_profiles_json) {
    try { learned = JSON.parse(cfg.learned_profiles_json); } catch { learned = null; }
  }
  const defaults = bucket === 'TRENDING'
    ? { target_pct: 25, stop_loss_pct: 20, trailing_sl_pct: 15, pnl_drop_exit_pct: 0 }
    : { target_pct: 18, stop_loss_pct: 20, trailing_sl_pct: 12, pnl_drop_exit_pct: 15 };
  const prof = bucket === 'TRENDING' ? (learned?.trend || null) : (learned?.range || null);

  return {
    active: true,
    bucket,
    target_pct: Number(prof?.target_pct ?? defaults.target_pct),
    stop_loss_pct: Number(prof?.stop_loss_pct ?? defaults.stop_loss_pct),
    trailing_sl_pct: Number(prof?.trailing_sl_pct ?? defaults.trailing_sl_pct),
    pnl_drop_exit_pct: Number(prof?.pnl_drop_exit_pct ?? defaults.pnl_drop_exit_pct),
  };
}

function getTodayTradeCount(userId, mode, configId = null) {
  const todayPrefix = new Date().toISOString().slice(0, 10);
  if (configId) {
    const row = db.get(
      `SELECT COUNT(*) AS cnt FROM positions WHERE user_id = ? AND mode = ? AND config_id = ? AND opened_at LIKE ?`,
      [userId, mode, configId, `${todayPrefix}%`]
    );
    return Number(row?.cnt || 0);
  }
  const row = db.get(
    `SELECT COUNT(*) AS cnt FROM positions WHERE user_id = ? AND mode = ? AND opened_at LIKE ?`,
    [userId, mode, `${todayPrefix}%`]
  );
  return Number(row?.cnt || 0);
}

function sanitizeConfigInput(raw = {}, existing = null) {
  const clampNum = (v, min, max, fallback) => {
    const n = Number.parseFloat(v);
    if (!Number.isFinite(n)) return fallback;
    return Math.min(max, Math.max(min, n));
  };
  const clampInt = (v, min, max, fallback) => {
    const n = Number.parseInt(v, 10);
    if (!Number.isFinite(n)) return fallback;
    return Math.min(max, Math.max(min, n));
  };
  const toBoolInt = (v, fallback) => {
    if (v === undefined || v === null) return fallback ? 1 : 0;
    return (v === true || v === 1 || v === '1' || v === 'true') ? 1 : 0;
  };

  const symbol = sanitizeSymbol(raw.symbol || existing?.symbol || '^NSEI');
  const mode = ['paper', 'live'].includes(String(raw.mode || existing?.mode || 'paper').toLowerCase())
    ? String(raw.mode || existing?.mode || 'paper').toLowerCase()
    : 'paper';
  const optionType = ['AUTO', 'CE', 'PE'].includes(String(raw.option_type || raw.optionType || existing?.option_type || 'AUTO').toUpperCase())
    ? String(raw.option_type || raw.optionType || existing?.option_type || 'AUTO').toUpperCase()
    : 'AUTO';
  const strategyMode = [
    'AUTO_SWITCH_CE_PE',
    'BREAKOUT_BUY_CE',
    'REJECTION_BUY_PE',
    'REGIME_ADAPTIVE',
    'ML_META_STRATEGY',
    'CREDIT_SPREAD',
    'IRON_CONDOR_RANGE',
  ].includes(
    String(raw.strategy_mode || raw.strategyMode || existing?.strategy_mode || 'AUTO_SWITCH_CE_PE').toUpperCase()
  )
    ? String(raw.strategy_mode || raw.strategyMode || existing?.strategy_mode || 'AUTO_SWITCH_CE_PE').toUpperCase()
    : 'AUTO_SWITCH_CE_PE';
  const rawAutoProfile = String(raw.auto_switch_profile || raw.autoSwitchProfile || existing?.auto_switch_profile || 'NEUTRAL').toUpperCase().trim();
  const autoSwitchProfile = ['CONSERVATIVE', 'NEUTRAL', 'AGGRESSIVE'].includes(rawAutoProfile)
    ? rawAutoProfile
    : 'NEUTRAL';
  const strikeMode = ['ATM', 'ITM1', 'OTM1', 'OTM2'].includes(String(raw.strike_mode || raw.strikeMode || existing?.strike_mode || 'ATM').toUpperCase())
    ? String(raw.strike_mode || raw.strikeMode || existing?.strike_mode || 'ATM').toUpperCase()
    : 'ATM';
  const dataSource = ['sample', 'eod_free', 'live', '5paisa', 'mofsl', 'nifty50_cache'].includes(String(raw.data_source || raw.dataSource || existing?.data_source || 'sample'))
    ? String(raw.data_source || raw.dataSource || existing?.data_source || 'sample')
    : 'sample';
  const rawSqOff = String(raw.square_off_hhmm || raw.squareOffHhmm || existing?.square_off_hhmm || '15:20').trim();
  const squareOffHhmm = /^\d{2}:\d{2}$/.test(rawSqOff) ? rawSqOff : '15:20';

  return {
    name: String(raw.name || existing?.name || 'Options Auto Strategy').trim().slice(0, 80),
    symbol,
    mode,
    option_type: optionType,
    strategy_mode: strategyMode,
    auto_switch_profile: autoSwitchProfile,
    strike_mode: strikeMode,
    lots: clampInt(raw.lots ?? existing?.lots, 1, 50, 1),
    lot_size: clampInt(raw.lot_size ?? raw.lotSize ?? existing?.lot_size, 1, 5000, 65),
    stop_loss_pct: clampNum(raw.stop_loss_pct ?? raw.stopLossPct ?? existing?.stop_loss_pct, 2, 95, 25),
    target_pct: clampNum(raw.target_pct ?? raw.targetPct ?? existing?.target_pct, 5, 500, 45),
    trailing_sl_pct: clampNum(raw.trailing_sl_pct ?? raw.trailingSlPct ?? existing?.trailing_sl_pct, 0, 80, 15),
    pnl_drop_exit_pct: (() => {
      const v = raw.pnl_drop_exit_pct ?? raw.pnlDropExitPct ?? existing?.pnl_drop_exit_pct;
      if (v === undefined || v === null || String(v).trim() === '') return 15;
      const n = Number(v);
      if (!Number.isFinite(n) || n <= 0) return 0;
      return Math.max(10, Math.min(25, n));
    })(),
    resistance_buffer_pct: clampNum(raw.resistance_buffer_pct ?? raw.resistanceBufferPct ?? existing?.resistance_buffer_pct, 0.05, 5, 0.35),
    use_dynamic_thresholds: toBoolInt(raw.use_dynamic_thresholds ?? raw.useDynamicThresholds, existing?.use_dynamic_thresholds ?? 1),
    breakout_buffer_pts: clampNum(raw.breakout_buffer_pts ?? raw.breakoutBufferPts ?? existing?.breakout_buffer_pts, 0.5, 500, 15),
    rejection_drop_pts: clampNum(raw.rejection_drop_pts ?? raw.rejectionDropPts ?? existing?.rejection_drop_pts, 1, 800, 25),
    resistance_test_band_pts: clampNum(raw.resistance_test_band_pts ?? raw.resistanceTestBandPts ?? existing?.resistance_test_band_pts, 0.5, 500, 20),
    enable_direction_flip: toBoolInt(raw.enable_direction_flip ?? raw.enableDirectionFlip, existing?.enable_direction_flip ?? 1),
    min_hold_sec: clampInt(raw.min_hold_sec ?? raw.minHoldSec ?? existing?.min_hold_sec, 0, 3600, 45),
    max_hold_minutes: clampInt(raw.max_hold_minutes ?? raw.maxHoldMinutes ?? existing?.max_hold_minutes, 0, 390, 0),
    max_trades_per_session: clampInt(raw.max_trades_per_session ?? raw.maxTradesPerSession ?? existing?.max_trades_per_session, 1, 100, 8),
    square_off_hhmm: squareOffHhmm,
    enforce_square_off: toBoolInt(raw.enforce_square_off ?? raw.enforceSquareOff, existing?.enforce_square_off ?? 0),
    use_news_filter: toBoolInt(raw.use_news_filter ?? raw.useNewsFilter, existing?.use_news_filter ?? 0),
    use_regime_filter: toBoolInt(raw.use_regime_filter ?? raw.useRegimeFilter, existing?.use_regime_filter ?? 0),
    use_meta_labeling: toBoolInt(raw.use_meta_labeling ?? raw.useMetaLabeling, existing?.use_meta_labeling ?? 0),
    meta_min_prob: clampNum(raw.meta_min_prob ?? raw.metaMinProb ?? existing?.meta_min_prob, 0.35, 0.90, 0.55),
    use_triple_barrier: toBoolInt(raw.use_triple_barrier ?? raw.useTripleBarrier, existing?.use_triple_barrier ?? 0),
    tb_horizon_bars: clampInt(raw.tb_horizon_bars ?? raw.tbHorizonBars ?? existing?.tb_horizon_bars, 2, 60, 10),
    use_vol_sizing: toBoolInt(raw.use_vol_sizing ?? raw.useVolSizing, existing?.use_vol_sizing ?? 0),
    risk_per_trade_pct: clampNum(raw.risk_per_trade_pct ?? raw.riskPerTradePct ?? existing?.risk_per_trade_pct, 0.25, 10, 1.0),
    use_self_learning: toBoolInt(raw.use_self_learning ?? raw.useSelfLearning, existing?.use_self_learning ?? 0),
    auto_retrain_hours: clampInt(raw.auto_retrain_hours ?? raw.autoRetrainHours ?? existing?.auto_retrain_hours, 1, 168, 24),
    auto_apply_learning: toBoolInt(raw.auto_apply_learning ?? raw.autoApplyLearning, existing?.auto_apply_learning ?? 0),
    use_dual_profile_routing: toBoolInt(raw.use_dual_profile_routing ?? raw.useDualProfileRouting, existing?.use_dual_profile_routing ?? 0),
    use_microstructure_gate: toBoolInt(raw.use_microstructure_gate ?? raw.useMicrostructureGate, existing?.use_microstructure_gate ?? 0),
    microstructure_mode: (() => {
      const val = String(raw.microstructure_mode ?? raw.microstructureMode ?? existing?.microstructure_mode ?? 'shadow').trim().toLowerCase();
      return val === 'filter' ? 'filter' : 'shadow';
    })(),
    spread_wing_width_pts: clampInt(raw.spread_wing_width_pts ?? raw.spreadWingWidthPts ?? existing?.spread_wing_width_pts, 50, 1000, 200),
    spread_short_delta: clampNum(raw.spread_short_delta ?? raw.spreadShortDelta ?? existing?.spread_short_delta, 0.10, 0.38, 0.22),
    spread_profit_target_pct: clampNum(raw.spread_profit_target_pct ?? raw.spreadProfitTargetPct ?? existing?.spread_profit_target_pct, 20, 90, 55),
    spread_sl_credit_mult: clampNum(raw.spread_sl_credit_mult ?? raw.spreadSlCreditMult ?? existing?.spread_sl_credit_mult, 0.5, 3.5, 1.5),
    min_signal_score: clampInt(raw.min_signal_score ?? raw.minSignalScore ?? existing?.min_signal_score, 0, 4, 1),
    max_open_positions: clampInt(raw.max_open_positions ?? raw.maxOpenPositions ?? existing?.max_open_positions, 1, 20, 2),
    max_daily_loss: clampNum(raw.max_daily_loss ?? raw.maxDailyLoss ?? existing?.max_daily_loss, 500, 10000000, 10000),
    max_daily_profit: clampNum(raw.max_daily_profit ?? raw.maxDailyProfit ?? existing?.max_daily_profit, 0, 10000000, 0),
    max_consecutive_losses: clampInt(raw.max_consecutive_losses ?? raw.maxConsecutiveLosses ?? existing?.max_consecutive_losses, 0, 20, 0),
    max_portfolio_heat_pct: clampNum(raw.max_portfolio_heat_pct ?? raw.maxPortfolioHeatPct ?? existing?.max_portfolio_heat_pct, 0, 100, 0),
    max_drawdown_pct: clampNum(raw.max_drawdown_pct ?? raw.maxDrawdownPct ?? existing?.max_drawdown_pct, 0, 100, 0),
    cooldown_minutes: clampInt(raw.cooldown_minutes ?? raw.cooldownMinutes ?? existing?.cooldown_minutes, 0, 240, 15),
    selected_strike: (() => {
      const val = raw.selected_strike !== undefined ? raw.selected_strike : (raw.selectedStrike !== undefined ? raw.selectedStrike : existing?.selected_strike);
      if (val === null || val === undefined || String(val).trim() === '') return null;
      const num = Number.parseFloat(val);
      return Number.isFinite(num) && num > 0 ? num : null;
    })(),
    selected_expiry: (() => {
      const val = raw.selected_expiry !== undefined ? raw.selected_expiry : (raw.selectedExpiry !== undefined ? raw.selectedExpiry : existing?.selected_expiry);
      const s = String(val || '').trim();
      return /^\d{4}-\d{2}-\d{2}$/.test(s) ? s : null;
    })(),
    data_source: dataSource,
    execution_broker: (() => {
      const val = raw.execution_broker !== undefined
        ? raw.execution_broker
        : (raw.executionBroker !== undefined ? raw.executionBroker : existing?.execution_broker);
      const b = String(val || '').trim().toLowerCase();
      return ['5paisa', 'mofsl'].includes(b) ? b : null;
    })(),
  };
}

function listConfigs(userId) {
  ensureDefaultConfig(userId);
  return db.all(
    `SELECT * FROM auto_configs WHERE user_id = ?
     ORDER BY CASE WHEN arena_tag IS NULL THEN 0 ELSE 1 END, created_at ASC`,
    [userId]
  ).map(formatConfig);
}

function formatConfig(c) {
  if (!c) return null;
  let lastSignal = null;
  if (c.last_signal) {
    try {
      lastSignal = JSON.parse(c.last_signal);
    } catch {
      lastSignal = null;
    }
  }
  let learnedProfiles = null;
  if (c.learned_profiles_json) {
    try { learnedProfiles = JSON.parse(c.learned_profiles_json); } catch { learnedProfiles = null; }
  }
  let paramHistory = [];
  if (c.param_history_json) {
    try {
      const parsed = JSON.parse(c.param_history_json);
      if (Array.isArray(parsed)) paramHistory = parsed;
    } catch { paramHistory = []; }
  }
  return {
    id: c.id,
    name: c.name,
    symbol: c.symbol,
    mode: c.mode,
    optionType: c.option_type,
    strategyMode: c.strategy_mode || 'AUTO_SWITCH_CE_PE',
    autoSwitchProfile: c.auto_switch_profile || 'NEUTRAL',
    arenaTag: c.arena_tag || null,
    strikeMode: c.strike_mode,
    selectedStrike: c.selected_strike !== null && c.selected_strike !== undefined ? Number(c.selected_strike) : null,
    selectedExpiry: c.selected_expiry || null,
    lots: Number(c.lots),
    lotSize: Number(c.lot_size),
    stopLossPct: Number(c.stop_loss_pct),
    targetPct: Number(c.target_pct),
    trailingSlPct: Number(c.trailing_sl_pct),
    pnlDropExitPct: Number(c.pnl_drop_exit_pct ?? 15),
    resistanceBufferPct: Number(c.resistance_buffer_pct),
    useDynamicThresholds: Boolean(c.use_dynamic_thresholds ?? 1),
    breakoutBufferPts: Number(c.breakout_buffer_pts ?? 15),
    rejectionDropPts: Number(c.rejection_drop_pts ?? 25),
    resistanceTestBandPts: Number(c.resistance_test_band_pts ?? 20),
    enableDirectionFlip: Boolean(c.enable_direction_flip ?? 1),
    minHoldSec: Number(c.min_hold_sec ?? 45),
    maxHoldMinutes: Number(c.max_hold_minutes ?? 0),
    maxTradesPerSession: Number(c.max_trades_per_session ?? 8),
    squareOffHhmm: c.square_off_hhmm || '15:20',
    enforceSquareOff: Boolean(c.enforce_square_off ?? 0),
    useNewsFilter: Boolean(c.use_news_filter ?? 0),
    useRegimeFilter: Boolean(c.use_regime_filter ?? 0),
    useMetaLabeling: Boolean(c.use_meta_labeling ?? 0),
    metaMinProb: Number(c.meta_min_prob ?? 0.55),
    useTripleBarrier: Boolean(c.use_triple_barrier ?? 0),
    tbHorizonBars: Number(c.tb_horizon_bars ?? 10),
    useVolSizing: Boolean(c.use_vol_sizing ?? 0),
    riskPerTradePct: Number(c.risk_per_trade_pct ?? 1.0),
    useSelfLearning: Boolean(c.use_self_learning ?? 0),
    autoRetrainHours: Number(c.auto_retrain_hours ?? 24),
    autoApplyLearning: Boolean(c.auto_apply_learning ?? 0),
    useDualProfileRouting: Boolean(c.use_dual_profile_routing ?? 0),
    useMicrostructureGate: Boolean(c.use_microstructure_gate ?? 0),
    microstructureMode: String(c.microstructure_mode || 'shadow').toLowerCase() === 'filter' ? 'filter' : 'shadow',
    spreadWingWidthPts: Number(c.spread_wing_width_pts ?? 200),
    spreadShortDelta: Number(c.spread_short_delta ?? 0.22),
    spreadProfitTargetPct: Number(c.spread_profit_target_pct ?? 55),
    spreadSlCreditMult: Number(c.spread_sl_credit_mult ?? 1.5),
    learnedProfiles,
    paramHistoryCount: paramHistory.length,
    lastEodLearningDate: c.last_eod_learning_date || null,
    lastRetrainedAt: c.last_retrained_at || null,
    smoothedResistance: c.smoothed_resistance !== null && c.smoothed_resistance !== undefined ? Number(c.smoothed_resistance) : null,
    testedResistance: Boolean(c.tested_resistance ?? 0),
    minSignalScore: Number(c.min_signal_score),
    maxOpenPositions: Number(c.max_open_positions),
    maxDailyLoss: Number(c.max_daily_loss),
    maxDailyProfit: Number(c.max_daily_profit ?? 0),
    maxConsecutiveLosses: Number(c.max_consecutive_losses ?? 0),
    maxPortfolioHeatPct: Number(c.max_portfolio_heat_pct ?? 0),
    maxDrawdownPct: Number(c.max_drawdown_pct ?? 0),
    cooldownMinutes: Number(c.cooldown_minutes),
    dataSource: c.data_source,
    executionBroker: c.execution_broker || null,
    isEnabled: Boolean(c.is_enabled),
    killSwitch: Boolean(c.kill_switch),
    lastSignal,
    lastRunAt: c.last_run_at,
    createdAt: c.created_at,
    updatedAt: c.updated_at,
  };
}

function getTodayRealizedPnl(userId, mode, configId = null) {
  const todayIst = getIstDateKey();
  const rows = configId
    ? db.all(
      `SELECT realized_pnl, closed_at, opened_at
       FROM positions
       WHERE user_id = ? AND mode = ? AND config_id = ? AND status = 'CLOSED'`,
      [userId, mode, configId]
    )
    : db.all(
      `SELECT realized_pnl, closed_at, opened_at
       FROM positions
       WHERE user_id = ? AND mode = ? AND status = 'CLOSED'`,
      [userId, mode]
    );
  let total = 0;
  for (const r of rows) {
    if (getIstDateKey(r.closed_at || r.opened_at) === todayIst) {
      total += Number(r.realized_pnl || 0);
    }
  }
  return total;
}

function getDailyRiskPnl(userId, mode, configId = null) {
  const openRow = configId
    ? db.get(
      `SELECT COALESCE(SUM(unrealized_pnl), 0) AS total
       FROM positions WHERE user_id = ? AND mode = ? AND config_id = ? AND status = 'OPEN'`,
      [userId, mode, configId]
    )
    : db.get(
      `SELECT COALESCE(SUM(unrealized_pnl), 0) AS total
       FROM positions WHERE user_id = ? AND mode = ? AND status = 'OPEN'`,
      [userId, mode]
    );
  const realized = getTodayRealizedPnl(userId, mode, configId);
  const open = Number(openRow?.total || 0);
  return { realized, open, total: round2(realized + open) };
}

function getDailyLossBlockMessage(dailyPnl, maxDailyLoss) {
  const limit = Math.abs(Number(maxDailyLoss || 0));
  if (Number(dailyPnl?.total || 0) > -limit) return null;
  if (dailyPnl?.includeOpen === false) {
    return `Risk block: daily loss limit reached (realized ₹${Number(dailyPnl.realized || 0).toFixed(2)} <= -₹${limit.toFixed(2)}).`;
  }
  return `Risk block: daily loss limit reached including open P&L (realized ₹${Number(dailyPnl?.realized || 0).toFixed(2)} + open ₹${Number(dailyPnl?.open || 0).toFixed(2)} = ₹${Number(dailyPnl?.total || 0).toFixed(2)} <= -₹${limit.toFixed(2)}); new entries blocked.`;
}

function isVerified5PaisaOrderId(orderId) {
  const s = String(orderId ?? '').trim();
  if (!s) return false;
  if (/^(5P-|PAPER-|LIVE-|SIM-)/i.test(s)) return false;
  return /^\d+$/.test(s) && s !== '0';
}

function isVerifiedMofslOrderId(orderId) {
  const s = String(orderId ?? '').trim();
  if (!s || s.length < 4) return false;
  if (/^(5P-|PAPER-|LIVE-|SIM-)/i.test(s)) return false;
  return /^[A-Za-z0-9_-]+$/.test(s);
}

function isVerifiedLivePosition(p) {
  if (!p || String(p.mode || '').toLowerCase() !== 'live') return false;
  const broker = String(p.broker || '').toLowerCase();
  if (broker === '5paisa') return isVerified5PaisaOrderId(p.broker_order_id);
  if (broker === 'mofsl') return isVerifiedMofslOrderId(p.broker_order_id);
  return false;
}

function buildVerifiedLivePnlSeries(userId, { scope = 'today', dateIst = null } = {}) {
  const cleanScope = scope === 'all' ? 'all' : 'today';
  const todayIst = dateIst || getIstDateKey();
  const allRows = db.all(
    `SELECT id, mode, broker, broker_order_id, contract_symbol, status,
            realized_pnl, unrealized_pnl, opened_at, closed_at
     FROM positions
     WHERE user_id = ? AND mode = 'live'
     ORDER BY COALESCE(opened_at, closed_at) ASC`,
    [userId]
  ).filter(isVerifiedLivePosition);

  const rows = cleanScope === 'today'
    ? allRows.filter((r) => r.status === 'OPEN' || getIstDateKey(r.closed_at || r.opened_at) === todayIst)
    : allRows;

  if (!rows.length) {
    if (cleanScope === 'today') {
      return [{
        timestamp: new Date().toISOString(),
        realized_pnl: 0,
        unrealized_pnl: 0,
        total_pnl: 0,
        open_positions: 0,
        equity: 0,
        note: `Daily live start (${todayIst} IST)`,
      }];
    }
    return [];
  }

  const events = [];
  let minMs = Infinity;
  for (const r of rows) {
    const openMs = Date.parse(r.opened_at || '') || Date.now();
    if (openMs < minMs) minMs = openMs;
    events.push({
      ts: r.opened_at || new Date(openMs).toISOString(),
      ms: openMs,
      order: 0,
      type: 'OPEN',
      row: r,
    });
    if (r.status === 'CLOSED') {
      const closeMs = Date.parse(r.closed_at || r.opened_at || '') || openMs;
      events.push({
        ts: r.closed_at || new Date(closeMs).toISOString(),
        ms: closeMs,
        order: 1,
        type: 'CLOSE',
        row: r,
      });
    }
  }
  events.sort((a, b) => (a.ms - b.ms) || (a.order - b.order));

  const series = [{
    timestamp: new Date(Math.max(0, minMs - 60000)).toISOString(),
    realized_pnl: 0,
    unrealized_pnl: 0,
    total_pnl: 0,
    open_positions: 0,
    equity: 0,
    note: cleanScope === 'today' ? `Daily live start (${todayIst} IST)` : 'Live start',
  }];

  let realized = 0;
  let openCount = 0;
  for (const ev of events) {
    const r = ev.row;
    if (ev.type === 'OPEN') {
      openCount += 1;
      series.push({
        timestamp: ev.ts,
        realized_pnl: round2(realized),
        unrealized_pnl: 0,
        total_pnl: round2(realized),
        open_positions: openCount,
        equity: round2(realized),
        note: `OPEN ${r.contract_symbol}`,
      });
    } else {
      const rpnl = Number(r.realized_pnl || 0);
      realized += rpnl;
      openCount = Math.max(0, openCount - 1);
      series.push({
        timestamp: ev.ts,
        realized_pnl: round2(realized),
        unrealized_pnl: 0,
        total_pnl: round2(realized),
        open_positions: openCount,
        equity: round2(realized),
        note: `CLOSE ${r.contract_symbol} (${rpnl >= 0 ? '+' : ''}₹${rpnl.toFixed(0)})`,
      });
    }
  }

  const openRows = rows.filter((r) => r.status === 'OPEN');
  if (openRows.length > 0) {
    const unreal = openRows.reduce((s, r) => s + Number(r.unrealized_pnl || 0), 0);
    const total = realized + unreal;
    series.push({
      timestamp: new Date().toISOString(),
      realized_pnl: round2(realized),
      unrealized_pnl: round2(unreal),
      total_pnl: round2(total),
      open_positions: openRows.length,
      equity: round2(total),
      note: 'MTM',
    });
  }

  return series;
}

function buildPaperDailyPnlSeries(userId, dateIst = getIstDateKey(), todaySummary = null) {
  const closedRows = db.all(
    `SELECT realized_pnl, closed_at, opened_at
     FROM positions
     WHERE user_id = ? AND mode = 'paper' AND status = 'CLOSED'`,
    [userId]
  );
  let priorRealized = 0;
  for (const r of closedRows) {
    const dayKey = getIstDateKey(r.closed_at || r.opened_at);
    if (dayKey < dateIst) {
      priorRealized += Number(r.realized_pnl || 0);
    }
  }

  const rawSnaps = db.all(
    `SELECT timestamp, realized_pnl, unrealized_pnl, total_pnl, open_positions, equity, note
     FROM pnl_snapshots
     WHERE user_id = ? AND mode = 'paper'
     ORDER BY timestamp DESC
     LIMIT 500`,
    [userId]
  ).reverse();

  const todaySnaps = rawSnaps
    .filter((pt) => getIstDateKey(pt.timestamp) === dateIst)
    .filter((pt) => !(Math.abs(priorRealized) > 0.01 && ['Admin Account Created', 'Account Created'].includes(String(pt.note || ''))))
    .map((pt) => {
      const dailyReal = round2(Number(pt.realized_pnl || 0) - priorRealized);
      const unreal = round2(Number(pt.unrealized_pnl || 0));
      const dailyTotal = round2(Number(pt.total_pnl || 0) - priorRealized);
      return {
        timestamp: pt.timestamp,
        realized_pnl: dailyReal,
        unrealized_pnl: unreal,
        total_pnl: dailyTotal,
        open_positions: Number(pt.open_positions || 0),
        equity: round2(CONFIG.paperInitialCapital + dailyTotal),
        note: pt.note || '',
      };
    });

  const series = [];
  if (todaySnaps.length === 0) {
    series.push({
      timestamp: new Date().toISOString(),
      realized_pnl: 0,
      unrealized_pnl: 0,
      total_pnl: 0,
      open_positions: 0,
      equity: CONFIG.paperInitialCapital,
      note: `Daily paper start (${dateIst} IST)`,
    });
  } else {
    const first = todaySnaps[0];
    if (Math.abs(Number(first.total_pnl || 0)) > 0.01 || Math.abs(Number(first.realized_pnl || 0)) > 0.01) {
      const firstMs = Date.parse(first.timestamp || '') || Date.now();
      series.push({
        timestamp: new Date(Math.max(0, firstMs - 60000)).toISOString(),
        realized_pnl: 0,
        unrealized_pnl: 0,
        total_pnl: 0,
        open_positions: 0,
        equity: CONFIG.paperInitialCapital,
        note: `Daily paper start (${dateIst} IST)`,
      });
    }
    series.push(...todaySnaps);
  }

  if (todaySummary) {
    const last = series[series.length - 1];
    const diff = Math.abs(Number(last?.total_pnl || 0) - Number(todaySummary.totalPnl || 0));
    if (diff > 0.01) {
      series.push({
        timestamp: new Date().toISOString(),
        realized_pnl: round2(todaySummary.realizedPnl),
        unrealized_pnl: round2(todaySummary.unrealizedPnl),
        total_pnl: round2(todaySummary.totalPnl),
        open_positions: Number(todaySummary.openPositions || 0),
        equity: round2(todaySummary.equity),
        note: 'Today MTM',
      });
    }
  }

  return series;
}

function summarizePositionRows(rows, mode, baseEquity) {
  let realized = 0;
  let unrealized = 0;
  let fees = 0;
  let closedCount = 0;
  let openCount = 0;
  let winCount = 0;
  let grossProfit = 0;
  let grossLoss = 0;
  for (const r of rows) {
    if (r.status === 'CLOSED') {
      const rpnl = Number(r.realized_pnl || 0);
      realized += rpnl;
      fees += Number(r.fees || 0);
      closedCount += 1;
      if (rpnl > 0) {
        winCount += 1;
        grossProfit += rpnl;
      } else if (rpnl < 0) {
        grossLoss += Math.abs(rpnl);
      }
    } else if (r.status === 'OPEN') {
      unrealized += Number(r.unrealized_pnl || 0);
      openCount += 1;
    }
  }
  const totalPnl = realized + unrealized;
  const winRate = closedCount > 0 ? (winCount / closedCount) * 100 : 0;
  const profitFactor = grossLoss > 0 ? grossProfit / grossLoss : (grossProfit > 0 ? 99 : 0);
  return {
    mode,
    initialCapital: mode === 'paper' ? CONFIG.paperInitialCapital : 0,
    equity: round2(baseEquity + totalPnl),
    realizedPnl: round2(realized),
    unrealizedPnl: round2(unrealized),
    totalPnl: round2(totalPnl),
    totalFees: round2(fees),
    openPositions: openCount,
    closedTrades: closedCount,
    winCount,
    winRatePct: round2(winRate),
    profitFactor: round2(profitFactor),
  };
}

function computePnlSummary(userId, mode = 'paper', brokerFilter = null, { scope = 'all', dateIst = null } = {}) {
  const cleanScope = scope === 'today' ? 'today' : 'all';
  const todayIst = dateIst || getIstDateKey();
  const user = db.get('SELECT paper_cash FROM users WHERE id = ?', [userId]);
  const baseEquity = mode === 'paper'
    ? (cleanScope === 'today' ? CONFIG.paperInitialCapital : Number(user?.paper_cash ?? CONFIG.paperInitialCapital))
    : 0;

  const rawRows = db.all(
    `SELECT mode, broker, broker_order_id, status, realized_pnl, unrealized_pnl, fees, opened_at, closed_at
     FROM positions
     WHERE user_id = ? AND mode = ?`,
    [userId, mode]
  );

  const allRows = cleanScope === 'today'
    ? rawRows.filter((r) => r.status === 'OPEN' || getIstDateKey(r.closed_at || r.opened_at) === todayIst)
    : rawRows;

  let filteredRows = allRows;
  if (brokerFilter === '5paisa') {
    filteredRows = mode === 'live'
      ? allRows.filter(isVerifiedLivePosition)
      : allRows.filter((r) => String(r.broker || '').toLowerCase() === '5paisa');
  } else if (brokerFilter === 'non_5paisa') {
    filteredRows = mode === 'live'
      ? allRows.filter((r) => !isVerifiedLivePosition(r))
      : allRows.filter((r) => String(r.broker || '').toLowerCase() !== '5paisa');
  }

  const result = summarizePositionRows(filteredRows, mode, baseEquity);
  result.scope = cleanScope;
  result.dateIst = todayIst;
  result.todayRealizedPnl = round2(brokerFilter ? 0 : getTodayRealizedPnl(userId, mode));

  if (mode === 'live' && !brokerFilter) {
    const actualRows = allRows.filter(isVerifiedLivePosition);
    const simulatedRows = allRows.filter((r) => !isVerifiedLivePosition(r));
    const actual = summarizePositionRows(actualRows, 'live', 0);
    const simulated = summarizePositionRows(simulatedRows, 'live', 0);
    result.actual = {
      realizedPnl: actual.realizedPnl,
      unrealizedPnl: actual.unrealizedPnl,
      totalPnl: actual.totalPnl,
      totalFees: actual.totalFees,
      openPositions: actual.openPositions,
      closedTrades: actual.closedTrades,
      winCount: actual.winCount,
      winRatePct: actual.winRatePct,
      profitFactor: actual.profitFactor,
    };
    result.simulatedInLive = {
      realizedPnl: simulated.realizedPnl,
      unrealizedPnl: simulated.unrealizedPnl,
      totalPnl: simulated.totalPnl,
      totalFees: simulated.totalFees,
      openPositions: simulated.openPositions,
      closedTrades: simulated.closedTrades,
    };
  }

  return result;
}

function recordPnlSnapshot(userId, mode = 'paper', note = '', customTs = null) {
  const summary = computePnlSummary(userId, mode, null, { scope: 'all' });
  const ts = customTs || new Date().toISOString();
  db.run(
    `INSERT INTO pnl_snapshots (id, user_id, mode, timestamp, realized_pnl, unrealized_pnl, total_pnl, open_positions, equity, note)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    [
      generateId('snp'),
      userId,
      mode,
      ts,
      summary.realizedPnl,
      summary.unrealizedPnl,
      summary.totalPnl,
      summary.openPositions,
      summary.equity,
      String(note || '').slice(0, 120),
    ]
  );
  return summary;
}

function round2(n) {
  return Math.round(Number(n || 0) * 100) / 100;
}

const TRADE_REVIEW_SCRIPT = path.join(CONFIG.rootDir, 'engine', 'trade_review.py');

function runTradeReviewPython(pythonBin, payload, timeoutMs = 15000) {
  return new Promise((resolve, reject) => {
    const child = spawn(pythonBin || 'python3', [TRADE_REVIEW_SCRIPT], {
      cwd: CONFIG.rootDir,
      env: buildPythonEnv(),
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    const timer = setTimeout(() => {
      child.kill();
      reject(new Error('Trade review engine timed out.'));
    }, timeoutMs);
    child.stdout.on('data', (chunk) => { stdout += chunk.toString('utf8'); });
    child.stderr.on('data', (chunk) => { stderr += chunk.toString('utf8'); });
    child.on('error', (err) => {
      clearTimeout(timer);
      reject(err);
    });
    child.on('close', (code) => {
      clearTimeout(timer);
      if (code !== 0) {
        reject(new Error(stderr.trim() || `trade_review.py exited with code ${code}`));
        return;
      }
      try {
        resolve(JSON.parse(stdout));
      } catch (err) {
        reject(new Error(`Invalid trade_review output: ${err.message}`));
      }
    });
    child.stdin.end(JSON.stringify(payload || {}));
  });
}

const TIME_MACHINE_SCRIPT = path.join(CONFIG.rootDir, 'engine', 'time_machine.py');

function runTimeMachinePython(pythonBin, payload, timeoutMs = 15000) {
  return new Promise((resolve, reject) => {
    const child = spawn(pythonBin || 'python3', [TIME_MACHINE_SCRIPT, '--stdin'], {
      cwd: CONFIG.rootDir,
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    const timer = setTimeout(() => {
      try { child.kill('SIGKILL'); } catch { /* ignore */ }
      reject(new Error('Time Machine engine timed out.'));
    }, timeoutMs);
    child.stdout.on('data', (c) => { stdout += c.toString('utf8'); });
    child.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    child.on('error', (err) => { clearTimeout(timer); reject(err); });
    child.on('close', (code) => {
      clearTimeout(timer);
      if (code !== 0) {
        try {
          const parsed = JSON.parse(stdout);
          if (parsed && parsed.error) return reject(new Error(parsed.error));
        } catch { /* ignore */ }
        return reject(new Error(stderr.trim() || `time_machine.py exited with code ${code}`));
      }
      try { resolve(JSON.parse(stdout)); } catch (err) { reject(new Error(`Invalid time_machine output: ${err.message}`)); }
    });
    child.stdin.write(JSON.stringify(payload || {}));
    child.stdin.end();
  });
}

async function runTimeMachine(pythonBin, userId, opts = {}) {
  const cleanMode = opts.mode === 'live' ? 'live' : 'paper';
  const cfg = opts.configId
    ? db.get('SELECT * FROM auto_configs WHERE id = ? AND user_id = ?', [opts.configId, userId])
    : db.get(
      `SELECT * FROM auto_configs WHERE user_id = ? AND mode = ? AND (arena_tag IS NULL OR arena_tag = '') ORDER BY updated_at DESC LIMIT 1`,
      [userId, cleanMode]
    );
  let lastSig = null;
  if (cfg?.last_signal) {
    try { lastSig = JSON.parse(cfg.last_signal); } catch { lastSig = null; }
  }
  const rec = lastSig?.recommended_contract || {};
  const oa = lastSig?.option_analysis || {};
  const wsSpot = fivePaisaWsFeed.getSpotTick(opts.symbol || cfg?.symbol || '^NSEI', 30000);
  const rawAction = String(lastSig?.action || '').toUpperCase();
  const inferredOpt = rawAction.includes('PE') ? 'PE' : (rawAction.includes('CE') ? 'CE' : (rec.option_type || 'CE'));
  const entrySpot = Number(opts.entrySpot ?? opts.entry_spot ?? wsSpot?.ltp ?? lastSig?.spot ?? 25000);
  const entryPrem = Number(opts.entryPremium ?? opts.entry_premium ?? oa.ltp ?? rec.ltp ?? 0);
  const delta = Number(opts.delta ?? oa.delta ?? 0.50);
  const thetaPerDay = Number(opts.thetaPerDay ?? opts.theta_per_day ?? oa.theta ?? 0);
  const stopLossPct = Number(opts.stopLossPct ?? opts.stop_loss_pct ?? cfg?.stop_loss_pct ?? 12);
  const targetPct = Number(opts.targetPct ?? opts.target_pct ?? cfg?.target_pct ?? 24);
  const nowIst = new Date(Date.now() + 5.5 * 3600 * 1000);
  const curMin = nowIst.getUTCHours() * 60 + nowIst.getUTCMinutes();
  const defaultTimeIst = (curMin >= 9 * 60 + 15 && curMin <= 15 * 60)
    ? `${String(Math.floor(curMin / 60)).padStart(2, '0')}:${String(Math.floor((curMin % 60) / 5) * 5).padStart(2, '0')}`
    : '10:15';

  const payload = {
    symbol: opts.symbol || cfg?.symbol || '^NSEI',
    option_type: String(opts.optionType || opts.option_type || inferredOpt).toUpperCase(),
    entry_spot: entrySpot,
    stop_spot: opts.stopSpot ?? opts.stop_spot ?? null,
    target_spot: opts.targetSpot ?? opts.target_spot ?? null,
    entry_premium: entryPrem > 0 ? entryPrem : null,
    delta,
    theta_per_day: thetaPerDay || null,
    stop_loss_pct: stopLossPct,
    target_pct: targetPct,
    entry_time_ist: opts.entryTimeIst || opts.entry_time_ist || defaultTimeIst,
    flat_by_ist: opts.flatByIst || opts.flat_by_ist || cfg?.square_off_hhmm || '15:15',
    replays: Math.max(500, Math.min(20000, Number(opts.replays || 5000))),
    window: opts.window !== undefined ? Number(opts.window) : 2,
    seed: opts.seed !== undefined ? Number(opts.seed) : 19,
    disable_network: Boolean(opts.disableNetwork || opts.disable_network),
    offline_path: opts.offlinePath || opts.offline_path || null,
  };
  // Above the engine's worst case: two 8s Yahoo hosts before the synthetic fallback.
  return runTimeMachinePython(pythonBin, payload, 25000);
}

function recordReconciliationAlert(userId, { configId = null, mode = 'live', spreadGroupId = null, severity = 'CRITICAL', summary, detail = null } = {}) {
  const id = generateId('rec');
  const now = new Date().toISOString();
  db.run(
    `INSERT INTO reconciliation_alerts (id, user_id, config_id, mode, spread_group_id, severity, summary, detail_json, status, created_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?)`,
    [id, userId, configId, mode === 'live' ? 'live' : 'paper', spreadGroupId, severity, String(summary || 'Manual reconciliation required').slice(0, 500), detail ? JSON.stringify(detail) : null, now]
  );
  return db.get('SELECT * FROM reconciliation_alerts WHERE id = ?', [id]);
}

function listReconciliationAlerts(userId, mode = null, { includeResolved = false } = {}) {
  const whereStatus = includeResolved ? '' : " AND status = 'OPEN'";
  const rows = mode
    ? db.all(
      `SELECT * FROM reconciliation_alerts WHERE user_id = ? AND mode = ?${whereStatus} ORDER BY created_at DESC LIMIT 30`,
      [userId, mode === 'live' ? 'live' : 'paper']
    )
    : db.all(
      `SELECT * FROM reconciliation_alerts WHERE user_id = ?${whereStatus} ORDER BY created_at DESC LIMIT 30`,
      [userId]
    );
  return rows.map((row) => {
    let detail = null;
    if (row.detail_json) {
      try { detail = JSON.parse(row.detail_json); } catch { detail = null; }
    }
    return {
      id: row.id,
      configId: row.config_id,
      mode: row.mode,
      spreadGroupId: row.spread_group_id,
      severity: row.severity,
      summary: row.summary,
      detail,
      status: row.status,
      createdAt: row.created_at,
      resolvedAt: row.resolved_at,
      resolvedNote: row.resolved_note,
    };
  });
}

function resolveReconciliationAlert(userId, alertId, note = 'Resolved by user') {
  const row = db.get('SELECT * FROM reconciliation_alerts WHERE id = ? AND user_id = ?', [alertId, userId]);
  if (!row) return null;
  db.run(
    'UPDATE reconciliation_alerts SET status = ?, resolved_at = ?, resolved_note = ? WHERE id = ? AND user_id = ?',
    ['RESOLVED', new Date().toISOString(), String(note || 'Resolved').slice(0, 240), alertId, userId]
  );
  return listReconciliationAlerts(userId, row.mode, { includeResolved: true }).find((alert) => alert.id === alertId) || null;
}

function claimOrderIdempotency(userId, { key, mode = 'paper', action = 'open', ttlSec = 120 } = {}) {
  const cleanKey = String(key || '').trim().slice(0, 120);
  if (!cleanKey) return { claimed: false, key: '' };
  const scopedKey = `${userId}:${mode}:${action}:${cleanKey}`;
  const nowMs = Date.now();
  const existing = db.get('SELECT * FROM order_idempotency WHERE idempotency_key = ?', [scopedKey]);
  if (existing && Date.parse(existing.expires_at) > nowMs) {
    if (existing.status === 'COMPLETED' && existing.response_json) {
      try {
        return { duplicate: true, status: 'COMPLETED', key: scopedKey, response: JSON.parse(existing.response_json) };
      } catch {
        return { duplicate: true, status: 'COMPLETED', key: scopedKey, response: null };
      }
    }
    return { duplicate: true, status: 'IN_PROGRESS', key: scopedKey, response: null };
  }
  const now = new Date(nowMs).toISOString();
  const expiresAt = new Date(nowMs + Math.max(15, ttlSec) * 1000).toISOString();
  db.run(
    `INSERT OR REPLACE INTO order_idempotency (idempotency_key, user_id, mode, action, status, response_json, created_at, expires_at)
     VALUES (?, ?, ?, ?, 'IN_PROGRESS', NULL, ?, ?)`,
    [scopedKey, userId, mode, action, now, expiresAt]
  );
  return { claimed: true, duplicate: false, key: scopedKey };
}

function completeOrderIdempotency(scopedKey, responseObj) {
  if (!scopedKey) return;
  db.run('UPDATE order_idempotency SET status = ?, response_json = ? WHERE idempotency_key = ?', [
    'COMPLETED',
    JSON.stringify(responseObj || null),
    scopedKey,
  ]);
}

function releaseOrderIdempotency(scopedKey) {
  if (scopedKey) db.run('DELETE FROM order_idempotency WHERE idempotency_key = ?', [scopedKey]);
}

async function getTradeReview(pythonBin, userId, { mode = 'paper', days = 0 } = {}) {
  const cleanMode = mode === 'live' ? 'live' : 'paper';
  const rows = db.all(
    `SELECT id, symbol, option_type, spread_group_id, spread_type, entry_price, stop_loss_price, quantity, max_loss_cap,
            realized_pnl, fees, mfe_pct, mae_pct, exit_event, exit_reason, entry_context_json, opened_at, closed_at
     FROM positions
     WHERE user_id = ? AND mode = ? AND status = 'CLOSED'
     ORDER BY COALESCE(closed_at, opened_at) ASC`,
    [userId, cleanMode]
  );
  const cutoffMs = days > 0 ? Date.now() - days * 86400000 : 0;
  const filtered = cutoffMs > 0
    ? rows.filter((row) => Date.parse(row.closed_at || row.opened_at || 0) >= cutoffMs)
    : rows;
  const pnl = computePnlSummary(userId, cleanMode);
  return runTradeReviewPython(pythonBin, {
    action: 'review',
    trades: filtered,
    start_equity: pnl.initialCapital || CONFIG.paperInitialCapital,
  });
}

async function runTradeMonteCarlo(pythonBin, userId, { mode = 'paper', riskPct = 1, nTrades = 50, nSims = 3000, ruinDdPct = 30 } = {}) {
  const cleanMode = mode === 'live' ? 'live' : 'paper';
  const review = await getTradeReview(pythonBin, userId, { mode: cleanMode });
  const pnl = computePnlSummary(userId, cleanMode);
  return runTradeReviewPython(pythonBin, {
    action: 'montecarlo',
    r_multiples: review.r_multiples || [],
    risk_pct: Number(riskPct || 1),
    n_trades: Number(nTrades || 50),
    n_sims: Number(nSims || 3000),
    start_equity: pnl.equity > 1000 ? pnl.equity : CONFIG.paperInitialCapital,
    ruin_dd_pct: Number(ruinDdPct || 30),
  });
}

function getDashboardState(userId, mode = 'paper', { pnlScope = 'today' } = {}) {
  const cleanMode = mode === 'live' ? 'live' : 'paper';
  const cleanScope = pnlScope === 'all' ? 'all' : 'today';
  const todayIst = getIstDateKey();
  const configs = listConfigs(userId);
  const positions = db.all(
    `SELECT * FROM positions WHERE user_id = ? AND mode = ? ORDER BY opened_at DESC LIMIT 100`,
    [userId, cleanMode]
  ).map((p) => ({
    ...p,
    is_verified_live: cleanMode === 'live' ? isVerifiedLivePosition(p) : false,
  }));
  const openPositions = positions.filter((p) => p.status === 'OPEN');
  const closedPositions = positions.filter((p) => p.status === 'CLOSED');
  const summary = computePnlSummary(userId, cleanMode, null, { scope: cleanScope, dateIst: todayIst });
  const pnlSeries = cleanMode === 'live'
    ? buildVerifiedLivePnlSeries(userId, { scope: cleanScope, dateIst: todayIst })
    : (cleanScope === 'today'
      ? buildPaperDailyPnlSeries(userId, todayIst, summary)
      : db.all(
        `SELECT timestamp, realized_pnl, unrealized_pnl, total_pnl, open_positions, equity, note
         FROM pnl_snapshots
         WHERE user_id = ? AND mode = ?
         ORDER BY timestamp DESC
         LIMIT 300`,
        [userId, cleanMode]
      ).reverse());
  const events = db.all(
    `SELECT id, config_id, position_id, mode, event_type, message, payload_json, created_at
     FROM trade_events
     WHERE user_id = ? AND (mode = ? OR event_type = 'CRED_UPDATE')
     ORDER BY created_at DESC
     LIMIT 60`,
    [userId, cleanMode]
  );

  // Max drawdown from pnlSeries
  let peak = -Infinity;
  let maxDrawdown = 0;
  for (const pt of pnlSeries) {
    const val = Number(pt.total_pnl || 0);
    if (val > peak) peak = val;
    const dd = peak - val;
    if (dd > maxDrawdown) maxDrawdown = dd;
  }
  summary.maxDrawdown = round2(maxDrawdown);

  const activeWatchers = configs
    .filter((c) => !c.arenaTag && c.isEnabled && !c.killSwitch)
    .map((c) => {
      const sig = c.lastSignal || {};
      const openPos = db.get(
        `SELECT id, contract_symbol, option_type
         FROM positions
         WHERE user_id = ? AND config_id = ? AND mode = ? AND status = 'OPEN'
         ORDER BY opened_at DESC
         LIMIT 1`,
        [userId, c.id, c.mode]
      );
      const pending = pendingSignalByConfig.get(c.id) || null;
      const pendingConfirmation = pending
        ? {
          sigKey: pending.sigKey,
          count: pending.count,
          required: pending.required || 2,
          updatedAt: pending.updatedAt ? new Date(pending.updatedAt).toISOString() : null,
        }
        : null;
      const action = String(sig.action || 'HOLD').toUpperCase();
      const status = pendingConfirmation
        ? 'CONFIRMING'
        : (openPos ? 'MONITORING' : 'WAITING');
      return {
        configId: c.id,
        name: c.name,
        symbol: c.symbol,
        mode: c.mode,
        strategyMode: c.strategyMode,
        autoSwitchProfile: c.autoSwitchProfile,
        optionType: c.optionType,
        strikeMode: c.strikeMode,
        selectedExpiry: c.selectedExpiry,
        dataSource: c.dataSource,
        action,
        signalKind: sig.signal_kind || null,
        spot: sig.spot !== undefined && sig.spot !== null ? Number(sig.spot) : null,
        reason: sig.reason || '',
        recommendedContract: sig.recommended_contract?.contract_symbol || null,
        lastRunAt: c.lastRunAt || null,
        hasOpenPosition: Boolean(openPos),
        openContract: openPos?.contract_symbol || null,
        openOptionType: openPos?.option_type || null,
        pendingConfirmation,
        status,
      };
    });

  const arenaRunningCount = configs.filter((c) => Boolean(c.arenaTag) && c.isEnabled && !c.killSwitch).length;
  const watcher = {
    schedulerIntervalSec: Math.max(1, Math.round(Number(CONFIG.autoSchedulerIntervalMs || 30000) / 1000)),
    lastSchedulerTickAt,
    schedulerRunning: Boolean(tickInProgress),
    arenaRunningCount,
    activeWatchers,
    wsFeed: fivePaisaWsFeed.getStatus(),
  };

  const pnlSplit = {
    paper: cleanMode === 'paper' ? summary : computePnlSummary(userId, 'paper', null, { scope: cleanScope, dateIst: todayIst }),
    live: cleanMode === 'live' ? summary : computePnlSummary(userId, 'live', null, { scope: cleanScope, dateIst: todayIst }),
  };

  return {
    mode: cleanMode,
    pnlScope: cleanScope,
    pnlDateIst: todayIst,
    summary,
    pnlSplit,
    configs,
    openPositions,
    closedPositions,
    pnlSeries,
    events,
    reconciliationAlerts: listReconciliationAlerts(userId, cleanMode),
    watcher,
  };
}

function getUserEntitlements(userId) {
  const user = db.get('SELECT id, username, email, role, can_live_trade, execution_broker FROM users WHERE id = ?', [userId]);
  if (!user) return null;
  const sub = getEffectiveSubscription(userId);
  return buildEntitlements(user, sub);
}

// Read-only market data credential resolver:
// - sample / eod_free / nifty50_cache / live (Yahoo Live): available to all users with stripped broker env
// - 5paisa: owner uses .env/vault by default; other users use their own verified 5paisa vault creds
//           (or owner's read-only 5paisa only when owner explicitly turns ON sharing)
// - mofsl: strictly caller's own verified Motilal Oswal vault creds (never shared across users)
function resolve5PaisaMarketDataContext(userId, dataSource = 'sample') {
  const cleanSource = String(dataSource || 'sample').toLowerCase();
  if (!['5paisa', 'mofsl', 'truedata'].includes(cleanSource)) {
    return {
      creds: null,
      env: build5PaisaChildEnv(null, { allowHostEnv: false }),
      source: cleanSource,
    };
  }
  const ent = getUserEntitlements(userId);
  const owner = getOwnerUser();
  const shared = getShared5PaisaState(owner?.id || null);
  const userVerifiedBrokers = getUserVerifiedBrokers(userId);
  const check = validateRequestedDataSource(ent, cleanSource, shared, getDefaultDemoOrCachedSource(), userVerifiedBrokers);
  if (!check.ok) {
    const err = new Error(check.error);
    err.statusCode = check.status || 403;
    err.code = check.code;
    throw err;
  }
  if (cleanSource === 'mofsl') {
    const ownMofsl = getDecryptedBrokerCredentials(userId, 'mofsl');
    if (!ownMofsl) {
      const err = new Error('Motilal Oswal Live requires saving and verifying your Motilal Oswal credentials in Account → My Broker.');
      err.statusCode = 403;
      err.code = 'BROKER_CONNECTION_REQUIRED';
      throw err;
    }
    return {
      creds: ownMofsl,
      env: buildMofslChildEnv(ownMofsl),
      source: 'mofsl',
    };
  }
  if (cleanSource === '5paisa') {
    if (ent?.isOwner) {
      const resolved = resolveOwner5PaisaCredentials(userId);
      return {
        creds: resolved.creds,
        env: build5PaisaChildEnv(resolved.creds, { allowHostEnv: true, source: resolved.source }),
        source: '5paisa',
      };
    }
    if (userVerifiedBrokers.includes('5paisa')) {
      const own5p = getDecryptedBrokerCredentials(userId, '5paisa');
      return {
        creds: own5p,
        env: build5PaisaChildEnv(own5p, { allowHostEnv: Boolean(own5p), source: 'vault' }),
        source: '5paisa',
      };
    }
    const resolved = resolveOwner5PaisaCredentials(owner?.id || null);
    return {
      creds: resolved.creds,
      env: build5PaisaChildEnv(resolved.creds, { allowHostEnv: true, source: resolved.source }),
      source: '5paisa',
    };
  }
  return {
    creds: null,
    env: build5PaisaChildEnv(null, { allowHostEnv: false }),
    source: cleanSource,
  };
}

// Per-user live order execution credential resolver:
// Strictly isolated — non-owner accounts NEVER fall back to owner's vault or host .env.
function resolveUserLiveOrderContext(userId, requestedBroker = null) {
  const user = db.get('SELECT id, username, email, role, can_live_trade, execution_broker FROM users WHERE id = ?', [userId]);
  if (!canUserLiveTrade(user)) {
    const err = new Error('Live trading has not been enabled for your account yet. Ask an Admin to grant Live Broker access (Paper trading is always available).');
    err.statusCode = 403;
    throw err;
  }
  const isOwner = isOwnerAccount(user);
  const broker = String(requestedBroker || user.execution_broker || '5paisa').toLowerCase();
  if (broker === '5paisa' && isOwner) {
    const resolved = resolveOwner5PaisaCredentials(userId);
    return {
      broker: '5paisa',
      creds: resolved.creds,
      source: resolved.source,
      env: build5PaisaChildEnv(resolved.creds, { allowHostEnv: true, source: resolved.source }),
    };
  }
  const creds = getDecryptedBrokerCredentials(userId, broker);
  return {
    broker,
    creds,
    source: creds ? 'vault' : 'none',
    env: broker === '5paisa'
      ? build5PaisaChildEnv(creds, { allowHostEnv: Boolean(creds), source: 'vault' })
      : build5PaisaChildEnv(null, { allowHostEnv: false }),
  };
}

function getLearningState(userId, symbol, mode = 'paper') {
  const cleanMode = mode === 'live' ? 'live' : 'paper';
  const cleanSym = sanitizeSymbol(symbol || '^NSEI');
  const row = db.get(
    'SELECT * FROM learning_states WHERE user_id = ? AND symbol = ? AND mode = ?',
    [userId, cleanSym, cleanMode]
  );
  if (!row) return null;
  try {
    return JSON.parse(row.state_json);
  } catch {
    return null;
  }
}

function saveLearningState(userId, symbol, mode, stateObj) {
  const cleanMode = mode === 'live' ? 'live' : 'paper';
  const cleanSym = sanitizeSymbol(symbol || '^NSEI');
  const now = new Date().toISOString();
  const champ = stateObj?.champion || {};
  const fb = stateObj?.last_trade_feedback || {};
  const existing = db.get(
    'SELECT id FROM learning_states WHERE user_id = ? AND symbol = ? AND mode = ?',
    [userId, cleanSym, cleanMode]
  );
  if (existing) {
    db.run(
      `UPDATE learning_states
       SET state_json = ?, champion_auc = ?, champion_brier = ?, trade_model_samples = ?, last_retrained_at = ?, updated_at = ?
       WHERE id = ?`,
      [
        JSON.stringify(stateObj),
        champ.roc_auc ?? null,
        champ.brier_score ?? null,
        Number(fb.samples || 0),
        stateObj?.last_retrained_at || now,
        now,
        existing.id,
      ]
    );
  } else {
    db.run(
      `INSERT INTO learning_states (id, user_id, symbol, mode, state_json, champion_auc, champion_brier, trade_model_samples, last_retrained_at, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      [
        generateId('lrn'),
        userId,
        cleanSym,
        cleanMode,
        JSON.stringify(stateObj),
        champ.roc_auc ?? null,
        champ.brier_score ?? null,
        Number(fb.samples || 0),
        stateObj?.last_retrained_at || now,
        now,
      ]
    );
  }
}

function resetLearningState(userId, symbol, mode = 'paper') {
  const cleanMode = mode === 'live' ? 'live' : 'paper';
  const cleanSym = sanitizeSymbol(symbol || '^NSEI');
  db.run('DELETE FROM learning_states WHERE user_id = ? AND symbol = ? AND mode = ?', [userId, cleanSym, cleanMode]);
  db.run('UPDATE auto_configs SET last_retrained_at = NULL WHERE user_id = ? AND symbol = ? AND mode = ?', [userId, cleanSym, cleanMode]);
  logTradeEvent(userId, {
    mode: cleanMode,
    eventType: 'LEARN_UPDATE',
    message: `Reset learned state for ${cleanSym} (${cleanMode}).`,
  });
  return { ok: true };
}

async function retrainLearning(pythonBin, userId, configId = null) {
  const cfg = configId
    ? db.get('SELECT * FROM auto_configs WHERE id = ? AND user_id = ?', [configId, userId])
    : ensureDefaultConfig(userId);
  if (!cfg) throw new Error('Automation config not found.');

  const cleanMode = cfg.mode === 'live' ? 'live' : 'paper';
  const prevState = getLearningState(userId, cfg.symbol, cleanMode);

  const closedRows = db.all(
    `SELECT option_type, status, entry_price, exit_price, highest_price, lowest_price,
            mfe_pct, mae_pct, time_to_mfe_min, post_exit_15m_pct,
            realized_pnl, exit_event, exit_reason, entry_context_json, opened_at, closed_at
     FROM positions
     WHERE user_id = ? AND symbol = ? AND mode = ? AND status = 'CLOSED'
     ORDER BY COALESCE(closed_at, opened_at) DESC
     LIMIT 500`,
    [userId, cfg.symbol, cleanMode]
  );
  const closedTrades = closedRows.map((r) => {
    let entryCtx = {};
    if (r.entry_context_json) {
      try { entryCtx = JSON.parse(r.entry_context_json); } catch { entryCtx = {}; }
    }
    const entryPx = Number(r.entry_price || 0);
    const exitPx = Number(r.exit_price || 0);
    const highPx = Number(r.highest_price || entryPx);
    const lowPx = r.lowest_price !== null && r.lowest_price !== undefined ? Number(r.lowest_price) : Math.min(entryPx, exitPx || entryPx);
    const mfePct = r.mfe_pct !== null && r.mfe_pct !== undefined
      ? Number(r.mfe_pct)
      : (entryPx > 0 ? round2(((highPx - entryPx) / entryPx) * 100) : null);
    const maePct = r.mae_pct !== null && r.mae_pct !== undefined
      ? Number(r.mae_pct)
      : (entryPx > 0 ? round2(((lowPx - entryPx) / entryPx) * 100) : null);
    return {
      option_type: r.option_type,
      status: r.status,
      entry_price: entryPx,
      exit_price: exitPx,
      mfe_pct: mfePct,
      mae_pct: maePct,
      time_to_mfe_min: r.time_to_mfe_min !== null && r.time_to_mfe_min !== undefined ? Number(r.time_to_mfe_min) : null,
      post_exit_15m_pct: r.post_exit_15m_pct !== null && r.post_exit_15m_pct !== undefined ? Number(r.post_exit_15m_pct) : null,
      realized_pnl: Number(r.realized_pnl || 0),
      exit_event: r.exit_event || '',
      exit_reason: r.exit_reason || '',
      entry_context: entryCtx,
      opened_at: r.opened_at,
      closed_at: r.closed_at,
    };
  });

  const currentParams = {
    target_pct: Number(cfg.target_pct ?? 25),
    stop_loss_pct: Number(cfg.stop_loss_pct ?? 20),
    trailing_sl_pct: Number(cfg.trailing_sl_pct ?? 15),
    pnl_drop_exit_pct: Number(cfg.pnl_drop_exit_pct ?? 15),
    breakout_buffer_pts: Number(cfg.breakout_buffer_pts ?? 15),
    rejection_drop_pts: Number(cfg.rejection_drop_pts ?? 25),
  };

  let brokerCreds = null;
  let spawnEnv = build5PaisaChildEnv(null, { allowHostEnv: false });
  if (['5paisa', 'mofsl', 'truedata'].includes(cfg.data_source)) {
    const ctx = resolve5PaisaMarketDataContext(userId, cfg.data_source);
    brokerCreds = ctx.creds;
    spawnEnv = ctx.env;
  }

  const res = await runAutoTrader(pythonBin, {
    action: 'retrain_learning',
    config: cfg,
    symbol: cfg.symbol,
    data_source: cfg.data_source,
    closed_trades: closedTrades,
    current_params: currentParams,
    previous_state: prevState,
    broker_credentials: brokerCreds,
  }, 90000, { env: spawnEnv });

  if (!res.ok || !res.state) {
    throw new Error(res.error || 'Self-learning retrain failed.');
  }

  saveLearningState(userId, cfg.symbol, cleanMode, res.state);
  const now = res.state.last_retrained_at || new Date().toISOString();
  db.run('UPDATE auto_configs SET last_retrained_at = ?, updated_at = ? WHERE id = ?', [now, now, cfg.id]);

  logTradeEvent(userId, {
    configId: cfg.id,
    mode: cleanMode,
    eventType: 'LEARN_UPDATE',
    message: res.summary || 'Self-learning retrain completed.',
  });

  return res;
}

function applyLearningRecommendations(userId, configId = null, { scope = 'overall', source = 'manual', nowMs = Date.now() } = {}) {
  const cfg = configId
    ? db.get('SELECT * FROM auto_configs WHERE id = ? AND user_id = ?', [configId, userId])
    : ensureDefaultConfig(userId);
  if (!cfg) throw new Error('Automation config not found.');

  // Guardrail: never auto-mutate live/paper parameters mid-session (manual 1-click approval is allowed anytime)
  if (source === 'auto_eod' && isInsideMarketHoursIst(nowMs)) {
    return { ok: false, skipped: true, reason: 'Mid-session auto-apply blocked; updates only apply after 15:45 IST.' };
  }

  const cleanMode = cfg.mode === 'live' ? 'live' : 'paper';
  const learnState = getLearningState(userId, cfg.symbol, cleanMode);
  const advisor = learnState?.param_advisor || null;
  if (!advisor) {
    throw new Error('No learned parameter recommendations yet. Run Retrain Now first.');
  }

  const cleanScope = ['overall', 'trend', 'range', 'dual_profiles'].includes(String(scope || '').toLowerCase())
    ? String(scope).toLowerCase()
    : 'overall';

  const bucketObj = cleanScope === 'trend'
    ? advisor.profiles?.trend
    : (cleanScope === 'range' ? advisor.profiles?.range : advisor.overall);

  if (cleanScope !== 'dual_profiles' && (!bucketObj || !bucketObj.params)) {
    throw new Error(`No recommendations available for scope "${cleanScope}".`);
  }
  if (source === 'auto_eod' && !bucketObj?.ready) {
    return { ok: false, skipped: true, reason: `Warming up (${bucketObj?.trades || 0}/${bucketObj?.min_trades || 12} trades).` };
  }

  // Snapshot current parameters before applying so Rollback / Auto-Rollback can restore them cleanly
  let history = [];
  if (cfg.param_history_json) {
    try {
      const parsed = JSON.parse(cfg.param_history_json);
      if (Array.isArray(parsed)) history = parsed;
    } catch { history = []; }
  }
  const now = new Date(nowMs).toISOString();
  history.unshift({
    saved_at: now,
    source,
    scope: cleanScope,
    target_pct: Number(cfg.target_pct),
    stop_loss_pct: Number(cfg.stop_loss_pct),
    trailing_sl_pct: Number(cfg.trailing_sl_pct),
    pnl_drop_exit_pct: Number(cfg.pnl_drop_exit_pct ?? 15),
    breakout_buffer_pts: Number(cfg.breakout_buffer_pts ?? 15),
    rejection_drop_pts: Number(cfg.rejection_drop_pts ?? 25),
    learned_profiles_json: cfg.learned_profiles_json || null,
  });
  history = history.slice(0, 10);

  // Hard safety clamps on every parameter
  const clampBound = (v, lo, hi, fallback) => {
    const n = Number(v);
    if (!Number.isFinite(n)) return fallback;
    return round2(Math.max(lo, Math.min(hi, n)));
  };
  const clampSafeDrop = (v) => {
    const n = Number(v);
    if (!Number.isFinite(n) || n <= 0) return 0;
    return clampBound(n, 15, 25, 15);
  };
  const learnedProfiles = {
    trend: {
      target_pct: clampBound(advisor.profiles?.trend?.params?.target_pct, 15, 35, 25),
      stop_loss_pct: clampBound(advisor.profiles?.trend?.params?.stop_loss_pct, 12, 25, 20),
      trailing_sl_pct: clampBound(advisor.profiles?.trend?.params?.trailing_sl_pct, 8, 18, 15),
      pnl_drop_exit_pct: clampSafeDrop(advisor.profiles?.trend?.params?.pnl_drop_exit_pct ?? 0),
      breakout_buffer_pts: clampBound(advisor.profiles?.trend?.params?.breakout_buffer_pts, 8, 30, Number(cfg.breakout_buffer_pts ?? 15)),
      rejection_drop_pts: clampBound(advisor.profiles?.trend?.params?.rejection_drop_pts, 10, 40, Number(cfg.rejection_drop_pts ?? 25)),
      trades: Number(advisor.profiles?.trend?.trades || 0),
      ready: Boolean(advisor.profiles?.trend?.ready),
    },
    range: {
      target_pct: clampBound(advisor.profiles?.range?.params?.target_pct, 15, 35, 18),
      stop_loss_pct: clampBound(advisor.profiles?.range?.params?.stop_loss_pct, 12, 25, 20),
      trailing_sl_pct: clampBound(advisor.profiles?.range?.params?.trailing_sl_pct, 8, 18, 12),
      pnl_drop_exit_pct: clampSafeDrop(advisor.profiles?.range?.params?.pnl_drop_exit_pct ?? 15),
      breakout_buffer_pts: clampBound(advisor.profiles?.range?.params?.breakout_buffer_pts, 8, 30, Number(cfg.breakout_buffer_pts ?? 15)),
      rejection_drop_pts: clampBound(advisor.profiles?.range?.params?.rejection_drop_pts, 10, 40, Number(cfg.rejection_drop_pts ?? 25)),
      trades: Number(advisor.profiles?.range?.trades || 0),
      ready: Boolean(advisor.profiles?.range?.ready),
    },
    updated_at: now,
    source,
  };

  let nextTgt = Number(cfg.target_pct);
  let nextSl = Number(cfg.stop_loss_pct);
  let nextTrail = Number(cfg.trailing_sl_pct);
  let nextDrop = Number(cfg.pnl_drop_exit_pct ?? 15);
  let nextBo = Number(cfg.breakout_buffer_pts ?? 15);
  let nextRej = Number(cfg.rejection_drop_pts ?? 25);

  if (cleanScope !== 'dual_profiles') {
    const p = bucketObj.params;
    nextTgt = clampBound(p.target_pct, 15, 35, nextTgt);
    nextSl = clampBound(p.stop_loss_pct, 12, 25, nextSl);
    nextTrail = clampBound(p.trailing_sl_pct, 8, 18, nextTrail);
    nextDrop = clampSafeDrop(p.pnl_drop_exit_pct);
    nextBo = clampBound(p.breakout_buffer_pts, 8, 30, nextBo);
    nextRej = clampBound(p.rejection_drop_pts, 10, 40, nextRej);
  }

  db.run(
    `UPDATE auto_configs
     SET target_pct = ?, stop_loss_pct = ?, trailing_sl_pct = ?, pnl_drop_exit_pct = ?,
         breakout_buffer_pts = ?, rejection_drop_pts = ?,
         learned_profiles_json = ?, param_history_json = ?, updated_at = ?
     WHERE id = ?`,
    [
      nextTgt, nextSl, nextTrail, nextDrop,
      nextBo, nextRej,
      JSON.stringify(learnedProfiles), JSON.stringify(history), now, cfg.id,
    ]
  );

  const diffs = [];
  if (nextTgt !== Number(cfg.target_pct)) diffs.push(`TGT ${cfg.target_pct}%→${nextTgt}%`);
  if (nextSl !== Number(cfg.stop_loss_pct)) diffs.push(`SL ${cfg.stop_loss_pct}%→${nextSl}%`);
  if (nextTrail !== Number(cfg.trailing_sl_pct)) diffs.push(`Trail ${cfg.trailing_sl_pct}%→${nextTrail}%`);
  if (nextDrop !== Number(cfg.pnl_drop_exit_pct ?? 15)) diffs.push(`DropExit ${cfg.pnl_drop_exit_pct}%→${nextDrop}%`);
  if (nextBo !== Number(cfg.breakout_buffer_pts ?? 15)) diffs.push(`BO ${cfg.breakout_buffer_pts}→${nextBo}`);
  if (nextRej !== Number(cfg.rejection_drop_pts ?? 25)) diffs.push(`Rej ${cfg.rejection_drop_pts}→${nextRej}`);
  const summary = diffs.length
    ? `Applied ${source} learned params (${cleanScope}): ${diffs.join(', ')}`
    : `Synced learned Trend/Range profiles (${cleanScope}) with no base scalar change.`;

  logTradeEvent(userId, {
    configId: cfg.id,
    mode: cleanMode,
    eventType: 'LEARN_APPLY',
    message: summary,
  });

  const updated = db.get('SELECT * FROM auto_configs WHERE id = ?', [cfg.id]);
  return { ok: true, applied: true, summary, diffs, config: formatConfig(updated) };
}

function rollbackLearningParameters(userId, configId = null, { reason = 'Manual rollback' } = {}) {
  const cfg = configId
    ? db.get('SELECT * FROM auto_configs WHERE id = ? AND user_id = ?', [configId, userId])
    : ensureDefaultConfig(userId);
  if (!cfg) throw new Error('Automation config not found.');

  let history = [];
  if (cfg.param_history_json) {
    try {
      const parsed = JSON.parse(cfg.param_history_json);
      if (Array.isArray(parsed)) history = parsed;
    } catch { history = []; }
  }
  if (!history.length) {
    throw new Error('No previous parameter snapshot available to roll back.');
  }

  const prevSnap = history.shift();
  const now = new Date().toISOString();
  db.run(
    `UPDATE auto_configs
     SET target_pct = ?, stop_loss_pct = ?, trailing_sl_pct = ?, pnl_drop_exit_pct = ?,
         breakout_buffer_pts = ?, rejection_drop_pts = ?,
         learned_profiles_json = ?, param_history_json = ?, updated_at = ?
     WHERE id = ?`,
    [
      Number(prevSnap.target_pct),
      Number(prevSnap.stop_loss_pct),
      Number(prevSnap.trailing_sl_pct),
      Number(prevSnap.pnl_drop_exit_pct ?? 15),
      Number(prevSnap.breakout_buffer_pts ?? 15),
      Number(prevSnap.rejection_drop_pts ?? 25),
      prevSnap.learned_profiles_json ?? null,
      JSON.stringify(history),
      now,
      cfg.id,
    ]
  );

  const summary = `Rolled back parameters to snapshot from ${prevSnap.saved_at} (TGT ${prevSnap.target_pct}% / SL ${prevSnap.stop_loss_pct}% / Trail ${prevSnap.trailing_sl_pct}% / DropExit ${prevSnap.pnl_drop_exit_pct}%) — ${reason}`;
  logTradeEvent(userId, {
    configId: cfg.id,
    mode: cfg.mode === 'live' ? 'live' : 'paper',
    eventType: 'LEARN_ROLLBACK',
    message: summary,
  });

  const updated = db.get('SELECT * FROM auto_configs WHERE id = ?', [cfg.id]);
  return { ok: true, rolledBack: true, summary, restoredSnapshot: prevSnap, config: formatConfig(updated) };
}

let lastPostExitSampleMs = 0;
async function samplePostExitTelemetry(pythonBin, { force = false, nowMs = Date.now() } = {}) {
  if (!force && (nowMs - lastPostExitSampleMs) < 120000) return { checked: 0 };
  lastPostExitSampleMs = nowMs;

  const minAgeIso = new Date(nowMs - 15 * 60 * 1000).toISOString();
  const maxAgeIso = new Date(nowMs - 8 * 60 * 60 * 1000).toISOString();
  const candidates = db.all(
    `SELECT * FROM positions
     WHERE status = 'CLOSED' AND post_exit_checked_at IS NULL
       AND closed_at IS NOT NULL AND closed_at <= ? AND closed_at >= ?
     ORDER BY closed_at DESC
     LIMIT 5`,
    [minAgeIso, maxAgeIso]
  );
  if (!candidates.length) return { checked: 0 };

  let checked = 0;
  const nowIsoStr = new Date(nowMs).toISOString();
  for (const pos of candidates) {
    try {
      let postPx = null;
      if (pos.option_scrip_code && typeof fivePaisaWsFeed?.getLastTick === 'function') {
        const t = fivePaisaWsFeed.getLastTick(`N:D:${pos.option_scrip_code}`);
        if (t && Number(t.ltp) > 0 && (nowMs - Number(t.ts || 0)) < 120000) {
          postPx = Number(t.ltp);
        }
      }
      if (postPx === null) {
        const cfg = pos.config_id ? db.get('SELECT * FROM auto_configs WHERE id = ?', [pos.config_id]) : null;
        let brokerCreds = null;
        let spawnEnv = build5PaisaChildEnv(null, { allowHostEnv: false });
        if (cfg && ['5paisa', 'mofsl', 'truedata'].includes(cfg.data_source)) {
          const ctx = resolve5PaisaMarketDataContext(pos.user_id, cfg.data_source);
          brokerCreds = ctx.creds;
          spawnEnv = ctx.env;
        }
        const qRes = await runAutoTrader(pythonBin, {
          action: 'quote',
          symbol: pos.symbol,
          option_type: pos.option_type,
          strike: pos.strike,
          expiry: pos.expiry,
          source: cfg?.data_source || 'sample',
          broker_credentials: brokerCreds,
        }, 25000, { env: spawnEnv });
        if (qRes?.ok && Number(qRes.ltp) > 0) {
          postPx = Number(qRes.ltp);
        }
      }
      const exitPx = Math.max(0.01, Number(pos.exit_price || pos.current_price || pos.entry_price));
      if (postPx !== null && Number.isFinite(postPx) && postPx > 0) {
        const postPct = round2(((postPx - exitPx) / exitPx) * 100);
        db.run(
          `UPDATE positions SET post_exit_15m_price = ?, post_exit_15m_pct = ?, post_exit_checked_at = ? WHERE id = ?`,
          [round2(postPx), postPct, nowIsoStr, pos.id]
        );
        checked += 1;
      } else {
        db.run(`UPDATE positions SET post_exit_checked_at = ? WHERE id = ?`, [nowIsoStr, pos.id]);
      }
    } catch {
      db.run(`UPDATE positions SET post_exit_checked_at = ? WHERE id = ?`, [nowIsoStr, pos.id]);
    }
  }
  return { checked };
}

async function evaluateConfig(pythonBin, userId, configId, {
  overrideSpot = null,
  liveSpot = null,
  requireEnabled = false,
  persistSignal = true,
  includeIntradayBars = false,
} = {}) {
  const cfg = configId
    ? db.get('SELECT * FROM auto_configs WHERE id = ? AND user_id = ?', [configId, userId])
    : ensureDefaultConfig(userId);
  if (!cfg) throw new Error('Automation config not found.');

  let brokerCreds = null;
  let spawnEnv = build5PaisaChildEnv(null, { allowHostEnv: false });
  if (['5paisa', 'mofsl', 'truedata'].includes(cfg.data_source)) {
    const ctx = resolve5PaisaMarketDataContext(userId, cfg.data_source);
    brokerCreds = ctx.creds;
    spawnEnv = ctx.env;
  }
  const pnlInfo = computePnlSummary(userId, cfg.mode === 'live' ? 'live' : 'paper');
  const accountEquity = pnlInfo.equity > 1000 ? pnlInfo.equity : CONFIG.paperInitialCapital;
  const learningState = cfg.use_self_learning ? getLearningState(userId, cfg.symbol, cfg.mode) : null;

  const res = await runAutoTrader(pythonBin, {
    action: 'evaluate',
    config: cfg,
    account_equity: accountEquity,
    learning_state: learningState,
    override_spot: overrideSpot,
    live_spot: liveSpot,
    broker_credentials: brokerCreds,
    include_intraday_bars: Boolean(includeIntradayBars),
  }, 60000, { env: spawnEnv });

  if (!res.ok) {
    throw new Error(res.error || 'Signal evaluation failed.');
  }

  if (requireEnabled) {
    const cur = db.get('SELECT is_enabled, kill_switch FROM auto_configs WHERE id = ?', [cfg.id]);
    if (!cur || !cur.is_enabled || cur.kill_switch) {
      return { ...res, _abortedByPause: true };
    }
  }

  if (persistSignal) {
    const now = new Date().toISOString();
    db.run(
      'UPDATE auto_configs SET last_signal = ?, smoothed_resistance = ?, tested_resistance = ?, last_run_at = ?, updated_at = ? WHERE id = ?',
      [
        JSON.stringify(res),
        res.smoothed_resistance ?? null,
        res.tested_resistance ? 1 : 0,
        now,
        now,
        cfg.id,
      ]
    );
  }

  return res;
}

function getLiveSimulatedDataBlockReason(evalRes, cfg = {}) {
  if (!evalRes) return 'Live data guard: missing market evaluation result.';
  const engineMode = String(evalRes.engine_mode || '').toLowerCase();
  const dataSource = String(cfg?.data_source || '').toLowerCase();
  if (engineMode === 'stdlib_sim' || engineMode === 'sample_fallback' || evalRes.is_simulated === true) {
    const detail = evalRes.fallback_notice || evalRes.option_chain_error || evalRes.note || `engine_mode=${engineMode || 'unknown'}`;
    return `Live data guard blocked order: simulated/fallback market snapshot (${detail}).`;
  }
  if (evalRes.fallback_notice) {
    return `Live data guard blocked order: data source fallback active (${evalRes.fallback_notice}).`;
  }
  if ((dataSource === '5paisa' || dataSource === 'mofsl') && engineMode !== `${dataSource}_live`) {
    return `Live data guard blocked order: configured data source '${dataSource}' returned '${engineMode || 'unknown'}' instead of '${dataSource}_live'.`;
  }
  return null;
}

function getRiskBudgetBlockReason(evalRes, cfg = {}) {
  if (!cfg?.use_vol_sizing) return null;
  const sizing = evalRes?.sizing;
  if (!sizing) return null;
  const recLots = sizing.recommended_lots;
  if (sizing.risk_budget_exceeded === true || (recLots !== undefined && recLots !== null && Number(recLots) <= 0)) {
    const loss = Number(sizing.est_loss_per_lot || 0);
    const budget = Number(sizing.risk_budget || 0);
    if (sizing.summary) return `Risk block: ${sizing.summary}`;
    return `Risk block: 1-lot SL risk (~₹${loss.toFixed(0)}) exceeds per-trade risk budget (₹${budget.toFixed(0)}).`;
  }
  return null;
}

function getConsecutiveLossStreak(userId, mode, configId = null) {
  const rows = configId
    ? db.all(
      `SELECT id, spread_group_id, realized_pnl, closed_at, opened_at
       FROM positions WHERE user_id = ? AND mode = ? AND config_id = ? AND status = 'CLOSED'
       ORDER BY COALESCE(closed_at, opened_at) DESC`,
      [userId, mode, configId]
    )
    : db.all(
      `SELECT id, spread_group_id, realized_pnl, closed_at, opened_at
       FROM positions WHERE user_id = ? AND mode = ? AND status = 'CLOSED'
       ORDER BY COALESCE(closed_at, opened_at) DESC`,
      [userId, mode]
    );
  const today = getIstDateKey();
  const groups = new Map();
  for (const row of rows) {
    const ts = row.closed_at || row.opened_at;
    if (!ts || getIstDateKey(ts) !== today) continue;
    const key = row.spread_group_id || row.id;
    const group = groups.get(key);
    if (group) {
      group.pnl += Number(row.realized_pnl || 0);
      if (ts > group.ts) group.ts = ts;
    } else {
      groups.set(key, { pnl: Number(row.realized_pnl || 0), ts });
    }
  }
  const recent = [...groups.values()].sort((a, b) => b.ts.localeCompare(a.ts));
  let streak = 0;
  for (const trade of recent) {
    if (trade.pnl < 0) streak += 1;
    else break;
  }
  return streak;
}

function getOpenPortfolioHeatRs(userId, mode, configId = null) {
  const rows = configId
    ? db.all(
      `SELECT id, spread_group_id, entry_price, stop_loss_price, quantity, max_loss_cap
       FROM positions WHERE user_id = ? AND mode = ? AND config_id = ? AND status = 'OPEN'`,
      [userId, mode, configId]
    )
    : db.all(
      `SELECT id, spread_group_id, entry_price, stop_loss_price, quantity, max_loss_cap
       FROM positions WHERE user_id = ? AND mode = ? AND status = 'OPEN'`,
      [userId, mode]
    );
  let heat = 0;
  const countedSpreads = new Set();
  for (const row of rows) {
    if (row.spread_group_id) {
      if (!countedSpreads.has(row.spread_group_id)) {
        heat += Math.max(0, Number(row.max_loss_cap || 0));
        countedSpreads.add(row.spread_group_id);
      }
      continue;
    }
    const entry = Math.max(0, Number(row.entry_price || 0));
    const stop = Number(row.stop_loss_price);
    const quantity = Math.max(0, Number(row.quantity || 0));
    heat += Number.isFinite(stop) && stop > 0 && stop < entry
      ? (entry - stop) * quantity
      : entry * quantity;
  }
  return round2(heat);
}

function getCurrentDrawdownPct(userId, mode, currentEquity, startingEquity) {
  const equity = Number(currentEquity || 0);
  const row = db.get(
    'SELECT MAX(equity) AS peak_equity FROM pnl_snapshots WHERE user_id = ? AND mode = ?',
    [userId, mode]
  );
  const peak = Math.max(Number(row?.peak_equity || 0), equity, Number(startingEquity || 0));
  return peak <= 0 || equity >= peak ? 0 : round2((peak - equity) / peak * 100);
}

function evaluatePreTradeRiskGate({ userId, cfg, mode, scopeConfigId = null, candidateRiskRs = 0, equity = 100000 }) {
  const safeEquity = Math.max(1000, Number(equity || 100000));
  const candidateRisk = Math.max(0, Number(candidateRiskRs || 0));
  const checks = [];
  const blocking = [];
  const maxStreak = Math.max(0, Number(cfg?.max_consecutive_losses || 0));
  const maxHeatPct = Math.max(0, Number(cfg?.max_portfolio_heat_pct || 0));
  const maxDrawdownPct = Math.max(0, Number(cfg?.max_drawdown_pct || 0));

  if (maxStreak > 0) {
    const streak = getConsecutiveLossStreak(userId, mode, scopeConfigId);
    const ok = streak < maxStreak;
    const detail = `${streak} consecutive loss(es) today (limit ${maxStreak})`;
    checks.push({ check: 'loss_streak', ok, detail });
    if (!ok) blocking.push(`Loss-streak breaker: ${detail}`);
  }
  if (maxHeatPct > 0) {
    const openHeat = getOpenPortfolioHeatRs(userId, mode, scopeConfigId);
    const combinedHeat = openHeat + candidateRisk;
    const heatPct = combinedHeat / safeEquity * 100;
    const ok = heatPct <= maxHeatPct + 1e-6;
    const detail = `open+new risk ₹${combinedHeat.toFixed(0)} = ${heatPct.toFixed(2)}% of equity (limit ${maxHeatPct.toFixed(1)}%)`;
    checks.push({ check: 'portfolio_heat', ok, detail });
    if (!ok) blocking.push(`Portfolio heat cap: ${detail}`);
  }
  if (maxDrawdownPct > 0) {
    const startingEquity = mode === 'paper' ? CONFIG.paperInitialCapital : safeEquity;
    const drawdown = getCurrentDrawdownPct(userId, mode, safeEquity, startingEquity);
    const ok = drawdown < maxDrawdownPct;
    const detail = `equity drawdown ${drawdown.toFixed(2)}% below peak (limit ${maxDrawdownPct.toFixed(1)}%)`;
    checks.push({ check: 'max_drawdown', ok, detail });
    if (!ok) blocking.push(`Drawdown circuit breaker: ${detail}`);
  }
  return {
    ok: blocking.length === 0,
    checks,
    blocking,
    summary: blocking.length ? `Risk gate blocked entry: ${blocking.join(' | ')}` : 'Pre-trade risk gate passed.',
  };
}

function buildManualPositionPreview({
  cfg,
  mode,
  effectiveCfg,
  evalRes,
  contract,
  optionType,
  effectiveLots,
  effectiveLotSize,
  quantity,
  effectiveSlPct,
  effectiveTgtPct,
  candidateRiskRs,
  accountEquity,
  riskGate,
  riskBudgetBlockMsg,
}) {
  const entryPrice = Number(contract.ltp);
  if (!Number.isFinite(entryPrice) || entryPrice <= 0) {
    throw new Error('No valid option quote is available for this pre-trade preview.');
  }
  const stopLossPrice = round2(Math.max(0.5, entryPrice * (1 - effectiveSlPct / 100)));
  const targetPrice = round2(entryPrice * (1 + effectiveTgtPct / 100));
  const premiumOutlayRs = round2(entryPrice * quantity);
  const oneWayFeesRs = round2(20 + (premiumOutlayRs * 0.0008));
  const roundTripFeesRs = round2(oneWayFeesRs * 2);
  const lossAtStopRs = round2(Math.max(0, entryPrice - stopLossPrice) * quantity);
  const profitAtTargetRs = round2(Math.max(0, targetPrice - entryPrice) * quantity);
  const blockers = [
    ...(riskBudgetBlockMsg ? [riskBudgetBlockMsg] : []),
    ...(!riskGate.ok ? riskGate.blocking : []),
  ];
  const checks = [
    {
      check: 'entry_limits',
      ok: true,
      detail: 'Open-position, session-limit, and kill-switch checks passed; configured square-off constraints passed.',
    },
    {
      check: 'strategy_risk_budget',
      ok: !riskBudgetBlockMsg,
      detail: riskBudgetBlockMsg || 'Strategy risk budget passed.',
    },
    ...(riskGate.checks || []),
  ];

  return {
    ok: blockers.length === 0,
    configId: cfg.id,
    mode,
    symbol: effectiveCfg.symbol,
    contractSymbol: contract.contract_symbol,
    optionType,
    strike: Number(contract.strike),
    expiry: contract.expiry,
    spot: Number(evalRes.spot || 0),
    quotePrice: entryPrice,
    quoteSource: evalRes.option_analysis?.ltp_source || (evalRes.is_simulated ? 'Simulated / estimated' : 'Option market data'),
    evaluatedAt: evalRes.timestamp || new Date().toISOString(),
    isSimulated: Boolean(evalRes.is_simulated),
    dataWarning: evalRes.fallback_notice || evalRes.option_chain_error || '',
    lots: effectiveLots,
    lotSize: effectiveLotSize,
    quantity,
    premiumOutlayRs,
    estimatedRoundTripFeesRs: roundTripFeesRs,
    stopLossPct: effectiveSlPct,
    stopLossPrice,
    targetPct: effectiveTgtPct,
    targetPrice,
    estimatedLossAtStopRs: round2(lossAtStopRs + roundTripFeesRs),
    estimatedProfitAtTargetRs: round2(profitAtTargetRs - roundTripFeesRs),
    candidateRiskRs: round2(candidateRiskRs),
    candidateRiskPct: accountEquity > 0 ? round2(candidateRiskRs / accountEquity * 100) : 0,
    riskGate: {
      ok: riskGate.ok && !riskBudgetBlockMsg,
      summary: blockers.length ? blockers.join(' | ') : riskGate.summary,
      checks,
    },
    blockers,
  };
}

async function openPosition(pythonBin, { userId, configId = null, mode = 'paper', forceOptionType = null, forceStrike = null, forceExpiry = null, forceSymbol = null, overrideSpot = null, liveSpot = null, customReason = null, customTs = null, enforceOptionAnalysis = false, previewOnly = false }) {
  const cfg = configId
    ? db.get('SELECT * FROM auto_configs WHERE id = ? AND user_id = ?', [configId, userId])
    : ensureDefaultConfig(userId);
  if (!cfg) throw new Error('Automation config not found.');

  const cleanMode = mode === 'live' ? 'live' : 'paper';
  const entitlements = getUserEntitlements(userId);
  if (cleanMode === 'live' && !entitlements?.canLiveTrade) {
    const err = new Error('Live trading has not been enabled for your account yet. Ask an Admin to grant Live Broker access (Paper trading is always available).');
    err.statusCode = 403;
    throw err;
  }

  if (cfg.kill_switch) {
    throw new Error('Kill switch is active for this strategy. Reset kill switch before opening new positions.');
  }

  if (!previewOnly) assertNotPreOpen(userId, cfg.id, cleanMode, customTs);

  if (cfg.enforce_square_off && isPastSquareOffIst(cfg.square_off_hhmm)) {
    const msg = `Risk block: past intraday square-off time (${cfg.square_off_hhmm} IST).`;
    logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'RISK_BLOCK', message: msg });
    throw new Error(msg);
  }

  const isPaperArena = cleanMode === 'paper' && Boolean(cfg.arena_tag);
  const scopeConfigId = isPaperArena ? cfg.id : null;

  const maxTrades = Number(cfg.max_trades_per_session ?? 8);
  const tradesToday = getTodayTradeCount(userId, cleanMode, scopeConfigId);
  if (maxTrades > 0 && tradesToday >= maxTrades && !customTs) {
    const msg = `Risk block: reached max trades per session (${tradesToday}/${maxTrades}).`;
    logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'RISK_BLOCK', message: msg });
    throw new Error(msg);
  }

  // Risk guardrails: max open positions & daily loss cap (isolated per config for paper Arena)
  const openCountRow = isPaperArena
    ? db.get(
      `SELECT COUNT(*) AS cnt FROM positions WHERE user_id = ? AND mode = ? AND config_id = ? AND status = 'OPEN'`,
      [userId, cleanMode, cfg.id]
    )
    : db.get(
      `SELECT COUNT(*) AS cnt FROM positions WHERE user_id = ? AND mode = ? AND status = 'OPEN'`,
      [userId, cleanMode]
    );
  const openCount = Number(openCountRow?.cnt || 0);
  const planLimit = cleanMode === 'live' ? entitlements.limits.maxOpenLivePositions : entitlements.limits.maxOpenPaperPositions;
  const maxAllowed = isPaperArena
    ? Math.max(1, Number(cfg.max_open_positions))
    : Math.min(Number(cfg.max_open_positions), Math.max(1, planLimit));
  if (openCount >= maxAllowed) {
    const msg = `Risk block: max open ${cleanMode} positions reached (${openCount}/${maxAllowed}).`;
    logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'RISK_BLOCK', message: msg });
    throw new Error(msg);
  }

  const dailyRiskPnl = getDailyRiskPnl(userId, cleanMode, scopeConfigId);
  const dailyLossCheck = customTs
    ? { realized: dailyRiskPnl.realized, open: 0, total: dailyRiskPnl.realized, includeOpen: false }
    : dailyRiskPnl;
  const dailyLossBlock = getDailyLossBlockMessage(dailyLossCheck, cfg.max_daily_loss);
  if (dailyLossBlock) {
    const msg = dailyLossBlock;
    logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'RISK_BLOCK', message: msg });
    throw new Error(msg);
  }
  const todayRealized = dailyRiskPnl.realized;
  const maxDailyProfitGoal = Number(cfg.max_daily_profit || 0);
  if (maxDailyProfitGoal > 0 && todayRealized >= maxDailyProfitGoal) {
    const msg = `Daily profit goal reached (₹${todayRealized.toFixed(2)} >= ₹${maxDailyProfitGoal.toFixed(2)}); pausing new ${cleanMode} entries.`;
    logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'PROFIT_GOAL_PAUSED', message: msg });
    throw new Error(msg);
  }

  const effectiveCfg = {
    ...cfg,
    ...(forceSymbol ? { symbol: sanitizeSymbol(forceSymbol) } : {}),
    ...(forceOptionType ? { option_type: forceOptionType } : {}),
    ...(forceStrike !== null && forceStrike !== undefined && Number(forceStrike) > 0 ? { selected_strike: Number(forceStrike) } : {}),
    ...(forceExpiry ? { selected_expiry: String(forceExpiry).trim() } : {}),
  };

  let liveOrderBroker = null;
  let liveOrderCreds = null;
  let liveOrderEnv = build5PaisaChildEnv(null, { allowHostEnv: false });
  if (cleanMode === 'live') {
    const requestedBroker = effectiveCfg.execution_broker || getUserExecutionBroker(userId);
    const liveCtx = resolveUserLiveOrderContext(userId, requestedBroker);
    if (!liveCtx.creds) {
      throw new Error(`Link your ${liveCtx.broker.toUpperCase()} broker credentials in Account → My Broker before live trading.`);
    }
    liveOrderBroker = liveCtx.broker;
    liveOrderCreds = liveCtx.creds;
    liveOrderEnv = liveCtx.env;
  }

  // Read-only market data step enforces per-user broker verification for broker live sources
  let evalCreds = null;
  let evalEnv = build5PaisaChildEnv(null, { allowHostEnv: false });
  if (['5paisa', 'mofsl', 'truedata'].includes(effectiveCfg.data_source)) {
    const dataCtx = resolve5PaisaMarketDataContext(userId, effectiveCfg.data_source);
    evalCreds = dataCtx.creds;
    evalEnv = dataCtx.env;
  }

  const pnlInfo = computePnlSummary(userId, cleanMode);
  const accountEquity = pnlInfo.equity > 1000 ? pnlInfo.equity : CONFIG.paperInitialCapital;
  const learningState = cfg.use_self_learning ? getLearningState(userId, effectiveCfg.symbol, cleanMode) : null;
  const evalRes = await runAutoTrader(pythonBin, {
    action: 'evaluate',
    config: effectiveCfg,
    account_equity: accountEquity,
    learning_state: learningState,
    override_spot: overrideSpot,
    live_spot: liveSpot,
    broker_credentials: evalCreds,
  }, 45000, { env: evalEnv });
  if (!evalRes.ok) throw new Error(evalRes.error || 'Could not evaluate market before opening.');

  if (cleanMode === 'live') {
    const simBlockMsg = getLiveSimulatedDataBlockReason(evalRes, effectiveCfg);
    if (simBlockMsg) {
      logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'DATA_SOURCE_BLOCK', message: simBlockMsg });
      throw new Error(simBlockMsg);
    }
  }

  if (enforceOptionAnalysis && evalRes.option_analysis && evalRes.option_analysis.passed === false) {
    const msg = `Option analysis blocked entry: ${evalRes.option_analysis.block_reason || 'Failed option checks.'} | ${evalRes.option_analysis.summary || ''}`.trim();
    logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'RISK_BLOCK', message: msg });
    throw new Error(msg);
  }

  const riskBudgetBlockMsg = getRiskBudgetBlockReason(evalRes, cfg);
  if (riskBudgetBlockMsg && !previewOnly) {
    logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'RISK_BLOCK', message: riskBudgetBlockMsg });
    throw new Error(riskBudgetBlockMsg);
  }

  const contract = evalRes.recommended_contract;
  const optionType = forceOptionType || contract.option_type;
  const sizing = evalRes.sizing || {};
  const isBreakout = firstBreakout.isFirstBreakout(cfg);
  if (isBreakout && cleanMode === 'live' && evalRes.option_analysis?.ltp_source !== 'chain') {
    const msg = 'Live data guard blocked order: no live option-chain price for the selected contract.';
    logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'DATA_SOURCE_BLOCK', message: msg });
    throw new Error(msg);
  }
  const effectiveLots = isBreakout ? firstBreakout.RULES.lots : (cfg.use_vol_sizing && Number(sizing.recommended_lots) >= 1)
    ? Math.max(1, Math.min(Number(cfg.lots), Math.floor(Number(sizing.recommended_lots))))
    : Number(cfg.lots);
  const dualProf = resolveDualProfileForContext(cfg, evalRes);
  const baseCfgSlPct = dualProf.active ? dualProf.stop_loss_pct : Number(cfg.stop_loss_pct);
  const baseCfgTgtPct = dualProf.active ? dualProf.target_pct : Number(cfg.target_pct);
  const effectiveSlPct = isBreakout
    ? round2(Math.min(100, (firstBreakout.RULES.stopPts / Math.max(0.05, Number(contract.ltp || 0))) * 100))
    : (cfg.use_vol_sizing && Number(sizing.effective_stop_loss_pct) >= 2)
      ? Number(sizing.effective_stop_loss_pct)
      : baseCfgSlPct;
  const effectiveTgtPct = (cfg.use_vol_sizing && Number(sizing.effective_target_pct) >= 5)
    ? Number(sizing.effective_target_pct)
    : baseCfgTgtPct;
  const effectiveLotSize = Number(contract.lot_size || cfg.lot_size);
  const quantity = effectiveLots * effectiveLotSize;
  const candidateRiskRs = Math.max(0, Number(contract.ltp || 0) * quantity * (effectiveSlPct / 100));
  const riskGate = evaluatePreTradeRiskGate({
    userId,
    cfg,
    mode: cleanMode,
    scopeConfigId,
    candidateRiskRs,
    equity: accountEquity,
  });
  if (previewOnly) {
    return buildManualPositionPreview({
      cfg,
      mode: cleanMode,
      effectiveCfg,
      evalRes,
      contract,
      optionType,
      effectiveLots,
      effectiveLotSize,
      quantity,
      effectiveSlPct,
      effectiveTgtPct,
      candidateRiskRs,
      accountEquity,
      riskGate,
      riskBudgetBlockMsg,
    });
  }
  if (!riskGate.ok) {
    logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'RISK_BLOCK', message: riskGate.summary });
    throw new Error(riskGate.summary);
  }
  const orderRes = await runAutoTrader(pythonBin, {
    action: 'open_order',
    mode: cleanMode,
    broker: cleanMode === 'live' ? liveOrderBroker : 'paper',
    symbol: effectiveCfg.symbol,
    option_type: optionType,
    strike: contract.strike,
    expiry: contract.expiry,
    lots: effectiveLots,
    lot_size: effectiveLotSize,
    quantity,
    price: contract.ltp,
    client_order_id: generateId('ord'),
    broker_credentials: cleanMode === 'live' ? liveOrderCreds : null,
  }, 45000, { env: cleanMode === 'live' ? liveOrderEnv : build5PaisaChildEnv(null, { allowHostEnv: false }) });

  if (!orderRes.ok) {
    logTradeEvent(userId, {
      configId: cfg.id,
      mode: cleanMode,
      eventType: 'ERROR',
      message: `Open ${optionType} failed: ${orderRes.error}`,
    });
    throw new Error(orderRes.error || 'Order execution failed.');
  }

  const confirmedFillPrice = Number(orderRes.fill_price);
  const hasConfirmedFill = orderRes.status === 'FILLED' && confirmedFillPrice > 0;
  const fillPrice = hasConfirmedFill ? confirmedFillPrice : Number(contract.ltp);
  if (cleanMode === 'live' && !hasConfirmedFill) {
    recordReconciliationAlert(userId, {
      configId: cfg.id,
      mode: cleanMode,
      summary: `Broker fill not confirmed for ${contract.contract_symbol || optionType}; verify order ${orderRes.order_id || 'status'} before managing the position.`,
      detail: {
        orderId: orderRes.order_id || null,
        status: orderRes.status || 'SUBMITTED',
        signalPrice: Number(orderRes.signal_price || contract.ltp),
        contract: contract.contract_symbol || null,
      },
    });
  }
  const fees = Number(orderRes.fees || 0);
  const slPrice = round2(Math.max(0.5, isBreakout
    ? fillPrice - firstBreakout.RULES.stopPts
    : fillPrice * (1 - effectiveSlPct / 100)));
  const tgtPrice = round2(fillPrice * (1 + effectiveTgtPct / 100));
  const now = customTs || new Date().toISOString();
  const posId = generateId('pos');
  const reasonParts = [];
  if (orderRes.fill_source === 'order_book') {
    const slippage = Number(orderRes.slippage_rs || 0);
    reasonParts.push(`Fill reconciled (${slippage >= 0 ? '+' : ''}₹${slippage.toFixed(2)} slip vs ₹${Number(orderRes.signal_price || contract.ltp).toFixed(2)})`);
  }
  if (customReason) reasonParts.push(customReason);
  else if (forceOptionType) reasonParts.push(`Manual ${forceOptionType} entry at spot ${evalRes.spot} (${evalRes.reason})`);
  else reasonParts.push(evalRes.reason);
  if (dualProf.active) reasonParts.push(`Profile: ${dualProf.bucket} (TGT ${effectiveTgtPct}% / SL ${effectiveSlPct}% / Trail ${dualProf.trailing_sl_pct}% / DropExit ${dualProf.pnl_drop_exit_pct}%)`);
  if (cfg.use_vol_sizing) reasonParts.push(`Sizing: ${effectiveLots}/${cfg.lots} lot(s), Dyn SL ${effectiveSlPct.toFixed(1)}% / TGT ${effectiveTgtPct.toFixed(1)}%`);
  if (cfg.use_triple_barrier && evalRes.triple_barrier?.horizon_bars) {
    reasonParts.push(`TB Time-Stop: ${evalRes.triple_barrier.max_hold_minutes}m`);
  }
  if (evalRes.option_analysis?.summary && !reasonParts.some((p) => String(p).includes('Opt '))) {
    reasonParts.push(evalRes.option_analysis.summary);
  }
  if (cleanMode === 'live' && !hasConfirmedFill) {
    reasonParts.push('Broker order is submitted, not fill-confirmed; entry price is a reference quote.');
  }
  const reason = reasonParts.join(' | ');

  const entryContext = {
    signal_kind: evalRes.signal_kind || (forceOptionType ? 'MANUAL' : 'NONE'),
    regime_state: evalRes.regime_state?.state || 'UNKNOWN',
    active_profile_bucket: dualProf.bucket || null,
    option_type: optionType,
    trend_score: Number(evalRes.trend_score ?? 0),
    change_pct: Number(evalRes.change_pct ?? 0),
    rsi_14: Number(evalRes.rsi_14 ?? 50),
    atr_pct: Number(evalRes.regime_state?.atr_pct ?? 1.0),
    iv: Number(evalRes.iv ?? 0.16),
    pcr_overall: Number(evalRes.pcr_overall ?? 1.0),
    res_dist_pct: Number(evalRes.res_distance_pct ?? 0.6),
    sup_dist_pct: Number(evalRes.sup_distance_pct ?? 0.6),
    meta_win_prob: evalRes.meta_label?.win_prob ?? null,
    strategy_mode: evalRes.strategy_mode || cfg.strategy_mode || 'AUTO_SWITCH_CE_PE',
    auto_switch_profile: evalRes.auto_switch_profile || cfg.auto_switch_profile || 'NEUTRAL',
    option_ltp_source: evalRes.option_analysis?.ltp_source || null,
    option_oi: evalRes.option_analysis?.oi ?? null,
    option_volume: evalRes.option_analysis?.volume ?? null,
    option_delta: evalRes.option_analysis?.delta ?? null,
    option_theta: evalRes.option_analysis?.theta_per_day ?? null,
    kalman_direction: evalRes.kalman?.direction || null,
    kalman_z_slope: evalRes.kalman?.z_slope ?? null,
    broker_order_status: orderRes.status || 'UNKNOWN',
    entry_price_is_reference: cleanMode === 'live' && !hasConfirmedFill,
  };

  const optionScripCode = Number(contract.scrip_code) > 0 ? Math.trunc(Number(contract.scrip_code)) : null;

  db.run(
    `INSERT INTO positions (
      id, user_id, config_id, mode, broker, symbol, option_type, strike, expiry,
      contract_symbol, option_scrip_code, side, lots, lot_size, quantity, entry_spot, entry_price,
      current_price, stop_loss_price, target_price, highest_price, lowest_price, mfe_pct, mae_pct, peak_reached_at, status,
      entry_reason, entry_context_json, broker_order_id, unrealized_pnl, realized_pnl, fees, opened_at, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'BUY', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, 'OPEN', ?, ?, ?, ?, 0, ?, ?, ?)`,
    [
      posId, userId, cfg.id, cleanMode, orderRes.broker, effectiveCfg.symbol, optionType,
      contract.strike, contract.expiry, contract.contract_symbol, optionScripCode, effectiveLots,
      effectiveLotSize, quantity, evalRes.spot, fillPrice,
      fillPrice, slPrice, tgtPrice, fillPrice, fillPrice, now, reason, JSON.stringify(entryContext), orderRes.order_id, -fees, fees, now, now,
    ]
  );

  db.run(
    'UPDATE auto_configs SET last_signal = ?, smoothed_resistance = ?, tested_resistance = 0, last_run_at = ?, updated_at = ? WHERE id = ?',
    [JSON.stringify(evalRes), evalRes.smoothed_resistance ?? null, now, now, cfg.id]
  );

  logTradeEvent(userId, {
    configId: cfg.id,
    positionId: posId,
    mode: cleanMode,
    eventType: 'OPEN',
    message: `Opened ${cleanMode.toUpperCase()} (${orderRes.broker}) ${contract.contract_symbol} x${quantity} (${effectiveLots}L) @ ₹${fillPrice.toFixed(2)} | SL ₹${slPrice.toFixed(2)} | TGT ₹${tgtPrice.toFixed(2)}`,
    payload: { evalRes, orderRes },
  });

  recordPnlSnapshot(userId, cleanMode, `OPEN ${contract.contract_symbol}`, now);
  syncWsSubscriptions();
  return db.get('SELECT * FROM positions WHERE id = ?', [posId]);
}

async function closePosition(pythonBin, {
  userId,
  positionId,
  exitPriceOverride = null,
  exitSpotOverride = null,
  reason = 'Manual close',
  eventType = 'CLOSE',
  customTs = null,
  eventPayload = null,
  exitDiagnostics = null,
  _lockHeld = false,
}) {
  if (!_lockHeld) {
    if (closingPositionIds.has(positionId)) {
      throw new Error('Position close already in progress.');
    }
    closingPositionIds.add(positionId);
  }
  try {
    const pos = db.get(
      `SELECT * FROM positions WHERE id = ? AND user_id = ? AND status = 'OPEN'`,
      [positionId, userId]
    );
    if (!pos) throw new Error('Open position not found.');

    let closeBroker = 'paper';
    let brokerCreds = null;
    let orderEnv = build5PaisaChildEnv(null, { allowHostEnv: false });
    if (pos.mode === 'live') {
      const requestedBroker = (pos.broker && pos.broker !== 'paper')
        ? String(pos.broker).toLowerCase()
        : getUserExecutionBroker(userId);
      const liveCtx = resolveUserLiveOrderContext(userId, requestedBroker);
      closeBroker = liveCtx.broker;
      brokerCreds = liveCtx.creds;
      orderEnv = liveCtx.env;
      if (!brokerCreds) {
        throw new Error(`${closeBroker.toUpperCase()} credentials missing; cannot close live position automatically.`);
      }
    }

    const isShort = String(pos.side || 'BUY').toUpperCase() === 'SELL';
    const closeOrderSide = isShort ? 'BUY' : 'SELL';
    const refPrice = exitPriceOverride !== null ? Number(exitPriceOverride) : Number(pos.current_price || pos.entry_price);
    const orderRes = await runAutoTrader(pythonBin, {
      action: 'close_order',
      side: closeOrderSide,
      mode: pos.mode,
      broker: closeBroker,
      symbol: pos.symbol,
      option_type: pos.option_type,
      strike: pos.strike,
      expiry: pos.expiry,
      lots: Number(pos.lots || 1),
      lot_size: Number(pos.lot_size || 65),
      quantity: pos.quantity,
      price: refPrice,
      broker_credentials: pos.mode === 'live' ? brokerCreds : null,
    }, 45000, { env: orderEnv });

    if (!orderRes.ok) {
      logTradeEvent(userId, {
        configId: pos.config_id,
        positionId: pos.id,
        mode: pos.mode,
        eventType: 'ERROR',
        message: `Close failed for ${pos.contract_symbol}: ${orderRes.error}`,
      });
      throw new Error(orderRes.error || 'Close order failed.');
    }

    const exitPrice = Number(orderRes.fill_price);
    const exitFees = Number(orderRes.fees || 0);
    const totalFees = round2(Number(pos.fees || 0) + exitFees);
    const entryPx = Math.max(0.01, Number(pos.entry_price));
    const grossPnl = isShort
      ? (entryPx - exitPrice) * Number(pos.quantity)
      : (exitPrice - entryPx) * Number(pos.quantity);
    const realizedPnl = round2(grossPnl - totalFees);
    const now = customTs || new Date().toISOString();
    const exitSpot = exitSpotOverride !== null ? Number(exitSpotOverride) : Number(pos.entry_spot);
    const prevHigh = Number(pos.highest_price || entryPx);
    const finalHighest = Math.max(prevHigh, exitPrice);
    const prevLow = pos.lowest_price !== null && pos.lowest_price !== undefined ? Number(pos.lowest_price) : entryPx;
    const finalLowest = Math.min(prevLow, exitPrice);
    const peakAt = isShort
      ? (exitPrice < prevLow ? now : (pos.peak_reached_at || pos.opened_at || now))
      : (exitPrice > prevHigh ? now : (pos.peak_reached_at || pos.opened_at || now));
    const mfePct = isShort
      ? round2(((entryPx - finalLowest) / entryPx) * 100)
      : round2(((finalHighest - entryPx) / entryPx) * 100);
    const maePct = isShort
      ? round2(((entryPx - finalHighest) / entryPx) * 100)
      : round2(((finalLowest - entryPx) / entryPx) * 100);
    const timeToMfeMin = (Date.parse(peakAt) && Date.parse(pos.opened_at))
      ? round2(Math.max(0, (Date.parse(peakAt) - Date.parse(pos.opened_at)) / 60000))
      : 0;

    db.run(
      `UPDATE positions
       SET status = 'CLOSED', current_price = ?, exit_price = ?, exit_spot = ?,
           highest_price = ?, lowest_price = ?, mfe_pct = ?, mae_pct = ?, peak_reached_at = ?, time_to_mfe_min = ?,
           exit_reason = ?, exit_event = ?, exit_order_id = ?, unrealized_pnl = 0, realized_pnl = ?,
           fees = ?, closed_at = ?, updated_at = ?
       WHERE id = ?`,
      [
        exitPrice, exitPrice, exitSpot,
        finalHighest, finalLowest, mfePct, maePct, peakAt, timeToMfeMin,
        reason, eventType, orderRes.order_id, realizedPnl, totalFees, now, now, pos.id,
      ]
    );

    const executionDiagnostics = exitDiagnostics ? {
      ...exitDiagnostics,
      referencePrice: refPrice,
      fillPrice: exitPrice,
      fillDelta: round2(exitPrice - refPrice),
      totalFees,
      orderId: orderRes.order_id || null,
      orderStatus: orderRes.status || 'UNKNOWN',
    } : null;
    const payload = {
      ...(eventPayload && typeof eventPayload === 'object' ? eventPayload : {}),
      ...(executionDiagnostics ? { exitDiagnostics: executionDiagnostics } : {}),
    };
    const bidText = Number(executionDiagnostics?.bid) > 0
      ? `₹${Number(executionDiagnostics.bid).toFixed(2)}`
      : 'n/a';
    const askText = Number(executionDiagnostics?.ask) > 0
      ? `₹${Number(executionDiagnostics.ask).toFixed(2)}`
      : 'n/a';
    const executableQuoteText = Number(executionDiagnostics?.executableCloseQuote) > 0
      ? `₹${Number(executionDiagnostics.executableCloseQuote).toFixed(2)}`
      : 'n/a';
    const executableGiveback = executionDiagnostics?.executablePnlGivebackPct;
    const executableGivebackText = executableGiveback !== null
      && executableGiveback !== undefined
      && Number.isFinite(Number(executableGiveback))
      ? `, executable giveback ${Number(executionDiagnostics.executablePnlGivebackPct).toFixed(1)}%`
      : '';
    const diagnosticSummary = executionDiagnostics
      ? ` | Trigger ₹${Number(executionDiagnostics.markLtp || refPrice).toFixed(2)}`
        + ` (bid ${bidText}, ask ${askText}, exit quote ${executableQuoteText}, server age ${executionDiagnostics.quoteAgeMs ?? 'n/a'}ms${executableGivebackText})`
        + ` → fill ₹${exitPrice.toFixed(2)} (Δ ₹${executionDiagnostics.fillDelta.toFixed(2)})`
      : '';
    logTradeEvent(userId, {
      configId: pos.config_id,
      positionId: pos.id,
      mode: pos.mode,
      eventType,
      message: `Closed ${pos.mode.toUpperCase()} (${orderRes.broker || closeBroker}) ${isShort ? '[SHORT] ' : ''}${pos.contract_symbol} @ ₹${exitPrice.toFixed(2)} | PnL ${realizedPnl >= 0 ? '+' : ''}₹${realizedPnl.toFixed(2)} | MFE ${mfePct >= 0 ? '+' : ''}${mfePct}% / MAE ${maePct}%${diagnosticSummary} (${reason})`,
      payload: Object.keys(payload).length ? payload : null,
    });

    recordPnlSnapshot(userId, pos.mode, `CLOSE ${pos.contract_symbol} (${realizedPnl >= 0 ? '+' : ''}₹${realizedPnl.toFixed(0)})`, now);
    syncWsSubscriptions();
    return db.get('SELECT * FROM positions WHERE id = ?', [pos.id]);
  } finally {
    closingPositionIds.delete(positionId);
  }
}

async function openSpreadPosition(pythonBin, { userId, configId = null, mode = 'paper', evalRes = null, overrideSpot = null, liveSpot = null, customReason = null, customTs = null } = {}) {
  const cfg = configId
    ? db.get('SELECT * FROM auto_configs WHERE id = ? AND user_id = ?', [configId, userId])
    : ensureDefaultConfig(userId);
  if (!cfg) throw new Error('Automation config not found.');

  const cleanMode = mode === 'live' ? 'live' : 'paper';
  const entitlements = getUserEntitlements(userId);
  if (cleanMode === 'live' && !entitlements?.canLiveTrade) {
    const err = new Error('Live trading has not been enabled for your account yet. Ask an Admin to grant Live Broker access (Paper trading is always available).');
    err.statusCode = 403;
    throw err;
  }

  if (cfg.kill_switch) {
    throw new Error('Kill switch is active for this strategy. Reset kill switch before opening new spreads.');
  }

  assertNotPreOpen(userId, cfg.id, cleanMode, customTs);

  if (cfg.enforce_square_off && !customTs && isPastSquareOffIst(cfg.square_off_hhmm)) {
    const msg = `Risk block: past intraday square-off time (${cfg.square_off_hhmm} IST).`;
    logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'RISK_BLOCK', message: msg });
    throw new Error(msg);
  }

  const isPaperArena = cleanMode === 'paper' && Boolean(cfg.arena_tag);
  const scopeConfigId = isPaperArena ? cfg.id : null;

  const maxTrades = Number(cfg.max_trades_per_session ?? 8);
  const tradesToday = getTodayTradeCount(userId, cleanMode, scopeConfigId);
  if (maxTrades > 0 && tradesToday >= maxTrades && !customTs) {
    const msg = `Risk block: reached max trades per session (${tradesToday}/${maxTrades}).`;
    logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'RISK_BLOCK', message: msg });
    throw new Error(msg);
  }

  const openGroupRow = isPaperArena
    ? db.get(
      `SELECT COUNT(DISTINCT COALESCE(spread_group_id, id)) AS cnt FROM positions WHERE user_id = ? AND mode = ? AND config_id = ? AND status = 'OPEN'`,
      [userId, cleanMode, cfg.id]
    )
    : db.get(
      `SELECT COUNT(DISTINCT COALESCE(spread_group_id, id)) AS cnt FROM positions WHERE user_id = ? AND mode = ? AND status = 'OPEN'`,
      [userId, cleanMode]
    );
  const openCount = Number(openGroupRow?.cnt || 0);
  const planLimit = cleanMode === 'live' ? entitlements.limits.maxOpenLivePositions : entitlements.limits.maxOpenPaperPositions;
  const maxAllowed = isPaperArena
    ? Math.max(1, Number(cfg.max_open_positions))
    : Math.min(Number(cfg.max_open_positions), Math.max(1, planLimit));
  if (openCount >= maxAllowed) {
    const msg = `Risk block: max open ${cleanMode} positions/spreads reached (${openCount}/${maxAllowed}).`;
    logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'RISK_BLOCK', message: msg });
    throw new Error(msg);
  }

  const dailyRiskPnl = getDailyRiskPnl(userId, cleanMode, scopeConfigId);
  const dailyLossCheck = customTs
    ? { realized: dailyRiskPnl.realized, open: 0, total: dailyRiskPnl.realized, includeOpen: false }
    : dailyRiskPnl;
  const dailyLossBlock = getDailyLossBlockMessage(dailyLossCheck, cfg.max_daily_loss);
  if (dailyLossBlock) {
    const msg = dailyLossBlock;
    logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'RISK_BLOCK', message: msg });
    throw new Error(msg);
  }
  const todayRealized = dailyRiskPnl.realized;
  const maxDailyProfitGoal = Number(cfg.max_daily_profit || 0);
  if (maxDailyProfitGoal > 0 && todayRealized >= maxDailyProfitGoal) {
    const msg = `Daily profit goal reached (₹${todayRealized.toFixed(2)} >= ₹${maxDailyProfitGoal.toFixed(2)}); pausing new ${cleanMode} spread entries.`;
    logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'PROFIT_GOAL_PAUSED', message: msg });
    throw new Error(msg);
  }

  let liveOrderBroker = null;
  let liveOrderCreds = null;
  let liveOrderEnv = build5PaisaChildEnv(null, { allowHostEnv: false });
  if (cleanMode === 'live') {
    const requestedBroker = cfg.execution_broker || getUserExecutionBroker(userId);
    const liveCtx = resolveUserLiveOrderContext(userId, requestedBroker);
    if (!liveCtx.creds) {
      throw new Error(`Link your ${liveCtx.broker.toUpperCase()} broker credentials in Account → My Broker before live trading.`);
    }
    liveOrderBroker = liveCtx.broker;
    liveOrderCreds = liveCtx.creds;
    liveOrderEnv = liveCtx.env;
  }

  let sigRes = evalRes;
  if (!sigRes) {
    sigRes = await evaluateConfig(pythonBin, userId, cfg.id, { overrideSpot, liveSpot });
  }
  if (cleanMode === 'live') {
    const simBlockMsg = getLiveSimulatedDataBlockReason(sigRes, cfg);
    if (simBlockMsg) {
      logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'DATA_SOURCE_BLOCK', message: simBlockMsg });
      throw new Error(simBlockMsg);
    }
  }
  const plan = sigRes?.recommended_spread;
  if (!plan || !plan.passed || !Array.isArray(plan.legs) || plan.legs.length < 2) {
    const errMsg = plan?.reason || sigRes?.reason || 'No valid hedged option spread plan available.';
    logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'RISK_BLOCK', message: errMsg });
    throw new Error(errMsg);
  }

  const maxDailyLoss = Number(cfg.max_daily_loss || 0);
  if (maxDailyLoss > 0 && Number(plan.max_loss_rs || 0) > maxDailyLoss) {
    const msg = `Risk block: spread max defined loss (₹${Number(plan.max_loss_rs).toFixed(0)}) exceeds max daily loss limit (₹${maxDailyLoss.toFixed(0)}). Reduce lots or wing width.`;
    logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'RISK_BLOCK', message: msg });
    throw new Error(msg);
  }

  const spreadPnl = computePnlSummary(userId, cleanMode);
  const spreadEquity = spreadPnl.equity > 1000 ? spreadPnl.equity : CONFIG.paperInitialCapital;
  const spreadRiskGate = evaluatePreTradeRiskGate({
    userId,
    cfg,
    mode: cleanMode,
    scopeConfigId,
    candidateRiskRs: Math.max(0, Number(plan.max_loss_rs || 0)),
    equity: spreadEquity,
  });
  if (!spreadRiskGate.ok) {
    logTradeEvent(userId, { configId: cfg.id, mode: cleanMode, eventType: 'RISK_BLOCK', message: spreadRiskGate.summary });
    throw new Error(spreadRiskGate.summary);
  }

  const effectiveLots = Math.max(1, Number(plan.lots || cfg.lots || 1));
  const effectiveLotSize = Math.max(1, Number(plan.lot_size || cfg.lot_size || 65));
  const quantity = Math.max(1, Number(plan.quantity || (effectiveLots * effectiveLotSize)));

  // Enforce SEBI Hedge-First ordering: BUY protective hedge wings strictly BEFORE SELL short legs!
  const orderedLegs = [...plan.legs].sort((a, b) => {
    const aIsHedge = String(a.leg_role || '').toUpperCase() === 'HEDGE_LEG' || String(a.side || '').toUpperCase() === 'BUY';
    const bIsHedge = String(b.leg_role || '').toUpperCase() === 'HEDGE_LEG' || String(b.side || '').toUpperCase() === 'BUY';
    if (aIsHedge !== bIsHedge) return aIsHedge ? -1 : 1;
    return Number(a.order_seq || 0) - Number(b.order_seq || 0);
  });

  const filledLegs = [];
  const executionBroker = cleanMode === 'live' ? liveOrderBroker : 'paper';

  for (const leg of orderedLegs) {
    const legSide = String(leg.side || 'BUY').toUpperCase() === 'SELL' ? 'SELL' : 'BUY';
    let orderRes = null;
    try {
      orderRes = await runAutoTrader(pythonBin, {
        action: 'open_order',
        side: legSide,
        mode: cleanMode,
        broker: executionBroker,
        symbol: cfg.symbol,
        option_type: leg.option_type,
        strike: Number(leg.strike),
        expiry: leg.expiry,
        lots: effectiveLots,
        lot_size: effectiveLotSize,
        quantity,
        price: Number(leg.ltp),
        client_order_id: generateId('ord'),
        broker_credentials: cleanMode === 'live' ? liveOrderCreds : null,
      }, 45000, { env: cleanMode === 'live' ? liveOrderEnv : build5PaisaChildEnv(null, { allowHostEnv: false }) });
    } catch (err) {
      orderRes = { ok: false, error: err.message };
    }

    if (!orderRes || !orderRes.ok) {
      // Atomic rollback of any already-filled legs in SEBI Short-First order (never leave a naked short or orphan wing!)
      const rollbackQueue = [...filledLegs].sort((a, b) => {
        const aShort = a.side === 'SELL';
        const bShort = b.side === 'SELL';
        if (aShort !== bShort) return aShort ? -1 : 1;
        return 0;
      });

      const rollbackNotes = [];
      const failedRollbacks = [];
      for (const filled of rollbackQueue) {
        try {
          const closeSide = filled.side === 'SELL' ? 'BUY' : 'SELL';
          const rbRes = await runAutoTrader(pythonBin, {
            action: 'close_order',
            side: closeSide,
            mode: cleanMode,
            broker: executionBroker,
            symbol: cfg.symbol,
            option_type: filled.leg.option_type,
            strike: Number(filled.leg.strike),
            expiry: filled.leg.expiry,
            lots: effectiveLots,
            lot_size: effectiveLotSize,
            quantity,
            price: Number(filled.orderRes.fill_price || filled.leg.ltp),
            broker_credentials: cleanMode === 'live' ? liveOrderCreds : null,
          }, 45000, { env: cleanMode === 'live' ? liveOrderEnv : build5PaisaChildEnv(null, { allowHostEnv: false }) });
          rollbackNotes.push(`${filled.leg.contract_symbol}:${rbRes.ok ? 'ROLLED_BACK' : rbRes.error}`);
          if (!rbRes.ok) failedRollbacks.push(`${filled.leg.contract_symbol}: ${rbRes.error || 'rollback rejected'}`);
        } catch (rbErr) {
          rollbackNotes.push(`${filled.leg.contract_symbol}:ERR(${rbErr.message})`);
          failedRollbacks.push(`${filled.leg.contract_symbol}: ${rbErr.message}`);
        }
      }
      const errDetail = orderRes?.error || `Leg ${legSide} ${leg.contract_symbol} failed`;
      logTradeEvent(userId, {
        configId: cfg.id,
        mode: cleanMode,
        eventType: failedRollbacks.length ? 'NEEDS_RECONCILIATION' : 'SPREAD_ROLLBACK',
        message: `Spread leg failed (${legSide} ${leg.contract_symbol}): ${errDetail}${rollbackNotes.length ? ` | Rollback: ${rollbackNotes.join(', ')}` : ''}`,
      });
      if (failedRollbacks.length) {
        recordReconciliationAlert(userId, {
          configId: cfg.id,
          mode: cleanMode,
          severity: 'CRITICAL',
          summary: `Spread rollback incomplete — check broker positions immediately (${failedRollbacks.join('; ')})`,
          detail: {
            failedLeg: `${legSide} ${leg.contract_symbol}`,
            error: errDetail,
            rollbackFailures: failedRollbacks,
            rollbackAttempts: rollbackNotes,
          },
        });
      }
      throw new Error(`Spread execution aborted: ${errDetail}`);
    }

    if (cleanMode === 'live' && orderRes.status !== 'FILLED') {
      recordReconciliationAlert(userId, {
        configId: cfg.id,
        mode: cleanMode,
        severity: 'HIGH',
        summary: `Broker fill not confirmed for spread leg ${leg.contract_symbol}; verify order ${orderRes.order_id || 'status'}.`,
        detail: { orderId: orderRes.order_id || null, status: orderRes.status || 'SUBMITTED', contract: leg.contract_symbol },
      });
    }
    filledLegs.push({ leg, side: legSide, orderRes });
  }

  const now = customTs || new Date().toISOString();
  const spreadGroupId = generateId('spr');
  const spreadType = String(plan.spread_type || 'CREDIT_SPREAD').toUpperCase();
  const reason = customReason || sigRes.reason || `${spreadType} spread entry`;

  const shortCreditSum = filledLegs
    .filter((f) => f.side === 'SELL')
    .reduce((s, f) => s + Number(f.orderRes.fill_price || f.leg.ltp || 0), 0);
  const hedgeDebitSum = filledLegs
    .filter((f) => f.side === 'BUY')
    .reduce((s, f) => s + Number(f.orderRes.fill_price || f.leg.ltp || 0), 0);
  const actualNetCredit = round2(Math.max(0.05, shortCreditSum - hedgeDebitSum));
  const wingWidthPts = Number(plan.wing_width_pts || cfg.spread_wing_width_pts || 200);
  const actualMaxLossCap = round2(Math.max(0, (wingWidthPts - actualNetCredit) * quantity));
  const profitTargetPct = Number(cfg.spread_profit_target_pct ?? 55);
  const slCreditMult = Number(cfg.spread_sl_credit_mult ?? 1.5);

  const baseEntryCtx = {
    regime: sigRes.regime?.regime || 'UNKNOWN',
    vol_pct: Number(sigRes.regime?.vol_pct ?? 1.0),
    adx_14: Number(sigRes.regime?.adx_14 ?? 20),
    direction: sigRes.direction || 'NEUTRAL',
    signal_score: Number(sigRes.signal_score ?? 0),
    signal_kind: sigRes.signal_kind || spreadType,
    strategy_mode: sigRes.strategy_mode || cfg.strategy_mode || 'CREDIT_SPREAD',
    spread_group_id: spreadGroupId,
    spread_type: spreadType,
    wing_width_pts: wingWidthPts,
    net_credit: actualNetCredit,
    max_loss_cap: actualMaxLossCap,
    kalman_direction: sigRes.kalman?.direction || null,
    kalman_z_slope: sigRes.kalman?.z_slope ?? null,
  };

  const insertedIds = [];
  db.transaction(() => {
    for (const f of filledLegs) {
      const posId = generateId('pos');
      const fillPrice = Number(f.orderRes.fill_price);
      const fees = Number(f.orderRes.fees || 0);
      const isShort = f.side === 'SELL';
      const legRole = String(f.leg.leg_role || (isShort ? 'SHORT_LEG' : 'HEDGE_LEG')).toUpperCase();
      // Informational per-leg SL/TGT reference (actual spread exits run on combined MTM via evaluateSpreadGroupExits)
      const refSl = isShort
        ? round2(fillPrice * (1 + slCreditMult))
        : 0.05;
      const refTgt = isShort
        ? round2(Math.max(0.05, fillPrice * (1 - profitTargetPct / 100)))
        : round2(fillPrice * 3);
      const optionScripCode = Number(f.leg.scrip_code) > 0 ? Math.trunc(Number(f.leg.scrip_code)) : null;
      const legCtx = {
        ...baseEntryCtx,
        leg_role: legRole,
        leg_side: f.side,
        option_delta: f.leg.delta ?? null,
        option_iv_pct: f.leg.iv_pct ?? null,
        option_ltp_source: f.leg.ltp_source || null,
      };

      db.run(
        `INSERT INTO positions (
          id, user_id, config_id, mode, broker, symbol, option_type, strike, expiry,
          contract_symbol, option_scrip_code, side, lots, lot_size, quantity, entry_spot, entry_price,
          current_price, stop_loss_price, target_price, highest_price, lowest_price, mfe_pct, mae_pct, peak_reached_at, status,
          entry_reason, entry_context_json, broker_order_id, unrealized_pnl, realized_pnl, fees,
          spread_group_id, spread_type, leg_role, net_credit, max_loss_cap, opened_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, 'OPEN', ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?)`,
        [
          posId, userId, cfg.id, cleanMode, f.orderRes.broker || executionBroker, cfg.symbol, f.leg.option_type,
          Number(f.leg.strike), f.leg.expiry, f.leg.contract_symbol, optionScripCode, f.side, effectiveLots,
          effectiveLotSize, quantity, Number(sigRes.spot || 0), fillPrice,
          fillPrice, refSl, refTgt, fillPrice, fillPrice, now, reason, JSON.stringify(legCtx), f.orderRes.order_id, -fees, fees,
          spreadGroupId, spreadType, legRole, actualNetCredit, actualMaxLossCap, now, now,
        ]
      );
      insertedIds.push(posId);
    }

    db.run(
      'UPDATE auto_configs SET last_signal = ?, smoothed_resistance = ?, tested_resistance = 0, last_run_at = ?, updated_at = ? WHERE id = ?',
      [JSON.stringify(sigRes), sigRes.smoothed_resistance ?? null, now, now, cfg.id]
    );
  });

  const legSummary = filledLegs
    .map((f) => `${f.side} ${f.leg.strike} ${f.leg.option_type} @ ₹${Number(f.orderRes.fill_price).toFixed(2)}`)
    .join(' | ');
  logTradeEvent(userId, {
    configId: cfg.id,
    positionId: insertedIds[0] || null,
    mode: cleanMode,
    eventType: 'SPREAD_OPEN',
    message: `Opened ${cleanMode.toUpperCase()} ${spreadType} [${spreadGroupId}] (SEBI Hedge-First): ${legSummary} | Net Credit ₹${actualNetCredit.toFixed(2)}/sh (Max Profit ₹${round2(actualNetCredit * quantity).toFixed(0)} · Max Risk ₹${actualMaxLossCap.toFixed(0)})`,
    payload: { spreadGroupId, spreadType, netCredit: actualNetCredit, maxLossCap: actualMaxLossCap, legs: filledLegs.map((f) => ({ side: f.side, contract: f.leg.contract_symbol, fill: f.orderRes.fill_price, orderId: f.orderRes.order_id })) },
  });

  recordPnlSnapshot(userId, cleanMode, `SPREAD OPEN ${spreadType} (+₹${actualNetCredit.toFixed(1)} cr)`, now);
  syncWsSubscriptions();

  const legs = db.all('SELECT * FROM positions WHERE spread_group_id = ? ORDER BY side ASC, strike ASC', [spreadGroupId]);
  return {
    spreadGroupId,
    spreadType,
    netCredit: actualNetCredit,
    maxLossCap: actualMaxLossCap,
    quantity,
    legs,
  };
}

async function closeSpreadSidePair(pythonBin, { userId, spreadGroupId, optionType, reason = 'Iron Condor single-side defense', eventType = 'IC_DEFENSE', customTs = null, exitSpotOverride = null } = {}) {
  const cleanOpt = String(optionType || '').toUpperCase();
  if (!['CE', 'PE'].includes(cleanOpt)) {
    throw new Error('optionType must be CE or PE for closeSpreadSidePair.');
  }
  const lockKey = `${spreadGroupId}:${cleanOpt}`;
  if (closingSpreadGroupIds.has(spreadGroupId) || closingSpreadGroupIds.has(lockKey)) {
    return { spreadGroupId, optionType: cleanOpt, closedCount: 0, combinedPnl: 0, legs: [], skipped: true };
  }
  closingSpreadGroupIds.add(lockKey);
  try {
    const openLegs = db.all(
      `SELECT * FROM positions WHERE user_id = ? AND spread_group_id = ? AND option_type = ? AND status = 'OPEN'`,
      [userId, spreadGroupId, cleanOpt]
    );
    if (!openLegs.length) {
      return { spreadGroupId, optionType: cleanOpt, closedCount: 0, combinedPnl: 0, legs: [] };
    }

    // SEBI Short-First exit order: BUY-to-close SELL short leg strictly BEFORE selling BUY hedge leg!
    const ordered = [...openLegs].sort((a, b) => {
      const aShort = String(a.side || '').toUpperCase() === 'SELL';
      const bShort = String(b.side || '').toUpperCase() === 'SELL';
      if (aShort !== bShort) return aShort ? -1 : 1;
      return 0;
    });

    const closedLegs = [];
    const errors = [];
    for (const leg of ordered) {
      if (closingPositionIds.has(leg.id)) continue;
      try {
        const closed = await closePosition(pythonBin, {
          userId,
          positionId: leg.id,
          exitSpotOverride,
          reason,
          eventType,
          customTs,
        });
        closedLegs.push(closed);
      } catch (err) {
        errors.push({ positionId: leg.id, contract: leg.contract_symbol, error: err.message });
      }
    }

    const combinedPnl = round2(closedLegs.reduce((s, l) => s + Number(l.realized_pnl || 0), 0));
    const mode = openLegs[0].mode || 'paper';
    logTradeEvent(userId, {
      configId: openLegs[0].config_id,
      positionId: closedLegs[0]?.id || null,
      mode,
      eventType,
      message: `${eventType} [${spreadGroupId}] closed ${cleanOpt} side (${closedLegs.length} legs, Short-First) | Side PnL ${combinedPnl >= 0 ? '+' : ''}₹${combinedPnl.toFixed(2)} | ${reason}`,
    });

    return {
      spreadGroupId,
      optionType: cleanOpt,
      mode,
      closedCount: closedLegs.length,
      combinedPnl,
      legs: closedLegs,
      errors,
    };
  } finally {
    closingSpreadGroupIds.delete(lockKey);
  }
}

async function closeSpreadGroup(pythonBin, { userId, spreadGroupId, reason = 'Manual spread close', eventType = 'SPREAD_CLOSE', customTs = null, exitSpotOverride = null } = {}) {
  if (!spreadGroupId) throw new Error('spreadGroupId is required.');
  if (closingSpreadGroupIds.has(spreadGroupId)) {
    throw new Error('Spread close already in progress.');
  }
  closingSpreadGroupIds.add(spreadGroupId);
  try {
    const openLegs = db.all(
      `SELECT * FROM positions WHERE user_id = ? AND spread_group_id = ? AND status = 'OPEN'`,
      [userId, spreadGroupId]
    );
    if (!openLegs.length) {
      throw new Error('No open legs found for this spread.');
    }

    // SEBI Short-First exit order: close ALL SELL (SHORT_LEG) positions BEFORE closing BUY (HEDGE_LEG) wings!
    const ordered = [...openLegs].sort((a, b) => {
      const aShort = String(a.side || '').toUpperCase() === 'SELL';
      const bShort = String(b.side || '').toUpperCase() === 'SELL';
      if (aShort !== bShort) return aShort ? -1 : 1;
      return 0;
    });

    const closedLegs = [];
    const errors = [];
    for (const leg of ordered) {
      if (closingPositionIds.has(leg.id)) continue;
      try {
        const closed = await closePosition(pythonBin, {
          userId,
          positionId: leg.id,
          exitSpotOverride,
          reason,
          eventType,
          customTs,
        });
        closedLegs.push(closed);
      } catch (err) {
        errors.push({ positionId: leg.id, contract: leg.contract_symbol, error: err.message });
      }
    }

    const combinedPnl = round2(closedLegs.reduce((s, l) => s + Number(l.realized_pnl || 0), 0));
    const mode = openLegs[0].mode || 'paper';
    const spreadType = openLegs[0].spread_type || 'CREDIT_SPREAD';

    logTradeEvent(userId, {
      configId: openLegs[0].config_id,
      positionId: closedLegs[0]?.id || null,
      mode,
      eventType,
      message: `Closed ${mode.toUpperCase()} ${spreadType} [${spreadGroupId}] (${closedLegs.length} legs, Short-First) | Combined PnL ${combinedPnl >= 0 ? '+' : ''}₹${combinedPnl.toFixed(2)} (${reason})`,
    });

    return {
      spreadGroupId,
      spreadType,
      mode,
      closedCount: closedLegs.length,
      combinedPnl,
      legs: closedLegs,
      errors,
    };
  } finally {
    closingSpreadGroupIds.delete(spreadGroupId);
  }
}

async function evaluateSpreadGroupExits(pythonBin, spreadGroupId, { baseSpot = null, now = null, customTs = null, source = 'mtm' } = {}) {
  if (!spreadGroupId || closingSpreadGroupIds.has(spreadGroupId)) {
    return { action: 'NONE' };
  }
  const legs = db.all(
    `SELECT * FROM positions WHERE spread_group_id = ? AND status = 'OPEN'`,
    [spreadGroupId]
  );
  if (!legs.length) return { action: 'NONE' };

  const userId = legs[0].user_id;
  const cfg = legs[0].config_id ? db.get('SELECT * FROM auto_configs WHERE id = ?', [legs[0].config_id]) : null;
  const nowIso = now || customTs || new Date().toISOString();
  const tag = source === 'ws' ? '[WS] ' : '';

  const combinedPnl = round2(legs.reduce((s, l) => s + Number(l.unrealized_pnl || 0), 0));
  const qty = Math.max(1, Number(legs[0].quantity || 65));
  const spreadType = String(legs[0].spread_type || 'CREDIT_SPREAD').toUpperCase();
  const openShortEntrySum = legs.filter((l) => String(l.side).toUpperCase() === 'SELL').reduce((s, l) => s + Number(l.entry_price || 0), 0);
  const openHedgeEntrySum = legs.filter((l) => String(l.side).toUpperCase() === 'BUY').reduce((s, l) => s + Number(l.entry_price || 0), 0);
  const activeNetCredit = Math.max(0.05, openShortEntrySum - openHedgeEntrySum || Number(legs[0].net_credit || 0));
  const maxCreditRs = round2(activeNetCredit * qty);
  const profitTargetPct = Number(cfg?.spread_profit_target_pct ?? 55);
  const slCreditMult = Number(cfg?.spread_sl_credit_mult ?? 1.5);
  const targetProfitRs = round2(maxCreditRs * (profitTargetPct / 100));
  const maxLossCap = Number(legs[0].max_loss_cap || 0);
  const slLossRs = round2(maxLossCap > 0 ? Math.min(maxLossCap, maxCreditRs * slCreditMult) : (maxCreditRs * slCreditMult));

  const heldSec = (Date.parse(nowIso) - Date.parse(legs[0].opened_at)) / 1000;
  const minHoldSec = Number(cfg?.min_hold_sec ?? 45);
  const boBufPts = Number(cfg?.breakout_buffer_pts ?? 15);

  if (cfg && cfg.enforce_square_off && !customTs && isPastSquareOffIst(cfg.square_off_hhmm)) {
    const res = await closeSpreadGroup(pythonBin, {
      userId,
      spreadGroupId,
      reason: `${tag}Auto square-off (${cfg.square_off_hhmm} IST)`,
      eventType: 'SQUARE_OFF',
      customTs: nowIso,
      exitSpotOverride: baseSpot,
    });
    return { action: 'CLOSED_SPREAD', eventType: 'SQUARE_OFF', result: res };
  }

  if (targetProfitRs > 0 && combinedPnl >= targetProfitRs) {
    const res = await closeSpreadGroup(pythonBin, {
      userId,
      spreadGroupId,
      reason: `${tag}Spread profit target hit (+₹${combinedPnl.toFixed(0)} >= +₹${targetProfitRs.toFixed(0)}, ${profitTargetPct}% of max credit)`,
      eventType: 'SPREAD_TARGET',
      customTs: nowIso,
      exitSpotOverride: baseSpot,
    });
    return { action: 'CLOSED_SPREAD', eventType: 'SPREAD_TARGET', result: res };
  }

  if (slLossRs > 0 && combinedPnl <= -slLossRs) {
    const res = await closeSpreadGroup(pythonBin, {
      userId,
      spreadGroupId,
      reason: `${tag}Spread SL hit (₹${combinedPnl.toFixed(0)} <= -₹${slLossRs.toFixed(0)}, ${slCreditMult}x credit)`,
      eventType: 'SPREAD_SL',
      customTs: nowIso,
      exitSpotOverride: baseSpot,
    });
    return { action: 'CLOSED_SPREAD', eventType: 'SPREAD_SL', result: res };
  }

  if (cfg && Number(cfg.max_hold_minutes || 0) >= 1 && heldSec >= Number(cfg.max_hold_minutes) * 60) {
    const res = await closeSpreadGroup(pythonBin, {
      userId,
      spreadGroupId,
      reason: `${tag}Max hold time reached (${cfg.max_hold_minutes}m elapsed)`,
      eventType: 'TIME_STOP',
      customTs: nowIso,
      exitSpotOverride: baseSpot,
    });
    return { action: 'CLOSED_SPREAD', eventType: 'TIME_STOP', result: res };
  }

  if (Number.isFinite(Number(baseSpot)) && Number(baseSpot) > 0 && (Boolean(customTs) || heldSec >= minHoldSec)) {
    const spotNum = Number(baseSpot);
    const shortCe = legs.find((l) => String(l.side).toUpperCase() === 'SELL' && l.option_type === 'CE');
    const shortPe = legs.find((l) => String(l.side).toUpperCase() === 'SELL' && l.option_type === 'PE');

    if (spreadType.startsWith('IRON_CONDOR') && shortCe && shortPe) {
      if (spotNum >= Number(shortCe.strike) + boBufPts) {
        const res = await closeSpreadSidePair(pythonBin, {
          userId,
          spreadGroupId,
          optionType: 'CE',
          reason: `${tag}Iron Condor CE short strike breached (spot ${spotNum.toFixed(1)} >= ${shortCe.strike} + ${boBufPts}); keeping unchallenged PE wing open`,
          eventType: 'IC_DEFENSE',
          customTs: nowIso,
          exitSpotOverride: spotNum,
        });
        return { action: 'DEFENDED_SIDE', optionType: 'CE', eventType: 'IC_DEFENSE', result: res };
      }
      if (spotNum <= Number(shortPe.strike) - boBufPts) {
        const res = await closeSpreadSidePair(pythonBin, {
          userId,
          spreadGroupId,
          optionType: 'PE',
          reason: `${tag}Iron Condor PE short strike breached (spot ${spotNum.toFixed(1)} <= ${shortPe.strike} - ${boBufPts}); keeping unchallenged CE wing open`,
          eventType: 'IC_DEFENSE',
          customTs: nowIso,
          exitSpotOverride: spotNum,
        });
        return { action: 'DEFENDED_SIDE', optionType: 'PE', eventType: 'IC_DEFENSE', result: res };
      }
    } else {
      if (shortCe && spotNum >= Number(shortCe.strike) + boBufPts) {
        const res = await closeSpreadGroup(pythonBin, {
          userId,
          spreadGroupId,
          reason: `${tag}Short CE strike breached (spot ${spotNum.toFixed(1)} >= ${shortCe.strike} + ${boBufPts})`,
          eventType: 'SPREAD_BREACH',
          customTs: nowIso,
          exitSpotOverride: spotNum,
        });
        return { action: 'CLOSED_SPREAD', eventType: 'SPREAD_BREACH', result: res };
      }
      if (shortPe && spotNum <= Number(shortPe.strike) - boBufPts) {
        const res = await closeSpreadGroup(pythonBin, {
          userId,
          spreadGroupId,
          reason: `${tag}Short PE strike breached (spot ${spotNum.toFixed(1)} <= ${shortPe.strike} - ${boBufPts})`,
          eventType: 'SPREAD_BREACH',
          customTs: nowIso,
          exitSpotOverride: spotNum,
        });
        return { action: 'CLOSED_SPREAD', eventType: 'SPREAD_BREACH', result: res };
      }
    }
  }

  return { action: 'HOLD', combinedPnl, targetProfitRs, slLossRs };
}

async function applyPositionPriceUpdateAndCheckExits(pythonBin, pos, cfg, {
  ltp,
  bid = null,
  ask = null,
  quoteReceivedAt = null,
  quoteTickTimestamp = null,
  baseSpot,
  now,
  customTs = null,
  source = 'mtm',
}) {
  if (!pos || pos.status !== 'OPEN') return { closedPos: null, updatedPos: null };
  if (closingPositionIds.has(pos.id)) return { closedPos: null, updatedPos: null };
  const liveRow = db.get(`SELECT status FROM positions WHERE id = ?`, [pos.id]);
  if (!liveRow || liveRow.status !== 'OPEN') return { closedPos: null, updatedPos: null };

  const userId = pos.user_id;
  const mode = pos.mode;
  const isShort = String(pos.side || 'BUY').toUpperCase() === 'SELL';
  const parsedQuoteTime = Date.parse(quoteReceivedAt || '');
  const quoteAgeMs = Number.isFinite(parsedQuoteTime)
    ? Math.max(0, Date.now() - parsedQuoteTime)
    : null;
  const executableCloseQuote = Number(isShort ? ask : bid);
  const entryPx = Number(pos.entry_price);
  const prevHighest = Number(pos.highest_price || entryPx);
  const highest = Math.max(prevHighest, ltp);
  const prevLowest = pos.lowest_price !== null && pos.lowest_price !== undefined ? Number(pos.lowest_price) : entryPx;
  const lowest = Math.min(prevLowest, ltp);
  const peakReachedAt = isShort
    ? (ltp < prevLowest ? now : (pos.peak_reached_at || pos.opened_at || now))
    : (ltp > prevHighest ? now : (pos.peak_reached_at || pos.opened_at || now));
  const mfePct = isShort
    ? round2(((entryPx - lowest) / Math.max(0.01, entryPx)) * 100)
    : round2(((highest - entryPx) / Math.max(0.01, entryPx)) * 100);
  const maePct = isShort
    ? round2(((entryPx - highest) / Math.max(0.01, entryPx)) * 100)
    : round2(((lowest - entryPx) / Math.max(0.01, entryPx)) * 100);

  // Multi-leg option spread legs: update signed leg MTM and delegate exit checks to combined spread-group evaluator
  // (never run single-leg option-buyer SL/Target/ProfitLock on individual spread legs!)
  if (pos.spread_group_id) {
    const legUnrealized = round2(
      (isShort ? (entryPx - ltp) : (ltp - entryPx)) * Number(pos.quantity) - Number(pos.fees || 0)
    );
    db.run(
      `UPDATE positions SET current_price = ?, highest_price = ?, lowest_price = ?, mfe_pct = ?, mae_pct = ?, peak_reached_at = ?, unrealized_pnl = ?, updated_at = ?
       WHERE id = ? AND status = 'OPEN'`,
      [ltp, highest, lowest, mfePct, maePct, peakReachedAt, legUnrealized, now, pos.id]
    );
    const spreadEval = await evaluateSpreadGroupExits(pythonBin, pos.spread_group_id, {
      baseSpot,
      now,
      customTs,
      source,
    });
    if (spreadEval.action === 'CLOSED_SPREAD' || spreadEval.action === 'DEFENDED_SIDE') {
      const closedMatch = spreadEval.result?.legs?.find((l) => l.id === pos.id) || null;
      return {
        closedPos: closedMatch,
        updatedPos: closedMatch ? null : db.get('SELECT * FROM positions WHERE id = ?', [pos.id]),
        spreadAction: spreadEval,
      };
    }
    return { closedPos: null, updatedPos: db.get('SELECT * FROM positions WHERE id = ?', [pos.id]) };
  }

  let stopLoss = Number(pos.stop_loss_price);
  // First-breakout positions use only the points stop/trail and square-off; all other exit rules are skipped.
  const isBreakout = firstBreakout.isFirstBreakout(cfg);
  if (isBreakout) {
    const trailed = round2(highest - firstBreakout.RULES.trailPts);
    if (trailed > stopLoss) {
      stopLoss = trailed;
      const prevLogged = lastLoggedTrailSlByPos.get(pos.id);
      if (!prevLogged || stopLoss - prevLogged.sl >= 1.0) {
        lastLoggedTrailSlByPos.set(pos.id, { sl: stopLoss, runner: false });
        logTradeEvent(userId, {
          configId: pos.config_id,
          positionId: pos.id,
          mode,
          eventType: 'TRAIL_SL',
          message: `Trailed SL up for ${pos.contract_symbol} to ₹${stopLoss.toFixed(2)} (high ₹${highest.toFixed(2)} − ${firstBreakout.RULES.trailPts} pts)`,
        });
      }
    }
  }
  const profitPct = ((ltp - entryPx) / Math.max(0.01, entryPx)) * 100;
  const peakProfitPct = ((highest - entryPx) / Math.max(0.01, entryPx)) * 100;
  let posEntryCtx = null;
  if (cfg?.use_dual_profile_routing && pos.entry_context_json) {
    try { posEntryCtx = JSON.parse(pos.entry_context_json); } catch { posEntryCtx = null; }
  }
  const activeProf = resolveDualProfileForContext(cfg, posEntryCtx);
  const cfgTargetPct = cfg ? (activeProf.active ? activeProf.target_pct : Number(cfg.target_pct || 25)) : 25;
  const cfgTrailPct = cfg ? (activeProf.active ? activeProf.trailing_sl_pct : Number(cfg.trailing_sl_pct || 0)) : 0;
  const trailArmPct = cfg ? cfgTargetPct * 0.5 : 0;

  // Trend-Runner detection: when a single-leg winning trade reaches >=75% of target (min +18%) or target_price
  // and the latest fresh 5m signal confirms an intact aligned trend (EMA9 vs EMA20 or Kalman), trail instead of capping early.
  let runnerActive = false;
  let runnerTrailNote = '';
  const runnerArmPct = Math.max(18, cfgTargetPct * 0.75);
  if (cfg && !isBreakout && (peakProfitPct >= runnerArmPct || ltp >= Number(pos.target_price)) && cfg.last_signal) {
    let lastSig = null;
    try { lastSig = JSON.parse(cfg.last_signal); } catch { lastSig = null; }
    const sigAgeMin = cfg.last_run_at ? (Date.parse(now) - Date.parse(cfg.last_run_at)) / 60000 : 0;
    if (lastSig && Number.isFinite(sigAgeMin) && sigAgeMin <= 15) {
      const sigEma9 = Number(lastSig.ema_9 ?? lastSig.intraday?.ema_9 ?? 0);
      const sigEma20 = Number(lastSig.ema_20 ?? 0);
      const kfDir = String(lastSig.kalman?.direction || '').toUpperCase();
      const spotRef = Number(baseSpot || lastSig.spot || 0);
      if (pos.option_type === 'PE') {
        const emaBearIntact = sigEma9 > 0 && sigEma20 > 0 && sigEma9 < sigEma20 && (spotRef <= 0 || spotRef < sigEma9);
        if ((emaBearIntact || kfDir === 'DOWN') && kfDir !== 'UP') {
          runnerActive = true;
          runnerTrailNote = emaBearIntact ? `EMA9 ${sigEma9.toFixed(0)}<EMA20 ${sigEma20.toFixed(0)}` : `KF DOWN`;
        }
      } else if (pos.option_type === 'CE') {
        const emaBullIntact = sigEma9 > 0 && sigEma20 > 0 && sigEma9 > sigEma20 && (spotRef <= 0 || spotRef > sigEma9);
        if ((emaBullIntact || kfDir === 'UP') && kfDir !== 'DOWN') {
          runnerActive = true;
          runnerTrailNote = emaBullIntact ? `EMA9 ${sigEma9.toFixed(0)}>EMA20 ${sigEma20.toFixed(0)}` : `KF UP`;
        }
      }
    }
  }

  // Profit-activated Stepped Trailing SL with breakeven floor (+1% normally, +10% in Trend-Runner mode).
  // In Trend-Runner mode keep a wider 12-20% trail so minor intraday bounces don't shake out a big trend leg.
  if (cfg && !isBreakout && (cfgTrailPct > 0 || runnerActive) && highest > entryPx && (peakProfitPct >= trailArmPct || runnerActive)) {
    const baseTrailPct = cfgTrailPct > 0 ? cfgTrailPct : 16;
    const effTrailPct = runnerActive
      ? Math.max(12, Math.min(20, baseTrailPct))
      : (peakProfitPct >= (cfgTargetPct * 0.7) ? Math.min(baseTrailPct, 8) : baseTrailPct);
    const floorMult = runnerActive ? 1.10 : 1.01;
    const breakevenFloor = round2(entryPx * floorMult);
    const trailed = Math.max(breakevenFloor, round2(highest * (1 - effTrailPct / 100)));
    if (trailed > stopLoss) {
      stopLoss = trailed;
      const prevLogged = lastLoggedTrailSlByPos.get(pos.id);
      const runnerJustArmed = Boolean(runnerActive && !prevLogged?.runner);
      const movedEnough = !prevLogged || (stopLoss - prevLogged.sl) >= 1.0;
      if (runnerJustArmed || movedEnough) {
        lastLoggedTrailSlByPos.set(pos.id, { sl: stopLoss, runner: Boolean(runnerActive) });
        logTradeEvent(userId, {
          configId: pos.config_id,
          positionId: pos.id,
          mode,
          eventType: 'TRAIL_SL',
          message: `${source === 'ws' ? '[WS] ' : ''}${runnerActive ? '[RUNNER] ' : ''}Trailed SL up for ${pos.contract_symbol} to ₹${stopLoss.toFixed(2)} (high ₹${highest.toFixed(2)}, peak +${peakProfitPct.toFixed(1)}%, trail ${effTrailPct}%${runnerTrailNote ? `, ${runnerTrailNote}` : ''})`,
        });
      }
    }
  }

  const unrealized = round2((ltp - entryPx) * Number(pos.quantity) - Number(pos.fees || 0));
  const peakPnl = round2((highest - entryPx) * Number(pos.quantity) - Number(pos.fees || 0));
  const profitLockArmPct = cfg ? Math.min(10, Math.max(4, cfgTargetPct * 0.4)) : 10;
  const heldSec = (Date.parse(now) - Date.parse(pos.opened_at)) / 1000;
  const pnlDropLimitPct = cfg ? (activeProf.active ? activeProf.pnl_drop_exit_pct : Number(cfg.pnl_drop_exit_pct ?? 15)) : 0;
  const pnlDropPct = (peakPnl > 0) ? ((peakPnl - unrealized) / peakPnl) * 100 : 0;
  const executableUnrealizedPnl = Number.isFinite(executableCloseQuote) && executableCloseQuote > 0
    ? round2(((isShort ? entryPx - executableCloseQuote : executableCloseQuote - entryPx) * Number(pos.quantity)) - Number(pos.fees || 0))
    : null;
  const executablePnlDropPct = peakPnl > 0 && executableUnrealizedPnl !== null
    ? round2(((peakPnl - executableUnrealizedPnl) / peakPnl) * 100)
    : null;
  const pnlDropTriggered = (
    !isBreakout
    && !runnerActive
    && pnlDropLimitPct > 0
    && peakPnl > 0
    && peakProfitPct >= profitLockArmPct
    && (Boolean(customTs) || heldSec >= 15)
    && pnlDropPct >= pnlDropLimitPct
  );

  db.run(
    `UPDATE positions SET current_price = ?, highest_price = ?, lowest_price = ?, mfe_pct = ?, mae_pct = ?, peak_reached_at = ?, stop_loss_price = ?, unrealized_pnl = ?, updated_at = ?
     WHERE id = ? AND status = 'OPEN'`,
    [ltp, highest, lowest, mfePct, maePct, peakReachedAt, stopLoss, unrealized, now, pos.id]
  );

  const smoothedRes = cfg?.smoothed_resistance !== null && cfg?.smoothed_resistance !== undefined ? Number(cfg.smoothed_resistance) : null;
  const boBufPts = cfg ? Number(cfg.breakout_buffer_pts || 15) : 15;
  const peInvalidatedBySpotBreakout = (
    !isBreakout
    && pos.option_type === 'PE'
    && smoothedRes !== null
    && smoothedRes > 0
    && cfg
    && heldSec >= Number(cfg.min_hold_sec ?? 45)
    && baseSpot >= (smoothedRes + boBufPts)
  );

  const tag = source === 'ws' ? '[WS] ' : '';
  let exitSpec = null;
  if (cfg && cfg.enforce_square_off && !customTs && isPastSquareOffIst(cfg.square_off_hhmm)) {
    exitSpec = {
      reason: `${tag}Auto square-off (${cfg.square_off_hhmm} IST)`,
      eventType: 'SQUARE_OFF',
    };
  } else if (peInvalidatedBySpotBreakout) {
    exitSpec = {
      reason: `${tag}Resistance breakout invalidation (spot ${baseSpot.toFixed(2)} >= ${(smoothedRes + boBufPts).toFixed(2)})`,
      eventType: 'INVALIDATION',
    };
  } else if (pnlDropTriggered) {
    exitSpec = {
      reason: `${tag}Positive PnL dropped ${pnlDropPct.toFixed(1)}% from peak (peak ₹${peakPnl.toFixed(2)} → ₹${unrealized.toFixed(2)}, limit ${pnlDropLimitPct.toFixed(0)}%)`,
      eventType: 'PROFIT_LOCK',
    };
  } else if (ltp <= stopLoss) {
    exitSpec = {
      reason: `${tag}${runnerActive ? 'Runner Trailing ' : ''}Stop-Loss hit (₹${ltp.toFixed(2)} <= ₹${stopLoss.toFixed(2)})`,
      eventType: 'SL_HIT',
    };
  } else if (ltp >= Number(pos.target_price) && !runnerActive && !isBreakout) {
    exitSpec = {
      reason: `${tag}Target hit (₹${ltp.toFixed(2)} >= ₹${Number(pos.target_price).toFixed(2)})`,
      eventType: 'TARGET_HIT',
    };
  } else if (cfg && !runnerActive && Number(cfg.max_hold_minutes || 0) >= 1 && heldSec >= Number(cfg.max_hold_minutes) * 60) {
    exitSpec = {
      reason: `${tag}Max hold time reached (${cfg.max_hold_minutes}m elapsed)`,
      eventType: 'TIME_STOP',
    };
  } else if (cfg && cfg.use_triple_barrier && !runnerActive && Number(cfg.tb_horizon_bars || 0) >= 2 && heldSec >= Number(cfg.tb_horizon_bars) * 15 * 60) {
    exitSpec = {
      reason: `${tag}Triple-Barrier time stop (${cfg.tb_horizon_bars} bars / ${Number(cfg.tb_horizon_bars) * 15}m elapsed)`,
      eventType: 'TIME_STOP',
    };
  }

  if (exitSpec) {
    if (closingPositionIds.has(pos.id)) {
      return { closedPos: null, updatedPos: null };
    }
    const fresh = db.get(`SELECT status FROM positions WHERE id = ?`, [pos.id]);
    if (!fresh || fresh.status !== 'OPEN') {
      return { closedPos: null, updatedPos: null };
    }
    // Synchronously acquire lock before any await so rapid WebSocket ticks never double-close
    closingPositionIds.add(pos.id);
    const closedPos = await closePosition(pythonBin, {
      userId,
      positionId: pos.id,
      exitPriceOverride: ltp,
      exitSpotOverride: baseSpot,
      reason: exitSpec.reason,
      eventType: exitSpec.eventType,
      customTs: now,
      exitDiagnostics: {
        marketDataSource: source,
        triggeredAt: new Date().toISOString(),
        quoteReceivedAt,
        quoteTickTimestamp,
        quoteAgeMs,
        spot: baseSpot,
        markLtp: ltp,
        bid,
        ask,
        executableCloseQuote: Number.isFinite(executableCloseQuote) && executableCloseQuote > 0
          ? executableCloseQuote
          : null,
        unrealizedPnlAtTrigger: unrealized,
        executableUnrealizedPnlAtTrigger: executableUnrealizedPnl,
        executablePnlGivebackPct: executablePnlDropPct,
        peakPnlAtTrigger: peakPnl,
        pnlGivebackPct: round2(pnlDropPct),
        pnlGivebackLimitPct: pnlDropLimitPct,
        exitReasonType: exitSpec.eventType,
      },
      _lockHeld: true,
    });
    lastLoggedTrailSlByPos.delete(pos.id);
    return { closedPos, updatedPos: null };
  }

  return { closedPos: null, updatedPos: db.get('SELECT * FROM positions WHERE id = ?', [pos.id]) };
}

async function markToMarketAndCheckExits(pythonBin, userId, mode = 'paper', { spotShockPct = 0, customTs = null, overrideSpot = null } = {}) {
  const openPositions = db.all(
    `SELECT * FROM positions WHERE user_id = ? AND mode = ? AND status = 'OPEN'`,
    [userId, mode]
  );
  const closed = [];
  const updated = [];
  const quoteFailures = [];
  let liveQuoteCtx = null;
  const need5PaisaQuotes = openPositions.length > 0 && (
    mode === 'live' || openPositions.some((p) => {
      const cfg = p.config_id ? db.get('SELECT data_source FROM auto_configs WHERE id = ?', [p.config_id]) : null;
      return cfg?.data_source === '5paisa';
    })
  );
  if (need5PaisaQuotes) {
    // Use read-only 5paisa market data feed for live/5paisa option MTM quotes when available;
    // falls back cleanly to Black-Scholes quotes if 5paisa is unavailable.
    try {
      liveQuoteCtx = resolve5PaisaMarketDataContext(userId, '5paisa');
    } catch {
      liveQuoteCtx = null;
    }
  }

  for (const pos of openPositions) {
    if (closingPositionIds.has(pos.id)) continue;
    const cfg = pos.config_id ? db.get('SELECT * FROM auto_configs WHERE id = ?', [pos.config_id]) : null;
    const wsSpotTick = (spotShockPct === 0 && overrideSpot === null && !customTs)
      ? fivePaisaWsFeed.getSpotTick(pos.symbol, 10000)
      : null;
    const baseSpot = overrideSpot !== null
      ? Number(overrideSpot)
      : (wsSpotTick ? wsSpotTick.ltp : Number(pos.entry_spot) * (1 + spotShockPct / 100));

    let ltp = null;
    let quoteSource = 'mtm';
    const wsOptTick = (spotShockPct === 0 && overrideSpot === null && !customTs && pos.option_scrip_code)
      ? fivePaisaWsFeed.getLatestTick(pos.option_scrip_code, 5000)
      : null;

    if (wsOptTick && wsOptTick.ltp > 0) {
      ltp = Number(wsOptTick.ltp);
      quoteSource = 'ws';
    } else {
      const preferLiveQuote = Boolean((mode === 'live' || cfg?.data_source === '5paisa') && liveQuoteCtx?.creds);
      const quoteRes = await runAutoTrader(pythonBin, {
        action: 'quote',
        mode,
        prefer_live_quote: preferLiveQuote,
        symbol: pos.symbol,
        option_type: pos.option_type,
        strike: pos.strike,
        expiry: pos.expiry || '',
        scrip_code: pos.option_scrip_code || null,
        spot: baseSpot,
        dte: 5,
        broker_credentials: preferLiveQuote ? liveQuoteCtx.creds : null,
      }, 30000, { env: preferLiveQuote ? liveQuoteCtx.env : build5PaisaChildEnv(null, { allowHostEnv: false }) });
      if (!quoteRes.ok) {
        quoteFailures.push({
          positionId: pos.id,
          contract: pos.contract_symbol,
          error: quoteRes.error || 'Live quote unavailable; previous PnL mark retained.',
        });
        continue;
      }
      ltp = Number(quoteRes.ltp);
      if (quoteRes.scrip_code && !pos.option_scrip_code) {
        const sc = Math.trunc(Number(quoteRes.scrip_code));
        if (sc > 0) {
          db.run('UPDATE positions SET option_scrip_code = ? WHERE id = ?', [sc, pos.id]);
          pos.option_scrip_code = sc;
          syncWsSubscriptions();
        }
      }
    }

    if (!Number.isFinite(ltp) || ltp <= 0) continue;
    const now = customTs || new Date().toISOString();
    const res = await applyPositionPriceUpdateAndCheckExits(pythonBin, pos, cfg, {
      ltp,
      baseSpot,
      now,
      customTs,
      source: quoteSource,
    });
    if (res.closedPos) closed.push(res.closedPos);
    else if (res.updatedPos) updated.push(res.updatedPos);
  }

  recordPnlSnapshot(userId, mode, spotShockPct ? `Tick (${spotShockPct > 0 ? '+' : ''}${spotShockPct.toFixed(2)}%)` : 'MTM', customTs);
  return {
    updated,
    closed,
    quoteFailures,
    summary: computePnlSummary(userId, mode, null, { scope: 'today' }),
    allTimeSummary: computePnlSummary(userId, mode, null, { scope: 'all' }),
  };
}

function stopAllWatchers(userId) {
  const now = new Date().toISOString();
  const enabledRows = db.all(
    `SELECT id, mode, arena_tag FROM auto_configs WHERE user_id = ? AND is_enabled = 1`,
    [userId]
  );
  let paperCount = 0;
  let liveCount = 0;
  let arenaCount = 0;
  for (const r of enabledRows) {
    if (r.arena_tag) arenaCount += 1;
    else if (r.mode === 'live') liveCount += 1;
    else paperCount += 1;
    clearPendingSignal(r.id);
  }
  if (enabledRows.length > 0) {
    db.run(
      `UPDATE auto_configs SET is_enabled = 0, last_signal = NULL, last_run_at = NULL, tested_resistance = 0, updated_at = ? WHERE user_id = ? AND is_enabled = 1`,
      [now, userId]
    );
    const parts = [];
    if (paperCount > 0) parts.push(`${paperCount} PAPER`);
    if (liveCount > 0) parts.push(`${liveCount} LIVE`);
    if (arenaCount > 0) parts.push(`${arenaCount} Arena`);
    logTradeEvent(userId, {
      mode: liveCount > 0 && paperCount === 0 && arenaCount === 0 ? 'live' : 'paper',
      eventType: 'SIGNAL',
      message: `Stopped all waiting watchers (${parts.join(' · ')}) — open positions left untouched.`,
    });
  }
  syncWsSubscriptions();
  return {
    pausedCount: enabledRows.length,
    paperCount,
    liveCount,
    arenaCount,
  };
}

function activateAutomationConfig(userId, configId, { resetKill = false } = {}) {
  const cfg = db.get(
    'SELECT * FROM auto_configs WHERE id = ? AND user_id = ?',
    [configId, userId]
  );
  if (!cfg) return null;
  if (cfg.kill_switch && !resetKill) {
    throw new Error('Kill switch is active. Reset it before resuming automation.');
  }

  const now = new Date().toISOString();
  const previous = db.all(
    `SELECT id FROM auto_configs
     WHERE user_id = ? AND mode = ? AND arena_tag IS NULL AND is_enabled = 1 AND id != ?`,
    [userId, cfg.mode, cfg.id]
  );
  db.transaction(() => {
    db.run(
      `UPDATE auto_configs
       SET is_enabled = 0, last_signal = NULL, last_run_at = NULL, tested_resistance = 0, updated_at = ?
       WHERE user_id = ? AND mode = ? AND arena_tag IS NULL AND is_enabled = 1 AND id != ?`,
      [now, userId, cfg.mode, cfg.id]
    );
    db.run(
      `UPDATE auto_configs
       SET is_enabled = 1, kill_switch = 0, last_signal = NULL, last_run_at = NULL,
           tested_resistance = 0, updated_at = ?
       WHERE id = ? AND user_id = ?`,
      [now, cfg.id, userId]
    );
  });
  previous.forEach((row) => clearPendingSignal(row.id));
  clearPendingSignal(cfg.id);
  syncWsSubscriptions();
  return {
    config: formatConfig(db.get('SELECT * FROM auto_configs WHERE id = ?', [cfg.id])),
    pausedCount: previous.length,
  };
}

function pauseAllWatchersOnBoot() {
  const now = new Date().toISOString();
  const enabledRows = db.all(
    `SELECT id, user_id, mode, arena_tag FROM auto_configs WHERE is_enabled = 1`
  );
  if (!enabledRows.length) {
    return { pausedCount: 0, paperCount: 0, liveCount: 0, arenaCount: 0 };
  }

  let paperCount = 0;
  let liveCount = 0;
  let arenaCount = 0;
  const byUser = new Map();

  for (const r of enabledRows) {
    clearPendingSignal(r.id);
    if (r.arena_tag) arenaCount += 1;
    else if (r.mode === 'live') liveCount += 1;
    else paperCount += 1;
    if (!byUser.has(r.user_id)) {
      byUser.set(r.user_id, { paper: 0, live: 0, arena: 0 });
    }
    const bucket = byUser.get(r.user_id);
    if (r.arena_tag) bucket.arena += 1;
    else if (r.mode === 'live') bucket.live += 1;
    else bucket.paper += 1;
  }

  db.run(
    `UPDATE auto_configs
     SET is_enabled = 0, last_signal = NULL, last_run_at = NULL, tested_resistance = 0, updated_at = ?
     WHERE is_enabled = 1`,
    [now]
  );

  for (const [uid, counts] of byUser.entries()) {
    const parts = [];
    if (counts.paper > 0) parts.push(`${counts.paper} PAPER`);
    if (counts.live > 0) parts.push(`${counts.live} LIVE`);
    if (counts.arena > 0) parts.push(`${counts.arena} Arena`);
    logTradeEvent(uid, {
      mode: counts.live > 0 && counts.paper === 0 && counts.arena === 0 ? 'live' : 'paper',
      eventType: 'SIGNAL',
      message: `Server restarted — auto-paused ${parts.join(' · ')} waiting watcher(s); open positions left untouched & protected.`,
    });
  }

  syncWsSubscriptions();
  return {
    pausedCount: enabledRows.length,
    paperCount,
    liveCount,
    arenaCount,
  };
}

async function runKillSwitch(pythonBin, userId, mode = 'paper') {
  const cleanMode = mode === 'live' ? 'live' : 'paper';
  if (cleanMode === 'live') {
    const user = db.get('SELECT id, username, email, role, can_live_trade, execution_broker FROM users WHERE id = ?', [userId]);
    if (!canUserLiveTrade(user)) {
      const err = new Error('Live trading has not been enabled for your account yet. Ask an Admin to grant Live Broker access.');
      err.statusCode = 403;
      throw err;
    }
  }
  db.run('UPDATE auto_configs SET is_enabled = 0, kill_switch = 1, updated_at = ? WHERE user_id = ? AND mode = ?', [
    new Date().toISOString(),
    userId,
    cleanMode,
  ]);
  const openPositions = db.all(
    `SELECT * FROM positions WHERE user_id = ? AND mode = ? AND status = 'OPEN'
     ORDER BY CASE WHEN UPPER(COALESCE(side, 'BUY')) = 'SELL' THEN 0 ELSE 1 END, opened_at ASC`,
    [userId, cleanMode]
  );
  const closed = [];
  const errors = [];
  for (const pos of openPositions) {
    try {
      closed.push(
        await closePosition(pythonBin, {
          userId,
          positionId: pos.id,
          reason: 'Emergency Kill Switch — Close All',
          eventType: 'KILL_SWITCH',
        })
      );
    } catch (err) {
      errors.push({ positionId: pos.id, error: err.message });
    }
  }
  logTradeEvent(userId, {
    mode: cleanMode,
    eventType: 'KILL_SWITCH',
    message: `Kill switch triggered (${cleanMode}): paused strategies and closed ${closed.length} open position(s).`,
  });
  syncWsSubscriptions();
  return { closedCount: closed.length, errors, state: getDashboardState(userId, cleanMode) };
}

// Instant 1-day intraday simulation replay so registered users can immediately verify PnL graph & strategy logic
async function runPaperReplay(pythonBin, userId, configId = null) {
  const cfg = configId
    ? db.get('SELECT * FROM auto_configs WHERE id = ? AND user_id = ?', [configId, userId])
    : ensureDefaultConfig(userId);
  if (!cfg) throw new Error('Automation config not found.');

  const baseSpot = cfg.symbol.includes('BANK') ? 52100 : (cfg.symbol.includes('RELIANCE') ? 1280 : 24450);
  const startMs = Date.now() - 6.5 * 60 * 60 * 1000;
  const steps = 16;
  let spot = baseSpot;

  const evalSeed = await evaluateConfig(pythonBin, userId, cfg.id, { overrideSpot: spot });
  const chosenBase = cfg.option_type === 'AUTO' ? (evalSeed.recommended_contract?.option_type || 'CE') : cfg.option_type;
  const wave = [0.0018, 0.0024, 0.0012, -0.0015, 0.0029, 0.0022, -0.0030, -0.0021, 0.0016, 0.0032, 0.0019, -0.0012, 0.0026, -0.0028, 0.0015, 0.0021];

  const openedTrades = [];
  for (let i = 0; i < steps; i++) {
    const ts = new Date(startMs + i * 24 * 60 * 1000).toISOString();
    const move = wave[i % wave.length] + (Math.random() - 0.45) * 0.0015;
    spot = round2(spot * (1 + move));

    await markToMarketAndCheckExits(pythonBin, userId, 'paper', { overrideSpot: spot, customTs: ts });

    const openCnt = Number(db.get(`SELECT COUNT(*) AS cnt FROM positions WHERE user_id = ? AND mode = 'paper' AND status = 'OPEN'`, [userId])?.cnt || 0);
    if (openCnt === 0 && i < steps - 2) {
      const optSide = cfg.option_type === 'AUTO' ? (move >= 0 ? 'CE' : 'PE') : chosenBase;
      try {
        const pos = await openPosition(pythonBin, {
          userId,
          configId: cfg.id,
          mode: 'paper',
          forceOptionType: optSide,
          overrideSpot: spot,
          customReason: `Replay signal (${move >= 0 ? 'Bullish breakout' : 'Resistance rejection'} at spot ${spot.toFixed(2)})`,
          customTs: ts,
        });
        openedTrades.push(pos);
      } catch {
        // Respect risk guardrails inside replay too
      }
    }
  }

  // Square off any remaining replay position at end of simulated session
  const remaining = db.all(`SELECT * FROM positions WHERE user_id = ? AND mode = 'paper' AND status = 'OPEN'`, [userId]);
  const endTs = new Date().toISOString();
  for (const pos of remaining) {
    await closePosition(pythonBin, {
      userId,
      positionId: pos.id,
      exitSpotOverride: spot,
      reason: 'Intraday Replay EOD Square-Off',
      customTs: endTs,
    });
  }

  return {
    simulatedSteps: steps,
    tradesOpened: openedTrades.length,
    state: getDashboardState(userId, 'paper'),
  };
}

function resetPaperWallet(userId) {
  db.transaction(() => {
    db.run(`DELETE FROM positions WHERE user_id = ? AND mode = 'paper'`, [userId]);
    db.run(`DELETE FROM pnl_snapshots WHERE user_id = ? AND mode = 'paper'`, [userId]);
    db.run(`DELETE FROM trade_events WHERE user_id = ? AND mode = 'paper'`, [userId]);
    db.run('UPDATE users SET paper_cash = ? WHERE id = ?', [CONFIG.paperInitialCapital, userId]);
    db.run('UPDATE auto_configs SET is_enabled = 0, kill_switch = 0 WHERE user_id = ? AND mode = ?', [userId, 'paper']);
  });
  recordPnlSnapshot(userId, 'paper', 'Paper Wallet Reset');
  logTradeEvent(userId, {
    mode: 'paper',
    eventType: 'SIGNAL',
    message: `Paper wallet reset to ₹${CONFIG.paperInitialCapital.toLocaleString('en-IN')}.`,
  });
  return getDashboardState(userId, 'paper');
}

async function testUserBroker(pythonBin, userId, broker = null) {
  const user = db.get('SELECT id, username, email, role, can_live_trade, execution_broker FROM users WHERE id = ?', [userId]);
  if (!user) {
    return { ok: false, error: 'User account not found.' };
  }
  const targetBroker = String(broker || user.execution_broker || '5paisa').toLowerCase();
  const isOwner = isOwnerAccount(user);

  let creds = null;
  let source = 'none';
  let env = build5PaisaChildEnv(null, { allowHostEnv: false });

  if (targetBroker === '5paisa' && isOwner) {
    const resolved = resolveOwner5PaisaCredentials(userId);
    creds = resolved.creds;
    source = resolved.source;
    env = build5PaisaChildEnv(resolved.creds, { allowHostEnv: true, source: resolved.source });
  } else {
    creds = getDecryptedBrokerCredentials(userId, targetBroker);
    source = creds ? 'vault' : 'none';
    if (targetBroker === '5paisa') {
      env = build5PaisaChildEnv(creds, { allowHostEnv: Boolean(creds), source: 'vault' });
    } else if (targetBroker === 'mofsl') {
      env = buildMofslChildEnv(creds);
    }
  }

  if (!creds) {
    return { ok: false, broker: targetBroker, error: `No ${targetBroker.toUpperCase()} broker credentials saved yet.` };
  }
  const res = await runAutoTrader(pythonBin, {
    action: 'test_broker',
    broker: targetBroker,
    broker_credentials: creds,
  }, 25000, { env });
  if (source === 'vault') {
    updateBrokerTestResult(userId, targetBroker, { ok: Boolean(res.ok), error: res.error });
  } else if (targetBroker === '5paisa' && source === 'env') {
    setEnv5PaisaTestResult({ ok: Boolean(res.ok), creds, error: res.error });
  }
  return { ...res, broker: targetBroker, source };
}

function getBreakoutAttemptToday(cfg) {
  return db.get(
    `SELECT message, created_at FROM trade_events
     WHERE config_id = ? AND mode = ? AND event_type = ? AND created_at LIKE ? ORDER BY created_at DESC LIMIT 1`,
    [cfg.id, cfg.mode, firstBreakout.ATTEMPT_EVENT, `${new Date().toISOString().slice(0, 10)}%`]
  ) || null;
}

async function enterFirstBreakout(pythonBin, cfg, sig, nowMs = Date.now()) {
  const signal = firstBreakout.detectBreakout(sig.intraday_bars, nowMs);
  const finish = (action, reason) => {
    const out = {
      ...sig,
      action: action.startsWith('BUY_') ? action : 'HOLD',
      signal_kind: firstBreakout.STRATEGY,
      reason,
    };
    db.run(
      'UPDATE auto_configs SET last_signal = ?, updated_at = ? WHERE id = ?',
      [JSON.stringify(out), new Date().toISOString(), cfg.id]
    );
    return { action, sig: out };
  };

  if (cfg.mode === 'live') {
    const blocked = getLiveSimulatedDataBlockReason(sig, cfg);
    if (blocked) return finish('DATA_SOURCE_BLOCK', blocked);
  }
  if (getBreakoutAttemptToday(cfg)) {
    return finish('DONE_FOR_TODAY', 'Today\'s one entry attempt has been used. If no trade shows, the order failed or is unconfirmed: check the event log and your broker.');
  }
  if (!signal.side) return finish('HOLD', signal.reason);
  const openRow = db.get(
    `SELECT id FROM positions WHERE user_id = ? AND mode = ? AND status = 'OPEN' LIMIT 1`,
    [cfg.user_id, cfg.mode]
  );
  if (openRow) return finish('ALREADY_OPEN', `Breakout seen but a ${cfg.mode} position is already open. ${signal.reason}`);

  // Claimed before the first await so concurrent ticks, or an order that times out, can never place a second order.
  logTradeEvent(cfg.user_id, {
    configId: cfg.id,
    mode: cfg.mode,
    eventType: firstBreakout.ATTEMPT_EVENT,
    message: `First-breakout ${signal.side} attempt: ${signal.reason}`,
  });
  await openPosition(pythonBin, {
    userId: cfg.user_id,
    configId: cfg.id,
    mode: cfg.mode,
    forceOptionType: signal.side,
    customReason: `FIRST_BREAKOUT_30M ${signal.reason}`,
    liveSpot: sig.spot,
  });
  return finish(`BUY_${signal.side}`, signal.reason);
}

function findFirstBreakoutConfig(userId) {
  return db.get(
    'SELECT * FROM auto_configs WHERE user_id = ? AND strategy_mode = ? AND arena_tag IS NULL LIMIT 1',
    [userId, firstBreakout.STRATEGY]
  ) || null;
}

/** Create or reset the dedicated config with the fixed rules. Does not start it. */
function upsertFirstBreakoutConfig(userId, mode) {
  const cleanMode = mode === 'live' ? 'live' : 'paper';
  const { RULES } = firstBreakout;
  ensureDefaultConfig(userId);
  const now = new Date().toISOString();
  let row = findFirstBreakoutConfig(userId);
  if (!row) {
    const id = generateId('cfg');
    db.run(
      `INSERT INTO auto_configs (id, user_id, name, symbol, mode, strategy_mode, is_enabled, kill_switch, created_at, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?, ?)`,
      [id, userId, RULES.name, RULES.symbol, cleanMode, firstBreakout.STRATEGY, now, now]
    );
    row = { id };
  }
  db.run(
    `UPDATE auto_configs SET
       name = ?, symbol = ?, mode = ?, option_type = 'AUTO', strike_mode = 'ATM', selected_strike = NULL, selected_expiry = '',
       lots = ?, lot_size = ?, stop_loss_pct = 20, target_pct = 500, trailing_sl_pct = 0, pnl_drop_exit_pct = 0,
       enable_direction_flip = 0, max_trades_per_session = 8, square_off_hhmm = ?, enforce_square_off = 1,
       use_news_filter = 0, use_regime_filter = 0, use_meta_labeling = 0, use_triple_barrier = 0, use_vol_sizing = 0,
       use_self_learning = 0, auto_apply_learning = 0, use_dual_profile_routing = 0, use_microstructure_gate = 0,
       max_open_positions = 1, max_daily_loss = ?, max_daily_profit = 0, cooldown_minutes = 0,
       data_source = '5paisa', execution_broker = '5paisa', updated_at = ?
     WHERE id = ? AND user_id = ?`,
    [RULES.name, RULES.symbol, cleanMode, RULES.lots, RULES.lotSize, RULES.squareOff, RULES.maxDailyLoss, now, row.id, userId]
  );
  return db.get('SELECT * FROM auto_configs WHERE id = ?', [row.id]);
}

/** Saves the fixed rules when the strategy is picked. A running strategy is left untouched. */
function saveFirstBreakoutConfig(userId, mode) {
  const row = findFirstBreakoutConfig(userId);
  return row?.is_enabled ? row : upsertFirstBreakoutConfig(userId, mode);
}

function getFirstBreakoutStatus(userId) {
  const cfg = findFirstBreakoutConfig(userId);
  if (!cfg) return { rules: firstBreakout.RULES, config: null, attemptToday: null, openPosition: null, lastError: null };
  // Only errors newer than the last successful market check are still relevant.
  const lastError = db.get(
    `SELECT message, created_at FROM trade_events
     WHERE config_id = ? AND event_type = 'ERROR' AND created_at > ? ORDER BY created_at DESC LIMIT 1`,
    [cfg.id, cfg.last_run_at || cfg.updated_at]
  );
  return {
    rules: firstBreakout.RULES,
    lastError: lastError || null,
    config: formatConfig(cfg),
    attemptToday: getBreakoutAttemptToday(cfg),
    openPosition: db.get(
      `SELECT contract_symbol, mode, entry_price, current_price, stop_loss_price, unrealized_pnl
       FROM positions WHERE user_id = ? AND config_id = ? AND status = 'OPEN' LIMIT 1`,
      [userId, cfg.id]
    ) || null,
  };
}

async function evaluateAndMaybeEnterConfig(pythonBin, cfg, { overrideSpot = null, liveSpot = null, fromWsTick = false } = {}) {
  const sig = await evaluateConfig(pythonBin, cfg.user_id, cfg.id, {
    overrideSpot,
    liveSpot,
    requireEnabled: true,
    includeIntradayBars: true,
  });
  if (sig._abortedByPause) {
    return { action: 'PAUSED', sig };
  }
  if (firstBreakout.isFirstBreakout(cfg)) return enterFirstBreakout(pythonBin, cfg, sig);
  const isSpreadAction = ['SELL_CALL_SPREAD', 'SELL_PUT_SPREAD', 'SELL_IRON_CONDOR'].includes(sig.action);
  if (sig.action !== 'BUY_CE' && sig.action !== 'BUY_PE' && !isSpreadAction) {
    pendingSignalByConfig.delete(cfg.id);
    pendingDirectionFlipByConfig.delete(cfg.id);
    lastDirectionFlipWaitLogByConfig.delete(cfg.id);
    // Protective reversal exit for one-sided strategies (e.g. BREAKOUT_BUY_CE exiting CE on FAILED_BREAKOUT_PE)
    // or regime-blocked flips: closes the invalidated open side without opening the opposite side.
    const protSide = sig.protective_exit_side === 'CE' || sig.protective_exit_side === 'PE'
      ? sig.protective_exit_side
      : null;
    if (protSide) {
      const minHoldSec = Number(cfg.min_hold_sec ?? 45);
      const protOpen = db.all(
        `SELECT * FROM positions WHERE config_id = ? AND mode = ? AND status = 'OPEN' AND option_type = ? AND spread_group_id IS NULL`,
        [cfg.id, cfg.mode, protSide]
      );
      let closedAny = false;
      for (const p of protOpen) {
        if (closingPositionIds.has(p.id)) continue;
        const heldSec = (Date.now() - Date.parse(p.opened_at)) / 1000;
        if (heldSec < minHoldSec) continue;
        await closePosition(pythonBin, {
          userId: cfg.user_id,
          positionId: p.id,
          exitSpotOverride: sig.spot,
          reason: `${fromWsTick ? '[WS] ' : ''}PROTECTIVE_EXIT_${protSide} (${sig.protective_exit_reason || 'REVERSAL'})`,
          eventType: 'INVALIDATION',
        });
        closedAny = true;
      }
      if (closedAny) return { action: 'PROTECTIVE_EXIT', side: protSide, sig };
    }
    return { action: 'HOLD', sig };
  }
  // Checked here too so auto mode neither flips positions nor logs an error on every tick.
  if (nseCalendar.isPreOpenWindow()) {
    pendingSignalByConfig.delete(cfg.id);
    pendingDirectionFlipByConfig.delete(cfg.id);
    const preOpenSig = { ...sig, action: 'HOLD', signal_kind: 'PRE_OPEN_BLOCK', reason: PRE_OPEN_BLOCK_MSG };
    db.run(
      `UPDATE auto_configs SET last_signal = ?, updated_at = ? WHERE id = ?`,
      [JSON.stringify(preOpenSig), new Date().toISOString(), cfg.id]
    );
    return { action: 'PRE_OPEN_BLOCK', sig: preOpenSig };
  }
  if (cfg.enforce_square_off && isPastEntryCutoffIst(cfg.square_off_hhmm, 45)) {
    pendingSignalByConfig.delete(cfg.id);
    const cutoffReason = `[LATE_SESSION_CUTOFF] No new entries within 45m of square-off (${cfg.square_off_hhmm || '15:20'} IST); exits remain active. (${sig.reason || sig.action})`;
    const cutoffSig = { ...sig, action: 'HOLD', signal_kind: 'LATE_SESSION_CUTOFF', reason: cutoffReason };
    db.run(
      `UPDATE auto_configs SET last_signal = ?, updated_at = ? WHERE id = ?`,
      [JSON.stringify(cutoffSig), new Date().toISOString(), cfg.id]
    );
    return { action: 'LATE_SESSION_CUTOFF', sig: cutoffSig };
  }
  const maxDailyProfitGoal = Number(cfg.max_daily_profit || 0);
  if (maxDailyProfitGoal > 0) {
    const scopeConfigId = cfg.arena_tag ? cfg.id : null;
    const todayRealized = getTodayRealizedPnl(cfg.user_id, cfg.mode, scopeConfigId);
    if (todayRealized >= maxDailyProfitGoal) {
      pendingSignalByConfig.delete(cfg.id);
      const goalReason = `[PROFIT_GOAL_PAUSED] Daily profit goal reached (₹${todayRealized.toFixed(2)} >= ₹${maxDailyProfitGoal.toFixed(2)}) — automation auto-paused for today.`;
      const goalSig = { ...sig, action: 'HOLD', signal_kind: 'PROFIT_GOAL_PAUSED', reason: goalReason };
      db.run(
        `UPDATE auto_configs SET is_enabled = 0, last_signal = ?, updated_at = ? WHERE id = ?`,
        [JSON.stringify(goalSig), new Date().toISOString(), cfg.id]
      );
      logTradeEvent(cfg.user_id, {
        configId: cfg.id,
        mode: cfg.mode,
        eventType: 'PROFIT_GOAL_PAUSED',
        message: goalReason,
      });
      return { action: 'PROFIT_GOAL_PAUSED', sig: goalSig };
    }
  }

  if (cfg.mode === 'live') {
    const simBlockMsg = getLiveSimulatedDataBlockReason(sig, cfg);
    if (simBlockMsg) {
      pendingSignalByConfig.delete(cfg.id);
      const blockedSig = { ...sig, action: 'HOLD', signal_kind: 'DATA_SOURCE_BLOCK', reason: simBlockMsg };
      db.run(
        `UPDATE auto_configs SET last_signal = ?, updated_at = ? WHERE id = ?`,
        [JSON.stringify(blockedSig), new Date().toISOString(), cfg.id]
      );
      logTradeEvent(cfg.user_id, {
        configId: cfg.id,
        mode: cfg.mode,
        eventType: 'DATA_SOURCE_BLOCK',
        message: simBlockMsg,
      });
      return { action: 'DATA_SOURCE_BLOCK', sig: blockedSig };
    }
  }

  // Multi-leg defined-risk Option Selling flow (SEBI Hedge-First)
  if (isSpreadAction) {
    const plan = sig.recommended_spread || {};
    if (!plan.passed || !Array.isArray(plan.legs) || plan.legs.length < 2) {
      pendingSignalByConfig.delete(cfg.id);
      return { action: 'HOLD', sig };
    }
    const existingSpread = db.get(
      `SELECT spread_group_id FROM positions WHERE config_id = ? AND mode = ? AND status = 'OPEN' AND spread_group_id IS NOT NULL LIMIT 1`,
      [cfg.id, cfg.mode]
    );
    if (existingSpread) {
      pendingSignalByConfig.delete(cfg.id);
      return { action: 'ALREADY_OPEN', spreadGroupId: existingSpread.spread_group_id, sig };
    }

    const lastExit = db.get(
      `SELECT closed_at FROM positions WHERE config_id = ? AND status = 'CLOSED' ORDER BY closed_at DESC LIMIT 1`,
      [cfg.id]
    );
    if (lastExit && Number(cfg.cooldown_minutes) > 0) {
      const elapsedMin = (Date.now() - Date.parse(lastExit.closed_at)) / 60000;
      if (elapsedMin < Number(cfg.cooldown_minutes)) {
        pendingSignalByConfig.delete(cfg.id);
        return { action: 'COOLDOWN', sig };
      }
    }

    const spreadScopeId = (cfg.mode === 'paper' && cfg.arena_tag) ? cfg.id : null;
    const spreadPnl = computePnlSummary(cfg.user_id, cfg.mode);
    const spreadEquity = spreadPnl.equity > 1000 ? spreadPnl.equity : CONFIG.paperInitialCapital;
    const spreadGate = evaluatePreTradeRiskGate({
      userId: cfg.user_id,
      cfg,
      mode: cfg.mode,
      scopeConfigId: spreadScopeId,
      candidateRiskRs: Math.max(0, Number(plan.max_loss_rs || 0)),
      equity: spreadEquity,
    });
    if (!spreadGate.ok) {
      pendingSignalByConfig.delete(cfg.id);
      const blockedSig = { ...sig, action: 'HOLD', signal_kind: 'RISK_GATE_BLOCK', reason: spreadGate.summary };
      db.run(
        'UPDATE auto_configs SET last_signal = ?, updated_at = ? WHERE id = ?',
        [JSON.stringify(blockedSig), new Date().toISOString(), cfg.id]
      );
      logTradeEvent(cfg.user_id, { configId: cfg.id, mode: cfg.mode, eventType: 'RISK_BLOCK', message: spreadGate.summary });
      return { action: 'RISK_GATE_BLOCK', sig: blockedSig };
    }

    const requiredConfirmations = 2;
    const sigKey = `${sig.action}:${plan.spread_type || ''}:${plan.short_strike || plan.ce_short_strike || ''}:${plan.expiry || ''}`;
    const prev = pendingSignalByConfig.get(cfg.id);
    const count = (prev && prev.sigKey === sigKey) ? prev.count + 1 : 1;
    pendingSignalByConfig.set(cfg.id, { sigKey, count, required: requiredConfirmations, updatedAt: Date.now() });
    if (count < requiredConfirmations) {
      logTradeEvent(cfg.user_id, {
        configId: cfg.id,
        mode: cfg.mode,
        eventType: 'CONFIRM_WAIT',
        message: `${fromWsTick ? '[WS] ' : ''}Analyzing ${plan.spread_type || sig.action} (${count}/${requiredConfirmations} checks before hedge-first entry) | ${plan.summary || sig.reason}`,
      });
      return { action: 'CONFIRM_WAIT', count, required: requiredConfirmations, sig };
    }

    pendingSignalByConfig.delete(cfg.id);
    const spread = await openSpreadPosition(pythonBin, {
      userId: cfg.user_id,
      configId: cfg.id,
      mode: cfg.mode,
      evalRes: sig,
      overrideSpot,
      liveSpot,
      customReason: `${fromWsTick ? '[WS] ' : ''}${sig.reason}`,
    });
    return { action: 'OPENED_SPREAD', spread, sig };
  }

  const optSide = sig.action === 'BUY_CE' ? 'CE' : 'PE';
  const contract = sig.recommended_contract || {};
  const openPositions = db.all(
    `SELECT * FROM positions WHERE config_id = ? AND mode = ? AND status = 'OPEN'`,
    [cfg.id, cfg.mode]
  );
  const sameSide = openPositions.find((p) => p.option_type === optSide);
  if (sameSide) {
    pendingSignalByConfig.delete(cfg.id);
    pendingDirectionFlipByConfig.delete(cfg.id);
    lastDirectionFlipWaitLogByConfig.delete(cfg.id);
    return { action: 'ALREADY_OPEN', sig };
  }

  const opposing = openPositions.filter((p) => p.option_type !== optSide);

  // Cooldown check BEFORE CONFIRM_WAIT so we don't spam re-entry analysis right after a manual/SL exit
  const lastExit = db.get(
    `SELECT closed_at FROM positions WHERE config_id = ? AND status = 'CLOSED' ORDER BY closed_at DESC LIMIT 1`,
    [cfg.id]
  );
  if (lastExit && Number(cfg.cooldown_minutes) > 0 && opposing.length === 0) {
    const elapsedMin = (Date.now() - Date.parse(lastExit.closed_at)) / 60000;
    if (elapsedMin < Number(cfg.cooldown_minutes)) {
      pendingSignalByConfig.delete(cfg.id);
      pendingDirectionFlipByConfig.delete(cfg.id);
      lastDirectionFlipWaitLogByConfig.delete(cfg.id);
      return { action: 'COOLDOWN', remainingMin: Math.max(0.1, Number(cfg.cooldown_minutes) - elapsedMin), sig };
    }
  }

  const riskBudgetBlockMsg = getRiskBudgetBlockReason(sig, cfg);
  if (riskBudgetBlockMsg) {
    pendingSignalByConfig.delete(cfg.id);
    const blockedSig = { ...sig, action: 'HOLD', signal_kind: 'RISK_BUDGET_BLOCK', reason: riskBudgetBlockMsg };
    db.run(
      `UPDATE auto_configs SET last_signal = ?, updated_at = ? WHERE id = ?`,
      [JSON.stringify(blockedSig), new Date().toISOString(), cfg.id]
    );
    logTradeEvent(cfg.user_id, {
      configId: cfg.id,
      mode: cfg.mode,
      eventType: 'RISK_BLOCK',
      message: riskBudgetBlockMsg,
    });
    return { action: 'RISK_BUDGET_BLOCK', sig: blockedSig };
  }

  const singleScopeId = (cfg.mode === 'paper' && cfg.arena_tag) ? cfg.id : null;
  const singlePnl = computePnlSummary(cfg.user_id, cfg.mode);
  const singleEquity = singlePnl.equity > 1000 ? singlePnl.equity : CONFIG.paperInitialCapital;
  const singleSizing = sig.sizing || {};
  const estimatedLots = (cfg.use_vol_sizing && Number(singleSizing.recommended_lots) >= 1)
    ? Math.max(1, Math.min(Number(cfg.lots), Math.floor(Number(singleSizing.recommended_lots))))
    : Math.max(1, Number(cfg.lots || 1));
  const estimatedStopPct = (cfg.use_vol_sizing && Number(singleSizing.effective_stop_loss_pct) >= 2)
    ? Number(singleSizing.effective_stop_loss_pct)
    : Number(cfg.stop_loss_pct || 25);
  const estimatedRiskRs = Math.max(0, Number(contract.ltp || 0) * estimatedLots * Number(contract.lot_size || cfg.lot_size || 65) * (estimatedStopPct / 100));
  const singleGate = evaluatePreTradeRiskGate({
    userId: cfg.user_id,
    cfg,
    mode: cfg.mode,
    scopeConfigId: singleScopeId,
    candidateRiskRs: estimatedRiskRs,
    equity: singleEquity,
  });
  if (!singleGate.ok) {
    pendingSignalByConfig.delete(cfg.id);
    const blockedSig = { ...sig, action: 'HOLD', signal_kind: 'RISK_GATE_BLOCK', reason: singleGate.summary };
    db.run(
      'UPDATE auto_configs SET last_signal = ?, updated_at = ? WHERE id = ?',
      [JSON.stringify(blockedSig), new Date().toISOString(), cfg.id]
    );
    logTradeEvent(cfg.user_id, { configId: cfg.id, mode: cfg.mode, eventType: 'RISK_BLOCK', message: singleGate.summary });
    return { action: 'RISK_GATE_BLOCK', sig: blockedSig };
  }

  // Live ACD/Hawkes/Competing-Risks microstructure filter (O(1) state from WS ticks; shadow logs or filter blocks)
  let microGate = null;
  if (cfg.use_microstructure_gate) {
    microGate = microstructureEngine.evaluateEntryGate({
      side: optSide,
      token: contract.scrip_code ?? contract.option_scrip_code ?? null,
      symbol: cfg.symbol,
      mode: cfg.microstructure_mode || 'shadow',
    });
    sig.microstructure = microGate;
    if (!microGate.allowed) {
      pendingSignalByConfig.delete(cfg.id);
      const blockedSig = { ...sig, action: 'HOLD', signal_kind: 'MICROSTRUCTURE_BLOCK', reason: microGate.summary };
      db.run(
        'UPDATE auto_configs SET last_signal = ?, updated_at = ? WHERE id = ?',
        [JSON.stringify(blockedSig), new Date().toISOString(), cfg.id]
      );
      logTradeEvent(cfg.user_id, {
        configId: cfg.id,
        mode: cfg.mode,
        eventType: 'MICROSTRUCTURE_BLOCK',
        message: `${fromWsTick ? '[WS] ' : ''}Blocked ${sig.action} ${contract.contract_symbol || optSide} | ${microGate.summary}`,
      });
      return { action: 'MICROSTRUCTURE_BLOCK', sig: blockedSig };
    }
  }

  // Require consecutive matching, non-falling evaluations across ALL strategies before entering
  const isAutoSwitchConservative = String(cfg.strategy_mode || 'AUTO_SWITCH_CE_PE').toUpperCase() === 'AUTO_SWITCH_CE_PE'
    && String(cfg.auto_switch_profile || 'NEUTRAL').toUpperCase() === 'CONSERVATIVE';
  const requiredConfirmations = isAutoSwitchConservative ? 3 : 2;
  if (requiredConfirmations > 1) {
    const sigKey = `${sig.action}:${contract.strike || ''}:${contract.expiry || ''}`;
    const curLtp = Number(sig.option_analysis?.ltp ?? contract.ltp ?? 0);
    const prev = pendingSignalByConfig.get(cfg.id);
    if (prev && prev.sigKey === sigKey && curLtp > 0) {
      const droppedVsFirst = prev.firstLtp > 0 && curLtp < prev.firstLtp * 0.99;
      const droppedVsLast = prev.lastLtp > 0 && curLtp < prev.lastLtp * 0.985;
      if (droppedVsFirst || droppedVsLast) {
        const refLtp = droppedVsFirst ? prev.firstLtp : prev.lastLtp;
        const dropPct = ((curLtp - refLtp) / refLtp) * 100;
        pendingSignalByConfig.delete(cfg.id);
        logTradeEvent(cfg.user_id, {
          configId: cfg.id,
          mode: cfg.mode,
          eventType: 'CONFIRM_RESET',
          message: `${fromWsTick ? '[WS] ' : ''}Reset ${sig.action} ${contract.contract_symbol || ''} — option LTP fell ₹${refLtp.toFixed(2)} → ₹${curLtp.toFixed(2)} (${dropPct.toFixed(1)}%) during confirmation`,
        });
        return { action: 'CONFIRM_RESET', sig };
      }
    }
    const isContinuing = Boolean(prev && prev.sigKey === sigKey);
    const count = isContinuing ? prev.count + 1 : 1;
    pendingSignalByConfig.set(cfg.id, {
      sigKey,
      count,
      required: requiredConfirmations,
      firstLtp: isContinuing ? (prev.firstLtp || curLtp) : curLtp,
      lastLtp: curLtp > 0 ? curLtp : (isContinuing ? prev.lastLtp : 0),
      firstSpot: isContinuing ? (prev.firstSpot || Number(sig.spot || 0)) : Number(sig.spot || 0),
      updatedAt: Date.now(),
    });
    if (count < requiredConfirmations) {
      const optSummary = sig.option_analysis?.summary || `${contract.contract_symbol || optSide}`;
      const microSuffix = microGate?.summary ? ` | ${microGate.summary}` : '';
      logTradeEvent(cfg.user_id, {
        configId: cfg.id,
        mode: cfg.mode,
        eventType: 'CONFIRM_WAIT',
        message: `${fromWsTick ? '[WS] ' : ''}Analyzing ${sig.action} ${contract.contract_symbol || ''} (${count}/${requiredConfirmations} checks before entry) | ${optSummary}${microSuffix}`,
      });
      return { action: 'CONFIRM_WAIT', count, required: requiredConfirmations, sig };
    }
  }

  // Direction-flip switching inspired by option_trader_v1.py
  if (opposing.length > 0) {
    if (!cfg.enable_direction_flip) {
      pendingDirectionFlipByConfig.delete(cfg.id);
      lastDirectionFlipWaitLogByConfig.delete(cfg.id);
      return { action: 'FLIP_DISABLED', sig };
    }
    const completedWindow = getCompletedWindow(sig.intraday_bars);
    const completedBarTimestamp = completedWindow.length
      ? completedWindow[completedWindow.length - 1].timestamp
      : null;
    const signalKey = `${sig.action}:${sig.signal_kind || sig.direction || ''}`;
    const confirmation = confirmDirectionFlip(
      pendingDirectionFlipByConfig.get(cfg.id),
      signalKey,
      completedBarTimestamp,
      getLastDirectionFlipBarTimestamp(cfg.id)
    );
    if (!confirmation.ready) {
      if (confirmation.state) pendingDirectionFlipByConfig.set(cfg.id, confirmation.state);
      else pendingDirectionFlipByConfig.delete(cfg.id);

      const waitKey = `${signalKey}:${confirmation.reason}:${completedBarTimestamp ?? 'none'}`;
      if (lastDirectionFlipWaitLogByConfig.get(cfg.id) !== waitKey) {
        lastDirectionFlipWaitLogByConfig.set(cfg.id, waitKey);
        const detail = confirmation.reason === 'FLIP_COOLDOWN'
          ? 'One full completed 5m bar must pass after the previous flip.'
          : (confirmation.reason === 'NO_COMPLETED_BAR'
            ? 'A continuous window of six completed 5m bars is not available.'
            : `${confirmation.state?.confirmations || 0}/2 completed 5m bars confirm the signal.`);
        logTradeEvent(cfg.user_id, {
          configId: cfg.id,
          mode: cfg.mode,
          eventType: 'FLIP_CONFIRM_WAIT',
          message: `${fromWsTick ? '[WS] ' : ''}Holding direction flip to ${optSide}: ${detail}`,
          payload: {
            signalKey,
            reason: confirmation.reason,
            completedBarTimestamp,
            lastFlipBarTimestamp: getLastDirectionFlipBarTimestamp(cfg.id),
          },
        });
      }
      return { action: 'FLIP_CONFIRM_WAIT', reason: confirmation.reason, sig };
    }

    pendingDirectionFlipByConfig.delete(cfg.id);
    lastDirectionFlipWaitLogByConfig.delete(cfg.id);
    const minHoldSec = Number(cfg.min_hold_sec ?? 45);
    const allHeldLongEnough = opposing.every((p) => (Date.now() - Date.parse(p.opened_at)) / 1000 >= minHoldSec);
    if (!allHeldLongEnough) return { action: 'MIN_HOLD_WAIT', sig };
    const flipEventPayload = {
      directionFlip: {
        signalKey,
        completedBarTimestamp,
        confirmations: confirmation.state.confirmations,
      },
    };
    for (const opp of opposing) {
      if (closingPositionIds.has(opp.id)) continue;
      await closePosition(pythonBin, {
        userId: cfg.user_id,
        positionId: opp.id,
        exitSpotOverride: sig.spot,
        reason: `${fromWsTick ? '[WS] ' : ''}SWITCH_TO_${optSide} (${sig.signal_kind || sig.direction})`,
        eventType: 'FLIP_SWITCH',
        eventPayload: flipEventPayload,
      });
    }
  }

  pendingSignalByConfig.delete(cfg.id);
  const pos = await openPosition(pythonBin, {
    userId: cfg.user_id,
    configId: cfg.id,
    mode: cfg.mode,
    forceOptionType: optSide,
    overrideSpot,
    liveSpot,
    customReason: `${fromWsTick ? '[WS] ' : ''}${sig.reason}`,
    enforceOptionAnalysis: true,
  });
  return { action: 'OPENED', position: pos, sig };
}

function syncWsSubscriptions() {
  try {
    const items = [];
    // Always track NIFTY 50 spot when the WS feed is active so dashboard & triggers stay live
    items.push(KNOWN_INDEX_SCRIPS['^NSEI']);

    // When tick recording is active, keep pinned benchmark indices subscribed so
    // switching stocks/indices in the UI or auto_configs never drops their tick streams.
    if (tickRecorder.enabled && typeof tickRecorder.getPinnedSymbols === 'function') {
      for (const pinnedSym of tickRecorder.getPinnedSymbols()) {
        const idx = KNOWN_INDEX_SCRIPS[String(pinnedSym || '').toUpperCase()];
        if (idx) items.push(idx);
      }
    }

    const enabledCfgs = db.all(
      `SELECT DISTINCT symbol FROM auto_configs WHERE is_enabled = 1 AND kill_switch = 0 AND arena_tag IS NULL`
    );
    for (const row of enabledCfgs) {
      const idx = KNOWN_INDEX_SCRIPS[String(row.symbol || '').toUpperCase()];
      if (idx) items.push(idx);
    }

    const openPositions = db.all(
      `SELECT symbol, option_scrip_code FROM positions WHERE status = 'OPEN'`
    );
    for (const pos of openPositions) {
      const idx = KNOWN_INDEX_SCRIPS[String(pos.symbol || '').toUpperCase()];
      if (idx) items.push(idx);
      const sc = Number(pos.option_scrip_code);
      if (Number.isFinite(sc) && sc > 0) {
        items.push({ Exch: 'N', ExchType: 'D', ScripCode: Math.trunc(sc) });
      }
    }

    fivePaisaWsFeed.setSubscriptions(items);
  } catch {
    // Safe before DB init or during teardown
  }
}

async function handleLiveTick(pythonBin, tick) {
  if (!tick || !Number.isFinite(tick.ltp) || tick.ltp <= 0) return;

  // 1. Live NSE Derivative option tick -> sub-second MTM, Trailing SL, Profit Lock, SL, Target, Square-Off, Time-Stop
  if (tick.exchType === 'D') {
    const matchingPositions = db.all(
      `SELECT * FROM positions WHERE status = 'OPEN' AND option_scrip_code = ?`,
      [tick.token]
    );
    for (const pos of matchingPositions) {
      if (closingPositionIds.has(pos.id)) continue;
      const cfg = pos.config_id ? db.get('SELECT * FROM auto_configs WHERE id = ?', [pos.config_id]) : null;
      const spotTick = fivePaisaWsFeed.getSpotTick(pos.symbol, 30000);
      const baseSpot = spotTick ? spotTick.ltp : Number(pos.entry_spot);
      try {
        await applyPositionPriceUpdateAndCheckExits(pythonBin, pos, cfg, {
          ltp: tick.ltp,
          bid: tick.bid,
          ask: tick.ask,
          quoteReceivedAt: tick.receivedAt,
          quoteTickTimestamp: tick.tickDt,
          baseSpot,
          now: tick.receivedAt || new Date().toISOString(),
          source: 'ws',
        });
      } catch (err) {
        logTradeEvent(pos.user_id, {
          configId: pos.config_id,
          positionId: pos.id,
          mode: pos.mode,
          eventType: 'ERROR',
          message: `[WS] Exit check error for ${pos.contract_symbol}: ${err.message}`,
        });
      }
    }
    return;
  }

  // 2. Live Spot Index tick (^NSEI, ^NSEBANK, FINNIFTY)
  const sym = tick.symbol || SYMBOL_BY_TOKEN[tick.token];
  if (tick.exchType === 'C' && sym) {
    // 2a. Immediate PE Resistance Breakout Invalidation check on open single-leg PE positions for this index
    const openPePositions = db.all(
      `SELECT * FROM positions WHERE status = 'OPEN' AND symbol = ? AND option_type = 'PE' AND spread_group_id IS NULL`,
      [sym]
    );
    for (const pos of openPePositions) {
      if (closingPositionIds.has(pos.id)) continue;
      const cfg = pos.config_id ? db.get('SELECT * FROM auto_configs WHERE id = ?', [pos.config_id]) : null;
      if (!cfg) continue;
      const smoothedRes = cfg.smoothed_resistance !== null && cfg.smoothed_resistance !== undefined
        ? Number(cfg.smoothed_resistance)
        : null;
      if (!smoothedRes || smoothedRes <= 0) continue;
      const boBufPts = Number(cfg.breakout_buffer_pts || 15);
      const nowIso = tick.receivedAt || new Date().toISOString();
      const heldSec = (Date.parse(nowIso) - Date.parse(pos.opened_at)) / 1000;
      if (heldSec >= Number(cfg.min_hold_sec ?? 45) && tick.ltp >= (smoothedRes + boBufPts)) {
        const optTick = pos.option_scrip_code ? fivePaisaWsFeed.getLatestTick(pos.option_scrip_code, 10000) : null;
        const exitLtp = optTick ? optTick.ltp : Number(pos.current_price || pos.entry_price);
        try {
          await applyPositionPriceUpdateAndCheckExits(pythonBin, pos, cfg, {
            ltp: exitLtp,
            bid: optTick?.bid ?? null,
            ask: optTick?.ask ?? null,
            quoteReceivedAt: optTick?.receivedAt ?? null,
            quoteTickTimestamp: optTick?.tickDt ?? null,
            baseSpot: tick.ltp,
            now: nowIso,
            source: 'ws',
          });
        } catch (err) {
          logTradeEvent(pos.user_id, {
            configId: pos.config_id,
            positionId: pos.id,
            mode: pos.mode,
            eventType: 'ERROR',
            message: `[WS] PE invalidation error: ${err.message}`,
          });
        }
      }
    }

    // 2a-bis. Sub-second spot breach & Iron Condor leg-defense check for open multi-leg spreads on this index
    const openSpreadGroups = db.all(
      `SELECT DISTINCT spread_group_id FROM positions WHERE status = 'OPEN' AND symbol = ? AND spread_group_id IS NOT NULL`,
      [sym]
    );
    for (const row of openSpreadGroups) {
      if (!row.spread_group_id || closingSpreadGroupIds.has(row.spread_group_id)) continue;
      try {
        await evaluateSpreadGroupExits(pythonBin, row.spread_group_id, {
          baseSpot: tick.ltp,
          now: tick.receivedAt || new Date().toISOString(),
          source: 'ws',
        });
      } catch (err) {
        console.error(`[WS] Spread exit check error (${row.spread_group_id}):`, err.message);
      }
    }

    // 2b. Fast debounced breakout / rejection trigger for active 5paisa watchers on this index
    const activeCfgs = db.all(
      `SELECT ac.*, u.username AS u_username, u.email AS u_email, u.role AS u_role,
              u.can_live_trade AS u_can_live_trade, u.execution_broker AS u_execution_broker
       FROM auto_configs ac
       INNER JOIN users u ON u.id = ac.user_id
       WHERE ac.is_enabled = 1 AND ac.kill_switch = 0 AND ac.arena_tag IS NULL
         AND ac.symbol = ? AND ac.data_source = '5paisa' AND COALESCE(u.is_active, 1) = 1`,
      [sym]
    );
    const nowMs = Date.now();
    for (const cfg of activeCfgs) {
      if (fastEvalInFlight.has(cfg.id)) continue;
      const lastAt = lastFastEvalAtByConfig.get(cfg.id) || 0;
      if ((nowMs - lastAt) < CONFIG.wsFastTriggerCooldownMs) continue;

      let lastSig = null;
      if (cfg.last_signal) {
        try { lastSig = JSON.parse(cfg.last_signal); } catch { lastSig = null; }
      }
      const smoothedRes = cfg.smoothed_resistance !== null && cfg.smoothed_resistance !== undefined
        ? Number(cfg.smoothed_resistance)
        : (lastSig?.smoothed_resistance ? Number(lastSig.smoothed_resistance) : null);
      const boBufPts = Number(lastSig?.breakout_buffer_pts || cfg.breakout_buffer_pts || 8);
      const rejDropPts = Number(lastSig?.rejection_drop_pts || cfg.rejection_drop_pts || 12);

      const crossedBreakout = Boolean(smoothedRes && smoothedRes > 0 && tick.ltp >= (smoothedRes + boBufPts));
      const crossedRejection = Boolean(smoothedRes && smoothedRes > 0 && cfg.tested_resistance && tick.ltp <= (smoothedRes - rejDropPts));

      const intra = lastSig?.intraday || null;
      const orbHigh = Number(intra?.orb_high || 0);
      const orbLow = Number(intra?.orb_low || 0);
      const postOrbHigh = Number(intra?.post_orb_high || 0);
      const postOrbLow = Number(intra?.post_orb_low || 0);
      const vwap = Number(intra?.vwap || 0);
      const lastSpot = Number(lastSig?.spot || 0);

      const crossedOrbBreakout = Boolean(intra?.orb_ready && orbHigh > 0 && tick.ltp >= (orbHigh + boBufPts));
      const crossedOrbBreakdown = Boolean(intra?.orb_ready && orbLow > 0 && tick.ltp <= (orbLow - boBufPts));
      const crossedFailedBo = Boolean(
        intra?.orb_ready && orbHigh > 0
        && postOrbHigh >= (orbHigh + boBufPts * 0.75)
        && tick.ltp <= (orbHigh - Math.max(3, boBufPts * 0.4))
      );
      const crossedFailedBd = Boolean(
        intra?.orb_ready && orbLow > 0
        && postOrbLow > 0 && postOrbLow <= (orbLow - boBufPts * 0.75)
        && tick.ltp >= (orbLow + Math.max(3, boBufPts * 0.4))
      );
      const ema9 = Number(intra?.ema_9 || 0);
      const crossedVwap = Boolean(
        vwap > 0 && lastSpot > 0
        && ((lastSpot >= vwap && tick.ltp <= vwap - 2) || (lastSpot <= vwap && tick.ltp >= vwap + 2))
      );
      const crossedPullback = Boolean(
        intra?.orb_ready && ema9 > 0 && lastSpot > 0
        && (
          (orbLow > 0 && tick.ltp < orbLow && (vwap <= 0 || tick.ltp < vwap) && lastSpot >= ema9 - 2 && tick.ltp < ema9 - 2)
          || (orbHigh > 0 && tick.ltp > orbHigh && (vwap <= 0 || tick.ltp > vwap) && lastSpot <= ema9 + 2 && tick.ltp > ema9 + 2)
        )
      );

      if (!crossedBreakout && !crossedRejection && !crossedOrbBreakout && !crossedOrbBreakdown && !crossedFailedBo && !crossedFailedBd && !crossedVwap && !crossedPullback) {
        continue;
      }

      const cfgUser = {
        id: cfg.user_id,
        username: cfg.u_username,
        email: cfg.u_email,
        role: cfg.u_role,
        can_live_trade: cfg.u_can_live_trade,
        execution_broker: cfg.u_execution_broker,
      };
      if (cfg.mode === 'live' && !canUserLiveTrade(cfgUser)) continue;

      fastEvalInFlight.add(cfg.id);
      lastFastEvalAtByConfig.set(cfg.id, nowMs);
      evaluateAndMaybeEnterConfig(pythonBin, cfg, { liveSpot: tick.ltp, fromWsTick: true })
        .catch((err) => {
          logTradeEvent(cfg.user_id, {
            configId: cfg.id,
            mode: cfg.mode,
            eventType: 'ERROR',
            message: `[WS] Fast trigger error: ${err.message}`,
          });
        })
        .finally(() => {
          fastEvalInFlight.delete(cfg.id);
        });
    }
  }
}

async function startWsFeed(pythonBin, opts = {}) {
  wsPythonBin = pythonBin;
  if (!wsTickHandlerAttached) {
    wsTickHandlerAttached = true;
    fivePaisaWsFeed.on('tick', (tick) => {
      tickRecorder.recordTick(tick);
      microstructureEngine.onTick(tick);
      if (!wsPythonBin) return;
      handleLiveTick(wsPythonBin, tick).catch((err) => {
        console.error('[5paisa-ws] Tick handler error:', err?.message || err);
      });
    });
  }

  syncWsSubscriptions();

  if (opts.wsUrl) {
    return fivePaisaWsFeed.start(opts.creds || { client_code: 'TESTCLIENT', access_token: 'test-token' }, opts);
  }
  if (!CONFIG.fivePaisaWsEnabled) {
    return { ok: false, error: '5paisa WebSocket feed disabled via FIVEPAISA_WS_ENABLED=false.' };
  }

  const owner = getOwnerUser();
  if (!owner) {
    return { ok: false, error: 'Owner account not found; WebSocket feed waiting for owner setup.' };
  }
  const resolved = resolveOwner5PaisaCredentials(owner.id);
  if (!resolved.creds) {
    return { ok: false, error: 'Owner 5paisa credentials not configured yet; using standard polling.' };
  }

  const res = await fivePaisaWsFeed.start(resolved.creds, opts);
  if (res.ok) {
    console.log(`[5paisa-ws] Persistent WebSocket feed connecting (${resolved.source}) — sub-second exits & triggers armed.`);
  } else {
    console.log(`[5paisa-ws] WebSocket feed standby (${res.error}) — falling back to ${Math.round(CONFIG.autoSchedulerIntervalMs / 1000)}s polling.`);
  }
  return res;
}

function stopWsFeed() {
  fivePaisaWsFeed.stop();
}

async function reconnectWsFeed(pythonBin, opts = {}) {
  wsPythonBin = pythonBin || wsPythonBin;
  if (!wsTickHandlerAttached) {
    return startWsFeed(wsPythonBin, opts);
  }
  syncWsSubscriptions();
  if (opts.wsUrl) {
    return fivePaisaWsFeed.reconnect(opts.creds || { client_code: 'TESTCLIENT', access_token: 'test-token' }, opts);
  }
  const owner = getOwnerUser();
  if (!owner) {
    fivePaisaWsFeed.stop();
    return { ok: false, error: 'Owner account not found.' };
  }
  const resolved = resolveOwner5PaisaCredentials(owner.id);
  if (!resolved.creds) {
    fivePaisaWsFeed.stop();
    return { ok: false, error: 'Owner 5paisa credentials are not configured.' };
  }
  return fivePaisaWsFeed.reconnect(resolved.creds, opts);
}

async function runSchedulerCycle(pythonBin) {
  if (tickInProgress) return;
  tickInProgress = true;
  lastSchedulerTickAt = new Date().toISOString();
  try {
    syncWsSubscriptions();
    const mtmChecked = new Set();
    const activeConfigs = db.all(
      `SELECT ac.*, u.username AS u_username, u.email AS u_email, u.role AS u_role,
              u.can_live_trade AS u_can_live_trade, u.execution_broker AS u_execution_broker
       FROM auto_configs ac
       INNER JOIN users u ON u.id = ac.user_id
       WHERE ac.is_enabled = 1 AND ac.kill_switch = 0 AND ac.arena_tag IS NULL AND COALESCE(u.is_active, 1) = 1`
    );
    for (const cfg of activeConfigs) {
      const cfgUser = {
        id: cfg.user_id,
        username: cfg.u_username,
        email: cfg.u_email,
        role: cfg.u_role,
        can_live_trade: cfg.u_can_live_trade,
        execution_broker: cfg.u_execution_broker,
      };
      if (cfg.mode === 'live' && !canUserLiveTrade(cfgUser)) {
        pendingSignalByConfig.delete(cfg.id);
        db.run('UPDATE auto_configs SET is_enabled = 0, updated_at = ? WHERE id = ?', [new Date().toISOString(), cfg.id]);
        logTradeEvent(cfg.user_id, {
          configId: cfg.id,
          mode: 'live',
          eventType: 'RISK_BLOCK',
          message: 'Paused live automation: live broker access is not enabled for this account.',
        });
        continue;
      }
      try {
        if (cfg.use_self_learning) {
          const intervalHrs = Math.max(1, Number(cfg.auto_retrain_hours ?? 24));
          const lastMs = cfg.last_retrained_at ? Date.parse(cfg.last_retrained_at) : 0;
          const elapsedHrs = lastMs > 0 ? (Date.now() - lastMs) / 3600000 : Infinity;
          if (elapsedHrs >= intervalHrs) {
            try {
              await retrainLearning(pythonBin, cfg.user_id, cfg.id);
            } catch (learnErr) {
              logTradeEvent(cfg.user_id, {
                configId: cfg.id,
                mode: cfg.mode,
                eventType: 'ERROR',
                message: `Scheduled retrain warning: ${learnErr.message}`,
              });
            }
          }
        }
        const mtmKey = `${cfg.user_id}:${cfg.mode}`;
        if (!mtmChecked.has(mtmKey)) {
          mtmChecked.add(mtmKey);
          await markToMarketAndCheckExits(pythonBin, cfg.user_id, cfg.mode);
        }
        await evaluateAndMaybeEnterConfig(pythonBin, cfg);
      } catch (err) {
        logTradeEvent(cfg.user_id, {
          configId: cfg.id,
          mode: cfg.mode,
          eventType: 'ERROR',
          message: `Scheduler error: ${err.message}`,
        });
      }
    }

    // Keep open positions protected by SL/Target/Trailing/Square-Off even when entry watchers are paused (e.g. after boot)
    const openOwners = db.all(
      `SELECT DISTINCT p.user_id, p.mode
       FROM positions p
       INNER JOIN users u ON u.id = p.user_id
       WHERE p.status = 'OPEN' AND COALESCE(u.is_active, 1) = 1`
    );
    for (const row of openOwners) {
      const mtmKey = `${row.user_id}:${row.mode}`;
      if (mtmChecked.has(mtmKey)) continue;
      mtmChecked.add(mtmKey);
      try {
        await markToMarketAndCheckExits(pythonBin, row.user_id, row.mode);
      } catch (err) {
        logTradeEvent(row.user_id, {
          mode: row.mode,
          eventType: 'ERROR',
          message: `Open-position MTM warning: ${err.message}`,
        });
      }
    }

    // Phase 1: Sample 15-minute post-exit option prices for recently closed trades (throttled every 2m)
    try {
      await samplePostExitTelemetry(pythonBin);
    } catch {
      // Non-fatal telemetry sampling
    }

    // Phase 2/3: Nightly EOD 15:45 IST learning cycle (runs once per IST trading day after market close)
    try {
      await runEodLearningSweep(pythonBin);
    } catch {
      // Non-fatal EOD sweep
    }
  } finally {
    tickInProgress = false;
  }
}

async function runEodLearningSweep(pythonBin, { nowMs = Date.now(), force = false } = {}) {
  if (!force && !isAfterEodLearningIst(nowMs, '15:45')) return { ran: 0 };
  const todayIst = getIstDateKey(new Date(nowMs));
  const cfgs = db.all(
    `SELECT c.* FROM auto_configs c
     INNER JOIN users u ON u.id = c.user_id
     WHERE c.use_self_learning = 1
       AND COALESCE(u.is_active, 1) = 1
       AND (c.last_eod_learning_date IS NULL OR c.last_eod_learning_date <> ?)`,
    [todayIst]
  );
  let ran = 0;
  for (const cfg of cfgs) {
    try {
      const res = await retrainLearning(pythonBin, cfg.user_id, cfg.id);
      const nowStr = new Date(nowMs).toISOString();
      db.run('UPDATE auto_configs SET last_eod_learning_date = ?, updated_at = ? WHERE id = ?', [todayIst, nowStr, cfg.id]);
      ran += 1;

      const advisor = res?.state?.param_advisor || null;
      const drift = advisor?.drift_alert || null;
      let hasHistory = false;
      if (cfg.param_history_json) {
        try { hasHistory = JSON.parse(cfg.param_history_json).length > 0; } catch { hasHistory = false; }
      }

      // Layer 4: Automatic Rollback Circuit Breaker if recent 8-trade WR < 35% & negative 5-trade PnL
      if (drift?.should_rollback && hasHistory) {
        try {
          rollbackLearningParameters(cfg.user_id, cfg.id, {
            reason: `Auto-rollback circuit breaker (${drift.note})`,
          });
        } catch (rbErr) {
          logTradeEvent(cfg.user_id, {
            configId: cfg.id,
            mode: cfg.mode,
            eventType: 'ERROR',
            message: `Auto-rollback warning: ${rbErr.message}`,
          });
        }
      } else if (cfg.auto_apply_learning && advisor?.ready) {
        // Layer 2/4: Auto-Apply bounded EOD recommendations (only outside market hours!)
        try {
          applyLearningRecommendations(cfg.user_id, cfg.id, {
            scope: cfg.use_dual_profile_routing ? 'dual_profiles' : 'overall',
            source: 'auto_eod',
            nowMs,
          });
        } catch (apErr) {
          logTradeEvent(cfg.user_id, {
            configId: cfg.id,
            mode: cfg.mode,
            eventType: 'ERROR',
            message: `EOD auto-apply warning: ${apErr.message}`,
          });
        }
      }
    } catch (err) {
      logTradeEvent(cfg.user_id, {
        configId: cfg.id,
        mode: cfg.mode,
        eventType: 'ERROR',
        message: `EOD learning sweep warning: ${err.message}`,
      });
    }
  }
  return { ran };
}

function startScheduler(pythonBin) {
  if (schedulerTimer) return;
  schedulerTimer = setInterval(() => {
    runSchedulerCycle(pythonBin).catch((err) => {
      console.error('Auto-trader scheduler cycle error:', err.message);
    });
  }, CONFIG.autoSchedulerIntervalMs);
  schedulerTimer.unref?.();
}

function stopScheduler() {
  if (schedulerTimer) {
    clearInterval(schedulerTimer);
    schedulerTimer = null;
  }
}

async function listContracts(pythonBin, userId, { symbol = '^NSEI', dataSource = 'sample', expiry = null } = {}) {
  const cleanSymbol = sanitizeSymbol(symbol || '^NSEI');
  const cleanSource = ['sample', 'eod_free', 'live', '5paisa', 'mofsl', 'nifty50_cache'].includes(dataSource) ? dataSource : 'sample';
  let brokerCreds = null;
  let spawnEnv = build5PaisaChildEnv(null, { allowHostEnv: false });
  if (['5paisa', 'mofsl', 'truedata'].includes(cleanSource)) {
    const ctx = resolve5PaisaMarketDataContext(userId, cleanSource);
    brokerCreds = ctx.creds;
    spawnEnv = ctx.env;
  }
  const res = await runAutoTrader(pythonBin, {
    action: 'list_contracts',
    symbol: cleanSymbol,
    data_source: cleanSource,
    expiry: expiry || '',
    broker_credentials: brokerCreds,
  }, 30000, { env: spawnEnv });
  if (!res.ok) {
    throw new Error(res.error || 'Could not load option contracts.');
  }
  return res;
}

function getDailyPnlBreakdown(userId, mode = 'all') {
  const params = [userId];
  let modeSql = '';
  if (mode === 'paper' || mode === 'live') {
    modeSql = ' AND mode = ?';
    params.push(mode);
  }
  const rows = db.all(
    `SELECT id, mode, broker, broker_order_id, symbol, option_type, strike, expiry, contract_symbol, quantity,
            entry_spot, entry_price, current_price, exit_spot, exit_price, status,
            entry_reason, exit_reason, unrealized_pnl, realized_pnl, fees, opened_at, closed_at
     FROM positions
     WHERE user_id = ?${modeSql}
     ORDER BY COALESCE(closed_at, opened_at) DESC
     LIMIT 500`,
    params
  );

  const byDate = new Map();
  for (const r of rows) {
    const rawTs = r.status === 'CLOSED' ? (r.closed_at || r.opened_at) : r.opened_at;
    const dayKey = rawTs ? getIstDateKey(rawTs) : 'unknown';
    if (!byDate.has(dayKey)) {
      byDate.set(dayKey, {
        date: dayKey,
        trades: 0,
        openCount: 0,
        closedCount: 0,
        wins: 0,
        losses: 0,
        ceCount: 0,
        peCount: 0,
        realizedPnl: 0,
        unrealizedPnl: 0,
        paperPnl: 0,
        actualLivePnl: 0,
        simulatedInLivePnl: 0,
        fees: 0,
        netPnl: 0,
        details: [],
      });
    }
    const bucket = byDate.get(dayKey);
    bucket.trades += 1;
    if (r.option_type === 'CE') bucket.ceCount += 1;
    if (r.option_type === 'PE') bucket.peCount += 1;
    const fees = Number(r.fees || 0);
    bucket.fees += fees;

    const broker = String(r.broker || (r.mode === 'live' ? '5paisa' : 'paper')).toLowerCase();
    const verifiedLive = isVerifiedLivePosition(r);
    const rowPnl = r.status === 'CLOSED' ? Number(r.realized_pnl || 0) : Number(r.unrealized_pnl || 0);
    if (r.status === 'CLOSED') {
      bucket.closedCount += 1;
      bucket.realizedPnl += rowPnl;
      if (rowPnl > 0) bucket.wins += 1;
      else if (rowPnl < 0) bucket.losses += 1;
    } else {
      bucket.openCount += 1;
      bucket.unrealizedPnl += rowPnl;
    }
    if (r.mode === 'live') {
      if (verifiedLive) bucket.actualLivePnl += rowPnl;
      else bucket.simulatedInLivePnl += rowPnl;
    } else {
      bucket.paperPnl += rowPnl;
    }

    bucket.details.push({
      id: r.id,
      mode: r.mode,
      broker,
      brokerOrderId: r.broker_order_id || null,
      isVerifiedLive: verifiedLive,
      contractSymbol: r.contract_symbol,
      optionType: r.option_type,
      strike: Number(r.strike),
      quantity: Number(r.quantity),
      entryPrice: Number(r.entry_price),
      exitPrice: r.exit_price !== null && r.exit_price !== undefined ? Number(r.exit_price) : Number(r.current_price),
      status: r.status,
      pnl: round2(rowPnl),
      fees: round2(fees),
      entryReason: r.entry_reason || '',
      exitReason: r.exit_reason || '',
      openedAt: r.opened_at,
      closedAt: r.closed_at,
    });
  }

  return Array.from(byDate.values())
    .sort((a, b) => b.date.localeCompare(a.date))
    .map((d) => ({
      ...d,
      realizedPnl: round2(d.realizedPnl),
      unrealizedPnl: round2(d.unrealizedPnl),
      paperPnl: round2(d.paperPnl),
      actualLivePnl: round2(d.actualLivePnl),
      simulatedInLivePnl: round2(d.simulatedInLivePnl),
      fees: round2(d.fees),
      netPnl: round2(d.realizedPnl + d.unrealizedPnl),
    }));
}

const ARENA_REGIMES = ['TRENDING_BULL', 'TRENDING_BEAR', 'RANGE_BOUND', 'HIGH_VOL_SHOCK'];

const ARENA_VARIANTS = [
  {
    key: 'ML_META_STRATEGY',
    tag: 'ARENA:ML_META_STRATEGY',
    label: 'ML Quant Stack',
    strategyMode: 'ML_META_STRATEGY',
    autoSwitchProfile: 'NEUTRAL',
    optionType: 'AUTO',
    stopLossPct: 15, targetPct: 28, trailingSlPct: 10,
    minSignalScore: 1, resistanceBufferPct: 0.35, metaMinProb: 0.55,
    riskPerTradePct: 1.0, maxTradesPerSession: 8, cooldownMinutes: 15,
    useRegimeFilter: 1, useMetaLabeling: 1, useTripleBarrier: 1, useVolSizing: 1, useNewsFilter: 1, useSelfLearning: 1,
  },
  {
    key: 'REGIME_ADAPTIVE',
    tag: 'ARENA:REGIME_ADAPTIVE',
    label: 'Regime-Adaptive',
    strategyMode: 'REGIME_ADAPTIVE',
    autoSwitchProfile: 'NEUTRAL',
    optionType: 'AUTO',
    stopLossPct: 15, targetPct: 28, trailingSlPct: 10,
    minSignalScore: 1, resistanceBufferPct: 0.35, metaMinProb: 0.55,
    riskPerTradePct: 1.0, maxTradesPerSession: 8, cooldownMinutes: 15,
    useRegimeFilter: 1, useMetaLabeling: 0, useTripleBarrier: 0, useVolSizing: 0, useNewsFilter: 0, useSelfLearning: 0,
  },
  {
    key: 'BREAKOUT_BUY_CE',
    tag: 'ARENA:BREAKOUT_BUY_CE',
    label: 'Breakout Buy CE',
    strategyMode: 'BREAKOUT_BUY_CE',
    autoSwitchProfile: 'NEUTRAL',
    optionType: 'CE',
    stopLossPct: 15, targetPct: 28, trailingSlPct: 10,
    minSignalScore: 1, resistanceBufferPct: 0.35, metaMinProb: 0.55,
    riskPerTradePct: 1.0, maxTradesPerSession: 8, cooldownMinutes: 15,
    useRegimeFilter: 0, useMetaLabeling: 0, useTripleBarrier: 0, useVolSizing: 0, useNewsFilter: 0, useSelfLearning: 0,
  },
  {
    key: 'REJECTION_BUY_PE',
    tag: 'ARENA:REJECTION_BUY_PE',
    label: 'Rejection Buy PE',
    strategyMode: 'REJECTION_BUY_PE',
    autoSwitchProfile: 'NEUTRAL',
    optionType: 'PE',
    stopLossPct: 15, targetPct: 28, trailingSlPct: 10,
    minSignalScore: 1, resistanceBufferPct: 0.35, metaMinProb: 0.55,
    riskPerTradePct: 1.0, maxTradesPerSession: 8, cooldownMinutes: 15,
    useRegimeFilter: 0, useMetaLabeling: 0, useTripleBarrier: 0, useVolSizing: 0, useNewsFilter: 0, useSelfLearning: 0,
  },
  {
    key: 'AUTO_SWITCH_CE_PE:CONSERVATIVE',
    tag: 'ARENA:AUTO_SWITCH_CE_PE:CONSERVATIVE',
    label: 'Auto Switch · Conservative',
    strategyMode: 'AUTO_SWITCH_CE_PE',
    autoSwitchProfile: 'CONSERVATIVE',
    optionType: 'AUTO',
    stopLossPct: 12, targetPct: 20, trailingSlPct: 8,
    minSignalScore: 1, resistanceBufferPct: 0.35, metaMinProb: 0.55,
    riskPerTradePct: 0.75, maxTradesPerSession: 5, cooldownMinutes: 25,
    useRegimeFilter: 0, useMetaLabeling: 0, useTripleBarrier: 0, useVolSizing: 0, useNewsFilter: 0, useSelfLearning: 0,
  },
  {
    key: 'AUTO_SWITCH_CE_PE:NEUTRAL',
    tag: 'ARENA:AUTO_SWITCH_CE_PE:NEUTRAL',
    label: 'Auto Switch · Neutral',
    strategyMode: 'AUTO_SWITCH_CE_PE',
    autoSwitchProfile: 'NEUTRAL',
    optionType: 'AUTO',
    stopLossPct: 15, targetPct: 28, trailingSlPct: 10,
    minSignalScore: 1, resistanceBufferPct: 0.35, metaMinProb: 0.55,
    riskPerTradePct: 1.0, maxTradesPerSession: 8, cooldownMinutes: 15,
    useRegimeFilter: 0, useMetaLabeling: 0, useTripleBarrier: 0, useVolSizing: 0, useNewsFilter: 0, useSelfLearning: 0,
  },
  {
    key: 'AUTO_SWITCH_CE_PE:AGGRESSIVE',
    tag: 'ARENA:AUTO_SWITCH_CE_PE:AGGRESSIVE',
    label: 'Auto Switch · Aggressive',
    strategyMode: 'AUTO_SWITCH_CE_PE',
    autoSwitchProfile: 'AGGRESSIVE',
    optionType: 'AUTO',
    stopLossPct: 20, targetPct: 40, trailingSlPct: 14,
    minSignalScore: 1, resistanceBufferPct: 0.35, metaMinProb: 0.55,
    riskPerTradePct: 1.5, maxTradesPerSession: 12, cooldownMinutes: 8,
    useRegimeFilter: 0, useMetaLabeling: 0, useTripleBarrier: 0, useVolSizing: 0, useNewsFilter: 0, useSelfLearning: 0,
  },
  {
    key: 'CREDIT_SPREAD',
    tag: 'ARENA:CREDIT_SPREAD',
    label: 'Regime Credit Spreads (Sell)',
    strategyMode: 'CREDIT_SPREAD',
    autoSwitchProfile: 'NEUTRAL',
    optionType: 'AUTO',
    stopLossPct: 25, targetPct: 55, trailingSlPct: 0,
    minSignalScore: 1, resistanceBufferPct: 0.35, metaMinProb: 0.55,
    riskPerTradePct: 1.0, maxTradesPerSession: 4, cooldownMinutes: 20,
    useRegimeFilter: 1, useMetaLabeling: 0, useTripleBarrier: 0, useVolSizing: 0, useNewsFilter: 1, useSelfLearning: 0,
  },
  {
    key: 'IRON_CONDOR_RANGE',
    tag: 'ARENA:IRON_CONDOR_RANGE',
    label: 'Range Iron Condor (4-Leg Sell)',
    strategyMode: 'IRON_CONDOR_RANGE',
    autoSwitchProfile: 'NEUTRAL',
    optionType: 'AUTO',
    stopLossPct: 25, targetPct: 50, trailingSlPct: 0,
    minSignalScore: 1, resistanceBufferPct: 0.35, metaMinProb: 0.55,
    riskPerTradePct: 1.0, maxTradesPerSession: 2, cooldownMinutes: 30,
    useRegimeFilter: 1, useMetaLabeling: 0, useTripleBarrier: 0, useVolSizing: 0, useNewsFilter: 1, useSelfLearning: 0,
  },
];

function variantKeyFromStrategy(strategyMode, autoSwitchProfile) {
  const sm = String(strategyMode || 'AUTO_SWITCH_CE_PE').toUpperCase();
  if (sm === 'AUTO_SWITCH_CE_PE') {
    const prof = ['CONSERVATIVE', 'NEUTRAL', 'AGGRESSIVE'].includes(String(autoSwitchProfile || '').toUpperCase())
      ? String(autoSwitchProfile).toUpperCase()
      : 'NEUTRAL';
    return `AUTO_SWITCH_CE_PE:${prof}`;
  }
  return sm;
}

async function getBayesianSelector(pythonBin, userId, {
  mode = 'paper',
  configId = null,
  labsArtifact = null,
} = {}) {
  const entitlements = getUserEntitlements(userId);
  const requestedMode = mode === 'live' && entitlements?.canLiveTrade ? 'live' : 'paper';
  let cfg = configId
    ? db.get('SELECT * FROM auto_configs WHERE id = ? AND user_id = ?', [configId, userId])
    : db.get(
      'SELECT * FROM auto_configs WHERE user_id = ? AND mode = ? AND arena_tag IS NULL ORDER BY created_at ASC LIMIT 1',
      [userId, requestedMode]
    );
  if (configId && !cfg) {
    const err = new Error('Automation config not found.');
    err.statusCode = 404;
    throw err;
  }
  if (!cfg) cfg = ensureDefaultConfig(userId);
  if (!cfg) throw new Error('No automation config is available for Bayesian advice.');
  if (cfg.mode === 'live' && !entitlements?.canLiveTrade) {
    const err = new Error('Live Bayesian advice requires Live trading access.');
    err.statusCode = 403;
    throw err;
  }

  const cleanMode = cfg.mode === 'live' ? 'live' : 'paper';
  const signal = await evaluateConfig(pythonBin, userId, cfg.id, {
    persistSignal: false,
    includeIntradayBars: true,
  });
  const closedTrades = db.all(
    `SELECT id, spread_group_id, spread_type, entry_price, stop_loss_price,
            quantity, max_loss_cap, realized_pnl, entry_context_json
     FROM positions
     WHERE user_id = ? AND mode = ? AND symbol = ? AND status = 'CLOSED'
     ORDER BY COALESCE(closed_at, opened_at) DESC
     LIMIT 2000`,
    [userId, cleanMode, cfg.symbol]
  );
  const candidates = ARENA_VARIANTS.map((variant) => ({ key: variant.key, label: variant.label }));
  const currentStrategy = variantKeyFromStrategy(cfg.strategy_mode, cfg.auto_switch_profile);

  return calculateBayesianSelector({
    bars: signal.intraday_bars,
    artifact: labsArtifact,
    snapshotRegime: signal.regime_state,
    trades: closedTrades,
    candidates,
    currentStrategy,
    isSimulated: signal.is_simulated !== false,
  });
}

function sanitizeExpiryDate(raw) {
  const s = String(raw || '').trim();
  return /^\d{4}-\d{2}-\d{2}$/.test(s) ? s : null;
}

function upsertArenaVariantConfig(userId, v, { symbol = '^NSEI', dataSource = 'sample', expiry = null, isEnabled = 0 } = {}) {
  const cleanSym = sanitizeSymbol(symbol);
  const cleanSrc = ['sample', 'eod_free', 'live', '5paisa', 'mofsl', 'nifty50_cache'].includes(String(dataSource || 'sample'))
    ? String(dataSource)
    : 'sample';
  const cleanExpiry = sanitizeExpiryDate(expiry);
  const now = new Date().toISOString();
  let row = db.get(
    `SELECT * FROM auto_configs WHERE user_id = ? AND arena_tag = ?`,
    [userId, v.tag]
  );
  if (row) {
    db.run(
      `UPDATE auto_configs
       SET name = ?, symbol = ?, mode = 'paper', option_type = ?, strategy_mode = ?, auto_switch_profile = ?,
           stop_loss_pct = ?, target_pct = ?, trailing_sl_pct = ?, resistance_buffer_pct = ?,
           min_signal_score = ?, max_open_positions = 1, max_daily_loss = 15000, cooldown_minutes = ?,
           max_trades_per_session = ?, data_source = ?, selected_expiry = ?,
           use_regime_filter = ?, use_meta_labeling = ?, meta_min_prob = ?,
           use_triple_barrier = ?, use_vol_sizing = ?, risk_per_trade_pct = ?,
           use_news_filter = ?, use_self_learning = ?,
           is_enabled = ?, kill_switch = 0, updated_at = ?
       WHERE id = ?`,
      [
        `Arena · ${v.label}`, cleanSym, v.optionType, v.strategyMode, v.autoSwitchProfile,
        v.stopLossPct, v.targetPct, v.trailingSlPct, v.resistanceBufferPct,
        v.minSignalScore, v.cooldownMinutes, v.maxTradesPerSession, cleanSrc, cleanExpiry,
        v.useRegimeFilter, v.useMetaLabeling, v.metaMinProb,
        v.useTripleBarrier, v.useVolSizing, v.riskPerTradePct,
        v.useNewsFilter, v.useSelfLearning,
        isEnabled ? 1 : 0, now, row.id,
      ]
    );
    return db.get(`SELECT * FROM auto_configs WHERE id = ?`, [row.id]);
  }
  const id = generateId('cfg');
  db.run(
    `INSERT INTO auto_configs (
      id, user_id, name, symbol, mode, option_type, strategy_mode, auto_switch_profile, arena_tag,
      strike_mode, selected_expiry, lots, lot_size, stop_loss_pct, target_pct, trailing_sl_pct,
      resistance_buffer_pct, min_signal_score, max_open_positions, max_daily_loss, cooldown_minutes,
      max_trades_per_session, data_source,
      use_regime_filter, use_meta_labeling, meta_min_prob,
      use_triple_barrier, use_vol_sizing, risk_per_trade_pct,
      use_news_filter, use_self_learning,
      is_enabled, kill_switch, created_at, updated_at
    ) VALUES (?, ?, ?, ?, 'paper', ?, ?, ?, ?, 'ATM', ?, 1, 65, ?, ?, ?, ?, ?, 1, 15000, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)`,
    [
      id, userId, `Arena · ${v.label}`, cleanSym, v.optionType, v.strategyMode, v.autoSwitchProfile, v.tag,
      cleanExpiry,
      v.stopLossPct, v.targetPct, v.trailingSlPct, v.resistanceBufferPct, v.minSignalScore,
      v.cooldownMinutes, v.maxTradesPerSession, cleanSrc,
      v.useRegimeFilter, v.useMetaLabeling, v.metaMinProb,
      v.useTripleBarrier, v.useVolSizing, v.riskPerTradePct,
      v.useNewsFilter, v.useSelfLearning,
      isEnabled ? 1 : 0, now, now,
    ]
  );
  return db.get(`SELECT * FROM auto_configs WHERE id = ?`, [id]);
}

function startPaperArena(userId, { symbol = '^NSEI', dataSource = 'sample', strategyKey = null, expiry = null } = {}) {
  const cleanSym = sanitizeSymbol(symbol);
  const cleanExpiry = sanitizeExpiryDate(expiry);
  const requestedKey = String(strategyKey || '').trim().toUpperCase();
  const variant = requestedKey
    ? ARENA_VARIANTS.find((v) => v.key === requestedKey)
    : ARENA_VARIANTS[0];
  if (!variant) {
    throw new Error(`Unknown strategy variant: ${requestedKey}`);
  }
  const now = new Date().toISOString();
  let selectedRow = null;
  db.transaction(() => {
    // Pause all other arena variants so all variants never run automatically together
    db.run(
      `UPDATE auto_configs SET is_enabled = 0, updated_at = ? WHERE user_id = ? AND arena_tag IS NOT NULL`,
      [now, userId]
    );
    selectedRow = upsertArenaVariantConfig(userId, variant, {
      symbol: cleanSym,
      dataSource,
      expiry: cleanExpiry,
      isEnabled: 1,
    });
  });
  const maturityTxt = cleanExpiry ? ` · expiry ${cleanExpiry}` : ' · nearest weekly expiry';
  logTradeEvent(userId, {
    configId: selectedRow?.id || null,
    mode: 'paper',
    eventType: 'SIGNAL',
    message: `Paper Strategy selected: ${variant.label} on ${cleanSym} (${dataSource}${maturityTxt}). Manual click-to-run enabled.`,
  });
  return {
    configs: selectedRow ? [formatConfig(selectedRow)] : [],
    selectedStrategy: variant.key,
    selectedExpiry: cleanExpiry,
    ...getPaperArenaStats(userId),
  };
}

function stopPaperArena(userId) {
  const now = new Date().toISOString();
  db.run(
    `UPDATE auto_configs SET is_enabled = 0, updated_at = ? WHERE user_id = ? AND arena_tag IS NOT NULL`,
    [now, userId]
  );
  logTradeEvent(userId, {
    mode: 'paper',
    eventType: 'SIGNAL',
    message: 'Paper Strategy Arena PAUSED.',
  });
  return getPaperArenaStats(userId);
}

function resetPaperArena(userId) {
  const now = new Date().toISOString();
  db.transaction(() => {
    const arenaRows = db.all(
      `SELECT id FROM auto_configs WHERE user_id = ? AND arena_tag IS NOT NULL`,
      [userId]
    );
    const ids = arenaRows.map((r) => r.id);
    if (ids.length) {
      const ph = ids.map(() => '?').join(',');
      db.run(`DELETE FROM positions WHERE user_id = ? AND mode = 'paper' AND config_id IN (${ph})`, [userId, ...ids]);
      db.run(`UPDATE auto_configs SET is_enabled = 0, kill_switch = 0, last_signal = NULL, updated_at = ? WHERE user_id = ? AND arena_tag IS NOT NULL`, [now, userId]);
    }
  });
  logTradeEvent(userId, {
    mode: 'paper',
    eventType: 'SIGNAL',
    message: 'Paper Strategy Arena reset (arena positions cleared; primary paper trades preserved).',
  });
  return getPaperArenaStats(userId);
}

async function runPaperArenaTick(pythonBin, userId, { symbol = null, dataSource = null, strategyKey = null, expiry = null } = {}) {
  const requestedKey = String(strategyKey || '').trim().toUpperCase();
  const cleanExpiry = sanitizeExpiryDate(expiry);
  let targetCfgs = [];
  if (requestedKey) {
    const variant = ARENA_VARIANTS.find((v) => v.key === requestedKey);
    if (!variant) {
      throw new Error(`Unknown strategy variant: ${requestedKey}`);
    }
    const existing = db.get(`SELECT * FROM auto_configs WHERE user_id = ? AND arena_tag = ?`, [userId, variant.tag]);
    const effSym = symbol || existing?.symbol || '^NSEI';
    const effSrc = dataSource || existing?.data_source || 'sample';
    const effExp = cleanExpiry !== null ? cleanExpiry : (existing?.selected_expiry || null);
    const now = new Date().toISOString();
    let cfgRow = null;
    db.transaction(() => {
      db.run(`UPDATE auto_configs SET is_enabled = 0, updated_at = ? WHERE user_id = ? AND arena_tag IS NOT NULL`, [now, userId]);
      cfgRow = upsertArenaVariantConfig(userId, variant, {
        symbol: effSym,
        dataSource: effSrc,
        expiry: effExp,
        isEnabled: 0,
      });
    });
    targetCfgs = [cfgRow];
  } else {
    targetCfgs = db.all(
      `SELECT * FROM auto_configs WHERE user_id = ? AND mode = 'paper' AND arena_tag IS NOT NULL AND is_enabled = 1 AND kill_switch = 0`,
      [userId]
    ).slice(0, 1);
  }
  if (!targetCfgs.length) {
    throw new Error('Select a strategy and option maturity, then click Run Strategy.');
  }
  await markToMarketAndCheckExits(pythonBin, userId, 'paper', {
    spotShockPct: Number(((Math.random() - 0.45) * 1.4).toFixed(2)),
  });
  const actions = [];
  for (const cfg of targetCfgs) {
    const activeExpiry = cleanExpiry !== null ? cleanExpiry : (cfg.selected_expiry || null);
    try {
      const sig = await evaluateConfig(pythonBin, userId, cfg.id);
      const isSpreadAction = ['SELL_CALL_SPREAD', 'SELL_PUT_SPREAD', 'SELL_IRON_CONDOR'].includes(sig.action);
      if (isSpreadAction) {
        const existingSpread = db.get(
          `SELECT spread_group_id FROM positions WHERE config_id = ? AND mode = 'paper' AND status = 'OPEN' AND spread_group_id IS NOT NULL LIMIT 1`,
          [cfg.id]
        );
        if (existingSpread) {
          actions.push({ configId: cfg.id, tag: cfg.arena_tag, action: 'HOLD_SPREAD', reason: 'Spread already open', expiry: activeExpiry, spreadGroupId: existingSpread.spread_group_id });
          continue;
        }
        const spread = await openSpreadPosition(pythonBin, {
          userId,
          configId: cfg.id,
          mode: 'paper',
          evalRes: sig,
          customReason: `[Manual Run${activeExpiry ? ` · ${activeExpiry}` : ''}] ${sig.reason}`,
        });
        actions.push({ configId: cfg.id, tag: cfg.arena_tag, action: sig.action, expiry: activeExpiry, spreadGroupId: spread.spreadGroupId });
        continue;
      }
      if (sig.action !== 'BUY_CE' && sig.action !== 'BUY_PE') {
        actions.push({ configId: cfg.id, tag: cfg.arena_tag, action: 'HOLD', reason: sig.reason, expiry: activeExpiry });
        continue;
      }
      const optSide = sig.action === 'BUY_CE' ? 'CE' : 'PE';
      const openPos = db.all(
        `SELECT * FROM positions WHERE config_id = ? AND mode = 'paper' AND status = 'OPEN'`,
        [cfg.id]
      );
      if (openPos.some((p) => p.option_type === optSide)) {
        actions.push({ configId: cfg.id, tag: cfg.arena_tag, action: `HOLD_${optSide}`, reason: 'Position already open', expiry: activeExpiry });
        continue;
      }
      for (const opp of openPos) {
        if (cfg.enable_direction_flip) {
          await closePosition(pythonBin, {
            userId,
            positionId: opp.id,
            exitSpotOverride: sig.spot,
            reason: `ARENA_FLIP_TO_${optSide}`,
            eventType: 'FLIP_SWITCH',
          });
        }
      }
      const opened = await openPosition(pythonBin, {
        userId,
        configId: cfg.id,
        mode: 'paper',
        forceOptionType: optSide,
        forceExpiry: activeExpiry || null,
        customReason: `[Manual Run${activeExpiry ? ` · ${activeExpiry}` : ''}] ${sig.reason}`,
        enforceOptionAnalysis: true,
      });
      actions.push({ configId: cfg.id, tag: cfg.arena_tag, action: sig.action, expiry: activeExpiry, positionId: opened.position?.id || null });
    } catch (err) {
      actions.push({ configId: cfg.id, tag: cfg.arena_tag, action: 'SKIP', expiry: activeExpiry, reason: err.message });
    }
  }
  return { actions, ranStrategy: requestedKey || null, selectedExpiry: cleanExpiry, ...getPaperArenaStats(userId) };
}

function getPaperArenaStats(userId) {
  const arenaCfgs = db.all(
    `SELECT * FROM auto_configs WHERE user_id = ? AND arena_tag IS NOT NULL`,
    [userId]
  );
  const cfgById = new Map(arenaCfgs.map((c) => [c.id, c]));
  const cfgByTag = new Map(arenaCfgs.map((c) => [c.arena_tag, c]));
  const positions = db.all(
    `SELECT * FROM positions WHERE user_id = ? AND mode = 'paper' ORDER BY COALESCE(closed_at, opened_at) ASC`,
    [userId]
  );

  const buckets = new Map();
  for (const v of ARENA_VARIANTS) {
    const cfg = cfgByTag.get(v.tag) || null;
    buckets.set(v.key, {
      key: v.key,
      label: v.label,
      strategyMode: v.strategyMode,
      autoSwitchProfile: v.autoSwitchProfile,
      configId: cfg?.id || null,
      symbol: cfg?.symbol || null,
      selectedExpiry: cfg?.selected_expiry || null,
      isEnabled: Boolean(cfg?.is_enabled),
      openCount: 0,
      closedCount: 0,
      wins: 0,
      losses: 0,
      grossProfit: 0,
      grossLoss: 0,
      realizedPnl: 0,
      unrealizedPnl: 0,
      fees: 0,
      holdMinutesSum: 0,
      cumPnl: 0,
      peakPnl: 0,
      maxDrawdown: 0,
      regimes: Object.fromEntries(ARENA_REGIMES.map((rg) => [rg, { trades: 0, wins: 0, netPnl: 0, grossProfit: 0, grossLoss: 0 }])),
    });
  }

  for (const p of positions) {
    let ctx = null;
    if (p.entry_context_json) {
      try { ctx = JSON.parse(p.entry_context_json); } catch { ctx = null; }
    }
    const cfg = p.config_id ? cfgById.get(p.config_id) : null;
    const sm = ctx?.strategy_mode || cfg?.strategy_mode;
    const prof = ctx?.auto_switch_profile || cfg?.auto_switch_profile || 'NEUTRAL';
    if (!sm) continue;
    const key = variantKeyFromStrategy(sm, prof);
    const b = buckets.get(key);
    if (!b) continue;

    b.fees += Number(p.fees || 0);
    if (p.status === 'OPEN') {
      b.openCount += 1;
      b.unrealizedPnl += Number(p.unrealized_pnl || 0);
      continue;
    }

    const pnl = Number(p.realized_pnl || 0);
    b.closedCount += 1;
    b.realizedPnl += pnl;
    if (pnl > 0) {
      b.wins += 1;
      b.grossProfit += pnl;
    } else if (pnl < 0) {
      b.losses += 1;
      b.grossLoss += Math.abs(pnl);
    }
    const openMs = Date.parse(p.opened_at);
    const closeMs = Date.parse(p.closed_at || p.updated_at);
    if (Number.isFinite(openMs) && Number.isFinite(closeMs) && closeMs >= openMs) {
      b.holdMinutesSum += (closeMs - openMs) / 60000;
    }
    b.cumPnl += pnl;
    if (b.cumPnl > b.peakPnl) b.peakPnl = b.cumPnl;
    const dd = b.cumPnl - b.peakPnl;
    if (dd < b.maxDrawdown) b.maxDrawdown = dd;

    const rgRaw = String(ctx?.regime_state || '').toUpperCase();
    if (b.regimes[rgRaw]) {
      const cell = b.regimes[rgRaw];
      cell.trades += 1;
      cell.netPnl += pnl;
      if (pnl > 0) { cell.wins += 1; cell.grossProfit += pnl; }
      else if (pnl < 0) { cell.grossLoss += Math.abs(pnl); }
    }
  }

  const variants = [...buckets.values()].map((b) => {
    const winRatePct = b.closedCount ? (b.wins / b.closedCount) * 100 : 0;
    const profitFactor = b.grossLoss > 0 ? (b.grossProfit / b.grossLoss) : (b.grossProfit > 0 ? 9.99 : 0);
    const expectancy = b.closedCount ? (b.realizedPnl / b.closedCount) : 0;
    const avgHoldMin = b.closedCount ? (b.holdMinutesSum / b.closedCount) : 0;
    const netPnl = b.realizedPnl + b.unrealizedPnl;

    let bestRegime = null;
    let worstRegime = null;
    const regimeStats = {};
    for (const rg of ARENA_REGIMES) {
      const c = b.regimes[rg];
      const rs = {
        trades: c.trades,
        winRatePct: round2(c.trades ? (c.wins / c.trades) * 100 : 0),
        netPnl: round2(c.netPnl),
        profitFactor: round2(c.grossLoss > 0 ? c.grossProfit / c.grossLoss : (c.grossProfit > 0 ? 9.99 : 0)),
      };
      regimeStats[rg] = rs;
      if (c.trades > 0) {
        if (!bestRegime || c.netPnl > bestRegime.netPnl) bestRegime = { regime: rg, netPnl: round2(c.netPnl) };
        if (!worstRegime || c.netPnl < worstRegime.netPnl) worstRegime = { regime: rg, netPnl: round2(c.netPnl) };
      }
    }

    return {
      key: b.key,
      label: b.label,
      strategyMode: b.strategyMode,
      autoSwitchProfile: b.autoSwitchProfile,
      configId: b.configId,
      symbol: b.symbol,
      selectedExpiry: b.selectedExpiry,
      isEnabled: b.isEnabled,
      openCount: b.openCount,
      closedCount: b.closedCount,
      wins: b.wins,
      losses: b.losses,
      winRatePct: round2(winRatePct),
      realizedPnl: round2(b.realizedPnl),
      unrealizedPnl: round2(b.unrealizedPnl),
      netPnl: round2(netPnl),
      fees: round2(b.fees),
      profitFactor: round2(profitFactor),
      expectancy: round2(expectancy),
      maxDrawdown: round2(b.maxDrawdown),
      avgHoldMin: round2(avgHoldMin),
      bestRegime: bestRegime?.regime || null,
      worstRegime: worstRegime?.regime || null,
      readiness: b.closedCount >= 20 ? 'READY' : (b.closedCount > 0 ? 'COLLECTING' : 'IDLE'),
      regimes: regimeStats,
    };
  });

  variants.sort((a, b) => (b.netPnl - a.netPnl) || (b.closedCount - a.closedCount));
  const regimeLeaders = {};
  for (const rg of ARENA_REGIMES) {
    let leader = null;
    for (const v of variants) {
      const cell = v.regimes[rg];
      if (cell.trades > 0 && (!leader || cell.netPnl > leader.netPnl)) {
        leader = { key: v.key, label: v.label, netPnl: cell.netPnl, winRatePct: cell.winRatePct, trades: cell.trades };
      }
    }
    regimeLeaders[rg] = leader;
  }

  return {
    runningCount: variants.filter((v) => v.isEnabled).length,
    totalVariants: variants.length,
    totalClosedTrades: variants.reduce((s, v) => s + v.closedCount, 0),
    regimes: ARENA_REGIMES,
    variants,
    regimeLeaders,
  };
}

function getMicrostructureStatus({ symbol = null, token = null } = {}) {
  return microstructureEngine.getStatus({ symbol, token });
}

module.exports = {
  runTimeMachine,
  upsertFirstBreakoutConfig,
  saveFirstBreakoutConfig,
  getFirstBreakoutStatus,
  findFirstBreakoutConfig,
  enterFirstBreakout,
  runAutoTrader,
  ensureDefaultConfig,
  sanitizeConfigInput,
  listConfigs,
  formatConfig,
  computePnlSummary,
  getDashboardState,
  getDailyPnlBreakdown,
  getTradeReview,
  getBayesianSelector,
  getMicrostructureStatus,
  runTradeMonteCarlo,
  recordReconciliationAlert,
  listReconciliationAlerts,
  resolveReconciliationAlert,
  claimOrderIdempotency,
  completeOrderIdempotency,
  releaseOrderIdempotency,
  evaluatePreTradeRiskGate,
  getDailyRiskPnl,
  getDailyLossBlockMessage,
  confirmDirectionFlip,
  getLastDirectionFlipBarTimestamp,
  buildManualPositionPreview,
  listContracts,
  getLearningState,
  retrainLearning,
  resetLearningState,
  evaluateConfig,
  openPosition,
  closePosition,
  openSpreadPosition,
  closeSpreadGroup,
  closeSpreadSidePair,
  evaluateSpreadGroupExits,
  markToMarketAndCheckExits,
  runKillSwitch,
  runPaperReplay,
  resetPaperWallet,
  ARENA_VARIANTS,
  startPaperArena,
  stopPaperArena,
  resetPaperArena,
  getPaperArenaStats,
  runPaperArenaTick,
  testUserBroker,
  resolve5PaisaMarketDataContext,
  resolveUserLiveOrderContext,
  runSchedulerCycle,
  clearPendingSignal,
  stopAllWatchers,
  activateAutomationConfig,
  pauseAllWatchersOnBoot,
  startScheduler,
  stopScheduler,
  startWsFeed,
  stopWsFeed,
  reconnectWsFeed,
  syncWsSubscriptions,
  handleLiveTick,
  fivePaisaWsFeed,
  logTradeEvent,
  isPastEntryCutoffIst,
  isAfterEodLearningIst,
  isInsideMarketHoursIst,
  resolveDualProfileForContext,
  applyLearningRecommendations,
  rollbackLearningParameters,
  samplePostExitTelemetry,
  runEodLearningSweep,
  applyPositionPriceUpdateAndCheckExits,
  getLiveSimulatedDataBlockReason,
  getRiskBudgetBlockReason,
};
