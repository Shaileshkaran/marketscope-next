/**
 * IST-aware EOD, Bhavcopy, and RSS News pre-warming scheduler.
 *
 * Keeps L1 (memory) and L2 (disk/SQLite) warm for core presets so all <25
 * invite-only beta testers hit precomputed snapshots instead of spawning
 * redundant Python processes.
 *
 * Schedule (Asia/Kolkata, Mon-Fri):
 *   - 08:45 IST: Pre-market news pulse + warm eod_free snapshots
 *   - Every 15 min (09:00–16:00 IST): RSS news pulse for ^NSEI & ^NSEBANK
 *   - 16:15 IST: Refresh EOD OHLCV (nifty50_downloader) + FII/DII flows + re-warm
 *   - 18:30 IST: Sync official NSE F&O Bhavcopy + invalidate eod_free cache + re-warm
 */

const path = require('path');
const { CONFIG } = require('./config');
const db = require('./db');
const { analyzeCache, newsCache } = require('./concurrency');

const CORE_PRESETS = ['^NSEI', '^NSEBANK', 'RELIANCE.NS', 'HDFCBANK.NS', 'TCS.NS', 'INFY.NS'];
const NEWS_PULSE_SYMBOLS = ['^NSEI', '^NSEBANK'];

const BHAVCOPY_SCRIPT = path.join(CONFIG.rootDir, 'engine', 'providers', 'bhavcopy_fo.py');
const ANALYZE_SCRIPT = path.join(CONFIG.rootDir, 'engine', 'analyze.py');
const NEWS_SCRIPT = path.join(CONFIG.rootDir, 'engine', 'news_sentiment.py');
const NIFTY50_SCRIPT = path.join(CONFIG.rootDir, 'engine', 'nifty50_downloader.py');
const FII_DII_SCRIPT = path.join(CONFIG.rootDir, 'engine', 'fii_dii.py');

let tickTimer = null;
let runningJob = null;
let deps = null;

const state = {
  enabled: CONFIG.snapshotWarmupEnabled,
  startedAt: null,
  lastRunAt: null,
  lastJob: null,
  lastError: null,
  slotsExecuted: {}, // key -> YYYY-MM-DD (or YYYY-MM-DDTHH:MM for 15-min pulse)
  bhavcopy: null,
};

function getIstParts(now = new Date()) {
  const fmt = new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Asia/Kolkata',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    weekday: 'short',
    hour12: false,
  });
  const parts = Object.fromEntries(fmt.formatToParts(now).map((p) => [p.type, p.value]));
  const hour = Number.parseInt(parts.hour, 10) % 24;
  const minute = Number.parseInt(parts.minute, 10);
  const dateStr = `${parts.year}-${parts.month}-${parts.day}`;
  const isWeekday = !['Sat', 'Sun'].includes(parts.weekday);
  return { dateStr, hour, minute, minutesOfDay: hour * 60 + minute, isWeekday };
}

function recordSnapshotMeta(symbol, source, result) {
  if (!result || result?.meta?.is_demo) return;
  try {
    const now = new Date().toISOString();
    const meta = result.meta || {};
    db.run(
      `INSERT INTO market_snapshots (
         symbol, source, as_of_date, data_freshness, option_chain_source, option_expiry, bars_loaded, updated_at
       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
       ON CONFLICT(symbol, source) DO UPDATE SET
         as_of_date = excluded.as_of_date,
         data_freshness = excluded.data_freshness,
         option_chain_source = excluded.option_chain_source,
         option_expiry = excluded.option_expiry,
         bars_loaded = excluded.bars_loaded,
         updated_at = excluded.updated_at`,
      [
        symbol,
        source,
        String(meta.end_date || meta.as_of_iso || ''),
        String(meta.data_freshness || 'eod'),
        String(meta.option_chain_source || 'sample'),
        meta.option_expiry ? String(meta.option_expiry) : null,
        Number(meta.bars_loaded || 0),
        now,
      ]
    );
  } catch {
    // non-fatal metadata write
  }
}

async function warmNewsPulse(symbols = NEWS_PULSE_SYMBOLS) {
  if (!deps?.runPythonScript) return { ok: false, error: 'Scheduler not initialized' };
  const results = [];
  for (const sym of symbols) {
    try {
      const data = await deps.runPythonScript(NEWS_SCRIPT, ['--symbol', sym, '--max-items', '20'], 30000);
      if (deps.archiveNewsArticles) deps.archiveNewsArticles(sym, data);
      newsCache.set(`news|${sym}|0`, data, CONFIG.newsCacheTtlMs);
      results.push({ symbol: sym, ok: true, articles: data?.article_count || 0 });
    } catch (err) {
      results.push({ symbol: sym, ok: false, error: err.message });
    }
  }
  return { ok: true, job: 'news_pulse', results };
}

async function syncBhavcopy(force = false) {
  if (!deps?.runPythonScript) return { ok: false, error: 'Scheduler not initialized' };
  const args = ['--sync'];
  if (force) args.push('--force');
  const out = await deps.runPythonScript(BHAVCOPY_SCRIPT, args, 30000);
  state.bhavcopy = out;
  if (out?.synced) {
    analyzeCache.clearByPrefix('|eod_free|');
    analyzeCache.clearByPrefix('|nifty50_cache|');
    analyzeCache.clearByPrefix('|live|');
  }
  return out;
}

async function warmPresets(symbols = CORE_PRESETS, { period = '1y' } = {}) {
  if (!deps?.runPythonScript) return { ok: false, error: 'Scheduler not initialized' };
  const results = [];
  for (const sym of symbols) {
    try {
      const args = [
        '--symbol', sym,
        '--source', 'eod_free',
        '--horizon', '1',
        '--cost-bps', '5',
        '--threshold', '0.54',
        '--period', period,
      ];
      const data = await deps.runPythonScript(ANALYZE_SCRIPT, args, 45000);
      if (!data?.meta?.is_demo) {
        const fullKey = `full|eod_free|${sym}|1|5|0.54|${period}`;
        const fastKey = `fast|eod_free|${sym}|1|5|0.54|${period}`;
        analyzeCache.set(fullKey, data, CONFIG.eodCacheTtlMs);
        analyzeCache.set(fastKey, data, CONFIG.eodCacheTtlMs);
        recordSnapshotMeta(sym, 'eod_free', data);
      }
      results.push({
        symbol: sym,
        ok: true,
        source: data?.meta?.source,
        optionChainSource: data?.meta?.option_chain_source,
        endDate: data?.meta?.end_date,
      });
    } catch (err) {
      results.push({ symbol: sym, ok: false, error: err.message });
    }
  }
  return { ok: true, job: 'warm_presets', results };
}

async function runEodSync({ includeNifty50 = true, includeBhavcopy = true, forceBhavcopy = false } = {}) {
  const summary = { ok: true, job: 'eod_sync', steps: {} };
  if (includeNifty50) {
    try {
      summary.steps.nifty50 = await deps.runPythonScript(NIFTY50_SCRIPT, ['--period', '2y', '--interval', '1d'], 180000);
    } catch (err) {
      summary.steps.nifty50 = { ok: false, error: err.message };
    }
    try {
      summary.steps.fiiDii = await deps.runPythonScript(FII_DII_SCRIPT, ['--timeout', '12'], 30000);
    } catch (err) {
      summary.steps.fiiDii = { ok: false, error: err.message };
    }
  }
  if (includeBhavcopy) {
    try {
      summary.steps.bhavcopy = await syncBhavcopy(forceBhavcopy);
    } catch (err) {
      summary.steps.bhavcopy = { ok: false, error: err.message };
    }
  }
  analyzeCache.clearByPrefix('|eod_free|');
  analyzeCache.clearByPrefix('|nifty50_cache|');
  summary.steps.warm = await warmPresets(CORE_PRESETS);
  summary.steps.news = await warmNewsPulse(NEWS_PULSE_SYMBOLS);
  return summary;
}

async function runGuarded(jobName, fn) {
  if (runningJob) {
    return { ok: false, skipped: true, reason: `Job "${runningJob}" already running` };
  }
  runningJob = jobName;
  state.lastJob = jobName;
  try {
    const out = await fn();
    state.lastRunAt = new Date().toISOString();
    state.lastError = null;
    return out;
  } catch (err) {
    state.lastError = err.message || String(err);
    return { ok: false, job: jobName, error: state.lastError };
  } finally {
    runningJob = null;
  }
}

async function tickSchedule() {
  if (!state.enabled || runningJob) return;
  const ist = getIstParts();
  if (!ist.isWeekday) return;

  // 1) 08:45 IST Pre-market warmup (window 08:45–08:59)
  if (ist.minutesOfDay >= 525 && ist.minutesOfDay < 540 && state.slotsExecuted.premarket !== ist.dateStr) {
    state.slotsExecuted.premarket = ist.dateStr;
    await runGuarded('premarket_warmup', async () => {
      await warmNewsPulse(CORE_PRESETS.slice(0, 2));
      return warmPresets(CORE_PRESETS);
    });
    return;
  }

  // 2) Every 15 min during 09:00–16:00 IST: RSS News pulse
  if (ist.minutesOfDay >= 540 && ist.minutesOfDay <= 960 && ist.minute % 15 === 0) {
    const pulseSlot = `${ist.dateStr}T${String(ist.hour).padStart(2, '0')}:${String(ist.minute).padStart(2, '0')}`;
    if (state.slotsExecuted.newsPulse !== pulseSlot) {
      state.slotsExecuted.newsPulse = pulseSlot;
      await runGuarded('news_pulse', () => warmNewsPulse(NEWS_PULSE_SYMBOLS));
      return;
    }
  }

  // 3) 16:15 IST Post-market EOD OHLCV + FII/DII refresh (window 16:15–16:45)
  if (ist.minutesOfDay >= 975 && ist.minutesOfDay < 1005 && state.slotsExecuted.postmarketEod !== ist.dateStr) {
    state.slotsExecuted.postmarketEod = ist.dateStr;
    await runGuarded('postmarket_eod', () => runEodSync({ includeNifty50: true, includeBhavcopy: false }));
    return;
  }

  // 4) 18:30 IST NSE F&O Bhavcopy download & re-warm (window 18:30–19:15)
  if (ist.minutesOfDay >= 1110 && ist.minutesOfDay < 1155 && state.slotsExecuted.bhavcopy !== ist.dateStr) {
    state.slotsExecuted.bhavcopy = ist.dateStr;
    await runGuarded('bhavcopy_sync', () => runEodSync({ includeNifty50: false, includeBhavcopy: true }));
  }
}

async function runManualSync(kind = 'all') {
  const clean = String(kind || 'all').toLowerCase();
  if (clean === 'bhavcopy') {
    return runGuarded('manual_bhavcopy', () => syncBhavcopy(true));
  }
  if (clean === 'news') {
    return runGuarded('manual_news', () => warmNewsPulse(NEWS_PULSE_SYMBOLS));
  }
  if (clean === 'warm') {
    return runGuarded('manual_warm', () => warmPresets(CORE_PRESETS));
  }
  return runGuarded('manual_all', () => runEodSync({ includeNifty50: true, includeBhavcopy: true, forceBhavcopy: false }));
}

function startScheduler(injectedDeps) {
  deps = injectedDeps;
  if (!CONFIG.snapshotWarmupEnabled) {
    state.enabled = false;
    return;
  }
  state.enabled = true;
  state.startedAt = new Date().toISOString();
  if (tickTimer) clearInterval(tickTimer);
  // Check IST schedule once per minute
  tickTimer = setInterval(() => {
    tickSchedule().catch(() => {});
  }, 60_000);
  if (typeof tickTimer.unref === 'function') tickTimer.unref();
}

function stopScheduler() {
  if (tickTimer) {
    clearInterval(tickTimer);
    tickTimer = null;
  }
}

function getStatus() {
  let snapshots = [];
  try {
    snapshots = db.all('SELECT * FROM market_snapshots ORDER BY updated_at DESC LIMIT 20');
  } catch {
    snapshots = [];
  }
  return {
    enabled: state.enabled,
    runningJob,
    startedAt: state.startedAt,
    lastRunAt: state.lastRunAt,
    lastJob: state.lastJob,
    lastError: state.lastError,
    bhavcopy: state.bhavcopy,
    snapshots,
  };
}

module.exports = {
  CORE_PRESETS,
  startScheduler,
  stopScheduler,
  getStatus,
  runManualSync,
  recordSnapshotMeta,
};
