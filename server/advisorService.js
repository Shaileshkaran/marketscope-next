const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');
const db = require('./db');
const { CONFIG } = require('./config');
const { generateId } = require('./security');
const { resolveOwner5PaisaCredentials, build5PaisaChildEnv } = require('./brokerVault');
const { getOwnerUser } = require('./auth');

let scheduleTimer = null;
let runInProgress = false;
let lastRunAt = null;
let lastError = null;
let lastExitCode = null;
let lastDurationMs = null;
let recentConsole = [];
let totalRuns = 0;
let cachedEnrichedReport = null;
let cachedEnrichedAt = 0;
let cachedEnrichedSourceTs = null;

function resolveAdvisorDir() {
  return CONFIG.advisorDir;
}

function resolveAdvisorEntry() {
  return path.join(resolveAdvisorDir(), 'main.py');
}

function resolveAdvisorDataDir() {
  return path.join(resolveAdvisorDir(), 'data');
}

function resolveAdvisorReportPath() {
  return path.join(resolveAdvisorDataDir(), 'intraday_advisor_report.json');
}

function resolveAdvisorLogPath() {
  return path.join(resolveAdvisorDataDir(), 'intraday_advisor.log');
}

function resolveAdvisorPython(fallbackPythonBin) {
  const dir = resolveAdvisorDir();
  const candidates = [
    path.join(dir, '.venv', 'bin', 'python'),
    path.join(dir, '.venv', 'Scripts', 'python.exe'),
    fallbackPythonBin,
  ].filter(Boolean);
  for (const cand of candidates) {
    if (cand && fs.existsSync(cand)) return cand;
  }
  return fallbackPythonBin || 'python3';
}

function isAdvisorInstalled() {
  return fs.existsSync(resolveAdvisorEntry());
}

function sanitizeLogLine(line) {
  return String(line || '')
    .replace(/(token|secret|password|key|jwt|authorization)\s*[:=]\s*['"]?[^\s,'"]+/gi, '$1=[REDACTED]')
    .slice(0, 400);
}

function pushConsole(stream, chunk) {
  const lines = String(chunk || '').split(/\r?\n/).filter(Boolean);
  for (const ln of lines) {
    recentConsole.push(`[${new Date().toISOString().slice(11, 19)} ${stream}] ${sanitizeLogLine(ln)}`);
  }
  if (recentConsole.length > 120) {
    recentConsole = recentConsole.slice(-120);
  }
}

function ensureAdvisorConfig() {
  let row = db.get('SELECT * FROM advisor_config WHERE id = 1');
  if (!row) {
    const now = new Date().toISOString();
    db.run(
      `INSERT INTO advisor_config (
        id, interval_minutes, days, default_expiry, skip_news, with_5paisa_eod,
        subscribe_atm, send_email, send_whatsapp, force_window, is_schedule_active, updated_at
      ) VALUES (1, 15, 5, NULL, 0, 0, 1, 0, 0, 0, 0, ?)`,
      [now]
    );
    row = db.get('SELECT * FROM advisor_config WHERE id = 1');
  }
  return formatAdvisorConfig(row);
}

function formatAdvisorConfig(row) {
  if (!row) return null;
  return {
    intervalMinutes: Number(row.interval_minutes || 15),
    days: Number(row.days || 5),
    defaultExpiry: row.default_expiry || '',
    skipNews: Boolean(row.skip_news),
    with5paisaEod: Boolean(row.with_5paisa_eod),
    subscribeAtm: Boolean(row.subscribe_atm),
    sendEmail: Boolean(row.send_email),
    sendWhatsapp: Boolean(row.send_whatsapp),
    forceWindow: Boolean(row.force_window),
    isScheduleActive: Boolean(row.is_schedule_active),
    updatedAt: row.updated_at || null,
  };
}

function sanitizeExpiry(raw) {
  const s = String(raw || '').trim().toUpperCase();
  if (!s) return null;
  if (!/^[0-9]{1,2}\s+[A-Z]{3}\s+[0-9]{4}$/.test(s)) return null;
  return s;
}

function sanitizeAdminConfig(raw = {}, existing = {}) {
  const clampInt = (v, min, max, fallback) => {
    const n = Number.parseInt(v, 10);
    if (!Number.isFinite(n)) return fallback;
    return Math.min(max, Math.max(min, n));
  };
  const toBoolInt = (v, fallback) => {
    if (v === undefined || v === null) return fallback ? 1 : 0;
    return (v === true || v === 1 || v === '1' || v === 'true') ? 1 : 0;
  };
  return {
    interval_minutes: clampInt(raw.intervalMinutes ?? raw.interval_minutes, 1, 180, existing.intervalMinutes ?? 15),
    days: clampInt(raw.days, 1, 30, existing.days ?? 5),
    default_expiry: raw.defaultExpiry !== undefined ? sanitizeExpiry(raw.defaultExpiry) : (existing.defaultExpiry || null),
    skip_news: toBoolInt(raw.skipNews ?? raw.skip_news, existing.skipNews ?? false),
    with_5paisa_eod: toBoolInt(raw.with5paisaEod ?? raw.with_5paisa_eod, existing.with5paisaEod ?? false),
    subscribe_atm: toBoolInt(raw.subscribeAtm ?? raw.subscribe_atm, existing.subscribeAtm ?? true),
    send_email: toBoolInt(raw.sendEmail ?? raw.send_email, existing.sendEmail ?? false),
    send_whatsapp: toBoolInt(raw.sendWhatsapp ?? raw.send_whatsapp, existing.sendWhatsapp ?? false),
    force_window: toBoolInt(raw.forceWindow ?? raw.force_window, existing.forceWindow ?? false),
    is_schedule_active: toBoolInt(raw.isScheduleActive ?? raw.is_schedule_active, existing.isScheduleActive ?? false),
  };
}

function updateAdvisorConfig(raw = {}) {
  const current = ensureAdvisorConfig();
  const clean = sanitizeAdminConfig(raw, current);
  const now = new Date().toISOString();
  db.run(
    `UPDATE advisor_config
     SET interval_minutes = ?, days = ?, default_expiry = ?, skip_news = ?,
         with_5paisa_eod = ?, subscribe_atm = ?, send_email = ?, send_whatsapp = ?,
         force_window = ?, is_schedule_active = ?, updated_at = ?
     WHERE id = 1`,
    [
      clean.interval_minutes, clean.days, clean.default_expiry, clean.skip_news,
      clean.with_5paisa_eod, clean.subscribe_atm, clean.send_email, clean.send_whatsapp,
      clean.force_window, clean.is_schedule_active, now,
    ]
  );
  return ensureAdvisorConfig();
}

function readLatestReport() {
  const rp = resolveAdvisorReportPath();
  if (!fs.existsSync(rp)) return null;
  try {
    return JSON.parse(fs.readFileSync(rp, 'utf8'));
  } catch {
    return null;
  }
}

function isReportMarketDataMissing(report) {
  if (!report || typeof report !== 'object') return true;
  const note = String(report.data_source_note || '').trim().toLowerCase();
  const hasSpot = Number(report?.levels?.spot_or_ltp || 0) > 0;
  const hasContract = Boolean(report?.atm_option_plan?.active_contract);
  if (!note || note === 'unavailable' || note.includes('unavailable')) return true;
  return !hasSpot && !hasContract;
}

function round2(n) {
  return Math.round(Number(n || 0) * 100) / 100;
}

async function getEnrichedReport(fallbackPythonBin, { forceRefresh = false, baseReport = undefined } = {}) {
  const rawReport = baseReport !== undefined ? baseReport : readLatestReport();
  if (rawReport && !isReportMarketDataMissing(rawReport)) {
    return rawReport;
  }

  const srcTs = rawReport?.generated_at || null;
  if (
    !forceRefresh
    && cachedEnrichedReport
    && cachedEnrichedSourceTs === srcTs
    && (Date.now() - cachedEnrichedAt) < 60000
  ) {
    return cachedEnrichedReport;
  }

  // Lazy-require to avoid circular dependency with tradingService
  const trading = require('./tradingService');
  const owner = getOwnerUser();
  const resolved = owner ? resolveOwner5PaisaCredentials(owner.id) : { creds: null, source: null };

  const attempts = [];
  if (resolved?.creds) {
    attempts.push({
      source: '5paisa',
      label: '5paisa Live (MarketScope)',
      creds: resolved.creds,
      env: build5PaisaChildEnv(resolved.creds, { allowHostEnv: true, source: resolved.source }),
    });
  }
  attempts.push({
    source: 'live',
    label: 'Yahoo Live (MarketScope)',
    creds: null,
    env: build5PaisaChildEnv(null, { allowHostEnv: false }),
  });
  attempts.push({
    source: 'sample',
    label: 'Sample (MarketScope)',
    creds: null,
    env: build5PaisaChildEnv(null, { allowHostEnv: false }),
  });

  let ev = null;
  let usedLabel = 'MarketScope';
  for (const att of attempts) {
    try {
      const res = await trading.runAutoTrader(
        fallbackPythonBin,
        {
          action: 'evaluate',
          config: {
            symbol: '^NSEI',
            data_source: att.source,
            strategy_mode: 'AUTO_SWITCH_CE_PE',
            option_type: 'AUTO',
            strike_mode: 'ATM',
            stop_loss_pct: 15,
            target_pct: 28,
            use_dynamic_thresholds: true,
          },
          broker_credentials: att.creds,
        },
        35000,
        { env: att.env }
      );
      if (res && res.ok && Number(res.spot) > 0) {
        ev = res;
        usedLabel = att.label;
        break;
      }
    } catch {
      // Try next fallback source
    }
  }

  if (!ev) return rawReport;

  const spot = Number(ev.spot || 0);
  const atr = Math.max(10, Number(ev.atr_14 || spot * 0.008));
  const r1 = Number(ev.smoothed_resistance || ev.next_resistance?.price || spot + atr * 0.7);
  const s1 = Number(ev.next_support?.price || spot - atr * 0.7);
  const s2 = round2(s1 - atr * 0.65);
  const r2 = round2(r1 + atr * 0.65);
  const r3 = round2(r2 + atr * 0.65);
  const boBuf = Number(ev.breakout_buffer_pts || 15);
  const rejBuf = Number(ev.rejection_drop_pts || 25);
  const contract = ev.recommended_contract || {};
  const opt = ev.option_analysis || {};
  const rawAction = String(ev.action || 'HOLD').toUpperCase();
  const displayAction = rawAction === 'HOLD' ? 'WAIT' : rawAction;
  const prob = ev.meta_label?.win_prob !== undefined ? Number(ev.meta_label.win_prob) : null;
  const epQuality = String(ev.entry_price_plan?.quality || '').toUpperCase();
  const confidence = (prob !== null && prob >= 0.65) || (displayAction !== 'WAIT' && epQuality === 'OPTIMAL')
    ? 'HIGH'
    : (displayAction !== 'WAIT' ? 'MEDIUM' : 'LOW');

  const baseNews = rawReport?.news && Number(rawReport.news.count || 0) > 0
    ? rawReport.news
    : {
        signal: ev.news_gate?.signal && ev.news_gate.signal !== 'DISABLED' ? ev.news_gate.signal : 'NEUTRAL',
        count: Number(ev.news_gate?.count || 0),
        avg_score: Number(ev.news_gate?.score || 0),
      };

  const legText = contract.strike && contract.option_type
    ? `${displayAction === 'WAIT' ? 'WATCH' : displayAction} ${contract.strike} ${contract.option_type}${opt.ltp ? ` @ ₹${Number(opt.ltp).toFixed(2)}` : ''}`
    : '—';

  const enriched = {
    ...(rawReport || {}),
    symbol: rawReport?.symbol || 'NIFTY',
    generated_at: rawReport?.generated_at || new Date().toISOString(),
    data_source_note: usedLabel,
    fallback_from_advisor: true,
    fallback_notice: rawReport?.recommendation?.rationale
      ? `nifty-advisor had no local Parquet/5paisa candles (${rawReport.recommendation.rationale}) — showing live MarketScope levels & ATM option analysis instead.`
      : 'nifty-advisor service report unavailable — showing live MarketScope levels & ATM option analysis instead.',
    news: baseNews,
    levels: {
      lower_support_s2: s2,
      immediate_support_s1: round2(s1),
      spot_or_ltp: round2(spot),
      immediate_resistance_r1: round2(r1),
      mid_resistance_r2: r2,
      upper_resistance_r3: r3,
    },
    atm_option_plan: {
      active_contract: contract.contract_symbol || '—',
      suggested_leg: legText,
      strategy: `${ev.strategy_mode || 'AUTO_SWITCH_CE_PE'} · ${ev.signal_kind || 'ANALYSIS'}`,
    },
    recommendation: {
      action: displayAction,
      confidence,
      entry_window: rawReport?.recommendation?.entry_window || '09:30-15:00 IST',
      breakout_trigger: round2(r1 + boBuf),
      rejection_trigger: round2(r1 - rejBuf),
      rationale: ev.reason || 'Evaluated via MarketScope live engine.',
    },
    stock_picks: rawReport?.stock_picks || {},
  };

  cachedEnrichedReport = enriched;
  cachedEnrichedAt = Date.now();
  cachedEnrichedSourceTs = srcTs;
  return enriched;
}

function readLogTail(maxLines = 80) {
  const lp = resolveAdvisorLogPath();
  if (!fs.existsSync(lp)) return recentConsole.slice(-maxLines);
  try {
    const content = fs.readFileSync(lp, 'utf8');
    const lines = content.split(/\r?\n/).filter(Boolean).slice(-maxLines).map(sanitizeLogLine);
    return lines.length > 0 ? lines : recentConsole.slice(-maxLines);
  } catch {
    return recentConsole.slice(-maxLines);
  }
}

function buildCliArgs(opts = {}) {
  const args = [resolveAdvisorEntry()];
  const days = Math.min(30, Math.max(1, Number.parseInt(opts.days ?? 5, 10) || 5));
  args.push('--days', String(days));

  const exp = sanitizeExpiry(opts.expiry);
  if (exp) args.push('--expiry', exp);

  if (opts.spot !== undefined && opts.spot !== null && String(opts.spot).trim() !== '') {
    const spotNum = Number.parseFloat(opts.spot);
    if (Number.isFinite(spotNum) && spotNum >= 100 && spotNum <= 500000) {
      args.push('--spot', String(spotNum));
    }
  }
  if (opts.skipNews) args.push('--skip-news');
  if (opts.with5paisaEod) args.push('--with-5paisa-eod');
  if (opts.historyOnly) args.push('--history-only');
  args.push(opts.subscribeAtm === false ? '--no-subscribe-atm' : '--subscribe-atm');
  args.push(opts.sendEmail ? '--email' : '--no-email');
  if (opts.sendWhatsapp) args.push('--whatsapp');
  if (opts.forceWindow) args.push('--force-window');
  return args;
}

function recordRun({ userId = null, mode = 'run_once', status, actionResult = null, spotUsed = null, summary = '', durationMs = 0 }) {
  db.run(
    `INSERT INTO advisor_runs (id, triggered_by_user_id, mode, status, action_result, spot_used, summary, duration_ms, created_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    [
      generateId('adv'),
      userId,
      String(mode || 'run_once').slice(0, 32),
      String(status || 'ok').slice(0, 24),
      actionResult ? String(actionResult).slice(0, 48) : null,
      Number.isFinite(Number(spotUsed)) ? Number(spotUsed) : null,
      String(summary || '').slice(0, 400),
      Math.max(0, Math.round(Number(durationMs || 0))),
      new Date().toISOString(),
    ]
  );
}

function getRecentRuns(limit = 20) {
  return db.all(
    `SELECT id, triggered_by_user_id, mode, status, action_result, spot_used, summary, duration_ms, created_at
     FROM advisor_runs ORDER BY created_at DESC LIMIT ?`,
    [Math.min(100, Math.max(1, Number(limit) || 20))]
  );
}

function runOnce(fallbackPythonBin, opts = {}, { userId = null, mode = 'run_once', timeoutMs = 180000 } = {}) {
  if (!isAdvisorInstalled()) {
    return Promise.reject(new Error(`nifty-advisor not found at ${resolveAdvisorDir()}. Set NIFTY_ADVISOR_DIR in .env.`));
  }
  if (runInProgress) {
    return Promise.reject(new Error('An advisor run is already in progress. Please wait for it to finish.'));
  }

  runInProgress = true;
  cachedEnrichedReport = null;
  cachedEnrichedAt = 0;
  cachedEnrichedSourceTs = null;
  const startedMs = Date.now();
  const pythonBin = resolveAdvisorPython(fallbackPythonBin);
  const args = buildCliArgs(opts);
  const advisorDir = resolveAdvisorDir();
  totalRuns += 1;

  // Forward owner's decrypted 5paisa credentials so nifty-advisor can fetch live candles even when stored in Admin Vault
  let childEnv = { ...process.env, PYTHONUNBUFFERED: '1' };
  try {
    const owner = getOwnerUser();
    if (owner) {
      const resolved = resolveOwner5PaisaCredentials(owner.id);
      if (resolved?.creds) {
        childEnv = {
          ...build5PaisaChildEnv(resolved.creds, { allowHostEnv: true, source: resolved.source }),
          PYTHONUNBUFFERED: '1',
        };
      }
    }
  } catch {
    // Non-fatal: keep default env
  }

  return new Promise((resolve, reject) => {
    const child = spawn(pythonBin, args, {
      cwd: advisorDir,
      stdio: ['ignore', 'pipe', 'pipe'],
      env: childEnv,
    });

    let stderrBuf = '';
    let finished = false;

    const timer = setTimeout(() => {
      if (!finished) {
        finished = true;
        runInProgress = false;
        child.kill('SIGKILL');
        lastError = `Advisor timed out after ${timeoutMs / 1000}s`;
        lastExitCode = -1;
        lastDurationMs = Date.now() - startedMs;
        recordRun({ userId, mode, status: 'timeout', summary: lastError, durationMs: lastDurationMs });
        reject(new Error(lastError));
      }
    }, timeoutMs);

    child.stdout.on('data', (chunk) => pushConsole('out', chunk));
    child.stderr.on('data', (chunk) => {
      stderrBuf += chunk.toString();
      if (stderrBuf.length > 4000) stderrBuf = stderrBuf.slice(-4000);
      pushConsole('err', chunk);
    });

    child.on('error', (err) => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      runInProgress = false;
      lastError = sanitizeLogLine(`Failed to launch nifty-advisor: ${err.message}`);
      lastExitCode = -1;
      lastDurationMs = Date.now() - startedMs;
      recordRun({ userId, mode, status: 'error', summary: lastError, durationMs: lastDurationMs });
      reject(new Error(lastError));
    });

    child.on('close', (code) => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      runInProgress = false;
      lastRunAt = new Date().toISOString();
      lastExitCode = code;
      lastDurationMs = Date.now() - startedMs;

      const report = readLatestReport();
      if (code === 0 && report) {
        lastError = null;
        const actionRes = report?.recommendation?.action || report?.mode || 'DONE';
        const spotUsed = report?.atm_options?.spot_used ?? null;
        const summary = `OK (${report?.data_source_note || report?.mode || 'report'}) · Action=${actionRes}${spotUsed ? ` · Spot=${spotUsed}` : ''}`;
        recordRun({ userId, mode, status: 'ok', actionResult: actionRes, spotUsed, summary, durationMs: lastDurationMs });
        resolve({ ok: true, report, summary, durationMs: lastDurationMs });
      } else {
        const errMsg = sanitizeLogLine(stderrBuf.trim().split(/\r?\n/).slice(-2).join(' ') || `nifty-advisor exited with code ${code}`);
        lastError = errMsg;
        recordRun({ userId, mode, status: 'error', summary: errMsg, durationMs: lastDurationMs });
        reject(new Error(errMsg));
      }
    });
  });
}

function getRuntimeStatus(fallbackPythonBin) {
  const report = readLatestReport();
  const cfg = ensureAdvisorConfig();
  return {
    installed: isAdvisorInstalled(),
    advisorDir: resolveAdvisorDir(),
    pythonBin: resolveAdvisorPython(fallbackPythonBin),
    running: runInProgress,
    scheduleActive: Boolean(scheduleTimer),
    config: cfg,
    totalRuns,
    lastRunAt,
    lastError,
    lastExitCode,
    lastDurationMs,
    reportGeneratedAt: report?.generated_at || null,
    reportAction: report?.recommendation?.action || report?.mode || null,
    reportDataSource: report?.data_source_note || null,
    subscriberCount: Number(db.get('SELECT COUNT(*) AS cnt FROM advisor_subscriptions WHERE is_subscribed = 1')?.cnt || 0),
  };
}

function startSchedule(fallbackPythonBin) {
  stopSchedule(false);
  const cfg = ensureAdvisorConfig();
  const intervalMs = Math.max(60000, Number(cfg.intervalMinutes || 15) * 60000);
  updateAdvisorConfig({ isScheduleActive: true });

  const tick = () => {
    const latest = ensureAdvisorConfig();
    if (!latest.isScheduleActive || runInProgress || !isAdvisorInstalled()) return;
    runOnce(fallbackPythonBin, {
      days: latest.days,
      expiry: latest.defaultExpiry,
      skipNews: latest.skipNews,
      with5paisaEod: latest.with5paisaEod,
      subscribeAtm: latest.subscribeAtm,
      sendEmail: latest.sendEmail,
      sendWhatsapp: latest.sendWhatsapp,
      forceWindow: latest.forceWindow,
    }, { mode: 'scheduled' }).catch((err) => {
      console.error('NIFTY Advisor scheduled run error:', err.message);
    });
  };

  scheduleTimer = setInterval(tick, intervalMs);
  scheduleTimer.unref?.();
  return getRuntimeStatus(fallbackPythonBin);
}

function stopSchedule(persist = true) {
  if (scheduleTimer) {
    clearInterval(scheduleTimer);
    scheduleTimer = null;
  }
  if (persist) {
    updateAdvisorConfig({ isScheduleActive: false });
  }
}

function bootScheduleIfEnabled(fallbackPythonBin) {
  try {
    const cfg = ensureAdvisorConfig();
    if (cfg.isScheduleActive && isAdvisorInstalled()) {
      startSchedule(fallbackPythonBin);
    }
  } catch (err) {
    console.error('NIFTY Advisor schedule bootstrap skipped:', err.message);
  }
}

// Per-user alert subscription CRUD
function getUserSubscription(userId) {
  const row = db.get('SELECT * FROM advisor_subscriptions WHERE user_id = ?', [userId]);
  if (!row) {
    return {
      isSubscribed: false,
      notifyEmail: false,
      emailAddress: '',
      notifyWhatsapp: false,
      whatsappNumber: '',
      minAction: 'ALL',
      preferredExpiry: '',
      updatedAt: null,
    };
  }
  return {
    isSubscribed: Boolean(row.is_subscribed),
    notifyEmail: Boolean(row.notify_email),
    emailAddress: row.email_address || '',
    notifyWhatsapp: Boolean(row.notify_whatsapp),
    whatsappNumber: row.whatsapp_number || '',
    minAction: row.min_action === 'ACTIONABLE_ONLY' ? 'ACTIONABLE_ONLY' : 'ALL',
    preferredExpiry: row.preferred_expiry || '',
    updatedAt: row.updated_at || null,
  };
}

function saveUserSubscription(userId, raw = {}) {
  const isSubscribed = raw.isSubscribed !== undefined ? (raw.isSubscribed ? 1 : 0) : 1;
  const notifyEmail = raw.notifyEmail ? 1 : 0;
  const emailAddress = String(raw.emailAddress || '').trim().slice(0, 120);
  if (notifyEmail && emailAddress && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(emailAddress)) {
    throw new Error('Please enter a valid email address for advisor alerts.');
  }
  const notifyWhatsapp = raw.notifyWhatsapp ? 1 : 0;
  const whatsappNumber = String(raw.whatsappNumber || '').replace(/[^0-9+]/g, '').slice(0, 20);
  if (notifyWhatsapp && whatsappNumber.length < 10) {
    throw new Error('Please enter a valid WhatsApp number (include country code, e.g. +91...).');
  }
  const minAction = String(raw.minAction || 'ALL').toUpperCase() === 'ACTIONABLE_ONLY' ? 'ACTIONABLE_ONLY' : 'ALL';
  const preferredExpiry = sanitizeExpiry(raw.preferredExpiry) || '';
  const now = new Date().toISOString();

  const existing = db.get('SELECT user_id FROM advisor_subscriptions WHERE user_id = ?', [userId]);
  if (existing) {
    db.run(
      `UPDATE advisor_subscriptions
       SET is_subscribed = ?, notify_email = ?, email_address = ?, notify_whatsapp = ?,
           whatsapp_number = ?, min_action = ?, preferred_expiry = ?, updated_at = ?
       WHERE user_id = ?`,
      [isSubscribed, notifyEmail, emailAddress, notifyWhatsapp, whatsappNumber, minAction, preferredExpiry, now, userId]
    );
  } else {
    db.run(
      `INSERT INTO advisor_subscriptions (
        user_id, is_subscribed, notify_email, email_address, notify_whatsapp,
        whatsapp_number, min_action, preferred_expiry, updated_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      [userId, isSubscribed, notifyEmail, emailAddress, notifyWhatsapp, whatsappNumber, minAction, preferredExpiry, now]
    );
  }
  return getUserSubscription(userId);
}

function maskEmail(email) {
  if (!email || !email.includes('@')) return '—';
  const [u, d] = email.split('@');
  return `${u.slice(0, 2)}***@${d}`;
}

function maskPhone(phone) {
  if (!phone) return '—';
  return phone.length > 4 ? `***${phone.slice(-4)}` : '****';
}

function listSubscribersMasked() {
  const rows = db.all(
    `SELECT s.*, u.name, u.username, u.role
     FROM advisor_subscriptions s
     LEFT JOIN users u ON u.id = s.user_id
     ORDER BY s.updated_at DESC
     LIMIT 100`
  );
  return rows.map((r) => ({
    userId: r.user_id,
    name: r.name || 'User',
    username: r.username || '',
    isSubscribed: Boolean(r.is_subscribed),
    notifyEmail: Boolean(r.notify_email),
    emailMasked: maskEmail(r.email_address),
    notifyWhatsapp: Boolean(r.notify_whatsapp),
    whatsappMasked: maskPhone(r.whatsapp_number),
    minAction: r.min_action || 'ALL',
    preferredExpiry: r.preferred_expiry || '',
    updatedAt: r.updated_at,
  }));
}

module.exports = {
  resolveAdvisorDir,
  resolveAdvisorReportPath,
  isAdvisorInstalled,
  ensureAdvisorConfig,
  updateAdvisorConfig,
  readLatestReport,
  isReportMarketDataMissing,
  getEnrichedReport,
  readLogTail,
  getRecentRuns,
  buildCliArgs,
  runOnce,
  getRuntimeStatus,
  startSchedule,
  stopSchedule,
  bootScheduleIfEnabled,
  getUserSubscription,
  saveUserSubscription,
  listSubscribersMasked,
};
