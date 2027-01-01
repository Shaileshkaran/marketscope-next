const express = require('express');
const path = require('path');
const fs = require('fs');
const os = require('os');
const crypto = require('crypto');
const { spawn } = require('child_process');

const { CONFIG, getPublicPlans, getPlan } = require('./config');
const db = require('./db');
const nseCalendar = require('./nseCalendar');
const { tickRecorder } = require('./tickRecorder');
const { pythonGate, analyzeCache, newsCache } = require('./concurrency');
const {
  hashPassword,
  verifyPassword,
  generateId,
  createRateLimiter,
  sanitizeEmail,
  isValidEmail,
  sanitizeSymbol,
} = require('./security');
const {
  attachUser,
  requireAuth,
  requireFeature,
  requireAdmin,
  requireOwner,
  requireLiveTradeAccess,
  canUserLiveTrade,
  isOwnerAccount,
  getOwnerUser,
  hasFeature,
  buildDataSourceAccess,
  validateRequestedDataSource,
  createSession,
  deleteSessionByToken,
  deleteAllSessionsForUser,
  setSessionCookie,
  clearSessionCookie,
  logLoginEvent,
  createResetCodeForUser,
  verifyAndConsumeResetCode,
  findUserByIdentifier,
  sanitizeUsername,
  seedAdminAccount,
  serializeUserResponse,
} = require('./auth');
const {
  getRazorpayStatus,
  createCheckoutOrder,
  verifyAndActivatePayment,
  handleRazorpayWebhook,
  activateSubscription,
  listUserPayments,
} = require('./razorpay');
const {
  SUPPORTED_BROKERS,
  saveUserBrokerCredentials,
  getUserBrokerStatus,
  listUserBrokerStatuses,
  getUserVerifiedBrokers,
  getUserExecutionBroker,
  setUserExecutionBroker,
  getDecryptedBrokerCredentials,
  deleteUserBrokerCredentials,
  getShared5PaisaSetting,
  setShared5PaisaSetting,
  resolveOwner5PaisaCredentials,
  build5PaisaChildEnv,
  buildMofslChildEnv,
  getShared5PaisaState,
  getDefaultDemoOrCachedSource,
} = require('./brokerVault');
const trading = require('./tradingService');
const advisor = require('./advisorService');
const labs = require('./labsService');
const snapshotScheduler = require('./snapshotScheduler');

const app = express();
const ROOT_DIR = CONFIG.rootDir;
const ANALYZE_SCRIPT = path.join(ROOT_DIR, 'engine', 'analyze.py');
const NIFTY50_SCRIPT = path.join(ROOT_DIR, 'engine', 'nifty50_downloader.py');
const NEWS_SCRIPT = path.join(ROOT_DIR, 'engine', 'news_sentiment.py');
const FII_DII_SCRIPT = path.join(ROOT_DIR, 'engine', 'fii_dii.py');
const VENV_PYTHON = process.platform === 'win32'
  ? path.join(ROOT_DIR, '.venv', 'Scripts', 'python.exe')
  : path.join(ROOT_DIR, '.venv', 'bin', 'python');
const PYTHON_BIN = fs.existsSync(VENV_PYTHON)
  ? VENV_PYTHON
  : (process.platform === 'win32' ? 'python' : 'python3');

// Trust reverse proxy headers when deployed publicly behind Nginx / Caddy / Cloudflare
if (CONFIG.isProduction) {
  app.set('trust proxy', 1);
}

// Security response headers
app.use((_req, res, next) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('X-Frame-Options', 'DENY');
  res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
  next();
});

// Optional strict CORS allowlist when deploying publicly with separate frontend origin
if (CONFIG.allowedOrigins.length > 0) {
  app.use((req, res, next) => {
    const origin = req.headers.origin;
    if (origin && CONFIG.allowedOrigins.includes(origin)) {
      res.setHeader('Access-Control-Allow-Origin', origin);
      res.setHeader('Access-Control-Allow-Credentials', 'true');
      res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization');
      res.setHeader('Access-Control-Allow-Methods', 'GET, POST, PUT, DELETE, OPTIONS');
    }
    if (req.method === 'OPTIONS') return res.sendStatus(204);
    return next();
  });
}

// Razorpay webhook needs raw body for HMAC-SHA256 verification BEFORE express.json()
app.post('/api/webhooks/razorpay', express.raw({ type: 'application/json', limit: '2mb' }), (req, res) => {
  try {
    const sig = req.headers['x-razorpay-signature'] || '';
    const result = handleRazorpayWebhook(req.body, sig);
    res.json({ ok: true, ...result });
  } catch (err) {
    res.status(err.statusCode || 400).json({ ok: false, error: err.message });
  }
});

app.use(express.json({ limit: '10mb' }));

const WEB_APP_DIR = CONFIG.webAppDir;
const isWebAppInstalled = () => fs.existsSync(path.join(WEB_APP_DIR, 'index.html'));
let webAppStatic = null;

// Redirect legacy /app or /app/* URLs to root / (Guided App is now the only UI)
app.use('/app', (req, res) => {
  const qsIdx = req.originalUrl.indexOf('?');
  const qs = qsIdx >= 0 ? req.originalUrl.slice(qsIdx) : '';
  const subPath = req.path && req.path !== '/' ? req.path : '/';
  return res.redirect(302, `${subPath}${qs}`);
});

// Serve Guided Web App (marketscope-web) at root /
app.use((req, res, next) => {
  if (req.path.startsWith('/api/')) return next();
  if (isWebAppInstalled()) {
    if (!webAppStatic) {
      webAppStatic = express.static(WEB_APP_DIR, {
        index: 'index.html',
        redirect: false,
        setHeaders: (res, filePath) => {
          if (filePath.endsWith('.html')) {
            res.setHeader('Cache-Control', 'no-cache, no-store, must-revalidate');
          } else if (filePath.endsWith('.js') || filePath.endsWith('.css')) {
            res.setHeader('Cache-Control', 'no-cache');
          }
        },
      });
    }
    return webAppStatic(req, res, next);
  }
  webAppStatic = null;
  if (req.method === 'GET' && !req.path.includes('.')) {
    return res.status(404).type('html').send(
      '<!doctype html><meta charset="utf-8"><title>MarketScope Web Not Found</title>'
      + '<body style="font-family:sans-serif;background:#0c1117;color:#e6edf5;padding:40px">'
      + '<h2>MarketScope Guided Web App not found</h2>'
      + '<p>Clone <code>Shaileshkaran/marketscope-web</code> next to <code>market-decision-tool</code> (or set <code>MARKETSCOPE_WEB_DIR</code> in <code>.env</code>) and restart MarketScope.</p>'
      + '</body>'
    );
  }
  return next();
});

app.use(attachUser);

const authLimiter = createRateLimiter({ windowMs: 60_000, max: 20, keyPrefix: 'auth' });
const billingLimiter = createRateLimiter({ windowMs: 60_000, max: 15, keyPrefix: 'billing' });
const tradeLimiter = createRateLimiter({ windowMs: 60_000, max: 40, keyPrefix: 'trade' });

const CORE_PRESETS_FALLBACK = [
  { symbol: '^NSEI', label: 'NIFTY 50', group: 'Indian Indices' },
  { symbol: '^NSEBANK', label: 'BANK NIFTY', group: 'Indian Indices' },
  { symbol: '^BSESN', label: 'BSE SENSEX', group: 'Indian Indices' },
  { symbol: 'RELIANCE.NS', label: 'RELIANCE', group: 'NIFTY 50 Stocks (NSE)' },
  { symbol: 'HDFCBANK.NS', label: 'HDFCBANK', group: 'NIFTY 50 Stocks (NSE)' },
  { symbol: 'TCS.NS', label: 'TCS', group: 'NIFTY 50 Stocks (NSE)' },
  { symbol: 'INFY.NS', label: 'INFY', group: 'NIFTY 50 Stocks (NSE)' },
  { symbol: 'AAPL', label: 'Apple (AAPL)', group: 'US Stocks' },
];

function loadPresetsCatalog() {
  try {
    const catalogPath = path.join(ROOT_DIR, 'engine', 'instruments_catalog.json');
    const raw = JSON.parse(fs.readFileSync(catalogPath, 'utf8'));
    const sections = ['indices', 'nifty50', 'sensex30', 'us'];
    const items = [];
    const seen = new Set();
    for (const sec of sections) {
      const list = Array.isArray(raw[sec]) ? raw[sec] : [];
      for (const item of list) {
        if (!item?.symbol || seen.has(item.symbol)) continue;
        seen.add(item.symbol);
        items.push({
          symbol: item.symbol,
          label: item.label || item.symbol,
          name: item.name || item.label || item.symbol,
          sector: item.sector || '',
          group: item.group || 'Other',
          asset_type: item.asset_type || (item.symbol.startsWith('^') ? 'index' : 'stock'),
          currency: item.currency || (item.symbol.endsWith('.NS') || item.symbol.endsWith('.BO') || item.symbol.startsWith('^NSE') || item.symbol.startsWith('^BSE') ? 'INR' : 'USD'),
        });
      }
    }
    return items.length ? items : CORE_PRESETS_FALLBACK;
  } catch (_err) {
    return CORE_PRESETS_FALLBACK;
  }
}

const PRESETS = loadPresetsCatalog();

const OHLCV_TEMPLATE = [
  'date,open,high,low,close,volume',
  '2026-12-17,24180.50,24310.20,24120.00,24285.40,210450000',
  '2026-12-18,24295.00,24415.75,24240.10,24360.80,198300000',
  '2026-12-21,24375.25,24490.00,24310.50,24395.60,224100000',
  '2026-12-22,24405.00,24520.40,24340.20,24448.10,205800000',
  '2026-12-23,24460.00,24540.00,24390.00,24420.00,215200000',
].join('\n');

const OPTIONS_TEMPLATE = [
  'strike,call_oi,call_chg_oi,call_iv,call_ltp,put_oi,put_chg_oi,put_iv,put_ltp',
  '24000,420000,-25000,15.1,495.5,2450000,320000,15.6,48.2',
  '24200,680000,12000,14.4,328.0,1980000,260000,14.9,86.5',
  '24400,1250000,95000,13.9,184.2,1420000,110000,14.3,152.0',
  '24500,2150000,410000,13.6,124.5,1120000,45000,14.0,198.4',
  '24600,1760000,285000,13.4,78.0,740000,-32000,13.8,256.8',
  '24800,2680000,540000,13.2,29.5,410000,-18000,13.9,412.0',
].join('\n');

function safeCleanup(filePath) {
  if (!filePath) return;
  fs.unlink(filePath, () => {});
}

function writeTempCsv(prefix, content) {
  const filename = `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.csv`;
  const target = path.join(os.tmpdir(), filename);
  fs.writeFileSync(target, content, 'utf8');
  return target;
}

function buildPythonEnv(baseEnv = process.env) {
  const existingPyPath = baseEnv.PYTHONPATH || '';
  const pyPath = existingPyPath ? `${ROOT_DIR}${path.delimiter}${existingPyPath}` : ROOT_DIR;
  return {
    ...baseEnv,
    PYTHONPATH: pyPath,
    PYTHONUTF8: '1',
    PYTHONIOENCODING: 'utf-8',
  };
}

function runPythonScript(scriptPath, args, timeoutMs = 45000, options = {}) {
  return pythonGate.run(() => new Promise((resolve, reject) => {
    const spawnOpts = {
      cwd: ROOT_DIR,
      stdio: ['ignore', 'pipe', 'pipe'],
      env: buildPythonEnv(options.env ? { ...process.env, ...options.env } : process.env),
    };
    const child = spawn(PYTHON_BIN, [scriptPath, ...args], spawnOpts);

    let stdout = '';
    let stderr = '';
    let finished = false;

    const timer = setTimeout(() => {
      if (!finished) {
        finished = true;
        child.kill('SIGKILL');
        reject(new Error(`Python script timed out after ${timeoutMs / 1000}s`));
      }
    }, timeoutMs);

    child.stdout.on('data', (chunk) => { stdout += chunk.toString(); });
    child.stderr.on('data', (chunk) => { stderr += chunk.toString(); });
    child.on('error', (err) => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      reject(new Error(`Failed to launch Python (${PYTHON_BIN}): ${err.message}`));
    });
    child.on('close', (code) => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      if (code !== 0) {
        try {
          const parsedErr = JSON.parse(stderr.trim());
          return reject(new Error(parsedErr.error || `Python exited with code ${code}`));
        } catch {
          return reject(new Error(stderr.trim() || `Python exited with code ${code}`));
        }
      }
      try {
        resolve(JSON.parse(stdout));
      } catch (parseErr) {
        reject(new Error(`Invalid JSON from Python: ${parseErr.message}`));
      }
    });
  }));
}

function runPythonAnalyze(args, timeoutMs = 45000, options = {}) {
  return runPythonScript(ANALYZE_SCRIPT, args, timeoutMs, options);
}

function getUserDataSourceState(entitlements, userId = null) {
  const owner = getOwnerUser();
  const shared = getShared5PaisaState(owner?.id || null);
  const defaultSource = getDefaultDemoOrCachedSource();
  const userVerifiedBrokers = userId ? getUserVerifiedBrokers(userId) : [];
  const dataSourceAccess = buildDataSourceAccess(entitlements, shared, defaultSource, userVerifiedBrokers);
  return {
    owner,
    shared,
    defaultSource,
    userVerifiedBrokers,
    dataSourceAccess,
    publicShared: {
      active: shared.active,
      verified: shared.verified,
    },
  };
}

// ============================================================
// Public Health, Plans & Template Routes
// ============================================================

app.get('/api/health', (_req, res) => {
  const owner = getOwnerUser();
  const shared = getShared5PaisaState(owner?.id || null);
  const defaultSource = getDefaultDemoOrCachedSource();
  res.json({
    ok: true,
    node: process.version,
    python: PYTHON_BIN,
    venvActive: fs.existsSync(VENV_PYTHON),
    razorpay: getRazorpayStatus(),
    hostMode: CONFIG.isProduction ? 'production' : 'desktop',
    betaInviteOnly: CONFIG.betaInviteOnly,
    defaultDataSource: defaultSource,
    nseCalendar: nseCalendar.getCalendarStatus(),
    webApp: { installed: isWebAppInstalled(), url: '/' },
    sharedFivePaisa: { active: shared.active, verified: shared.verified },
    wsFeed: (() => {
      const ws = trading.fivePaisaWsFeed.getStatus();
      return {
        enabled: ws.enabled,
        running: ws.running,
        connected: ws.connected,
        tickCount: ws.tickCount,
        subscribedCount: ws.subscribedCount,
        lastTickAt: ws.lastTickAt,
      };
    })(),
    snapshots: snapshotScheduler.getStatus(),
    perf: {
      python: pythonGate.stats(),
      analyzeCache: analyzeCache.stats(),
      newsCache: newsCache.stats(),
      eodCacheTtlMs: CONFIG.eodCacheTtlMs,
      dbPersistDebounceMs: CONFIG.dbPersistDebounceMs,
    },
  });
});

app.get('/api/ws-feed/status', requireAuth, (_req, res) => {
  res.json({
    ok: true,
    wsFeed: trading.fivePaisaWsFeed.getStatus(),
  });
});

app.post('/api/ws-feed/reconnect', requireAuth, requireOwner, async (_req, res) => {
  try {
    const result = await trading.reconnectWsFeed(PYTHON_BIN);
    res.json({
      ok: Boolean(result?.ok),
      ...(result?.error ? { error: result.error } : {}),
      wsFeed: trading.fivePaisaWsFeed.getStatus(),
    });
  } catch (err) {
    res.status(500).json({ ok: false, error: err.message, wsFeed: trading.fivePaisaWsFeed.getStatus() });
  }
});

app.get('/api/presets', requireAuth, (_req, res) => {
  res.json({ presets: PRESETS });
});

app.get('/api/plans', (_req, res) => {
  res.json({
    plans: getPublicPlans(),
    razorpay: getRazorpayStatus(),
  });
});

app.get('/api/template/ohlcv', (_req, res) => {
  res.setHeader('Content-Type', 'text/csv');
  res.setHeader('Content-Disposition', 'attachment; filename="ohlcv_template.csv"');
  res.send(OHLCV_TEMPLATE);
});

app.get('/api/template/options', (_req, res) => {
  res.setHeader('Content-Type', 'text/csv');
  res.setHeader('Content-Disposition', 'attachment; filename="option_chain_template.csv"');
  res.send(OPTIONS_TEMPLATE);
});

// ============================================================
// Authentication Routes (Username/Email, 10-Fail Lockout, Reset)
// ============================================================

app.post('/api/auth/register', authLimiter, (req, res) => {
  const email = sanitizeEmail(req.body?.email);
  const name = String(req.body?.name || '').trim().slice(0, 80);
  const password = String(req.body?.password || '');
  const inviteCode = String(req.body?.inviteCode || req.body?.invite_code || '').trim().toUpperCase();
  const rawUsername = req.body?.username ? sanitizeUsername(req.body.username) : sanitizeUsername(email.split('@')[0]);

  if (!isValidEmail(email)) {
    return res.status(400).json({ error: 'Please enter a valid email address.' });
  }
  if (!rawUsername || rawUsername.length < 3) {
    return res.status(400).json({ error: 'Please enter a username (at least 3 letters/numbers).' });
  }
  if (name.length < 2) {
    return res.status(400).json({ error: 'Please enter your name (at least 2 characters).' });
  }
  if (password.length < 8) {
    return res.status(400).json({ error: 'Password must be at least 8 characters long.' });
  }

  const existingEmail = db.get('SELECT id FROM users WHERE lower(email) = ?', [email]);
  if (existingEmail) {
    return res.status(409).json({ error: 'An account with that email already exists.' });
  }
  const existingUsername = db.get('SELECT id FROM users WHERE lower(username) = ?', [rawUsername]);
  if (existingUsername) {
    return res.status(409).json({ error: 'That username is already taken. Please pick another.' });
  }

  const userCount = Number(db.get('SELECT COUNT(*) AS cnt FROM users')?.cnt || 0);
  const isFirstUser = userCount === 0;
  const matchesAdmin =
    (CONFIG.adminEmail && email === CONFIG.adminEmail)
    || (CONFIG.adminUsername && rawUsername === CONFIG.adminUsername);
  const role = matchesAdmin || (!CONFIG.adminEmail && !CONFIG.adminUsername && isFirstUser) ? 'admin' : 'user';

  let matchedInvite = null;
  let assignedPlan = role === 'admin' ? 'autotrade' : CONFIG.betaDefaultPlan;
  if (CONFIG.betaInviteOnly && role !== 'admin') {
    const emailAllowlisted = CONFIG.allowedBetaEmails.includes(email);
    if (inviteCode) {
      const row = db.get('SELECT * FROM invite_codes WHERE upper(code) = ?', [inviteCode]);
      const expired = row?.expires_at && new Date(row.expires_at).getTime() < Date.now();
      const emailMismatch = row?.email && row.email.toLowerCase() !== email;
      if (!row || Number(row.is_revoked) === 1 || expired || Number(row.uses_count) >= Number(row.max_uses) || emailMismatch) {
        logLoginEvent({ userId: null, identifier: email, eventType: 'REGISTER_BLOCKED_INVITE', req, detail: 'Invalid or expired invite code' });
        return res.status(403).json({
          error: 'Invalid, expired, or already-used beta invite code.',
          code: 'INVITE_INVALID',
        });
      }
      matchedInvite = row;
      if (['free', 'pro'].includes(String(row.plan_id || '').toLowerCase())) {
        assignedPlan = String(row.plan_id).toLowerCase();
      }
    } else if (!emailAllowlisted) {
      logLoginEvent({ userId: null, identifier: email, eventType: 'REGISTER_BLOCKED_INVITE', req, detail: 'Email not allowlisted and no invite code' });
      return res.status(403).json({
        error: 'MarketScope is currently invite-only. Enter a valid beta invite code or use an invited email address.',
        code: 'INVITE_REQUIRED',
      });
    }
  }

  const userId = generateId('usr');
  const now = new Date().toISOString();
  const passwordHash = hashPassword(password);

  db.transaction(() => {
    db.run(
      `INSERT INTO users (id, username, email, name, password_hash, role, paper_cash, failed_login_attempts, is_locked, created_at, last_login_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?)`,
      [userId, rawUsername, email, name, passwordHash, role, CONFIG.paperInitialCapital, now, now]
    );
    db.run(
      `INSERT INTO subscriptions (id, user_id, plan_id, billing_cycle, status, current_period_start, updated_at)
       VALUES (?, ?, ?, 'monthly', 'active', ?, ?)`,
      [generateId('sub'), userId, assignedPlan, now, now]
    );
    db.run(
      `INSERT INTO pnl_snapshots (id, user_id, mode, timestamp, realized_pnl, unrealized_pnl, total_pnl, open_positions, equity, note)
       VALUES (?, ?, 'paper', ?, 0, 0, 0, 0, ?, 'Account Created')`,
      [generateId('snp'), userId, now, CONFIG.paperInitialCapital]
    );
    if (matchedInvite) {
      db.run(
        `UPDATE invite_codes SET uses_count = uses_count + 1, last_used_at = ? WHERE code = ?`,
        [now, matchedInvite.code]
      );
    }
  });

  trading.ensureDefaultConfig(userId);
  const { token, expiresAt, sessionDateIst } = createSession(userId, req);
  setSessionCookie(res, token, expiresAt);
  logLoginEvent({ userId, identifier: rawUsername, eventType: 'REGISTER_SUCCESS', req, detail: `Role: ${role} · Plan: ${assignedPlan}` });

  const user = db.get(
    'SELECT id, username, email, name, role, can_live_trade, execution_broker, paper_cash, failed_login_attempts, is_locked, locked_at, lock_reason, created_at, last_login_at FROM users WHERE id = ?',
    [userId]
  );
  const serialized = serializeUserResponse(user);
  const ds = getUserDataSourceState(serialized.entitlements, user.id);
  return res.status(201).json({
    ok: true,
    ...serialized,
    sessionExpiresAt: expiresAt,
    sessionDateIst,
    sharedFivePaisa: serialized.entitlements.isOwner ? ds.shared : ds.publicShared,
    dataSourceAccess: ds.dataSourceAccess,
  });
});

app.post('/api/auth/login', authLimiter, (req, res) => {
  const identifier = String(req.body?.username || req.body?.identifier || req.body?.email || '').trim().toLowerCase();
  const password = String(req.body?.password || '');
  if (!identifier || !password) {
    return res.status(400).json({ error: 'Username/email and password are required.' });
  }

  const user = findUserByIdentifier(identifier);
  if (!user) {
    logLoginEvent({ userId: null, identifier, eventType: 'LOGIN_FAILED', req, detail: 'Unknown user' });
    return res.status(401).json({ error: 'Invalid username/email or password.' });
  }

  // Block deactivated accounts before checking password or incrementing fail counts
  if (Number(user.is_active ?? 1) === 0) {
    logLoginEvent({ userId: user.id, identifier: user.username || user.email, eventType: 'LOGIN_BLOCKED_DEACTIVATED', req, detail: user.deactivated_reason || 'Account deactivated by admin' });
    return res.status(403).json({
      error: 'This account has been deactivated by an administrator. Contact support or an Admin to reactivate it.',
      code: 'ACCOUNT_DEACTIVATED',
      deactivatedAt: user.deactivated_at || null,
    });
  }

  // Enforce lock even if password matches
  if (user.is_locked) {
    logLoginEvent({ userId: user.id, identifier: user.username || user.email, eventType: 'LOGIN_BLOCKED_LOCKED', req, detail: 'Account is locked' });
    return res.status(423).json({
      error: `Account is locked after ${CONFIG.maxFailedLogins} failed login attempts. Use "Forgot Password?" to reset or ask an Admin to unlock it.`,
      code: 'ACCOUNT_LOCKED',
      lockedAt: user.locked_at,
    });
  }

  if (!verifyPassword(password, user.password_hash)) {
    const nextAttempts = Number(user.failed_login_attempts || 0) + 1;
    const now = new Date().toISOString();
    if (nextAttempts >= CONFIG.maxFailedLogins) {
      const reason = `Locked after ${nextAttempts} consecutive failed login attempts`;
      db.run(
        `UPDATE users SET failed_login_attempts = ?, is_locked = 1, locked_at = ?, lock_reason = ? WHERE id = ?`,
        [nextAttempts, now, reason, user.id]
      );
      deleteAllSessionsForUser(user.id);
      logLoginEvent({ userId: user.id, identifier: user.username || user.email, eventType: 'ACCOUNT_LOCKED', req, detail: reason });
      return res.status(423).json({
        error: `Account locked after ${CONFIG.maxFailedLogins} failed login attempts. Use "Forgot Password?" to reset or contact an Admin.`,
        code: 'ACCOUNT_LOCKED',
        failedAttempts: nextAttempts,
      });
    }

    db.run('UPDATE users SET failed_login_attempts = ? WHERE id = ?', [nextAttempts, user.id]);
    const remaining = CONFIG.maxFailedLogins - nextAttempts;
    logLoginEvent({
      userId: user.id,
      identifier: user.username || user.email,
      eventType: 'LOGIN_FAILED',
      req,
      detail: `Attempt ${nextAttempts}/${CONFIG.maxFailedLogins}`,
    });
    return res.status(401).json({
      error: `Invalid username/email or password. ${remaining} attempt${remaining === 1 ? '' : 's'} remaining before account lock.`,
      failedAttempts: nextAttempts,
      attemptsRemaining: remaining,
    });
  }

  const now = new Date().toISOString();
  db.run(
    'UPDATE users SET failed_login_attempts = 0, last_login_at = ? WHERE id = ?',
    [now, user.id]
  );
  const { token, expiresAt, sessionDateIst } = createSession(user.id, req);
  setSessionCookie(res, token, expiresAt);
  logLoginEvent({ userId: user.id, identifier: user.username || user.email, eventType: 'LOGIN_SUCCESS', req, detail: 'Signed in' });

  const serialized = serializeUserResponse({ ...user, failed_login_attempts: 0, last_login_at: now });
  const ds = getUserDataSourceState(serialized.entitlements, user.id);
  return res.json({
    ok: true,
    ...serialized,
    sessionExpiresAt: expiresAt,
    sessionDateIst,
    sharedFivePaisa: serialized.entitlements.isOwner ? ds.shared : ds.publicShared,
    dataSourceAccess: ds.dataSourceAccess,
  });
});

app.post('/api/auth/forgot-password', authLimiter, (req, res) => {
  const identifier = String(req.body?.identifier || req.body?.username || req.body?.email || '').trim().toLowerCase();
  if (!identifier) {
    return res.status(400).json({ error: 'Enter your username or email address.' });
  }

  const user = findUserByIdentifier(identifier);
  if (user) {
    const { code, expiresAt } = createResetCodeForUser(user.id, 'self');
    logLoginEvent({
      userId: user.id,
      identifier: user.username || user.email,
      eventType: 'RESET_REQUESTED',
      req,
      detail: `Expires ${expiresAt}`,
    });
    // Print one-time reset code strictly to the local server console (NEVER return in public HTTP response)
    console.log(`[PASSWORD RESET] User: @${user.username || user.email} | One-Time Code: ${code} | Expires: ${expiresAt}`);
  }

  return res.json({
    ok: true,
    message: `If that account exists, a ${CONFIG.resetCodeTtlMinutes}-minute one-time reset code has been generated. Check your server console (owner/self-hosted recovery) or ask an Admin to issue a reset code.`,
  });
});

app.post('/api/auth/reset-password', authLimiter, (req, res) => {
  const identifier = String(req.body?.identifier || req.body?.username || req.body?.email || '').trim().toLowerCase();
  const resetCode = String(req.body?.resetCode || req.body?.code || '').trim();
  const newPassword = String(req.body?.newPassword || '');

  if (!identifier || !resetCode) {
    return res.status(400).json({ error: 'Username/email and reset code are required.' });
  }
  if (newPassword.length < 8) {
    return res.status(400).json({ error: 'New password must be at least 8 characters long.' });
  }

  const user = findUserByIdentifier(identifier);
  if (!user || !verifyAndConsumeResetCode(user.id, resetCode)) {
    logLoginEvent({ userId: user?.id || null, identifier, eventType: 'RESET_FAILED', req, detail: 'Invalid or expired reset code' });
    return res.status(400).json({ error: 'Invalid or expired reset code.' });
  }

  db.run(
    `UPDATE users
     SET password_hash = ?, failed_login_attempts = 0, is_locked = 0, locked_at = NULL, lock_reason = NULL
     WHERE id = ?`,
    [hashPassword(newPassword), user.id]
  );
  deleteAllSessionsForUser(user.id);
  logLoginEvent({ userId: user.id, identifier: user.username || user.email, eventType: 'RESET_SUCCESS', req, detail: 'Password reset & account unlocked' });

  return res.json({
    ok: true,
    message: 'Password has been reset and your account is unlocked. You can now sign in.',
  });
});

app.post('/api/auth/change-password', requireAuth, authLimiter, (req, res) => {
  const currentPassword = String(req.body?.currentPassword || '');
  const newPassword = String(req.body?.newPassword || '');
  if (newPassword.length < 8) {
    return res.status(400).json({ error: 'New password must be at least 8 characters long.' });
  }
  const user = db.get('SELECT * FROM users WHERE id = ?', [req.user.id]);
  if (!user || !verifyPassword(currentPassword, user.password_hash)) {
    return res.status(401).json({ error: 'Current password is incorrect.' });
  }
  db.run('UPDATE users SET password_hash = ? WHERE id = ?', [hashPassword(newPassword), user.id]);
  logLoginEvent({ userId: user.id, identifier: user.username || user.email, eventType: 'PASSWORD_CHANGED', req, detail: 'Changed by user' });
  return res.json({ ok: true, message: 'Password updated successfully.' });
});

app.get('/api/auth/activity', requireAuth, (req, res) => {
  const logins = db.all(
    `SELECT id, identifier, event_type, ip, user_agent, detail, created_at
     FROM login_audit
     WHERE user_id = ?
     ORDER BY created_at DESC
     LIMIT 30`,
    [req.user.id]
  );
  res.json({
    ok: true,
    user: serializeUserResponse(req.user).user,
    logins,
  });
});

app.post('/api/auth/logout', (req, res) => {
  if (req.user) {
    logLoginEvent({ userId: req.user.id, identifier: req.user.username || req.user.email, eventType: 'LOGOUT', req, detail: 'Signed out' });
  }
  if (req.sessionToken) {
    deleteSessionByToken(req.sessionToken);
  }
  clearSessionCookie(res);
  res.json({ ok: true });
});

app.get('/api/auth/me', (req, res) => {
  const ds = getUserDataSourceState(req.entitlements);
  if (!req.user) {
    return res.json({
      authenticated: false,
      user: null,
      subscription: null,
      entitlements: req.entitlements,
      sessionExpiredReason: req.sessionExpiredReason || null,
      razorpay: getRazorpayStatus(),
      maxFailedLogins: CONFIG.maxFailedLogins,
      sharedFivePaisa: ds.publicShared,
      dataSourceAccess: ds.dataSourceAccess,
    });
  }
  const serialized = serializeUserResponse(req.user);
  const authDs = getUserDataSourceState(serialized.entitlements, req.user.id);
  return res.json({
    authenticated: true,
    ...serialized,
    sessionExpiresAt: req.sessionExpiresAt || null,
    sessionDateIst: req.sessionDateIst || null,
    razorpay: getRazorpayStatus(),
    maxFailedLogins: CONFIG.maxFailedLogins,
    sharedFivePaisa: serialized.entitlements.isOwner ? authDs.shared : authDs.publicShared,
    dataSourceAccess: authDs.dataSourceAccess,
  });
});

// ============================================================
// Subscription & Razorpay Billing Routes
// ============================================================

app.get('/api/subscriptions/payments', requireAuth, (req, res) => {
  res.json({
    payments: listUserPayments(req.user.id, 30),
    razorpay: getRazorpayStatus(),
  });
});

app.post('/api/subscriptions/create-order', requireAuth, billingLimiter, async (req, res) => {
  try {
    const planId = String(req.body?.planId || '').toLowerCase();
    const billingCycle = req.body?.billingCycle === 'yearly' ? 'yearly' : 'monthly';
    const order = await createCheckoutOrder({ user: req.user, planId, billingCycle });
    res.json({ ok: true, order });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/subscriptions/verify', requireAuth, billingLimiter, (req, res) => {
  try {
    const orderId = String(req.body?.razorpay_order_id || req.body?.orderId || '').trim();
    const paymentId = String(req.body?.razorpay_payment_id || req.body?.paymentId || '').trim();
    const signature = String(req.body?.razorpay_signature || req.body?.signature || '').trim();
    const sandboxConfirm = Boolean(req.body?.sandboxConfirm);

    if (!orderId) {
      return res.status(400).json({ ok: false, error: 'Missing orderId.' });
    }

    const result = verifyAndActivatePayment({
      user: req.user,
      orderId,
      paymentId: paymentId || undefined,
      signature,
      isSandboxConfirm: sandboxConfirm,
    });
    const freshUser = db.get(
      'SELECT id, username, email, name, role, can_live_trade, execution_broker, paper_cash, failed_login_attempts, is_locked, locked_at, lock_reason, is_active, deactivated_at, deactivated_reason, created_at, last_login_at FROM users WHERE id = ?',
      [req.user.id]
    );
    res.json({
      ok: true,
      ...result,
      ...serializeUserResponse(freshUser),
    });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

// ============================================================
// Per-User Broker Credential Vault Routes (5paisa, Motilal Oswal)
// Any authenticated user can link & verify their own broker to unlock
// their broker's live data source; live automated order placement
// remains gated on canLiveTrade (owner or Admin-approved).
// ============================================================

app.get('/api/brokers', requireAuth, (req, res) => {
  const canLive = Boolean(req.entitlements.canLiveTrade);
  const isOwner = Boolean(req.entitlements.isOwner);
  const executionBroker = getUserExecutionBroker(req.user.id);
  const ds = getUserDataSourceState(req.entitlements, req.user.id);
  res.json({
    ok: true,
    canLinkBroker: true,
    canLiveTrade: canLive,
    isOwner,
    executionBroker,
    brokers: listUserBrokerStatuses(req.user.id),
    dataSourceAccess: ds.dataSourceAccess,
  });
});

app.post('/api/broker/active', requireAuth, (req, res) => {
  try {
    const broker = String(req.body?.broker || '').toLowerCase();
    const active = setUserExecutionBroker(req.user.id, broker);
    const ds = getUserDataSourceState(req.entitlements, req.user.id);
    res.json({
      ok: true,
      executionBroker: active,
      broker: getUserBrokerStatus(req.user.id, active),
      brokers: listUserBrokerStatuses(req.user.id),
      dataSourceAccess: ds.dataSourceAccess,
    });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.get('/api/broker/status', requireAuth, (req, res) => {
  const broker = String(req.query.broker || req.entitlements.executionBroker || '5paisa').toLowerCase();
  const ds = getUserDataSourceState(req.entitlements, req.user.id);
  res.json({
    ok: true,
    broker: getUserBrokerStatus(req.user.id, broker),
    canLinkBroker: true,
    canLiveTrade: Boolean(req.entitlements.canLiveTrade),
    executionBroker: getUserExecutionBroker(req.user.id),
    dataSourceAccess: ds.dataSourceAccess,
  });
});

app.post('/api/broker/credentials', requireAuth, billingLimiter, (req, res) => {
  try {
    const broker = String(req.body?.broker || '5paisa').toLowerCase();
    const status = saveUserBrokerCredentials(req.user.id, broker, req.body?.credentials || req.body || {}, req.body?.label);
    if (req.body?.setActive) {
      setUserExecutionBroker(req.user.id, broker);
    }
    analyzeCache.clear();
    if (req.entitlements.isOwner && broker === '5paisa') {
      trading.reconnectWsFeed(PYTHON_BIN).catch(() => {});
    }
    const ds = getUserDataSourceState(req.entitlements, req.user.id);
    res.json({
      ok: true,
      broker: status,
      executionBroker: getUserExecutionBroker(req.user.id),
      brokers: listUserBrokerStatuses(req.user.id),
      dataSourceAccess: ds.dataSourceAccess,
      ...(req.entitlements.isOwner ? { sharedFivePaisa: ds.shared } : {}),
    });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/broker/test', requireAuth, tradeLimiter, async (req, res) => {
  try {
    const broker = String(req.body?.broker || getUserExecutionBroker(req.user.id) || '5paisa').toLowerCase();
    const result = await trading.testUserBroker(PYTHON_BIN, req.user.id, broker);
    analyzeCache.clear();
    if (req.entitlements.isOwner && broker === '5paisa' && result?.ok) {
      trading.reconnectWsFeed(PYTHON_BIN).catch(() => {});
    }
    const ds = getUserDataSourceState(req.entitlements, req.user.id);
    res.json({
      ...result,
      brokerStatus: getUserBrokerStatus(req.user.id, broker),
      brokers: listUserBrokerStatuses(req.user.id),
      dataSourceAccess: ds.dataSourceAccess,
      ...(req.entitlements.isOwner ? { sharedFivePaisa: ds.shared } : {}),
    });
  } catch (err) {
    res.status(500).json({ ok: false, error: err.message });
  }
});

app.delete('/api/broker/credentials', requireAuth, (req, res) => {
  const broker = String(req.query.broker || req.body?.broker || '5paisa').toLowerCase();
  const status = deleteUserBrokerCredentials(req.user.id, broker);
  analyzeCache.clear();
  const ds = getUserDataSourceState(req.entitlements, req.user.id);
  res.json({
    ok: true,
    broker: status,
    executionBroker: getUserExecutionBroker(req.user.id),
    brokers: listUserBrokerStatuses(req.user.id),
    dataSourceAccess: ds.dataSourceAccess,
    ...(req.entitlements.isOwner ? { sharedFivePaisa: ds.shared } : {}),
  });
});

// ============================================================
// Automated Options Trading & PnL Time-Series Routes
// (Paper trading available to ALL logged-in users; Live trading available to owner + admin-approved BYOB users)
// ============================================================

app.get('/api/auto/state', requireAuth, (req, res) => {
  const isOwner = Boolean(req.entitlements.isOwner);
  const canLive = Boolean(req.entitlements.canLiveTrade);
  const executionBroker = getUserExecutionBroker(req.user.id);
  const requestedLive = req.query.mode === 'live';
  const mode = (requestedLive && canLive) ? 'live' : 'paper';
  const pnlScope = String(req.query.pnlScope || 'today').toLowerCase() === 'all' ? 'all' : 'today';
  const ds = getUserDataSourceState(req.entitlements, req.user.id);
  res.json({
    ok: true,
    ...trading.getDashboardState(req.user.id, mode, { pnlScope }),
    canLinkBroker: true,
    canLiveTrade: canLive,
    isOwner,
    executionBroker,
    sharedFivePaisa: isOwner ? ds.shared : ds.publicShared,
    dataSourceAccess: ds.dataSourceAccess,
    broker: getUserBrokerStatus(req.user.id, executionBroker),
    brokers: listUserBrokerStatuses(req.user.id),
  });
});

app.get('/api/auto/bayesian-selector', requireAuth, tradeLimiter, async (req, res) => {
  try {
    const mode = req.query.mode === 'live' && req.entitlements.canLiveTrade ? 'live' : 'paper';
    const configId = typeof req.query.configId === 'string' ? req.query.configId.trim() : null;
    const result = await trading.getBayesianSelector(PYTHON_BIN, req.user.id, {
      mode,
      configId: configId || null,
      labsArtifact: labs.getState(),
    });
    res.json(result);
  } catch (err) {
    res.status(err.statusCode || 500).json({ ok: false, error: err.message || 'Could not compute Bayesian 30m advice.' });
  }
});

app.get('/api/auto/microstructure', requireAuth, (req, res) => {
  try {
    const symbol = typeof req.query.symbol === 'string' && req.query.symbol.trim()
      ? sanitizeSymbol(req.query.symbol)
      : null;
    const token = req.query.token ? Number(req.query.token) : null;
    res.json(trading.getMicrostructureStatus({ symbol, token }));
  } catch (err) {
    res.status(500).json({ ok: false, error: err.message || 'Could not read live microstructure status.' });
  }
});

app.get('/api/auto/contracts', requireAuth, async (req, res) => {
  try {
    const symbol = sanitizeSymbol(req.query.symbol || '^NSEI');
    const dataSource = String(req.query.source || getDefaultDemoOrCachedSource());
    const expiry = req.query.expiry ? String(req.query.expiry).trim() : null;
    const data = await trading.listContracts(PYTHON_BIN, req.user.id, { symbol, dataSource, expiry });
    res.json(data);
  } catch (err) {
    res.status(err.statusCode || 400).json({ ok: false, error: err.message, code: err.code || undefined });
  }
});

app.get('/api/auto/first-breakout', requireAuth, (req, res) => {
  res.json({ ok: true, ...trading.getFirstBreakoutStatus(req.user.id) });
});

app.post('/api/auto/first-breakout', requireAuth, tradeLimiter, (req, res) => {
  try {
    const mode = req.body?.mode === 'live' ? 'live' : 'paper';
    // start:false only stores the fixed rules (used when the strategy is picked in the selector).
    if (req.body?.start === false) {
      const saved = trading.saveFirstBreakoutConfig(req.user.id, mode === 'live' && req.entitlements.canLiveTrade ? 'live' : 'paper');
      const status = trading.getFirstBreakoutStatus(req.user.id);
      return res.json({ ok: true, ...status, configId: saved.id });
    }
    const existing = trading.findFirstBreakoutConfig(req.user.id);
    if (existing?.kill_switch) {
      return res.status(400).json({ error: 'Kill switch is active. Reset it before resuming automation.' });
    }
    if (mode === 'live') {
      if (!req.entitlements.canLiveTrade) {
        return res.status(403).json({
          error: 'Live trading has not been enabled for your account yet. Ask an Admin to grant Live Broker access.',
          code: 'LIVE_ACCESS_REQUIRED',
        });
      }
      if (!trading.resolveUserLiveOrderContext(req.user.id, '5paisa').creds) {
        return res.status(400).json({ error: 'Configure your 5PAISA broker credentials in Account → My Broker before starting live automation.' });
      }
    }
    const ds = getUserDataSourceState(req.entitlements, req.user.id);
    const dsCheck = validateRequestedDataSource(req.entitlements, '5paisa', ds.shared, ds.defaultSource, ds.userVerifiedBrokers);
    if (!dsCheck.ok || dsCheck.source !== '5paisa') {
      return res.status(400).json({ error: dsCheck.error || 'This strategy needs verified 5paisa market data.', code: dsCheck.code });
    }

    const cfg = trading.upsertFirstBreakoutConfig(req.user.id, mode);
    const activation = trading.activateAutomationConfig(req.user.id, cfg.id);
    trading.logTradeEvent(req.user.id, {
      configId: cfg.id,
      mode,
      eventType: 'SIGNAL',
      message: `First 30m Breakout STARTED (${mode.toUpperCase()}).${activation.pausedCount ? ` Paused ${activation.pausedCount} other ${mode} watcher(s).` : ''}`,
    });
    res.json({ ok: true, pausedCount: activation.pausedCount, ...trading.getFirstBreakoutStatus(req.user.id) });
  } catch (err) {
    res.status(err.statusCode || 400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/config', requireAuth, tradeLimiter, (req, res) => {
  try {
    const configId = req.body?.id || null;
    const existing = configId
      ? db.get('SELECT * FROM auto_configs WHERE id = ? AND user_id = ?', [configId, req.user.id])
      : trading.ensureDefaultConfig(req.user.id);
    if (!existing) return res.status(404).json({ error: 'Strategy config not found.' });
    if (existing.strategy_mode === 'FIRST_BREAKOUT_30M' || req.body?.strategyMode === 'FIRST_BREAKOUT_30M') {
      return res.status(400).json({ error: 'First 30m Breakout has fixed rules. Pick it in the Strategy Selector to start or stop it.' });
    }

    const clean = trading.sanitizeConfigInput(req.body || {}, existing);
    if (clean.mode === 'live' && !req.entitlements.canLiveTrade) {
      return res.status(403).json({
        error: 'Live trading has not been enabled for your account yet. Ask an Admin to grant Live Broker access (Paper trading is always available).',
        code: 'LIVE_ACCESS_REQUIRED',
      });
    }

    const ds = getUserDataSourceState(req.entitlements, req.user.id);
    const dsCheck = validateRequestedDataSource(req.entitlements, clean.data_source, ds.shared, ds.defaultSource, ds.userVerifiedBrokers);
    if (!dsCheck.ok) {
      return res.status(dsCheck.status || 403).json({
        error: dsCheck.error,
        code: dsCheck.code,
        dataSourceAccess: dsCheck.access,
      });
    }
    clean.data_source = dsCheck.source;

    const now = new Date().toISOString();
    db.run(
      `UPDATE auto_configs
       SET name = ?, symbol = ?, mode = ?, option_type = ?, strategy_mode = ?, auto_switch_profile = ?, strike_mode = ?,
           selected_strike = ?, selected_expiry = ?,
           lots = ?, lot_size = ?, stop_loss_pct = ?, target_pct = ?, trailing_sl_pct = ?, pnl_drop_exit_pct = ?,
           resistance_buffer_pct = ?, use_dynamic_thresholds = ?, breakout_buffer_pts = ?,
           rejection_drop_pts = ?, resistance_test_band_pts = ?, enable_direction_flip = ?,
           min_hold_sec = ?, max_hold_minutes = ?, max_trades_per_session = ?, square_off_hhmm = ?,
           enforce_square_off = ?, use_news_filter = ?, min_signal_score = ?,
           use_regime_filter = ?, use_meta_labeling = ?, meta_min_prob = ?,
           use_triple_barrier = ?, tb_horizon_bars = ?, use_vol_sizing = ?, risk_per_trade_pct = ?,
           use_self_learning = ?, auto_retrain_hours = ?, auto_apply_learning = ?, use_dual_profile_routing = ?,
           use_microstructure_gate = ?, microstructure_mode = ?,
           spread_wing_width_pts = ?, spread_short_delta = ?, spread_profit_target_pct = ?, spread_sl_credit_mult = ?,
           max_open_positions = ?, max_daily_loss = ?, max_daily_profit = ?,
           max_consecutive_losses = ?, max_portfolio_heat_pct = ?, max_drawdown_pct = ?, cooldown_minutes = ?,
           data_source = ?, execution_broker = ?, updated_at = ?
       WHERE id = ? AND user_id = ?`,
      [
        clean.name, clean.symbol, clean.mode, clean.option_type, clean.strategy_mode, clean.auto_switch_profile, clean.strike_mode,
        clean.selected_strike, clean.selected_expiry,
        clean.lots, clean.lot_size, clean.stop_loss_pct, clean.target_pct, clean.trailing_sl_pct, clean.pnl_drop_exit_pct,
        clean.resistance_buffer_pct, clean.use_dynamic_thresholds, clean.breakout_buffer_pts,
        clean.rejection_drop_pts, clean.resistance_test_band_pts, clean.enable_direction_flip,
        clean.min_hold_sec, clean.max_hold_minutes, clean.max_trades_per_session, clean.square_off_hhmm,
        clean.enforce_square_off, clean.use_news_filter, clean.min_signal_score,
        clean.use_regime_filter, clean.use_meta_labeling, clean.meta_min_prob,
        clean.use_triple_barrier, clean.tb_horizon_bars, clean.use_vol_sizing, clean.risk_per_trade_pct,
        clean.use_self_learning, clean.auto_retrain_hours, clean.auto_apply_learning, clean.use_dual_profile_routing,
        clean.use_microstructure_gate, clean.microstructure_mode,
        clean.spread_wing_width_pts, clean.spread_short_delta, clean.spread_profit_target_pct, clean.spread_sl_credit_mult,
        clean.max_open_positions, clean.max_daily_loss, clean.max_daily_profit,
        clean.max_consecutive_losses, clean.max_portfolio_heat_pct, clean.max_drawdown_pct, clean.cooldown_minutes,
        clean.data_source, clean.execution_broker, now,
        existing.id, req.user.id,
      ]
    );

    const updated = db.get('SELECT * FROM auto_configs WHERE id = ?', [existing.id]);
    const tickRecStatus = tickRecorder.markSourceSelected(clean.data_source);
    trading.syncWsSubscriptions();
    res.json({ ok: true, config: trading.formatConfig(updated), tickRecorder: tickRecStatus });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/toggle', requireAuth, tradeLimiter, (req, res) => {
  const configId = req.body?.id || null;
  const enabled = Boolean(req.body?.enabled);
  const resetKill = Boolean(req.body?.resetKillSwitch);
  const cfg = configId
    ? db.get('SELECT * FROM auto_configs WHERE id = ? AND user_id = ?', [configId, req.user.id])
    : trading.ensureDefaultConfig(req.user.id);
  if (!cfg) return res.status(404).json({ error: 'Strategy config not found.' });

  if (enabled && cfg.mode === 'live') {
    if (!req.entitlements.canLiveTrade) {
      return res.status(403).json({
        error: 'Live automated trading has not been enabled for your account yet. Ask an Admin to grant Live Broker access.',
        code: 'LIVE_ACCESS_REQUIRED',
      });
    }
    const targetBroker = cfg.execution_broker || getUserExecutionBroker(req.user.id);
    const liveCtx = trading.resolveUserLiveOrderContext(req.user.id, targetBroker);
    if (!liveCtx.creds) {
      return res.status(400).json({
        error: `Configure your ${liveCtx.broker.toUpperCase()} broker credentials in Account → My Broker before starting live automation.`,
      });
    }
  }

  const nextKill = resetKill ? 0 : cfg.kill_switch;
  if (enabled && nextKill) {
    return res.status(400).json({ error: 'Kill switch is active. Reset it before resuming automation.' });
  }

  let updatedConfig;
  let pausedCount = 0;
  if (enabled) {
    tickRecorder.markSourceSelected(cfg.data_source);
    const activation = trading.activateAutomationConfig(req.user.id, cfg.id, { resetKill });
    if (!activation) return res.status(404).json({ error: 'Strategy config not found.' });
    trading.syncWsSubscriptions();
    updatedConfig = activation.config;
    pausedCount = activation.pausedCount;
  } else {
    db.run(
      'UPDATE auto_configs SET is_enabled = 0, kill_switch = ?, last_signal = NULL, last_run_at = NULL, tested_resistance = 0, updated_at = ? WHERE id = ?',
      [nextKill, new Date().toISOString(), cfg.id]
    );
    if (typeof trading.clearPendingSignal === 'function') {
      trading.clearPendingSignal(cfg.id);
    }
    trading.syncWsSubscriptions();
    updatedConfig = trading.formatConfig(db.get('SELECT * FROM auto_configs WHERE id = ?', [cfg.id]));
  }
  trading.logTradeEvent(req.user.id, {
    configId: cfg.id,
    mode: cfg.mode,
    eventType: 'SIGNAL',
    message: enabled
      ? `Automation STARTED (${cfg.mode.toUpperCase()} · ${cfg.symbol} · ${cfg.option_type}).${pausedCount ? ` Paused ${pausedCount} previous same-mode watcher(s); open positions remain open and monitored.` : ''}`
      : 'Automation PAUSED by user; open positions remain open and monitored.',
  });
  res.json({ ok: true, config: updatedConfig, pausedCount });
});

app.post('/api/auto/stop-all', requireAuth, tradeLimiter, (req, res) => {
  const isOwner = Boolean(req.entitlements.isOwner);
  const canLive = Boolean(req.entitlements.canLiveTrade);
  const executionBroker = getUserExecutionBroker(req.user.id);
  const requestedLive = req.body?.mode === 'live';
  const mode = (requestedLive && canLive) ? 'live' : 'paper';
  const pnlScope = String(req.body?.pnlScope || 'today').toLowerCase() === 'all' ? 'all' : 'today';
  const result = trading.stopAllWatchers(req.user.id);
  const ds = getUserDataSourceState(req.entitlements, req.user.id);
  res.json({
    ok: true,
    ...result,
    state: {
      ...trading.getDashboardState(req.user.id, mode, { pnlScope }),
      canLinkBroker: true,
      canLiveTrade: canLive,
      isOwner,
      executionBroker,
      sharedFivePaisa: isOwner ? ds.shared : ds.publicShared,
      dataSourceAccess: ds.dataSourceAccess,
      broker: getUserBrokerStatus(req.user.id, executionBroker),
      brokers: listUserBrokerStatuses(req.user.id),
    },
  });
});

app.post('/api/auto/evaluate', requireAuth, tradeLimiter, async (req, res) => {
  try {
    const signal = await trading.evaluateConfig(PYTHON_BIN, req.user.id, req.body?.configId || null);
    trading.logTradeEvent(req.user.id, {
      configId: req.body?.configId || null,
      mode: req.body?.mode === 'live' ? 'live' : 'paper',
      eventType: 'SIGNAL',
      message: `Evaluated ${signal.symbol}: ${signal.action} (spot ${signal.spot}) — ${signal.reason}`,
    });
    res.json({ ok: true, signal });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.get('/api/auto/learning', requireAuth, (req, res) => {
  try {
    const mode = req.query?.mode === 'live' ? 'live' : 'paper';
    const symbol = sanitizeSymbol(req.query?.symbol || '^NSEI');
    const state = trading.getLearningState(req.user.id, symbol, mode);
    res.json({ ok: true, symbol, mode, state });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/learning/retrain', requireAuth, tradeLimiter, async (req, res) => {
  try {
    const result = await trading.retrainLearning(PYTHON_BIN, req.user.id, req.body?.configId || null);
    res.json(result);
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/learning/reset', requireAuth, tradeLimiter, (req, res) => {
  try {
    const cfg = req.body?.configId
      ? db.get('SELECT * FROM auto_configs WHERE id = ? AND user_id = ?', [req.body.configId, req.user.id])
      : trading.ensureDefaultConfig(req.user.id);
    if (!cfg) return res.status(404).json({ ok: false, error: 'Strategy config not found.' });
    trading.resetLearningState(req.user.id, cfg.symbol, cfg.mode);
    res.json({ ok: true, symbol: cfg.symbol, mode: cfg.mode, state: null });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/learning/apply', requireAuth, tradeLimiter, (req, res) => {
  try {
    const result = trading.applyLearningRecommendations(req.user.id, req.body?.configId || null, {
      scope: req.body?.scope || 'overall',
      source: 'manual',
    });
    res.json(result);
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/learning/rollback', requireAuth, tradeLimiter, (req, res) => {
  try {
    const result = trading.rollbackLearningParameters(req.user.id, req.body?.configId || null, {
      reason: req.body?.reason || 'Manual rollback',
    });
    res.json(result);
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

function parseManualOpenOptions(body = {}) {
  const rawStrike = body?.strike;
  return {
    configId: body?.configId || null,
    mode: body?.mode === 'live' ? 'live' : 'paper',
    forceOptionType: ['CE', 'PE'].includes(String(body?.optionType || '').toUpperCase())
      ? String(body.optionType).toUpperCase()
      : null,
    forceStrike: rawStrike !== null && rawStrike !== undefined && String(rawStrike).trim() !== '' && Number(rawStrike) > 0
      ? Number(rawStrike)
      : null,
    forceExpiry: body?.expiry && /^\d{4}-\d{2}-\d{2}$/.test(String(body.expiry).trim())
      ? String(body.expiry).trim()
      : null,
    forceSymbol: body?.symbol ? sanitizeSymbol(body.symbol) : null,
    enforceOptionAnalysis: Boolean(body?.enforceOptionAnalysis),
  };
}

app.post('/api/auto/preview', requireAuth, tradeLimiter, async (req, res) => {
  try {
    const preview = await trading.openPosition(PYTHON_BIN, {
      userId: req.user.id,
      ...parseManualOpenOptions(req.body),
      previewOnly: true,
    });
    res.json({ ok: true, preview });
  } catch (err) {
    res.status(err.statusCode || 400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/open', requireAuth, tradeLimiter, async (req, res) => {
  let idempotencyKey = '';
  try {
    const openOptions = parseManualOpenOptions(req.body);
    const mode = openOptions.mode;
    const rawIdempotencyKey = req.headers['idempotency-key'] || req.body?.idempotencyKey || '';
    const idempotency = trading.claimOrderIdempotency(req.user.id, {
      key: rawIdempotencyKey,
      mode,
      action: 'open',
    });
    if (idempotency.duplicate) {
      if (idempotency.status === 'COMPLETED' && idempotency.response) {
        return res.json({ ...idempotency.response, deduplicated: true });
      }
      return res.status(409).json({
        ok: false,
        error: 'An identical order request is already in progress.',
        code: 'DUPLICATE_IN_FLIGHT',
      });
    }
    idempotencyKey = idempotency.key;
    const autoStart = Boolean(req.body?.autoStart);

    const position = await trading.openPosition(PYTHON_BIN, {
      userId: req.user.id,
      ...openOptions,
    });

    let autoStartPausedCount = 0;
    if (autoStart && position.config_id) {
      const activation = trading.activateAutomationConfig(req.user.id, position.config_id);
      if (activation) {
        autoStartPausedCount = activation.pausedCount;
        trading.logTradeEvent(req.user.id, {
          configId: position.config_id,
          positionId: position.id,
          mode,
          eventType: 'SIGNAL',
          message: `Auto-manage ENABLED for ${position.contract_symbol} (auto SL/Target/Trailing SL/Flip/Square-Off).${autoStartPausedCount ? ` Paused ${autoStartPausedCount} previous same-mode watcher(s); open positions remain open and monitored.` : ''}`,
        });
      }
    }

    const pnlScope = String(req.body?.pnlScope || 'today').toLowerCase() === 'all' ? 'all' : 'today';
    const response = {
      ok: true,
      position,
      autoStartPausedCount,
      state: trading.getDashboardState(req.user.id, mode, { pnlScope }),
    };
    trading.completeOrderIdempotency(idempotencyKey, response);
    res.json(response);
  } catch (err) {
    trading.releaseOrderIdempotency(idempotencyKey);
    res.status(err.statusCode || 400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/close', requireAuth, tradeLimiter, async (req, res) => {
  try {
    const positionId = String(req.body?.positionId || '').trim();
    if (!positionId) return res.status(400).json({ error: 'positionId is required.' });
    const position = await trading.closePosition(PYTHON_BIN, {
      userId: req.user.id,
      positionId,
      reason: String(req.body?.reason || 'Manual close').slice(0, 120),
    });
    const pnlScope = String(req.body?.pnlScope || 'today').toLowerCase() === 'all' ? 'all' : 'today';
    res.json({
      ok: true,
      position,
      state: trading.getDashboardState(req.user.id, position.mode, { pnlScope }),
    });
  } catch (err) {
    res.status(err.statusCode || 400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/open-spread', requireAuth, tradeLimiter, async (req, res) => {
  try {
    const mode = req.body?.mode === 'live' ? 'live' : 'paper';
    if (mode === 'live' && !req.entitlements.canLiveTrade) {
      return res.status(403).json({
        ok: false,
        error: 'Live trading has not been enabled for your account yet. Ask an Admin to grant Live Broker access.',
        code: 'LIVE_ACCESS_REQUIRED',
      });
    }
    const spread = await trading.openSpreadPosition(PYTHON_BIN, {
      userId: req.user.id,
      configId: req.body?.configId || null,
      mode,
      customReason: req.body?.reason ? String(req.body.reason).slice(0, 160) : null,
    });
    const pnlScope = String(req.body?.pnlScope || 'today').toLowerCase() === 'all' ? 'all' : 'today';
    res.json({
      ok: true,
      spread,
      state: trading.getDashboardState(req.user.id, mode, { pnlScope }),
    });
  } catch (err) {
    res.status(err.statusCode || 400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/close-spread', requireAuth, tradeLimiter, async (req, res) => {
  try {
    const spreadGroupId = String(req.body?.spreadGroupId || '').trim();
    if (!spreadGroupId) return res.status(400).json({ error: 'spreadGroupId is required.' });
    const result = await trading.closeSpreadGroup(PYTHON_BIN, {
      userId: req.user.id,
      spreadGroupId,
      reason: String(req.body?.reason || 'Manual spread close').slice(0, 120),
      eventType: 'SPREAD_CLOSE',
    });
    const pnlScope = String(req.body?.pnlScope || 'today').toLowerCase() === 'all' ? 'all' : 'today';
    const mode = result.mode || (req.body?.mode === 'live' ? 'live' : 'paper');
    res.json({
      ok: true,
      ...result,
      state: trading.getDashboardState(req.user.id, mode, { pnlScope }),
    });
  } catch (err) {
    res.status(err.statusCode || 400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/tick', requireAuth, tradeLimiter, async (req, res) => {
  try {
    const mode = req.body?.mode === 'live' ? 'live' : 'paper';
    const pnlScope = String(req.body?.pnlScope || 'today').toLowerCase() === 'all' ? 'all' : 'today';
    if (mode === 'live' && !req.entitlements.canLiveTrade) {
      return res.status(403).json({
        ok: false,
        error: 'Live trading has not been enabled for your account yet. Ask an Admin to grant Live Broker access.',
        code: 'LIVE_ACCESS_REQUIRED',
      });
    }
    const shockPct = mode === 'paper'
      ? Math.max(-5, Math.min(5, Number.parseFloat(req.body?.spotShockPct ?? ((Math.random() - 0.45) * 1.4)) || 0))
      : 0;
    const result = await trading.markToMarketAndCheckExits(PYTHON_BIN, req.user.id, mode, { spotShockPct: shockPct });
    const dashState = trading.getDashboardState(req.user.id, mode, { pnlScope });
    res.json({
      ok: true,
      spotShockPct: Number(shockPct.toFixed(2)),
      ...result,
      summary: dashState.summary,
      state: dashState,
    });
  } catch (err) {
    res.status(err.statusCode || 400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/paper/replay', requireAuth, tradeLimiter, async (req, res) => {
  try {
    const result = await trading.runPaperReplay(PYTHON_BIN, req.user.id, req.body?.configId || null);
    res.json({ ok: true, ...result });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/paper/reset', requireAuth, tradeLimiter, (req, res) => {
  const state = trading.resetPaperWallet(req.user.id);
  res.json({ ok: true, state });
});

app.get('/api/auto/arena/stats', requireAuth, (req, res) => {
  try {
    res.json({ ok: true, ...trading.getPaperArenaStats(req.user.id) });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/arena/start', requireAuth, tradeLimiter, (req, res) => {
  try {
    const symbol = sanitizeSymbol(req.body?.symbol || '^NSEI');
    const ds = getUserDataSourceState(req.entitlements, req.user.id);
    const rawSource = String(req.body?.dataSource || ds.defaultSource);
    const dsCheck = validateRequestedDataSource(req.entitlements, rawSource, ds.shared, ds.defaultSource, ds.userVerifiedBrokers);
    if (!dsCheck.ok) {
      return res.status(dsCheck.status || 403).json({
        ok: false,
        error: dsCheck.error,
        code: dsCheck.code,
        dataSourceAccess: dsCheck.access,
      });
    }
    const dataSource = dsCheck.source;
    const strategyKey = String(req.body?.strategyKey || req.body?.variantKey || '').trim().toUpperCase() || null;
    const expiry = String(req.body?.expiry || req.body?.selectedExpiry || '').trim() || null;
    const result = trading.startPaperArena(req.user.id, { symbol, dataSource, strategyKey, expiry });
    res.json({ ok: true, ...result });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/arena/stop', requireAuth, tradeLimiter, (req, res) => {
  try {
    const result = trading.stopPaperArena(req.user.id);
    res.json({ ok: true, ...result });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/arena/reset', requireAuth, tradeLimiter, (req, res) => {
  try {
    const result = trading.resetPaperArena(req.user.id);
    res.json({ ok: true, ...result });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/arena/tick', requireAuth, tradeLimiter, async (req, res) => {
  try {
    const symbol = req.body?.symbol ? sanitizeSymbol(req.body.symbol) : null;
    let dataSource = null;
    if (req.body?.dataSource) {
      const ds = getUserDataSourceState(req.entitlements, req.user.id);
      const dsCheck = validateRequestedDataSource(req.entitlements, req.body.dataSource, ds.shared, ds.defaultSource, ds.userVerifiedBrokers);
      if (!dsCheck.ok) {
        return res.status(dsCheck.status || 403).json({
          ok: false,
          error: dsCheck.error,
          code: dsCheck.code,
          dataSourceAccess: dsCheck.access,
        });
      }
      dataSource = dsCheck.source;
    }
    const strategyKey = String(req.body?.strategyKey || req.body?.variantKey || '').trim().toUpperCase() || null;
    const expiry = String(req.body?.expiry || req.body?.selectedExpiry || '').trim() || null;
    const result = await trading.runPaperArenaTick(PYTHON_BIN, req.user.id, { symbol, dataSource, strategyKey, expiry });
    res.json({ ok: true, ...result });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.get('/api/auto/daily-pnl', requireAuth, (req, res) => {
  const rawMode = ['paper', 'live', 'all'].includes(String(req.query.mode || 'all').toLowerCase())
    ? String(req.query.mode || 'all').toLowerCase()
    : 'all';
  const mode = !req.entitlements.canLiveTrade ? 'paper' : rawMode;
  res.json({
    ok: true,
    mode,
    days: trading.getDailyPnlBreakdown(req.user.id, mode),
  });
});

app.post('/api/auto/reconciliation/:id/resolve', requireAuth, tradeLimiter, (req, res) => {
  const alertId = String(req.params.id || '').trim();
  const note = String(req.body?.note || 'Verified with broker').slice(0, 240);
  const resolved = trading.resolveReconciliationAlert(req.user.id, alertId, note);
  if (!resolved) return res.status(404).json({ ok: false, error: 'Reconciliation alert not found.' });
  trading.logTradeEvent(req.user.id, {
    configId: resolved.configId || null,
    mode: resolved.mode,
    eventType: 'SIGNAL',
    message: `Resolved reconciliation alert ${resolved.id}: ${note}`,
  });
  res.json({ ok: true, alert: resolved });
});

app.get('/api/auto/review', requireAuth, async (req, res) => {
  try {
    const requestedMode = req.query?.mode === 'live' ? 'live' : 'paper';
    const mode = requestedMode === 'live' && !req.entitlements.canLiveTrade ? 'paper' : requestedMode;
    const days = Math.max(0, Math.min(365, Number.parseInt(req.query?.days || '0', 10) || 0));
    const review = await trading.getTradeReview(PYTHON_BIN, req.user.id, { mode, days });
    res.json({ ...review, mode, days });
  } catch (err) {
    res.status(500).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/montecarlo', requireAuth, tradeLimiter, async (req, res) => {
  try {
    const requestedMode = req.body?.mode === 'live' ? 'live' : 'paper';
    const mode = requestedMode === 'live' && !req.entitlements.canLiveTrade ? 'paper' : requestedMode;
    const result = await trading.runTradeMonteCarlo(PYTHON_BIN, req.user.id, {
      mode,
      riskPct: Number(req.body?.riskPct ?? 1),
      nTrades: Number(req.body?.nTrades ?? 50),
      nSims: Number(req.body?.nSims ?? 3000),
      ruinDdPct: Number(req.body?.ruinDdPct ?? 30),
    });
    res.json({ ...result, mode });
  } catch (err) {
    res.status(500).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/time-machine', requireAuth, async (req, res) => {
  try {
    const body = req.body || {};
    const rawMode = body.mode === 'live' ? 'live' : 'paper';
    const mode = rawMode === 'live' && !req.entitlements.canLiveTrade ? 'paper' : rawMode;
    const result = await trading.runTimeMachine(PYTHON_BIN, req.user.id, {
      mode,
      configId: body.configId ? String(body.configId).trim() : null,
      symbol: body.symbol ? sanitizeSymbol(body.symbol) : null,
      optionType: body.optionType || body.option_type || null,
      entrySpot: body.entrySpot ?? body.entry_spot ?? null,
      stopSpot: body.stopSpot ?? body.stop_spot ?? null,
      targetSpot: body.targetSpot ?? body.target_spot ?? null,
      entryPremium: body.entryPremium ?? body.entry_premium ?? null,
      delta: body.delta ?? null,
      thetaPerDay: body.thetaPerDay ?? body.theta_per_day ?? null,
      stopLossPct: body.stopLossPct ?? body.stop_loss_pct ?? null,
      targetPct: body.targetPct ?? body.target_pct ?? null,
      entryTimeIst: body.entryTimeIst || body.entry_time_ist || null,
      flatByIst: body.flatByIst || body.flat_by_ist || null,
      replays: body.replays ?? 5000,
      window: body.window ?? 2,
      seed: body.seed ?? 19,
      disableNetwork: Boolean(body.disableNetwork || body.disable_network),
    });
    res.json({ ...result, mode });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/auto/kill', requireAuth, tradeLimiter, async (req, res) => {
  try {
    const mode = req.body?.mode === 'live' ? 'live' : 'paper';
    if (mode === 'live' && !req.entitlements.canLiveTrade) {
      return res.status(403).json({
        ok: false,
        error: 'Live trading has not been enabled for your account yet. Ask an Admin to grant Live Broker access.',
        code: 'LIVE_ACCESS_REQUIRED',
      });
    }
    const result = await trading.runKillSwitch(PYTHON_BIN, req.user.id, mode);
    res.json({ ok: true, ...result });
  } catch (err) {
    res.status(err.statusCode || 500).json({ ok: false, error: err.message });
  }
});

// ============================================================
// NIFTY Advisor Service & Subscription Control Routes
// ============================================================

app.get('/api/advisor/status', requireAuth, (req, res) => {
  const unlocked = hasFeature(req.entitlements, 'nifty_advisor');
  const isAdmin = Boolean(req.entitlements.isAdmin);
  const fullStatus = advisor.getRuntimeStatus(PYTHON_BIN);
  const safeStatus = isAdmin
    ? fullStatus
    : {
        installed: fullStatus.installed,
        running: fullStatus.running,
        scheduleActive: fullStatus.scheduleActive,
        lastRunAt: fullStatus.lastRunAt,
        reportGeneratedAt: fullStatus.reportGeneratedAt,
        reportAction: fullStatus.reportAction,
        reportDataSource: fullStatus.reportDataSource,
        subscriberCount: fullStatus.subscriberCount,
      };
  res.json({
    ok: true,
    locked: !unlocked,
    requiredPlan: 'pro',
    isAdmin,
    status: safeStatus,
    subscription: unlocked ? advisor.getUserSubscription(req.user.id) : null,
  });
});

app.get('/api/advisor/report', requireAuth, requireFeature('nifty_advisor'), async (req, res) => {
  try {
    const fullStatus = advisor.getRuntimeStatus(PYTHON_BIN);
    const report = await advisor.getEnrichedReport(PYTHON_BIN);
    const status = req.entitlements.isAdmin
      ? {
          ...fullStatus,
          reportDataSource: report?.data_source_note || fullStatus.reportDataSource,
          reportAction: report?.recommendation?.action || fullStatus.reportAction,
        }
      : {
          installed: fullStatus.installed,
          running: fullStatus.running,
          scheduleActive: fullStatus.scheduleActive,
          lastRunAt: fullStatus.lastRunAt,
          lastError: fullStatus.lastError ? 'Last advisor run reported an error.' : null,
          reportGeneratedAt: report?.generated_at || fullStatus.reportGeneratedAt,
          reportAction: report?.recommendation?.action || fullStatus.reportAction,
          reportDataSource: report?.data_source_note || fullStatus.reportDataSource,
          subscriberCount: fullStatus.subscriberCount,
        };
    res.json({
      ok: true,
      report,
      status,
      recentRuns: req.entitlements.isAdmin ? advisor.getRecentRuns(10) : [],
    });
  } catch (err) {
    res.status(500).json({ ok: false, error: err.message || 'Could not load advisor report.' });
  }
});

app.get('/api/advisor/subscription', requireAuth, requireFeature('nifty_advisor'), (req, res) => {
  res.json({
    ok: true,
    subscription: advisor.getUserSubscription(req.user.id),
  });
});

app.post('/api/advisor/subscription', requireAuth, requireFeature('nifty_advisor'), (req, res) => {
  try {
    const subscription = advisor.saveUserSubscription(req.user.id, req.body || {});
    res.json({
      ok: true,
      subscription,
      subscriberCount: advisor.getRuntimeStatus(PYTHON_BIN).subscriberCount,
    });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/advisor/run', requireAuth, requireFeature('nifty_advisor'), tradeLimiter, async (req, res) => {
  try {
    const isAdmin = Boolean(req.entitlements.isAdmin);
    const cfg = advisor.ensureAdvisorConfig();
    const userSub = advisor.getUserSubscription(req.user.id);
    const body = req.body || {};

    const owner = getOwnerUser();
    const hasOwner5p = Boolean(owner && resolveOwner5PaisaCredentials(owner.id)?.creds);
    let opts;
    let mode;
    if (isAdmin) {
      opts = {
        days: body.days ?? cfg.days,
        expiry: body.expiry !== undefined ? body.expiry : cfg.defaultExpiry,
        spot: body.spot,
        skipNews: body.skipNews !== undefined ? Boolean(body.skipNews) : cfg.skipNews,
        with5paisaEod: body.with5paisaEod !== undefined ? Boolean(body.with5paisaEod) : (cfg.with5paisaEod || hasOwner5p),
        historyOnly: Boolean(body.historyOnly),
        subscribeAtm: body.subscribeAtm !== undefined ? Boolean(body.subscribeAtm) : cfg.subscribeAtm,
        sendEmail: body.sendEmail !== undefined ? Boolean(body.sendEmail) : false,
        sendWhatsapp: body.sendWhatsapp !== undefined ? Boolean(body.sendWhatsapp) : false,
        forceWindow: body.forceWindow !== undefined ? Boolean(body.forceWindow) : false,
      };
      mode = opts.historyOnly ? 'admin_eod' : 'admin_run';
    } else {
      // Non-admin subscribers can only trigger a safe read-only report refresh
      opts = {
        days: cfg.days,
        expiry: userSub.preferredExpiry || cfg.defaultExpiry,
        skipNews: cfg.skipNews,
        with5paisaEod: hasOwner5p,
        historyOnly: false,
        subscribeAtm: false,
        sendEmail: false,
        sendWhatsapp: false,
        forceWindow: false,
      };
      mode = 'subscriber_refresh';
    }

    let report;
    let summary;
    let durationMs = 0;
    if (advisor.isAdvisorInstalled()) {
      const result = await advisor.runOnce(PYTHON_BIN, opts, { userId: req.user.id, mode });
      report = await advisor.getEnrichedReport(PYTHON_BIN, { forceRefresh: true, baseReport: result.report });
      summary = report?.fallback_from_advisor
        ? `Refreshed via ${report.data_source_note} (nifty-advisor had no local Parquet/5paisa candles).`
        : result.summary;
      durationMs = result.durationMs;
    } else {
      const t0 = Date.now();
      report = await advisor.getEnrichedReport(PYTHON_BIN, { forceRefresh: true, baseReport: null });
      if (!report) throw new Error('NIFTY Advisor service is not configured on this server yet.');
      summary = `Generated via ${report.data_source_note}.`;
      durationMs = Date.now() - t0;
    }
    const fullStatus = advisor.getRuntimeStatus(PYTHON_BIN);
    res.json({
      ok: true,
      report,
      summary,
      durationMs,
      status: isAdmin
        ? {
            ...fullStatus,
            reportDataSource: report?.data_source_note || fullStatus.reportDataSource,
            reportAction: report?.recommendation?.action || fullStatus.reportAction,
          }
        : {
            installed: fullStatus.installed,
            running: fullStatus.running,
            scheduleActive: fullStatus.scheduleActive,
            lastRunAt: fullStatus.lastRunAt,
            reportGeneratedAt: report?.generated_at || fullStatus.reportGeneratedAt,
            reportAction: report?.recommendation?.action || fullStatus.reportAction,
            reportDataSource: report?.data_source_note || fullStatus.reportDataSource,
            subscriberCount: fullStatus.subscriberCount,
          },
      recentRuns: isAdmin ? advisor.getRecentRuns(10) : [],
    });
  } catch (err) {
    const code = /already in progress/i.test(err.message || '') ? 409 : 500;
    const isAdmin = Boolean(req.entitlements?.isAdmin);
    const msg = (!isAdmin && /not found at/i.test(err.message || ''))
      ? 'NIFTY Advisor service is not configured on this server yet.'
      : err.message;
    res.status(code).json({ ok: false, error: msg });
  }
});

app.get('/api/advisor/admin/overview', requireAuth, requireAdmin, (_req, res) => {
  res.json({
    ok: true,
    status: advisor.getRuntimeStatus(PYTHON_BIN),
    config: advisor.ensureAdvisorConfig(),
    recentRuns: advisor.getRecentRuns(25),
    subscribers: advisor.listSubscribersMasked(),
    logs: advisor.readLogTail(80),
  });
});

app.post('/api/advisor/admin/config', requireAuth, requireAdmin, (req, res) => {
  try {
    const config = advisor.updateAdvisorConfig(req.body || {});
    const status = config.isScheduleActive
      ? advisor.startSchedule(PYTHON_BIN)
      : (advisor.stopSchedule(false), advisor.getRuntimeStatus(PYTHON_BIN));
    res.json({ ok: true, config, status });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/advisor/admin/schedule', requireAuth, requireAdmin, (req, res) => {
  try {
    const active = Boolean(req.body?.active);
    let status;
    if (active) {
      status = advisor.startSchedule(PYTHON_BIN);
    } else {
      advisor.stopSchedule(true);
      status = advisor.getRuntimeStatus(PYTHON_BIN);
    }
    res.json({ ok: true, status, config: advisor.ensureAdvisorConfig() });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

// ============================================================
// Experimental Lab Routes (Zero-Drift Intraday Volatility & S/R Odds)
// ============================================================

app.get('/api/labs/intraday-vol/state', requireAuth, (_req, res) => {
  try {
    res.json({ ok: true, ...labs.getState() });
  } catch (err) {
    res.status(500).json({ ok: false, error: err.message });
  }
});

app.post('/api/labs/intraday-vol/touch-probs', requireAuth, (req, res) => {
  try {
    const levels = Array.isArray(req.body?.levels) ? req.body.levels : [];
    const nPaths = Math.min(2500, Math.max(500, Number(req.body?.nPaths) || 1500));
    res.json({ ok: true, ...labs.computeTouchProbs(levels, { nPaths }) });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.get('/api/labs/intraday-vol/model-health', requireAuth, (_req, res) => {
  try {
    res.json({ ok: true, ...labs.getModelHealth() });
  } catch (err) {
    res.status(500).json({ ok: false, error: err.message });
  }
});

app.post('/api/labs/intraday-vol/train', requireAuth, tradeLimiter, async (req, res) => {
  try {
    const symbol = sanitizeSymbol(req.body?.symbol || '^NSEI');
    const period = req.body?.period === '30d' ? '30d' : '60d';
    const result = await labs.runOfflineTraining(PYTHON_BIN, { symbol, period });
    res.json(result);
  } catch (err) {
    const status = /already running/i.test(err.message || '') ? 409 : 500;
    res.status(status).json({ ok: false, error: err.message });
  }
});

// ============================================================
// Tick Recorder & Quantitative Tick Analysis Routes
// ============================================================

const TICK_ANALYSIS_CLI = path.join(CONFIG.rootDir, 'engine', 'tick_analysis', 'cli.py');

function runTickAnalysisPython(payload, timeoutMs = 25000) {
  return new Promise((resolve, reject) => {
    const child = spawn(PYTHON_BIN || 'python3', [TICK_ANALYSIS_CLI], {
      cwd: CONFIG.rootDir,
      env: buildPythonEnv(),
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    const timer = setTimeout(() => {
      try { child.kill('SIGKILL'); } catch { /* ignore */ }
      reject(new Error('Tick analysis timed out. Try a shorter time range or coarser resample interval.'));
    }, timeoutMs);
    child.stdout.on('data', (c) => { stdout += c.toString('utf8'); });
    child.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    child.on('error', (err) => { clearTimeout(timer); reject(err); });
    child.on('close', (code) => {
      clearTimeout(timer);
      if (stdout.trim()) {
        try {
          const parsed = JSON.parse(stdout);
          if (code !== 0 && parsed.error) return reject(new Error(parsed.error));
          return resolve(parsed);
        } catch (err) {
          return reject(new Error(`Invalid tick analysis output: ${err.message}`));
        }
      }
      return reject(new Error(stderr.trim() || `tick_analysis exited with code ${code}`));
    });
    child.stdin.write(JSON.stringify(payload || {}));
    child.stdin.end();
  });
}

app.get('/api/ticks/status', requireAuth, async (_req, res) => {
  await tickRecorder.flush();
  res.json({
    ok: true,
    recorder: tickRecorder.getStatus(),
    files: tickRecorder.listFiles(120),
  });
});

app.post('/api/ticks/config', requireAuth, async (req, res) => {
  try {
    if (req.body?.symbols !== undefined) {
      tickRecorder.setSelectedSymbols(req.body.symbols);
    }
    if (req.body?.dedupe !== undefined) {
      tickRecorder.setDedupe(req.body.dedupe);
    }
    trading.syncWsSubscriptions();
    res.json({ ok: true, recorder: tickRecorder.getStatus(), files: tickRecorder.listFiles(120) });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/ticks/toggle', requireAuth, async (req, res) => {
  try {
    const enabled = Boolean(req.body?.enabled);
    if (req.body?.symbols !== undefined) tickRecorder.setSelectedSymbols(req.body.symbols);
    if (req.body?.dedupe !== undefined) tickRecorder.setDedupe(req.body.dedupe);
    const status = enabled
      ? tickRecorder.start({ auto: false, reason: 'manual' })
      : await tickRecorder.stop();
    trading.syncWsSubscriptions();
    res.json({ ok: true, recorder: status, files: tickRecorder.listFiles(120) });
  } catch (err) {
    res.status(400).json({ ok: false, error: err.message });
  }
});

app.post('/api/ticks/sample', requireAuth, async (req, res) => {
  try {
    const symbol = String(req.body?.symbol || 'NSEI_DEMO').slice(0, 32);
    const ticks = Number(req.body?.ticks || 420);
    const created = await tickRecorder.generateSampleFile({ symbol, ticks });
    res.json({ ok: true, created, files: tickRecorder.listFiles(120) });
  } catch (err) {
    res.status(500).json({ ok: false, error: err.message });
  }
});

app.get('/api/ticks/download', requireAuth, async (req, res) => {
  try {
    await tickRecorder.flush();
    const { resolved, file } = tickRecorder.resolveSafeTickPath(req.query.date, req.query.file);
    const format = String(req.query.format || 'csv').toLowerCase();
    if (format === 'jsonl') {
      const content = await fs.promises.readFile(resolved, 'utf8');
      const lines = content.split(/\r?\n/).filter(Boolean);
      const headers = (lines.shift() || '').split(',');
      res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8');
      res.setHeader('Content-Disposition', `attachment; filename="${file.replace(/\.csv$/i, '.jsonl')}"`);
      for (const line of lines) {
        const cols = line.split(',');
        const obj = {};
        headers.forEach((h, i) => { obj[h] = cols[i] ?? ''; });
        res.write(`${JSON.stringify(obj)}\n`);
      }
      return res.end();
    }
    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader('Content-Disposition', `attachment; filename="${file}"`);
    return fs.createReadStream(resolved).pipe(res);
  } catch (err) {
    return res.status(404).json({ ok: false, error: err.message });
  }
});

app.post('/api/ticks/analyze', requireAuth, async (req, res) => {
  try {
    await tickRecorder.flush();
    const body = req.body || {};
    const { resolved, date, file } = tickRecorder.resolveSafeTickPath(body.date, body.file);
    const result = await pythonGate.run(() => runTickAnalysisPython({
      file_path: resolved,
      last_minutes: body.lastMinutes ?? body.last_minutes ?? null,
      start_time_ist: body.startTimeIst || body.start_time_ist || null,
      end_time_ist: body.endTimeIst || body.end_time_ist || null,
      resample: body.resample || 'raw',
      mcmc_draws: body.mcmcDraws ?? 1200,
      mcmc_burn_in: body.mcmcBurnIn ?? 300,
      forecast_steps: body.forecastSteps ?? 10,
      seed: body.seed ?? 42,
    }));
    return res.json({ ...result, file, date });
  } catch (err) {
    return res.status(400).json({ ok: false, error: err.message });
  }
});

const REPLAY_STRATEGIES_CLI = path.join(CONFIG.rootDir, 'engine', 'replay_strategies.py');

function runTickReplayPython(cliArgs, timeoutMs = 30000) {
  return new Promise((resolve, reject) => {
    const child = spawn(PYTHON_BIN || 'python3', [REPLAY_STRATEGIES_CLI, ...cliArgs], {
      cwd: CONFIG.rootDir,
      env: buildPythonEnv(),
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    const timer = setTimeout(() => {
      try { child.kill('SIGKILL'); } catch { /* ignore */ }
      reject(new Error('Strategy replay timed out. Reduce grid size or try a single strategy.'));
    }, timeoutMs);
    child.stdout.on('data', (c) => { stdout += c.toString('utf8'); });
    child.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    child.on('error', (err) => { clearTimeout(timer); reject(err); });
    child.on('close', (code) => {
      clearTimeout(timer);
      if (stdout.trim()) {
        try {
          const parsed = JSON.parse(stdout);
          if (!parsed.ok || (code !== 0 && parsed.error)) {
            return reject(new Error(parsed.error || 'Strategy replay failed.'));
          }
          return resolve(parsed);
        } catch (err) {
          return reject(new Error(`Invalid replay output: ${err.message}`));
        }
      }
      return reject(new Error(stderr.trim() || `replay_strategies exited with code ${code}`));
    });
  });
}

app.post('/api/ticks/replay', requireAuth, async (req, res) => {
  const startedAt = Date.now();
  try {
    await tickRecorder.flush();
    const body = req.body || {};
    const cliArgs = ['--json-stdout'];
    let sourceMeta = {};

    const simulate = Boolean(body.simulate);
    if (simulate) {
      const allowedScenarios = new Set(['staircase', 'range', 'reversal', 'trend_down']);
      const scenario = allowedScenarios.has(String(body.scenario || '')) ? String(body.scenario) : 'staircase';
      cliArgs.push('--simulate', '--scenario', scenario);
      sourceMeta = { simulate: true, scenario };
    } else {
      const { resolved, date, file } = tickRecorder.resolveSafeTickPath(body.date, body.file);
      cliArgs.push('--file', resolved);
      sourceMeta = { simulate: false, date, file };
    }

    const numArg = (flag, val, lo, hi) => {
      if (val === undefined || val === null || val === '') return;
      const n = Number(val);
      if (!Number.isFinite(n)) return;
      cliArgs.push(flag, String(Math.min(hi, Math.max(lo, n))));
    };
    const intArg = (flag, val, lo, hi) => {
      if (val === undefined || val === null || val === '') return;
      const n = Number.parseInt(val, 10);
      if (!Number.isFinite(n)) return;
      cliArgs.push(flag, String(Math.min(hi, Math.max(lo, n))));
    };
    const gridArg = (flag, raw) => {
      if (!raw) return;
      const cleaned = String(raw)
        .split(',')
        .map((x) => Number(x.trim()))
        .filter((n) => Number.isFinite(n) && n >= 0 && n <= 500)
        .slice(0, 8);
      if (cleaned.length) cliArgs.push(flag, cleaned.join(','));
    };

    const allowedStrat = new Set([
      'ALL', 'AUTO_SWITCH_CE_PE', 'BREAKOUT_BUY_CE', 'REJECTION_BUY_PE',
      'REGIME_ADAPTIVE', 'ML_META_STRATEGY', 'CREDIT_SPREAD',
      'IRON_CONDOR_RANGE', 'FIRST_BREAKOUT_30M',
    ]);
    const strat = String(body.strategy || 'ALL').toUpperCase().trim();
    cliArgs.push('--strategy', allowedStrat.has(strat) ? strat : 'ALL');

    const allowedProf = new Set(['ALL', 'CONSERVATIVE', 'NEUTRAL', 'AGGRESSIVE']);
    const prof = String(body.profile || 'ALL').toUpperCase().trim();
    cliArgs.push('--profile', allowedProf.has(prof) ? prof : 'ALL');

    const allowedStrike = new Set(['ATM', 'ITM1', 'OTM1', 'OTM2']);
    const strikeMode = String(body.strikeMode || 'ATM').toUpperCase().trim();
    if (allowedStrike.has(strikeMode)) cliArgs.push('--strike-mode', strikeMode);

    cliArgs.push('--symbol', sanitizeSymbol(body.symbol || '^NSEI'));
    intArg('--bar-min', body.barMin, 1, 60);
    intArg('--lots', body.lots, 1, 50);
    numArg('--iv', body.iv, 0.05, 1.5);
    numArg('--dte', body.dte, 0.5, 45);
    numArg('--sl-pct', body.slPct, 2, 95);
    numArg('--tgt-pct', body.tgtPct, 5, 500);
    numArg('--trail-pct', body.trailPct, 0, 80);
    numArg('--profit-lock-arm-pct', body.profitLockArmPct, 0, 100);
    numArg('--profit-lock-drop-pct', body.profitLockDropPct, 0, 95);
    numArg('--bo-pts', body.boPts, 0, 200);
    numArg('--rej-pts', body.rejPts, 0, 200);
    intArg('--min-score', body.minScore, 0, 3);
    intArg('--max-trades', body.maxTrades, 1, 30);
    numArg('--wing-width', body.wingWidth, 50, 1000);
    numArg('--spread-tgt-pct', body.spreadTgtPct, 10, 95);
    numArg('--spread-sl-mult', body.spreadSlMult, 1.2, 5.0);
    intArg('--top', body.top, 1, 30);

    gridArg('--grid-sl', body.gridSl);
    gridArg('--grid-tgt', body.gridTgt);
    gridArg('--grid-bo', body.gridBo);
    gridArg('--grid-profit-lock', body.gridProfitLock);

    const result = await pythonGate.run(() => runTickReplayPython(cliArgs));
    return res.json({
      ...result,
      ...sourceMeta,
      elapsed_ms: Date.now() - startedAt,
    });
  } catch (err) {
    return res.status(400).json({ ok: false, error: err.message });
  }
});

// ============================================================
// Admin Routes (self-hosted owner management)
// ============================================================

app.get('/api/admin/overview', requireAuth, requireAdmin, (_req, res) => {
  const nowIso = new Date().toISOString();
  const activeSessions = db.all(
    `SELECT sess.id AS session_id, sess.user_id, sess.ip, sess.user_agent,
            sess.created_at AS logged_in_at,
            COALESCE(sess.last_seen_at, sess.created_at) AS last_seen_at,
            sess.expires_at,
            u.username, u.name, u.email, u.role,
            COALESCE(sub.plan_id, 'free') AS plan_id
     FROM sessions sess
     INNER JOIN users u ON u.id = sess.user_id
     LEFT JOIN subscriptions sub ON sub.user_id = u.id
     WHERE sess.expires_at > ?
     ORDER BY COALESCE(sess.last_seen_at, sess.created_at) DESC`,
    [nowIso]
  );

  const users = db.all(
    `SELECT u.id, u.username, u.email, u.name, u.role, u.failed_login_attempts, u.is_locked, u.locked_at, u.lock_reason,
            u.is_active, u.deactivated_at, u.deactivated_reason,
            u.can_live_trade, u.execution_broker,
            u.created_at, u.last_login_at,
            COALESCE(s.plan_id, 'free') AS plan_id,
            COALESCE(s.status, 'active') AS sub_status,
            s.current_period_end,
            (SELECT COUNT(*) FROM positions p WHERE p.user_id = u.id AND p.status = 'OPEN') AS open_positions,
            (SELECT COUNT(*) FROM positions p WHERE p.user_id = u.id AND p.status = 'CLOSED') AS closed_trades,
            (SELECT COALESCE(SUM(p.realized_pnl), 0) FROM positions p WHERE p.user_id = u.id AND p.status = 'CLOSED') AS realized_pnl,
            (SELECT COUNT(*) FROM sessions se WHERE se.user_id = u.id AND se.expires_at > ?) AS active_sessions,
            (SELECT COUNT(*) FROM password_reset_tokens rt WHERE rt.user_id = u.id AND rt.used_at IS NULL AND rt.expires_at > ?) AS pending_resets,
            (SELECT COUNT(*) FROM broker_credentials bc WHERE bc.user_id = u.id) AS linked_brokers
     FROM users u
     LEFT JOIN subscriptions s ON s.user_id = u.id
     ORDER BY u.created_at DESC`,
    [nowIso, nowIso]
  ).map((u) => ({
    ...u,
    is_online: Number(u.active_sessions || 0) > 0,
    is_locked: Boolean(u.is_locked),
    is_active: Number(u.is_active ?? 1) !== 0,
    is_owner: isOwnerAccount(u),
    can_live_trade: canUserLiveTrade(u),
    execution_broker: u.execution_broker || '5paisa',
    linked_brokers: Number(u.linked_brokers || 0),
    realized_pnl: Math.round(Number(u.realized_pnl || 0) * 100) / 100,
  }));

  const recentPayments = db.all(
    `SELECT p.id, p.user_id, u.email, u.username, p.plan_id, p.billing_cycle, p.amount_paise, p.provider, p.status, p.created_at, p.paid_at
     FROM payments p
     LEFT JOIN users u ON u.id = p.user_id
     ORDER BY p.created_at DESC
     LIMIT 30`
  );

  const loginAudit = db.all(
    `SELECT id, user_id, identifier, event_type, ip, user_agent, detail, created_at
     FROM login_audit
     ORDER BY created_at DESC
     LIMIT 50`
  );

  res.json({
    ok: true,
    activeSessions,
    users,
    recentPayments,
    loginAudit,
    razorpay: getRazorpayStatus(),
  });
});

app.post('/api/admin/subscriptions/grant', requireAuth, requireAdmin, (req, res) => {
  const targetUserId = String(req.body?.userId || '').trim();
  const planId = String(req.body?.planId || 'free').toLowerCase();
  const billingCycle = req.body?.billingCycle === 'yearly' ? 'yearly' : 'monthly';
  if (!['free', 'pro', 'autotrade'].includes(planId)) {
    return res.status(400).json({ error: 'Invalid planId.' });
  }
  const target = db.get('SELECT id, email FROM users WHERE id = ?', [targetUserId]);
  if (!target) return res.status(404).json({ error: 'User not found.' });

  const sub = activateSubscription({
    userId: target.id,
    planId,
    billingCycle,
    provider: 'admin',
    amountPaise: 0,
  });
  res.json({ ok: true, userId: target.id, subscription: sub });
});

app.post('/api/admin/users/:id/live-access', requireAuth, requireAdmin, (req, res) => {
  const target = db.get('SELECT id, username, email, role, can_live_trade, execution_broker FROM users WHERE id = ?', [req.params.id]);
  if (!target) return res.status(404).json({ error: 'User not found.' });

  const enabled = Boolean(req.body?.enabled);
  const label = target.username || target.email;

  if (!enabled && isOwnerAccount(target)) {
    return res.status(400).json({ error: 'Owner account always retains live broker access.' });
  }

  const now = new Date().toISOString();
  db.run('UPDATE users SET can_live_trade = ? WHERE id = ?', [enabled ? 1 : 0, target.id]);

  if (!enabled) {
    db.run(
      `UPDATE auto_configs SET is_enabled = 0, updated_at = ? WHERE user_id = ? AND mode = 'live'`,
      [now, target.id]
    );
  }

  logLoginEvent({
    userId: target.id,
    identifier: label,
    eventType: enabled ? 'ADMIN_GRANT_LIVE_ACCESS' : 'ADMIN_REVOKE_LIVE_ACCESS',
    req,
    detail: `${enabled ? 'Granted' : 'Revoked'} BYOB live broker access by admin @${req.user.username || req.user.email}`,
  });

  res.json({
    ok: true,
    userId: target.id,
    can_live_trade: enabled || isOwnerAccount(target),
    message: enabled
      ? `Granted Live Broker (BYOB) access to @${label}. They can now link their own 5paisa or Motilal Oswal account.`
      : `Revoked Live Broker access for @${label} and paused their live automation configs.`,
  });
});

app.post('/api/admin/users/:id/status', requireAuth, requireAdmin, (req, res) => {
  const target = db.get('SELECT id, username, email, role, is_active FROM users WHERE id = ?', [req.params.id]);
  if (!target) return res.status(404).json({ error: 'User not found.' });

  const nextActive = Boolean(req.body?.active);
  const label = target.username || target.email;
  const reason = String(req.body?.reason || '').trim().slice(0, 240);

  if (!nextActive && target.id === req.user.id) {
    return res.status(400).json({ error: 'You cannot deactivate your own admin account.' });
  }

  if (!nextActive && String(target.role || '').toLowerCase() === 'admin') {
    const activeAdmins = db.get(
      `SELECT COUNT(*) AS cnt FROM users WHERE LOWER(role) = 'admin' AND COALESCE(is_active, 1) = 1`
    );
    if (Number(activeAdmins?.cnt || 0) <= 1) {
      return res.status(400).json({ error: 'Cannot deactivate the last active admin account.' });
    }
  }

  const now = new Date().toISOString();
  if (nextActive) {
    db.run(
      `UPDATE users
       SET is_active = 1, deactivated_at = NULL, deactivated_reason = NULL,
           failed_login_attempts = 0, is_locked = 0, locked_at = NULL, lock_reason = NULL
       WHERE id = ?`,
      [target.id]
    );
    logLoginEvent({
      userId: target.id,
      identifier: label,
      eventType: 'ADMIN_ACTIVATE_USER',
      req,
      detail: `Activated by admin @${req.user.username || req.user.email}`,
    });
    return res.json({ ok: true, is_active: true, message: `Activated account @${label}.` });
  }

  const finalReason = reason || `Deactivated by admin @${req.user.username || req.user.email}`;
  db.run(
    `UPDATE users SET is_active = 0, deactivated_at = ?, deactivated_reason = ? WHERE id = ?`,
    [now, finalReason, target.id]
  );
  deleteAllSessionsForUser(target.id);
  db.run(
    `UPDATE auto_configs SET is_enabled = 0, updated_at = ? WHERE user_id = ?`,
    [now, target.id]
  );
  logLoginEvent({
    userId: target.id,
    identifier: label,
    eventType: 'ADMIN_DEACTIVATE_USER',
    req,
    detail: finalReason,
  });
  return res.json({
    ok: true,
    is_active: false,
    message: `Deactivated @${label}, revoked active sessions, and paused their auto-trade configs.`,
  });
});

app.post('/api/admin/users/:id/unlock', requireAuth, requireAdmin, (req, res) => {
  const target = db.get('SELECT id, username, email FROM users WHERE id = ?', [req.params.id]);
  if (!target) return res.status(404).json({ error: 'User not found.' });

  db.run(
    `UPDATE users SET failed_login_attempts = 0, is_locked = 0, locked_at = NULL, lock_reason = NULL WHERE id = ?`,
    [target.id]
  );
  logLoginEvent({
    userId: target.id,
    identifier: target.username || target.email,
    eventType: 'ADMIN_UNLOCK',
    req,
    detail: `Unlocked by admin @${req.user.username || req.user.email}`,
  });
  res.json({ ok: true, message: `Unlocked account @${target.username || target.email}.` });
});

app.post('/api/admin/users/:id/reset-code', requireAuth, requireAdmin, (req, res) => {
  const target = db.get('SELECT id, username, email FROM users WHERE id = ?', [req.params.id]);
  if (!target) return res.status(404).json({ error: 'User not found.' });

  const { code, expiresAt } = createResetCodeForUser(target.id, `admin:${req.user.username || req.user.id}`);
  logLoginEvent({
    userId: target.id,
    identifier: target.username || target.email,
    eventType: 'ADMIN_RESET_CODE',
    req,
    detail: `Issued by admin @${req.user.username || req.user.email}`,
  });
  res.json({
    ok: true,
    userId: target.id,
    identifier: target.username || target.email,
    resetCode: code,
    expiresAt,
  });
});

app.delete('/api/admin/sessions/:id', requireAuth, requireAdmin, (req, res) => {
  const sess = db.get('SELECT id, user_id FROM sessions WHERE id = ?', [req.params.id]);
  if (!sess) return res.status(404).json({ error: 'Session not found.' });
  db.run('DELETE FROM sessions WHERE id = ?', [sess.id]);
  logLoginEvent({
    userId: sess.user_id,
    identifier: sess.user_id,
    eventType: 'ADMIN_REVOKE_SESSION',
    req,
    detail: `Session revoked by admin @${req.user.username || req.user.email}`,
  });
  res.json({ ok: true });
});

app.get('/api/admin/invites', requireAuth, requireAdmin, (_req, res) => {
  const invites = db.all('SELECT * FROM invite_codes ORDER BY created_at DESC LIMIT 100');
  res.json({
    ok: true,
    betaInviteOnly: CONFIG.betaInviteOnly,
    betaDefaultPlan: CONFIG.betaDefaultPlan,
    allowedBetaEmails: CONFIG.allowedBetaEmails,
    invites,
  });
});

app.post('/api/admin/invites', requireAuth, requireAdmin, (req, res) => {
  const rawEmail = req.body?.email ? sanitizeEmail(req.body.email) : null;
  if (rawEmail && !isValidEmail(rawEmail)) {
    return res.status(400).json({ error: 'If specified, email must be a valid address.' });
  }
  const planId = ['free', 'pro'].includes(String(req.body?.planId || '').toLowerCase())
    ? String(req.body.planId).toLowerCase()
    : CONFIG.betaDefaultPlan;
  const maxUses = Math.max(1, Math.min(25, Number.parseInt(req.body?.maxUses || '1', 10) || 1));
  const ttlDays = Math.max(1, Math.min(90, Number.parseInt(req.body?.ttlDays || '14', 10) || 14));
  const note = String(req.body?.note || '').trim().slice(0, 120);
  const code = `MS-${crypto.randomBytes(4).toString('hex').toUpperCase()}`;
  const now = new Date().toISOString();
  const expiresAt = new Date(Date.now() + ttlDays * 86_400_000).toISOString();

  db.run(
    `INSERT INTO invite_codes (code, email, note, plan_id, max_uses, uses_count, created_by, expires_at, is_revoked, created_at)
     VALUES (?, ?, ?, ?, ?, 0, ?, ?, 0, ?)`,
    [code, rawEmail, note, planId, maxUses, req.user.username || req.user.email, expiresAt, now]
  );
  const created = db.get('SELECT * FROM invite_codes WHERE code = ?', [code]);
  res.status(201).json({ ok: true, invite: created });
});

app.delete('/api/admin/invites/:code', requireAuth, requireAdmin, (req, res) => {
  const code = String(req.params.code || '').trim().toUpperCase();
  const row = db.get('SELECT code FROM invite_codes WHERE upper(code) = ?', [code]);
  if (!row) return res.status(404).json({ error: 'Invite code not found.' });
  db.run('UPDATE invite_codes SET is_revoked = 1 WHERE code = ?', [row.code]);
  res.json({ ok: true, code: row.code });
});

app.post('/api/admin/snapshots/sync', requireAuth, requireAdmin, async (req, res) => {
  const kind = String(req.body?.kind || 'all').toLowerCase();
  try {
    const out = await snapshotScheduler.runManualSync(kind);
    res.json({ ok: Boolean(out?.ok), result: out, status: snapshotScheduler.getStatus() });
  } catch (err) {
    res.status(500).json({ ok: false, error: err.message });
  }
});

app.get('/api/providers', requireAuth, async (_req, res) => {
  try {
    const data = await runPythonAnalyze(['--list-providers'], 15000);
    res.json({ ok: true, ...(data || {}), snapshots: snapshotScheduler.getStatus() });
  } catch (err) {
    res.status(500).json({ ok: false, error: err.message });
  }
});

// ============================================================
// Existing MarketScope Analytics Routes (auth + plan gated)
// ============================================================

app.get('/api/5paisa/status', requireAuth, async (req, res) => {
  try {
    const ds = getUserDataSourceState(req.entitlements, req.user.id);
    const shared = ds.shared;
    if (!req.entitlements.isOwner) {
      const canUse5p = Boolean(ds.dataSourceAccess.canUse5Paisa);
      const viaShared = Boolean(ds.dataSourceAccess.fivePaisaViaShared);
      const ownVerified = ds.userVerifiedBrokers.includes('5paisa');
      return res.json({
        configured: canUse5p,
        verified: ownVerified || (viaShared && Boolean(shared.verified)),
        active: canUse5p,
        shared: viaShared,
        source: ownVerified ? 'user_vault' : (viaShared ? 'host' : 'none'),
        dataSourceAccess: ds.dataSourceAccess,
      });
    }
    const resolved = resolveOwner5PaisaCredentials(req.user.id);
    const childEnv = build5PaisaChildEnv(resolved.creds, { allowHostEnv: true, source: resolved.source });
    const pyStatus = await runPythonAnalyze(['--check-5paisa'], 10000, { env: childEnv });
    const configured = Boolean(pyStatus?.configured || resolved.creds);
    const verified = Boolean(shared.verified);
    const active = Boolean(shared.active);
    return res.json({
      ...pyStatus,
      configured,
      verified,
      active,
      shared: active,
      sharedMode: shared.sharedMode,
      credSource: resolved.source,
      dataSourceAccess: ds.dataSourceAccess,
    });
  } catch (err) {
    return res.status(500).json({ configured: false, verified: false, active: false, shared: false, error: err.message });
  }
});

app.post('/api/5paisa/share', requireAuth, requireOwner, (req, res) => {
  const enabled = Boolean(req.body?.enabled);
  const nextMode = setShared5PaisaSetting(enabled ? 'on' : 'off');
  analyzeCache.clear();
  const ds = getUserDataSourceState(req.entitlements, req.user.id);
  const state = ds.shared;
  return res.json({
    ok: true,
    sharedMode: nextMode,
    sharedFivePaisa: state,
    dataSourceAccess: ds.dataSourceAccess,
    message: enabled
      ? (state.configured
        ? '5paisa Live sharing ENABLED — other logged-in users can now also see and use your read-only 5paisa Live feed.'
        : '5paisa Live sharing enabled, but no owner 5paisa credentials are configured in .env or vault yet.')
      : '5paisa Live sharing OFF — only your Owner account uses your 5paisa feed; other users use Yahoo Live or verify their own broker in Account → My Broker.',
  });
});

app.get('/api/nifty50/status', requireAuth, requireFeature('nifty50'), async (_req, res) => {
  try {
    const data = await runPythonScript(NIFTY50_SCRIPT, ['--status'], 15000);
    res.json(data);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.post('/api/nifty50/download', requireAuth, requireFeature('nifty50'), async (req, res) => {
  const rawPeriod = String(req.body?.period || '2y');
  const rawInterval = String(req.body?.interval || '1d');
  const cleanPeriod = ['6mo', '1y', '2y', '5y'].includes(rawPeriod) ? rawPeriod : '2y';
  const cleanInterval = ['1d', '1wk'].includes(rawInterval) ? rawInterval : '1d';
  try {
    const data = await runPythonScript(
      NIFTY50_SCRIPT,
      ['--period', cleanPeriod, '--interval', cleanInterval],
      180000
    );
    res.json(data);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

function archiveNewsArticles(symbol, data) {
  if (!data || data.is_demo || !Array.isArray(data.articles)) return 0;
  const now = data.fetched_at || new Date().toISOString();
  let inserted = 0;
  for (const a of data.articles) {
    if (!a?.title || !a?.dedup_hash) continue;
    try {
      const id = `na_${a.dedup_hash}_${symbol.replace(/[^A-Za-z0-9]/g, '')}`.slice(0, 64);
      db.run(
        `INSERT OR IGNORE INTO news_archive (
          id, dedup_hash, symbol, fetched_at, published_at, publisher, feed,
          source_tier, event_type, is_recap, title, link, compound_score, label, spot_at_fetch
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
        [
          id, String(a.dedup_hash), symbol, String(a.fetched_at || now),
          String(a.published_at || ''), String(a.publisher || ''), String(a.feed || ''),
          String(a.source_tier || 'aggregator'), String(a.event_type || 'market_news'),
          a.is_recap ? 1 : 0, String(a.title), String(a.link || ''),
          Number(a.compound_score || 0), String(a.label || 'Neutral'), null,
        ]
      );
      inserted += 1;
    } catch {
      // ignore duplicate or write errors so news endpoint always succeeds
    }
  }
  return inserted;
}

function summarizeFiiDiiRows(rows) {
  const sorted = [...(rows || [])].sort((a, b) => String(b.trade_date).localeCompare(String(a.trade_date)));
  const latest = sorted[0] || null;
  const sumLast = (arr, n, field) => Number(arr.slice(0, n).reduce((s, r) => s + Number(r[field] || 0), 0).toFixed(2));
  const fiiNet = Number(latest?.fii_net_cr || 0);
  const diiNet = Number(latest?.dii_net_cr || 0);
  let flowRegime = 'NEUTRAL';
  if (fiiNet >= 500 && diiNet >= 0) flowRegime = 'RISK_ON';
  else if (fiiNet <= -500 && diiNet >= Math.abs(fiiNet) * 0.7) flowRegime = 'DII_ABSORBING';
  else if (fiiNet <= -500 && diiNet < Math.abs(fiiNet) * 0.7) flowRegime = 'RISK_OFF';
  else if (fiiNet >= 500 && diiNet < 0) flowRegime = 'FII_LEADING';
  return {
    as_of_date: latest?.trade_date || null,
    latest: latest ? {
      ...latest,
      combined_net_cr: Number((fiiNet + diiNet).toFixed(2)),
      divergence_cr: Number((fiiNet - diiNet).toFixed(2)),
      flow_regime: flowRegime,
    } : null,
    rolling: {
      fii_5d_net_cr: sumLast(sorted, 5, 'fii_net_cr'),
      dii_5d_net_cr: sumLast(sorted, 5, 'dii_net_cr'),
      fii_20d_net_cr: sumLast(sorted, 20, 'fii_net_cr'),
      dii_20d_net_cr: sumLast(sorted, 20, 'dii_net_cr'),
      sessions_stored: sorted.length,
    },
    records: sorted.slice(0, 20),
  };
}

app.get('/api/news', requireAuth, async (req, res) => {
  const cleanSymbol = sanitizeSymbol(req.query.symbol || '^NSEI');
  const useFinbert = req.query.finbert === '1' || req.query.finbert === 'true';
  const bypass = req.query.refresh === '1' || req.query.refresh === 'true';
  const args = ['--symbol', cleanSymbol, '--max-items', '20'];
  if (useFinbert) args.push('--finbert');
  const cacheKey = `news|${cleanSymbol}|${useFinbert ? 1 : 0}`;
  try {
    const loaded = await newsCache.getOrLoad(
      cacheKey,
      async () => {
        const fetched = await runPythonScript(NEWS_SCRIPT, args, 45000);
        archiveNewsArticles(cleanSymbol, fetched);
        return fetched;
      },
      {
        ttlMs: CONFIG.newsCacheTtlMs,
        bypass,
        shouldCache: (val) => Boolean(val && !val.is_demo),
      }
    );
    const data = { ...(loaded.value || {}), cache_status: bypass ? 'BYPASS' : loaded.status };
    const cntRow = db.get('SELECT COUNT(*) AS cnt FROM news_archive WHERE symbol = ?', [cleanSymbol]);
    data.archive_count = Number(cntRow?.cnt || 0);
    res.setHeader('X-MarketScope-Cache', data.cache_status);
    res.json(data);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.get('/api/news/archive', requireAuth, (req, res) => {
  try {
    const cleanSymbol = sanitizeSymbol(req.query.symbol || '^NSEI');
    const limit = Math.max(1, Math.min(200, Number.parseInt(req.query.limit || '50', 10) || 50));
    const rows = db.all(
      'SELECT * FROM news_archive WHERE symbol = ? ORDER BY fetched_at DESC LIMIT ?',
      [cleanSymbol, limit]
    );
    const totalRow = db.get('SELECT COUNT(*) AS cnt FROM news_archive WHERE symbol = ?', [cleanSymbol]);
    const tierRows = db.all(
      'SELECT source_tier, COUNT(*) AS cnt FROM news_archive WHERE symbol = ? GROUP BY source_tier',
      [cleanSymbol]
    );
    const eventRows = db.all(
      'SELECT event_type, COUNT(*) AS cnt FROM news_archive WHERE symbol = ? GROUP BY event_type',
      [cleanSymbol]
    );
    res.json({
      ok: true,
      symbol: cleanSymbol,
      total_archived: Number(totalRow?.cnt || 0),
      tier_counts: Object.fromEntries(tierRows.map((r) => [r.source_tier || 'unknown', Number(r.cnt || 0)])),
      event_counts: Object.fromEntries(eventRows.map((r) => [r.event_type || 'unknown', Number(r.cnt || 0)])),
      articles: rows.map((r) => ({ ...r, is_recap: Boolean(r.is_recap) })),
    });
  } catch (err) {
    res.status(500).json({ ok: false, error: err.message });
  }
});

app.get('/api/fii-dii', requireAuth, async (req, res) => {
  const forceRefresh = req.query.refresh === '1' || req.query.refresh === 'true';
  try {
    let existing = db.all('SELECT * FROM fii_dii_flows ORDER BY trade_date DESC LIMIT 30');
    let meta = { source: existing[0]?.source || 'Cached', is_demo: false, note: 'Loaded from local SQLite flow history.' };
    if (forceRefresh || !existing.length) {
      const live = await runPythonScript(FII_DII_SCRIPT, ['--timeout', '12'], 30000);
      const now = live.fetched_at || new Date().toISOString();
      if (!live.is_demo && Array.isArray(live.records)) {
        for (const r of live.records) {
          if (!r?.trade_date) continue;
          db.run(
            `INSERT INTO fii_dii_flows (
              trade_date, fii_buy_cr, fii_sell_cr, fii_net_cr,
              dii_buy_cr, dii_sell_cr, dii_net_cr, source, is_provisional, fetched_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(trade_date) DO UPDATE SET
              fii_buy_cr = excluded.fii_buy_cr, fii_sell_cr = excluded.fii_sell_cr, fii_net_cr = excluded.fii_net_cr,
              dii_buy_cr = excluded.dii_buy_cr, dii_sell_cr = excluded.dii_sell_cr, dii_net_cr = excluded.dii_net_cr,
              source = excluded.source, is_provisional = excluded.is_provisional, fetched_at = excluded.fetched_at`,
            [
              r.trade_date, Number(r.fii_buy_cr || 0), Number(r.fii_sell_cr || 0), Number(r.fii_net_cr || 0),
              Number(r.dii_buy_cr || 0), Number(r.dii_sell_cr || 0), Number(r.dii_net_cr || 0),
              String(r.source || live.source || 'NSE'), r.is_provisional ? 1 : 0, now,
            ]
          );
        }
        existing = db.all('SELECT * FROM fii_dii_flows ORDER BY trade_date DESC LIMIT 30');
      } else if (!existing.length && Array.isArray(live.records)) {
        existing = live.records;
      }
      meta = {
        source: live.source,
        is_demo: Boolean(live.is_demo),
        note: live.note,
        references: live.references,
      };
    }
    res.json({ ok: true, ...meta, ...summarizeFiiDiiRows(existing) });
  } catch (err) {
    res.status(500).json({ ok: false, error: err.message });
  }
});

app.post('/api/analyze', requireAuth, async (req, res) => {
  const ds = getUserDataSourceState(req.entitlements, req.user.id);
  const {
    symbol = '^NSEI',
    source = ds.defaultSource,
    horizon = 1,
    costBps = 5,
    threshold = 0.54,
    period = '2y',
    ohlcvCsv = null,
    optionsCsv = null,
    useFinbert = false,
  } = req.body || {};

  const cleanSymbol = sanitizeSymbol(symbol);
  const dsCheck = validateRequestedDataSource(req.entitlements, source, ds.shared, ds.defaultSource, ds.userVerifiedBrokers);
  if (!dsCheck.ok) {
    return res.status(dsCheck.status || 403).json({
      error: dsCheck.error,
      code: dsCheck.code,
      ...(dsCheck.requiredPlan ? { requiredPlan: dsCheck.requiredPlan } : {}),
      dataSourceAccess: dsCheck.access,
    });
  }
  const cleanSource = dsCheck.source;
  const cleanHorizon = Math.min(10, Math.max(1, Number.parseInt(horizon, 10) || 1));
  const cleanCostBps = Math.min(100, Math.max(0, Number.parseFloat(costBps) || 5));
  const cleanThreshold = Math.min(0.75, Math.max(0.50, Number.parseFloat(threshold) || 0.54));
  const cleanPeriod = ['6mo', '1y', '2y', '5y'].includes(period) ? period : '2y';

  let analyzeEnv = build5PaisaChildEnv(null, { allowHostEnv: false });
  let userScopedCache = false;
  if (cleanSource === '5paisa') {
    tickRecorder.markSourceSelected('5paisa');
    trading.syncWsSubscriptions();
    if (req.entitlements.isOwner) {
      const resolved = resolveOwner5PaisaCredentials(req.user.id);
      analyzeEnv = build5PaisaChildEnv(resolved.creds, { allowHostEnv: true, source: resolved.source });
    } else if (ds.userVerifiedBrokers.includes('5paisa')) {
      const own5p = getDecryptedBrokerCredentials(req.user.id, '5paisa');
      if (!own5p) {
        return res.status(403).json({
          error: '5paisa Live requires verifying your 5paisa credentials in Account → My Broker.',
          code: 'BROKER_CONNECTION_REQUIRED',
          dataSourceAccess: ds.dataSourceAccess,
        });
      }
      analyzeEnv = build5PaisaChildEnv(own5p, { allowHostEnv: true, source: 'vault' });
      userScopedCache = true;
    } else {
      const resolved = resolveOwner5PaisaCredentials(ds.owner?.id || null);
      analyzeEnv = build5PaisaChildEnv(resolved.creds, { allowHostEnv: true, source: resolved.source });
    }
  } else if (cleanSource === 'mofsl') {
    const ownMofsl = getDecryptedBrokerCredentials(req.user.id, 'mofsl');
    if (!ownMofsl) {
      return res.status(403).json({
        error: 'Motilal Oswal Live requires linking and verifying your Motilal Oswal account in Account → My Broker.',
        code: 'BROKER_CONNECTION_REQUIRED',
        dataSourceAccess: ds.dataSourceAccess,
      });
    }
    analyzeEnv = buildMofslChildEnv(ownMofsl);
    userScopedCache = true;
  }

  let ohlcvTmp = null;
  let optionsTmp = null;

  try {
    const args = [
      '--symbol', cleanSymbol,
      '--source', cleanSource,
      '--horizon', String(cleanHorizon),
      '--cost-bps', String(cleanCostBps),
      '--threshold', String(cleanThreshold),
      '--period', cleanPeriod,
    ];
    const isFast = Boolean(req.body?.fast);
    if (isFast) args.push('--fast');
    if (useFinbert && !isFast) args.push('--finbert');

    if (cleanSource === 'csv') {
      if (!ohlcvCsv || typeof ohlcvCsv !== 'string' || ohlcvCsv.trim().length < 20) {
        return res.status(400).json({ error: 'Please upload a valid OHLCV CSV file when using CSV source mode.' });
      }
      ohlcvTmp = writeTempCsv('ohlcv', ohlcvCsv);
      args.push('--csv', ohlcvTmp);
    }

    if (optionsCsv && typeof optionsCsv === 'string' && optionsCsv.trim().length > 20 && hasFeature(req.entitlements, 'options')) {
      optionsTmp = writeTempCsv('options', optionsCsv);
      args.push('--options-csv', optionsTmp);
    }

    const cacheable = ['sample', 'eod_free', 'live', '5paisa', 'mofsl', 'nifty50_cache'].includes(cleanSource)
      && !optionsTmp
      && !useFinbert;
    const bypassCache = Boolean(req.body?.refresh || req.body?.bypassCache);
    const cacheMode = isFast ? 'fast' : 'full';
    const cacheScope = userScopedCache ? `u:${req.user.id}|` : '';
    const cacheKey = `${cacheScope}${cacheMode}|${cleanSource}|${cleanSymbol}|${cleanHorizon}|${cleanCostBps}|${cleanThreshold}|${cleanPeriod}`;
    const sourceTtlMs = ['eod_free', 'nifty50_cache'].includes(cleanSource)
      ? CONFIG.eodCacheTtlMs
      : CONFIG.analyzeCacheTtlMs;
    const shouldCacheResult = (val) => !(cleanSource !== 'sample' && val?.meta?.is_demo);

    let rawResult;
    let cacheStatus = 'BYPASS';
    let cacheAgeMs = 0;
    if (cacheable && sourceTtlMs > 0) {
      const loaded = await analyzeCache.getOrLoad(
        cacheKey,
        () => runPythonAnalyze(args, 45000, { env: analyzeEnv }),
        { ttlMs: sourceTtlMs, bypass: bypassCache, shouldCache: shouldCacheResult }
      );
      rawResult = loaded.value;
      cacheStatus = bypassCache ? 'BYPASS' : loaded.status;
      cacheAgeMs = Number(loaded.ageMs || 0);
    } else {
      rawResult = await runPythonAnalyze(args, 45000, { env: analyzeEnv });
    }

    if (!rawResult?.meta?.is_demo && ['eod_free', 'nifty50_cache', 'live', '5paisa', 'mofsl'].includes(cleanSource) && cacheStatus !== 'HIT') {
      snapshotScheduler.recordSnapshotMeta(cleanSymbol, cleanSource, rawResult);
    }

    if (cleanSource !== 'sample' && rawResult?.meta?.fallback_notice) {
      console.warn(`[analyze:${cleanSource}] ${cleanSymbol} fallback: ${rawResult.meta.fallback_notice}`);
    }

    res.setHeader('X-MarketScope-Cache', cacheStatus);

    // Mask premium sections per caller on a shallow copy so Free & Pro users
    // safely share the exact same cached Python run without leaking entitlements.
    const result = {
      ...rawResult,
      meta: {
        ...(rawResult?.meta || {}),
        requested_source: cleanSource,
        fetched_at: new Date(Date.now() - cacheAgeMs).toISOString(),
        cache_status: cacheStatus,
      },
    };
    const allowOptions = hasFeature(req.entitlements, 'options');
    const allowMl = hasFeature(req.entitlements, 'ml');
    result.access = {
      planId: req.entitlements.planId,
      isOwner: Boolean(req.entitlements.isOwner),
      canLiveTrade: Boolean(req.entitlements.canLiveTrade),
      executionBroker: req.entitlements.executionBroker || '5paisa',
      optionsUnlocked: allowOptions,
      mlUnlocked: allowMl,
      nifty50Unlocked: hasFeature(req.entitlements, 'nifty50'),
      paperTradingUnlocked: hasFeature(req.entitlements, 'paper_trading'),
      liveTradingUnlocked: Boolean(req.entitlements.canLiveTrade),
      liveDataUnlocked: Boolean(ds.dataSourceAccess.liveDataUnlocked),
      dataSourceAccess: ds.dataSourceAccess,
    };
    if (!allowOptions) {
      result.options = { locked: true, requiredPlan: 'pro', pcr_overall: null, chain: [], top_call_walls: [], top_put_walls: [] };
    }
    if (!allowMl) {
      result.ml = { locked: true, requiredPlan: 'pro', available: false };
    }

    res.json(result);
  } catch (err) {
    const status = err?.status === 503 ? 503 : 500;
    res.status(status).json({ error: err.message || 'Analysis failed', code: err?.code || undefined });
  } finally {
    safeCleanup(ohlcvTmp);
    safeCleanup(optionsTmp);
  }
});

function autoVerifyOwner5PaisaOnBoot() {
  try {
    const owner = getOwnerUser();
    if (!owner) return;
    const shared = getShared5PaisaState(owner.id);
    if (!shared.configured || shared.verified) return;
    trading.testUserBroker(PYTHON_BIN, owner.id, '5paisa')
      .then((res) => {
        if (res?.ok) {
          console.log(`[5paisa] Startup check PASSED (${res.source || shared.source}) — Owner 5paisa Live feed ready.`);
          if (!trading.fivePaisaWsFeed.getStatus().connected) {
            trading.reconnectWsFeed(PYTHON_BIN).catch(() => {});
          }
        } else {
          console.log(`[5paisa] Startup check note (${res?.error || 'unverified'}) — Owner can still use 5paisa Live once token is active.`);
        }
      })
      .catch((err) => {
        console.log(`[5paisa] Startup check error: ${err?.message || err}`);
      });
  } catch {
    // non-fatal on boot
  }
}

// Startup bootstrap
async function startServer() {
  await db.initDb();
  seedAdminAccount();
  if (CONFIG.pauseWatchersOnBoot) {
    const bootPaused = trading.pauseAllWatchersOnBoot();
    if (bootPaused.pausedCount > 0) {
      console.log(`[auto-trader] Server boot safety: auto-paused ${bootPaused.pausedCount} waiting watcher(s) (${bootPaused.liveCount} LIVE, ${bootPaused.paperCount} PAPER, ${bootPaused.arenaCount} Arena); open positions remain protected.`);
    }
  }
  try {
    const row = db.get(`SELECT COUNT(*) AS cnt FROM auto_configs WHERE LOWER(data_source) = '5paisa' AND arena_tag IS NULL`);
    const hasActive5PaisaConfig = Number(row?.cnt || 0) > 0;
    const bootRec = tickRecorder.resumeOnBoot({ hasActive5PaisaConfig });
    if (bootRec.resumed) {
      console.log(`[ticks] Resumed automated tick recording (${bootRec.status.selectedSymbols.join(', ')}) — reason: ${bootRec.status.autoReason}.`);
    }
  } catch (err) {
    console.log(`[ticks] Boot resume note: ${err?.message || err}`);
  }
  trading.startScheduler(PYTHON_BIN);
  trading.startWsFeed(PYTHON_BIN).catch((err) => {
    console.log(`[5paisa-ws] Boot connect note: ${err?.message || err}`);
  });
  advisor.bootScheduleIfEnabled(PYTHON_BIN);
  snapshotScheduler.startScheduler({ runPythonScript, archiveNewsArticles });
  autoVerifyOwner5PaisaOnBoot();

  const server = app.listen(CONFIG.port, CONFIG.host, () => {
    console.log(`MarketScope running at http://${CONFIG.host === '0.0.0.0' ? 'localhost' : CONFIG.host}:${CONFIG.port}`);
    console.log(`Using Python engine: ${PYTHON_BIN}`);
    console.log(`SQLite database: ${CONFIG.dbPath}`);
    console.log(`NIFTY Advisor: ${advisor.isAdvisorInstalled() ? 'INSTALLED' : 'NOT FOUND'} (${advisor.resolveAdvisorDir()})`);
    console.log(`Guided Web App (/): ${isWebAppInstalled() ? 'INSTALLED' : 'NOT FOUND'} (${WEB_APP_DIR})`);
    console.log(`Razorpay mode: ${getRazorpayStatus().mode.toUpperCase()}`);
    console.log(`Beta Invite-Only: ${CONFIG.betaInviteOnly ? `ON (default plan: ${CONFIG.betaDefaultPlan})` : 'OFF'}`);
    const bootOwner = getOwnerUser();
    const bootShared = getShared5PaisaState(bootOwner?.id || null);
    console.log(`Owner account: ${bootOwner ? `@${bootOwner.username || bootOwner.email} (${bootOwner.email})` : 'NONE FOUND (create an admin account)'} | 5paisa creds: ${bootShared.configured ? bootShared.source.toUpperCase() : 'NOT CONFIGURED'} | WS feed: ${CONFIG.fivePaisaWsEnabled ? 'ENABLED' : 'DISABLED'}`);
    console.log(`Perf: analyzeCache=${CONFIG.analyzeCacheTtlMs}ms, eodCache=${CONFIG.eodCacheTtlMs}ms, newsCache=${CONFIG.newsCacheTtlMs}ms, maxPython=${CONFIG.maxConcurrentPython}, warmup=${CONFIG.snapshotWarmupEnabled}`);
  });

  const shutdown = () => {
    trading.stopWsFeed();
    trading.stopScheduler();
    advisor.stopSchedule(false);
    snapshotScheduler.stopScheduler();
    tickRecorder.flush().catch(() => {});
    db.persistDbNow();
    server.close(() => process.exit(0));
  };
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
}

if (require.main === module) {
  startServer().catch((err) => {
    console.error('Failed to start MarketScope:', err);
    process.exit(1);
  });
}

module.exports = { app, startServer };
