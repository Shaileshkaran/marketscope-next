const path = require('path');
const fs = require('fs');
const crypto = require('crypto');

const ROOT_DIR = path.resolve(__dirname, '..');
const DATA_DIR = path.join(ROOT_DIR, 'data');

// Minimal zero-dependency .env loader (never overwrites existing process.env vars)
function loadDotEnv() {
  const envPath = path.join(ROOT_DIR, '.env');
  if (!fs.existsSync(envPath)) return;
  const lines = fs.readFileSync(envPath, 'utf8').split(/\r?\n/);
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const eqIdx = line.indexOf('=');
    if (eqIdx <= 0) continue;
    const key = line.slice(0, eqIdx).trim();
    let val = line.slice(eqIdx + 1).trim();
    if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) {
      val = val.slice(1, -1);
    }
    if (key && !(key in process.env)) {
      process.env[key] = val;
    }
  }
}

loadDotEnv();

function loadOrCreateAppSecrets() {
  fs.mkdirSync(DATA_DIR, { recursive: true });
  const secretsPath = path.join(DATA_DIR, '.app_secrets.json');
  let stored = {};
  if (fs.existsSync(secretsPath)) {
    try {
      stored = JSON.parse(fs.readFileSync(secretsPath, 'utf8')) || {};
    } catch {
      stored = {};
    }
  }
  let dirty = false;
  if (!stored.sessionSecret) {
    stored.sessionSecret = crypto.randomBytes(32).toString('hex');
    dirty = true;
  }
  if (!stored.vaultKeyHex) {
    stored.vaultKeyHex = crypto.randomBytes(32).toString('hex');
    dirty = true;
  }
  if (dirty) {
    const tmp = `${secretsPath}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(stored, null, 2), { encoding: 'utf8', mode: 0o600 });
    fs.renameSync(tmp, secretsPath);
    try {
      fs.chmodSync(secretsPath, 0o600);
    } catch {
      // Windows does not support POSIX chmod bits
    }
  }
  return stored;
}

const persistedSecrets = loadOrCreateAppSecrets();

function deriveVaultKey() {
  const envKey = (process.env.APP_ENCRYPTION_KEY || '').trim();
  if (envKey) {
    if (/^[0-9a-fA-F]{64}$/.test(envKey)) {
      return Buffer.from(envKey, 'hex');
    }
    return crypto.createHash('sha256').update(envKey, 'utf8').digest();
  }
  return Buffer.from(persistedSecrets.vaultKeyHex, 'hex');
}

const PLANS = {
  free: {
    id: 'free',
    name: 'Free',
    public: true,
    tagline: 'Core technical levels, free EOD market data, news sentiment & paper trading sandbox',
    monthlyInr: 0,
    yearlyInr: 0,
    features: [
      'levels',
      'news',
      'eod_free',
      'paper_trading',
    ],
    limits: {
      maxAutoConfigs: 1,
      maxOpenPaperPositions: 3,
      maxOpenLivePositions: 0,
    },
    highlights: [
      'Free EOD Market Data (NSE Bhavcopy OI + Yahoo/Cached OHLCV)',
      'Support & Resistance Confluence Engine',
      'Financial News Sentiment Analyzer (15-min RSS Pulse)',
      'Paper Trading Automation Sandbox (₹1,00,000 virtual wallet)',
      'Time-Series Paper PnL Graph',
    ],
  },
  pro: {
    id: 'pro',
    name: 'Pro',
    public: true,
    tagline: 'Full analytics suite: Options OI walls, ML backtests, Nifty 50 scanner & NIFTY Advisor (Paper trading)',
    monthlyInr: 999,
    yearlyInr: 9990,
    features: [
      'levels',
      'news',
      'eod_free',
      'options',
      'ml',
      'nifty50',
      'live_data',
      'csv_upload',
      'paper_trading',
      'nifty_advisor',
    ],
    limits: {
      maxAutoConfigs: 3,
      maxOpenPaperPositions: 10,
      maxOpenLivePositions: 0,
    },
    highlights: [
      'Everything in Free',
      'Real EOD & Live Option Chain / OI Walls Analyzer + CSV Upload',
      'Walk-Forward ML Direction & R1 Touch Backtester',
      'Nifty 50 Bulk Downloader & Scanner',
      'NIFTY Advisor Service (Reports & Alert Subscription)',
      'Yahoo Finance Live Feed & FinBERT Sentiment Option',
      'Up to 3 active Paper Automation strategies (live orders are owner-only)',
    ],
  },
  autotrade: {
    id: 'autotrade',
    name: 'Auto-Trade (Owner Only)',
    public: false,
    tagline: 'Owner-only live broker execution + full analytics',
    monthlyInr: 2499,
    yearlyInr: 24990,
    features: [
      'levels',
      'news',
      'eod_free',
      'options',
      'ml',
      'nifty50',
      'live_data',
      'csv_upload',
      'paper_trading',
      'nifty_advisor',
      'broker_link',
      'live_trading',
      'auto_trading_unlimited',
    ],
    limits: {
      maxAutoConfigs: 20,
      maxOpenPaperPositions: 25,
      maxOpenLivePositions: 10,
    },
    highlights: [
      'Everything in Pro',
      'Owner-only encrypted 5paisa credentials & live execution',
      'Risk Guardrails: SL, Target, Trailing SL, Daily Loss Cap & Kill Switch',
      'Separate Paper & Live Time-Series PnL Graphs',
      'Up to 20 active Automation strategies',
    ],
  },
};

const FEATURE_REQUIRED_PLAN = {
  levels: 'free',
  news: 'free',
  eod_free: 'free',
  paper_trading: 'free',
  options: 'pro',
  ml: 'pro',
  nifty50: 'pro',
  live_data: 'pro',
  csv_upload: 'pro',
  nifty_advisor: 'pro',
  broker_link: 'autotrade',
  live_trading: 'autotrade',
  auto_trading_unlimited: 'autotrade',
};

const betaInviteOnly = String(process.env.BETA_INVITE_ONLY || '').toLowerCase() === 'true';
const rawBetaDefaultPlan = String(process.env.BETA_DEFAULT_PLAN || '').trim().toLowerCase();
const betaDefaultPlan = ['free', 'pro'].includes(rawBetaDefaultPlan)
  ? rawBetaDefaultPlan
  : (betaInviteOnly ? 'pro' : 'free');

const CONFIG = {
  rootDir: ROOT_DIR,
  dataDir: DATA_DIR,
  advisorDir: process.env.NIFTY_ADVISOR_DIR
    ? path.resolve(ROOT_DIR, process.env.NIFTY_ADVISOR_DIR)
    : path.resolve(ROOT_DIR, '..', 'nifty-advisor'),
  webAppDir: process.env.MARKETSCOPE_WEB_DIR
    ? path.resolve(ROOT_DIR, process.env.MARKETSCOPE_WEB_DIR)
    : path.resolve(ROOT_DIR, '..', 'marketscope-web'),
  dbPath: process.env.DB_PATH ? path.resolve(ROOT_DIR, process.env.DB_PATH) : path.join(DATA_DIR, 'marketscope.db'),
  port: Number.parseInt(process.env.PORT || '3050', 10) || 3050,
  host: (process.env.HOST || '127.0.0.1').trim(),
  nodeEnv: (process.env.NODE_ENV || 'development').trim(),
  isProduction: (process.env.NODE_ENV || '').trim() === 'production',
  secureCookies: String(process.env.SECURE_COOKIES || '').toLowerCase() === 'true',
  sessionCookieName: 'ms_session',
  sessionTtlDays: Number.parseInt(process.env.SESSION_TTL_DAYS || '1', 10) || 1,
  sessionDailyReset: !['0', 'false', 'off', 'no'].includes(String(process.env.SESSION_DAILY_RESET ?? 'true').trim().toLowerCase()),
  sessionSecret: (process.env.APP_SESSION_SECRET || '').trim() || persistedSecrets.sessionSecret,
  vaultKey: deriveVaultKey(),
  adminEmail: (process.env.ADMIN_EMAIL || '').trim().toLowerCase(),
  adminUsername: (process.env.ADMIN_USERNAME || '').trim().toLowerCase(),
  adminPassword: process.env.ADMIN_PASSWORD || '',
  ownerEmail: (process.env.OWNER_EMAIL || process.env.ADMIN_EMAIL || '').trim().toLowerCase(),
  ownerUsername: (process.env.OWNER_USERNAME || process.env.ADMIN_USERNAME || '').trim().toLowerCase(),
  betaInviteOnly,
  betaDefaultPlan,
  allowedBetaEmails: (process.env.ALLOWED_BETA_EMAILS || '')
    .split(',')
    .map((s) => s.trim().toLowerCase())
    .filter(Boolean),
  maxFailedLogins: Math.max(3, Number.parseInt(process.env.MAX_FAILED_LOGINS || '10', 10) || 10),
  resetCodeTtlMinutes: Math.max(5, Number.parseInt(process.env.RESET_CODE_TTL_MINUTES || '15', 10) || 15),
  allowedOrigins: (process.env.ALLOWED_ORIGINS || '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean),
  razorpayKeyId: (process.env.RAZORPAY_KEY_ID || '').trim(),
  razorpayKeySecret: (process.env.RAZORPAY_KEY_SECRET || '').trim(),
  razorpayWebhookSecret: (process.env.RAZORPAY_WEBHOOK_SECRET || '').trim(),
  razorpaySandboxFallback: String(process.env.RAZORPAY_SANDBOX_FALLBACK || 'true').toLowerCase() !== 'false',
  paperInitialCapital: Number.parseFloat(process.env.PAPER_INITIAL_CAPITAL || '100000') || 100000,
  autoSchedulerIntervalMs: Math.max(10000, Number.parseInt(process.env.AUTO_SCHEDULER_INTERVAL_MS || '30000', 10) || 30000),
  pauseWatchersOnBoot: !['0', 'false', 'off', 'no'].includes(String(process.env.PAUSE_WATCHERS_ON_BOOT ?? 'true').trim().toLowerCase()),
  fivePaisaWsEnabled: !['0', 'false', 'off', 'no'].includes(String(process.env.FIVEPAISA_WS_ENABLED ?? 'true').trim().toLowerCase()),
  wsFastTriggerCooldownMs: Math.max(1000, Number.parseInt(process.env.WS_FAST_TRIGGER_COOLDOWN_MS || '3000', 10) || 3000),
  analyzeCacheTtlMs: Math.max(0, Number.isFinite(Number.parseInt(process.env.ANALYZE_CACHE_TTL_MS, 10)) ? Number.parseInt(process.env.ANALYZE_CACHE_TTL_MS, 10) : 45000),
  eodCacheTtlMs: Math.max(0, Number.isFinite(Number.parseInt(process.env.EOD_CACHE_TTL_MS, 10)) ? Number.parseInt(process.env.EOD_CACHE_TTL_MS, 10) : 1800000),
  newsCacheTtlMs: Math.max(0, Number.isFinite(Number.parseInt(process.env.NEWS_CACHE_TTL_MS, 10)) ? Number.parseInt(process.env.NEWS_CACHE_TTL_MS, 10) : 900000),
  analyzeCacheMaxEntries: Math.max(10, Number.parseInt(process.env.ANALYZE_CACHE_MAX_ENTRIES || '120', 10) || 120),
  snapshotWarmupEnabled: String(process.env.SNAPSHOT_WARMUP_ENABLED || 'true').toLowerCase() !== 'false',
  maxConcurrentPython: Math.max(1, Number.parseInt(process.env.MAX_CONCURRENT_PYTHON || '3', 10) || 3),
  maxPythonQueue: Math.max(5, Number.parseInt(process.env.MAX_PYTHON_QUEUE || '40', 10) || 40),
  dbPersistDebounceMs: Math.max(0, Number.isFinite(Number.parseInt(process.env.DB_PERSIST_DEBOUNCE_MS, 10)) ? Number.parseInt(process.env.DB_PERSIST_DEBOUNCE_MS, 10) : 500),
  plans: PLANS,
  featureRequiredPlan: FEATURE_REQUIRED_PLAN,
};

CONFIG.razorpayLiveConfigured = Boolean(CONFIG.razorpayKeyId && CONFIG.razorpayKeySecret);

function getPlan(planId) {
  return PLANS[planId] || PLANS.free;
}

function getPlanAmountPaise(planId, billingCycle) {
  const plan = getPlan(planId);
  const inr = billingCycle === 'yearly' ? plan.yearlyInr : plan.monthlyInr;
  return Math.round(inr * 100);
}

function getPublicPlans() {
  return Object.values(PLANS)
    .filter((p) => p.public !== false)
    .map((p) => ({
      id: p.id,
      name: p.name,
      tagline: p.tagline,
      monthlyInr: p.monthlyInr,
      yearlyInr: p.yearlyInr,
      features: p.features,
      limits: p.limits,
      highlights: p.highlights,
    }));
}

module.exports = {
  CONFIG,
  PLANS,
  FEATURE_REQUIRED_PLAN,
  getPlan,
  getPlanAmountPaise,
  getPublicPlans,
};
