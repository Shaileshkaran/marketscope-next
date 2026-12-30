const crypto = require('crypto');
const db = require('./db');
const { CONFIG, getPlan } = require('./config');
const { generateSessionToken, hashToken, generateId, hashPassword } = require('./security');

function parseCookies(cookieHeader) {
  const cookies = {};
  if (!cookieHeader) return cookies;
  for (const part of String(cookieHeader).split(';')) {
    const idx = part.indexOf('=');
    if (idx <= 0) continue;
    const key = part.slice(0, idx).trim();
    const val = decodeURIComponent(part.slice(idx + 1).trim());
    cookies[key] = val;
  }
  return cookies;
}

function getClientIp(req) {
  return req?.headers?.['x-forwarded-for']?.toString().split(',')[0].trim() || req?.socket?.remoteAddress || '';
}

function getUserAgent(req) {
  return String(req?.headers?.['user-agent'] || '').slice(0, 200);
}

function extractSessionToken(req) {
  const authHeader = req.headers.authorization || '';
  if (authHeader.toLowerCase().startsWith('bearer ')) {
    const token = authHeader.slice(7).trim();
    if (token) return token;
  }
  const cookies = parseCookies(req.headers.cookie);
  return cookies[CONFIG.sessionCookieName] || null;
}

function setSessionCookie(res, token, expiresAtIso) {
  const parts = [
    `${CONFIG.sessionCookieName}=${encodeURIComponent(token)}`,
    'Path=/',
    'HttpOnly',
    'SameSite=Lax',
    `Expires=${new Date(expiresAtIso).toUTCString()}`,
  ];
  if (CONFIG.secureCookies || CONFIG.isProduction) {
    parts.push('Secure');
  }
  res.setHeader('Set-Cookie', parts.join('; '));
}

function clearSessionCookie(res) {
  const parts = [
    `${CONFIG.sessionCookieName}=`,
    'Path=/',
    'HttpOnly',
    'SameSite=Lax',
    'Max-Age=0',
  ];
  if (CONFIG.secureCookies || CONFIG.isProduction) {
    parts.push('Secure');
  }
  res.setHeader('Set-Cookie', parts.join('; '));
}

const IST_OFFSET_MS = 330 * 60 * 1000; // Asia/Kolkata (UTC+05:30)

function getIstDateKey(input = new Date()) {
  const ms = input instanceof Date ? input.getTime() : Date.parse(input);
  if (!Number.isFinite(ms)) return new Date(Date.now() + IST_OFFSET_MS).toISOString().slice(0, 10);
  return new Date(ms + IST_OFFSET_MS).toISOString().slice(0, 10);
}

function getNextIstMidnightUtc(now = new Date()) {
  const nowMs = now instanceof Date ? now.getTime() : Date.parse(now);
  const istShifted = new Date(nowMs + IST_OFFSET_MS);
  const nextMidnightIstAsUtc = Date.UTC(
    istShifted.getUTCFullYear(),
    istShifted.getUTCMonth(),
    istShifted.getUTCDate() + 1,
    0,
    0,
    0,
    0
  );
  return new Date(nextMidnightIstAsUtc - IST_OFFSET_MS);
}

function createSession(userId, req) {
  const token = generateSessionToken();
  const tokenHash = hashToken(token);
  const now = new Date();
  const ttlExpires = new Date(now.getTime() + CONFIG.sessionTtlDays * 24 * 60 * 60 * 1000);
  const expires = CONFIG.sessionDailyReset
    ? new Date(Math.min(ttlExpires.getTime(), getNextIstMidnightUtc(now).getTime()))
    : ttlExpires;
  const nowIso = now.toISOString();
  db.run(
    `INSERT INTO sessions (id, user_id, token_hash, expires_at, created_at, last_seen_at, ip, user_agent)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
    [generateId('sess'), userId, tokenHash, expires.toISOString(), nowIso, nowIso, getClientIp(req), getUserAgent(req)]
  );
  return { token, expiresAt: expires.toISOString(), sessionDateIst: getIstDateKey(now) };
}

function deleteSessionByToken(token) {
  if (!token) return;
  db.run('DELETE FROM sessions WHERE token_hash = ?', [hashToken(token)]);
}

function deleteAllSessionsForUser(userId) {
  db.run('DELETE FROM sessions WHERE user_id = ?', [userId]);
}

function logLoginEvent({ userId = null, identifier = '', eventType, req = null, detail = '' }) {
  db.run(
    `INSERT INTO login_audit (id, user_id, identifier, event_type, ip, user_agent, detail, created_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
    [
      generateId('aud'),
      userId,
      String(identifier || '').slice(0, 120),
      eventType,
      getClientIp(req),
      getUserAgent(req),
      String(detail || '').slice(0, 240),
      new Date().toISOString(),
    ]
  );
}

function generateResetCode() {
  // 8-character uppercase alphanumeric code (easy to read/enter manually, ~40 bits entropy)
  const alphabet = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
  const bytes = crypto.randomBytes(8);
  let out = '';
  for (let i = 0; i < 8; i++) {
    out += alphabet[bytes[i] % alphabet.length];
  }
  return out;
}

function createResetCodeForUser(userId, requestedBy = 'self') {
  const rawCode = generateResetCode();
  const codeHash = hashToken(rawCode.toUpperCase());
  const now = new Date();
  const expires = new Date(now.getTime() + CONFIG.resetCodeTtlMinutes * 60 * 1000);

  // Invalidate any previous unused codes for this user
  db.run(
    'UPDATE password_reset_tokens SET used_at = ? WHERE user_id = ? AND used_at IS NULL',
    [now.toISOString(), userId]
  );

  db.run(
    `INSERT INTO password_reset_tokens (id, user_id, token_hash, expires_at, requested_by, created_at)
     VALUES (?, ?, ?, ?, ?, ?)`,
    [generateId('rst'), userId, codeHash, expires.toISOString(), requestedBy, now.toISOString()]
  );

  return { code: rawCode, expiresAt: expires.toISOString() };
}

function verifyAndConsumeResetCode(userId, inputCode) {
  const cleaned = String(inputCode || '').trim().toUpperCase().replace(/[^A-Z0-9]/g, '');
  if (!cleaned) return false;
  const candidateHash = hashToken(cleaned);

  const tokens = db.all(
    `SELECT * FROM password_reset_tokens
     WHERE user_id = ? AND used_at IS NULL
     ORDER BY created_at DESC
     LIMIT 5`,
    [userId]
  );
  const nowMs = Date.now();
  for (const row of tokens) {
    if (Date.parse(row.expires_at) < nowMs) continue;
    try {
      const a = Buffer.from(row.token_hash, 'hex');
      const b = Buffer.from(candidateHash, 'hex');
      if (a.length === b.length && crypto.timingSafeEqual(a, b)) {
        db.run('UPDATE password_reset_tokens SET used_at = ? WHERE id = ?', [new Date().toISOString(), row.id]);
        return true;
      }
    } catch {
      // ignore malformed hash
    }
  }
  return false;
}

function findUserByIdentifier(identifier) {
  const id = String(identifier || '').trim().toLowerCase();
  if (!id) return null;
  return db.get(
    'SELECT * FROM users WHERE lower(email) = ? OR lower(username) = ?',
    [id, id]
  );
}

function sanitizeUsername(raw) {
  return String(raw || '')
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9._-]/g, '')
    .slice(0, 40);
}

// Seeds the admin account strictly from .env (never hardcodes passwords in git)
function seedAdminAccount() {
  const username = sanitizeUsername(CONFIG.adminUsername);
  const password = CONFIG.adminPassword;
  if (!username || !password) return null;

  const email = CONFIG.adminEmail || `${username}@marketscope.local`;
  const existing = db.get(
    'SELECT * FROM users WHERE lower(username) = ? OR lower(email) = ?',
    [username, email]
  );
  const now = new Date().toISOString();

  if (existing) {
    // Ensure role is admin and username is linked (preserve existing password unless user forgot/resets)
    db.run(
      `UPDATE users SET role = 'admin', username = COALESCE(username, ?) WHERE id = ?`,
      [username, existing.id]
    );
    return db.get('SELECT id, username, email, name, role FROM users WHERE id = ?', [existing.id]);
  }

  const userId = generateId('usr');
  const displayName = username.charAt(0).toUpperCase() + username.slice(1);
  db.transaction(() => {
    db.run(
      `INSERT INTO users (id, username, email, name, password_hash, role, paper_cash, failed_login_attempts, is_locked, created_at)
       VALUES (?, ?, ?, ?, ?, 'admin', ?, 0, 0, ?)`,
      [userId, username, email, displayName, hashPassword(password), CONFIG.paperInitialCapital, now]
    );
    db.run(
      `INSERT INTO subscriptions (id, user_id, plan_id, billing_cycle, status, current_period_start, updated_at)
       VALUES (?, ?, 'autotrade', 'yearly', 'active', ?, ?)`,
      [generateId('sub'), userId, now, now]
    );
    db.run(
      `INSERT INTO pnl_snapshots (id, user_id, mode, timestamp, realized_pnl, unrealized_pnl, total_pnl, open_positions, equity, note)
       VALUES (?, ?, 'paper', ?, 0, 0, 0, 0, ?, 'Admin Account Created')`,
      [generateId('snp'), userId, now, CONFIG.paperInitialCapital]
    );
  });
  console.log(`Seeded admin account: @${username} (${email})`);
  return db.get('SELECT id, username, email, name, role FROM users WHERE id = ?', [userId]);
}

function getEffectiveSubscription(userId) {
  const sub = db.get('SELECT * FROM subscriptions WHERE user_id = ?', [userId]);
  if (!sub) {
    return {
      plan_id: 'free',
      billing_cycle: 'monthly',
      status: 'active',
      current_period_start: null,
      current_period_end: null,
      isExpired: false,
    };
  }
  const nowMs = Date.now();
  const endMs = sub.current_period_end ? Date.parse(sub.current_period_end) : null;
  const expired = sub.plan_id !== 'free' && endMs !== null && Number.isFinite(endMs) && endMs < nowMs;
  if (expired || sub.status === 'expired' || sub.status === 'cancelled') {
    return {
      ...sub,
      effective_plan_id: 'free',
      isExpired: true,
    };
  }
  return {
    ...sub,
    effective_plan_id: sub.status === 'active' ? sub.plan_id : 'free',
    isExpired: false,
  };
}

const OWNER_ONLY_FEATURES = new Set(['live_trading', 'broker_link']);

function getOwnerUser() {
  const ownerEmail = (CONFIG.ownerEmail || CONFIG.adminEmail || '').trim().toLowerCase();
  const ownerUser = (CONFIG.ownerUsername || CONFIG.adminUsername || '').trim().toLowerCase();
  if (ownerEmail) {
    const byEmail = db.get('SELECT id, username, email, name, role FROM users WHERE lower(email) = ? LIMIT 1', [ownerEmail]);
    if (byEmail) return byEmail;
  }
  if (ownerUser) {
    const byUser = db.get('SELECT id, username, email, name, role FROM users WHERE lower(username) = ? LIMIT 1', [ownerUser]);
    if (byUser) return byUser;
  }
  // Always fall back to the primary admin user so an admin account is never locked out of owner
  // access just because .env ADMIN_USERNAME/ADMIN_EMAIL doesn't match the existing DB username.
  return db.get(
    `SELECT id, username, email, name, role FROM users WHERE lower(role) = 'admin' ORDER BY created_at ASC LIMIT 1`
  );
}

function isOwnerAccount(user) {
  if (!user) return false;
  const username = String(user.username || '').trim().toLowerCase();
  const email = String(user.email || '').trim().toLowerCase();
  const emailLocal = email.includes('@') ? email.split('@')[0] : '';
  const ownerEmail = (CONFIG.ownerEmail || CONFIG.adminEmail || '').trim().toLowerCase();
  const ownerUser = (CONFIG.ownerUsername || CONFIG.adminUsername || '').trim().toLowerCase();
  if (ownerEmail && email && email === ownerEmail) return true;
  if (ownerUser && ((username && username === ownerUser) || (emailLocal && emailLocal === ownerUser))) return true;

  // For admin accounts: recognize as owner if this user is the resolved primary owner, OR if no
  // separate explicit OWNER_USERNAME/OWNER_EMAIL account exists in the database.
  if (String(user.role || '').toLowerCase() === 'admin') {
    const resolvedOwner = getOwnerUser();
    if (!resolvedOwner || resolvedOwner.id === user.id) return true;
    const explicitOwnerSet = Boolean(
      (process.env.OWNER_EMAIL || '').trim() || (process.env.OWNER_USERNAME || '').trim()
    );
    if (!explicitOwnerSet) return true;
  }
  return false;
}

function canUserLiveTrade(user) {
  if (!user) return false;
  return Boolean(isOwnerAccount(user) || Number(user.can_live_trade || 0) === 1);
}

function buildEntitlements(user, subscription) {
  if (!user) {
    return {
      planId: 'guest',
      planName: 'Signed Out',
      features: [],
      limits: {
        maxAutoConfigs: 0,
        maxOpenPaperPositions: 0,
        maxOpenLivePositions: 0,
      },
      isAuthenticated: false,
      isAdmin: false,
      isOwner: false,
      canLiveTrade: false,
      executionBroker: '5paisa',
    };
  }
  const planId = subscription?.effective_plan_id || subscription?.plan_id || 'free';
  const plan = getPlan(planId);
  const isOwner = isOwnerAccount(user);
  const canLiveTrade = canUserLiveTrade(user);
  const executionBroker = String(user.execution_broker || '5paisa').toLowerCase();
  const features = canLiveTrade
    ? Array.from(new Set([...plan.features, 'live_trading', 'broker_link', 'paper_trading']))
    : plan.features.filter((f) => !OWNER_ONLY_FEATURES.has(f));
  const limits = {
    ...plan.limits,
    maxOpenLivePositions: canLiveTrade ? Math.max(10, Number(plan.limits?.maxOpenLivePositions || 0)) : 0,
  };
  return {
    planId: plan.id,
    planName: plan.name,
    features,
    limits,
    isAuthenticated: true,
    isAdmin: user.role === 'admin',
    isOwner,
    canLiveTrade,
    executionBroker,
  };
}

function hasFeature(entitlements, feature) {
  if (!entitlements) return false;
  if (OWNER_ONLY_FEATURES.has(feature)) {
    return Boolean(entitlements.canLiveTrade || entitlements.isOwner);
  }
  if (entitlements.isAdmin || entitlements.isOwner) return true;
  return Array.isArray(entitlements.features) && entitlements.features.includes(feature);
}

function attachUser(req, res, next) {
  req.user = null;
  req.subscription = null;
  req.entitlements = buildEntitlements(null, null);
  req.sessionExpiredReason = null;
  req.sessionExpiresAt = null;
  req.sessionDateIst = null;

  const token = extractSessionToken(req);
  if (!token) return next();

  const tokenHash = hashToken(token);
  const sess = db.get('SELECT * FROM sessions WHERE token_hash = ?', [tokenHash]);
  if (!sess) return next();

  const expiredByTime = Date.parse(sess.expires_at) < Date.now();
  const expiredByDay = Boolean(
    CONFIG.sessionDailyReset
    && sess.created_at
    && getIstDateKey(sess.created_at) !== getIstDateKey(new Date())
  );
  if (expiredByTime || expiredByDay) {
    db.run('DELETE FROM sessions WHERE id = ?', [sess.id]);
    if (res && typeof res.setHeader === 'function') {
      clearSessionCookie(res);
    }
    req.sessionExpiredReason = expiredByDay ? 'DAILY_REFRESH' : 'EXPIRED';
    return next();
  }

  const user = db.get(
    `SELECT id, username, email, name, role, paper_cash, failed_login_attempts, is_locked, locked_at, lock_reason, is_active, deactivated_at, deactivated_reason, can_live_trade, execution_broker, created_at, last_login_at
     FROM users WHERE id = ?`,
    [sess.user_id]
  );
  const isDeactivated = user && Number(user.is_active ?? 1) === 0;
  if (!user || user.is_locked || isDeactivated) {
    if (user && (user.is_locked || isDeactivated)) {
      db.run('DELETE FROM sessions WHERE id = ?', [sess.id]);
    }
    return next();
  }

  // Heartbeat last_seen_at at most once every 60s to keep disk writes light
  const lastSeenMs = sess.last_seen_at ? Date.parse(sess.last_seen_at) : 0;
  if (!lastSeenMs || Date.now() - lastSeenMs > 60_000) {
    db.run('UPDATE sessions SET last_seen_at = ? WHERE id = ?', [new Date().toISOString(), sess.id], { sync: false });
  }

  const sub = getEffectiveSubscription(user.id);
  req.user = user;
  req.subscription = sub;
  req.sessionToken = token;
  req.sessionId = sess.id;
  req.sessionExpiresAt = sess.expires_at;
  req.sessionDateIst = getIstDateKey(sess.created_at || new Date());
  req.entitlements = buildEntitlements(user, sub);
  return next();
}

function requireAuth(req, res, next) {
  if (!req.user) {
    if (req.sessionExpiredReason === 'DAILY_REFRESH') {
      return res.status(401).json({
        error: 'Daily login refreshed for the new trading day (IST). Please sign in again.',
        code: 'SESSION_EXPIRED_DAILY',
      });
    }
    return res.status(401).json({
      error: 'Please sign in to access MarketScope.',
      code: 'AUTH_REQUIRED',
    });
  }
  return next();
}

function requireFeature(featureKey) {
  return (req, res, next) => {
    if (!hasFeature(req.entitlements, featureKey)) {
      const requiredPlan = CONFIG.featureRequiredPlan[featureKey] || 'pro';
      const requiredPlanObj = getPlan(requiredPlan);
      return res.status(req.user ? 403 : 401).json({
        error: req.user
          ? `Your ${req.entitlements.planName} plan does not include "${featureKey}". Upgrade to ${requiredPlanObj.name} to unlock it.`
          : `Sign in and subscribe to ${requiredPlanObj.name} to unlock this feature.`,
        code: req.user ? 'PLAN_UPGRADE_REQUIRED' : 'AUTH_REQUIRED',
        feature: featureKey,
        requiredPlan,
      });
    }
    return next();
  };
}

function requireAdmin(req, res, next) {
  if (!req.user || req.user.role !== 'admin') {
    return res.status(403).json({
      error: 'Administrator privileges required.',
      code: 'ADMIN_REQUIRED',
    });
  }
  return next();
}

function requireOwner(req, res, next) {
  if (!req.user || !isOwnerAccount(req.user)) {
    return res.status(403).json({
      error: 'This action is restricted to the MarketScope owner account.',
      code: 'OWNER_REQUIRED',
    });
  }
  return next();
}

function requireLiveTradeAccess(req, res, next) {
  if (!req.user || !canUserLiveTrade(req.user)) {
    return res.status(403).json({
      error: 'Live broker access has not been enabled for your account yet. Ask an Admin to grant Live Broker access (Paper trading is always available).',
      code: 'LIVE_ACCESS_REQUIRED',
    });
  }
  return next();
}

function serializeUserResponse(user) {
  const sub = getEffectiveSubscription(user.id);
  const entitlements = buildEntitlements(user, sub);
  return {
    user: {
      id: user.id,
      username: user.username || (user.email ? user.email.split('@')[0] : ''),
      email: user.email,
      name: user.name,
      role: user.role,
      isOwner: Boolean(entitlements.isOwner),
      canLiveTrade: Boolean(entitlements.canLiveTrade),
      executionBroker: entitlements.executionBroker,
      paperCash: Number(user.paper_cash ?? CONFIG.paperInitialCapital),
      failedLoginAttempts: Number(user.failed_login_attempts || 0),
      isLocked: Boolean(user.is_locked),
      lockedAt: user.locked_at || null,
      lockReason: user.lock_reason || null,
      isActive: Number(user.is_active ?? 1) !== 0,
      deactivatedAt: user.deactivated_at || null,
      deactivatedReason: user.deactivated_reason || null,
      createdAt: user.created_at,
      lastLoginAt: user.last_login_at,
    },
    subscription: {
      planId: sub.effective_plan_id || sub.plan_id || 'free',
      storedPlanId: sub.plan_id || 'free',
      planName: getPlan(sub.effective_plan_id || sub.plan_id || 'free').name,
      billingCycle: sub.billing_cycle || 'monthly',
      status: sub.isExpired ? 'expired' : (sub.status || 'active'),
      currentPeriodStart: sub.current_period_start,
      currentPeriodEnd: sub.current_period_end,
      isExpired: Boolean(sub.isExpired),
    },
    entitlements,
  };
}

const DEMO_CACHED_SOURCES = ['sample', 'eod_free', 'nifty50_cache'];
const DEFAULT_ALL_USER_SOURCES = ['sample', 'eod_free', 'nifty50_cache', 'live'];
const LIVE_DATA_SOURCES = ['5paisa', 'mofsl', 'truedata'];

function isLiveDataEligible(entitlements) {
  return Boolean(entitlements?.isAuthenticated);
}

function buildDataSourceAccess(
  entitlements,
  sharedFivePaisa = null,
  defaultDataSource = 'sample',
  userVerifiedBrokers = []
) {
  const safeDefault = DEMO_CACHED_SOURCES.includes(String(defaultDataSource || '').toLowerCase())
    ? String(defaultDataSource).toLowerCase()
    : 'sample';
  const isOwner = Boolean(entitlements?.isOwner);
  const verifiedBrokers = Array.isArray(userVerifiedBrokers)
    ? Array.from(new Set(userVerifiedBrokers.map((b) => String(b || '').toLowerCase()).filter(Boolean)))
    : [];

  // (1) Yahoo Live ('live') is available to ALL logged-in users by default
  // (2) Owner gets '5paisa' by default (from .env or owner vault); NOT other users
  // (3) Other users get their own verified broker(s) (e.g. 'mofsl', '5paisa') only after Test Connection succeeds
  //     (or '5paisa' if Owner explicitly enabled sharing via Admin Console)
  const ownerSharedExplicitly = Boolean(sharedFivePaisa?.active && sharedFivePaisa?.sharedMode === 'on');
  const canUse5Paisa = Boolean(
    entitlements?.isAuthenticated
    && (isOwner || verifiedBrokers.includes('5paisa') || ownerSharedExplicitly)
  );
  const canUseMofsl = Boolean(
    entitlements?.isAuthenticated
    && verifiedBrokers.includes('mofsl')
  );

  const allowedDataSources = [...DEFAULT_ALL_USER_SOURCES];
  if (hasFeature(entitlements, 'csv_upload')) {
    allowedDataSources.push('csv');
  }
  if (canUse5Paisa) {
    allowedDataSources.push('5paisa');
  }
  if (canUseMofsl) {
    allowedDataSources.push('mofsl');
  }

  return {
    eligible: Boolean(entitlements?.isAuthenticated),
    isOwner,
    verifiedConnection: Boolean(isOwner || verifiedBrokers.length > 0 || ownerSharedExplicitly),
    verifiedBrokers,
    canUse5Paisa,
    canUseMofsl,
    fivePaisaViaShared: Boolean(!isOwner && !verifiedBrokers.includes('5paisa') && ownerSharedExplicitly),
    liveDataUnlocked: Boolean(canUse5Paisa || canUseMofsl),
    allowedDataSources,
    defaultDataSource: safeDefault,
  };
}

function validateRequestedDataSource(
  entitlements,
  requestedSource,
  sharedFivePaisa = null,
  defaultDataSource = 'sample',
  userVerifiedBrokers = []
) {
  const access = buildDataSourceAccess(entitlements, sharedFivePaisa, defaultDataSource, userVerifiedBrokers);
  const raw = String(requestedSource || '').trim().toLowerCase();
  const cleanSource = ['sample', 'eod_free', 'nifty50_cache', 'live', 'csv', '5paisa', 'mofsl', 'truedata'].includes(raw)
    ? raw
    : access.defaultDataSource;

  if (cleanSource === 'csv' && !hasFeature(entitlements, 'csv_upload')) {
    return {
      ok: false,
      status: entitlements?.isAuthenticated ? 403 : 401,
      code: entitlements?.isAuthenticated ? 'PLAN_UPGRADE_REQUIRED' : 'AUTH_REQUIRED',
      requiredPlan: 'pro',
      error: 'Custom CSV upload requires a Pro or Auto-Trade subscription.',
      source: cleanSource,
      access,
    };
  }

  if (cleanSource === '5paisa' && !access.canUse5Paisa) {
    return {
      ok: false,
      status: entitlements?.isAuthenticated ? 403 : 401,
      code: entitlements?.isAuthenticated ? 'BROKER_CONNECTION_REQUIRED' : 'AUTH_REQUIRED',
      error: '5paisa Live is not available for your account. Connect and verify your own broker in Account → My Broker, or use Yahoo Live / Demo / Cached data.',
      source: cleanSource,
      access,
    };
  }

  if (cleanSource === 'mofsl' && !access.canUseMofsl) {
    return {
      ok: false,
      status: entitlements?.isAuthenticated ? 403 : 401,
      code: entitlements?.isAuthenticated ? 'BROKER_CONNECTION_REQUIRED' : 'AUTH_REQUIRED',
      error: 'Motilal Oswal Live requires linking your Motilal Oswal account and passing Test Connection in Account → My Broker.',
      source: cleanSource,
      access,
    };
  }

  if (cleanSource === 'truedata') {
    return {
      ok: false,
      status: 403,
      code: 'LIVE_CONNECTION_REQUIRED',
      error: 'TrueData live feed is not verified/configured on this server.',
      source: cleanSource,
      access,
    };
  }

  return { ok: true, source: cleanSource, access };
}

module.exports = {
  DEMO_CACHED_SOURCES,
  LIVE_DATA_SOURCES,
  getIstDateKey,
  getNextIstMidnightUtc,
  createSession,
  deleteSessionByToken,
  deleteAllSessionsForUser,
  setSessionCookie,
  clearSessionCookie,
  extractSessionToken,
  logLoginEvent,
  createResetCodeForUser,
  verifyAndConsumeResetCode,
  findUserByIdentifier,
  sanitizeUsername,
  seedAdminAccount,
  getEffectiveSubscription,
  getOwnerUser,
  isOwnerAccount,
  canUserLiveTrade,
  isLiveDataEligible,
  buildDataSourceAccess,
  validateRequestedDataSource,
  buildEntitlements,
  hasFeature,
  attachUser,
  requireAuth,
  requireFeature,
  requireAdmin,
  requireOwner,
  requireLiveTradeAccess,
  serializeUserResponse,
};
