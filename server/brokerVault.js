const db = require('./db');
const { encryptJson, decryptJson, maskSecret, generateId } = require('./security');

const SUPPORTED_BROKERS = ['5paisa', 'mofsl'];

const BROKER_CATALOG = [
  {
    id: 'mofsl',
    name: 'Motilal Oswal (MOFSL)',
    supportsUatSandbox: true,
    requiresStaticIp: true,
    dailyTokenResetIst: '06:00',
    quantityUnit: 'lots',
    portalLoginBaseUrl: 'https://invest.motilaloswal.com/OpenAPI/Login.aspx',
  },
  {
    id: '5paisa',
    name: '5paisa OpenAPI',
    supportsUatSandbox: false,
    requiresStaticIp: true,
    dailyTokenResetIst: '23:59',
    quantityUnit: 'shares',
    portalLoginBaseUrl: 'https://dev-openapi.5paisa.com/WebVendorLogin/VLogin/Index',
  },
];

function normalize5PaisaPayload(input = {}) {
  const clean = (val) => String(val || '').trim();
  return {
    app_name: clean(input.app_name || input.appName),
    app_source: clean(input.app_source || input.appSource),
    user_id: clean(input.user_id || input.userId),
    password: clean(input.password),
    user_key: clean(input.user_key || input.userKey),
    encryption_key: clean(input.encryption_key || input.encryptionKey),
    client_code: clean(input.client_code || input.clientCode),
    access_token: clean(input.access_token || input.accessToken),
    response_token: clean(input.response_token || input.responseToken),
    pin: clean(input.pin || input.mpin),
    totp_secret: clean(input.totp_secret || input.totpSecret),
  };
}

function validate5PaisaPayload(creds) {
  const required = [
    ['app_name', 'App Name'],
    ['app_source', 'App Source'],
    ['user_id', 'User ID'],
    ['password', 'API Password'],
    ['user_key', 'User Key'],
    ['encryption_key', 'Encryption Key'],
    ['client_code', 'Client Code'],
  ];
  const missing = required.filter(([k]) => !creds[k]).map(([, label]) => label);
  if (missing.length > 0) {
    throw new Error(`Missing required 5paisa fields: ${missing.join(', ')}`);
  }
  const hasToken = Boolean(creds.access_token || creds.response_token);
  const hasTotp = Boolean(creds.pin && creds.totp_secret);
  if (!hasToken && !hasTotp) {
    throw new Error('Provide either a daily Access Token, OAuth Request Token, or PIN + TOTP Secret.');
  }
}

function normalizeMofslPayload(input = {}) {
  const clean = (val) => String(val || '').trim();
  const rawOrderType = clean(input.order_type || input.orderType || 'LIMIT').toUpperCase();
  const rawProd = clean(input.product_type || input.productType || 'Normal');
  const rawBuf = input.limit_buffer_pct ?? input.limitBufferPct;
  const parsedBuf = rawBuf !== undefined && rawBuf !== '' && Number.isFinite(Number(rawBuf))
    ? Math.max(0.25, Math.min(15, Number(rawBuf)))
    : undefined;
  const hasUseUat = input.use_uat !== undefined || input.useUat !== undefined;
  return {
    api_key: clean(input.api_key || input.apiKey),
    access_token: clean(input.access_token || input.accessToken || input.auth_token || input.authToken),
    client_code: clean(input.client_code || input.clientCode),
    public_ip: clean(input.public_ip || input.publicIp || input.client_public_ip),
    local_ip: clean(input.local_ip || input.localIp || input.client_local_ip),
    mac_address: clean(input.mac_address || input.macAddress),
    product_type: ['Normal', 'ValuePlus', 'Delivery'].includes(rawProd) ? rawProd : 'Normal',
    order_type: ['LIMIT', 'MARKET'].includes(rawOrderType) ? rawOrderType : 'LIMIT',
    ...(parsedBuf !== undefined ? { limit_buffer_pct: parsedBuf } : {}),
    ...(hasUseUat ? { use_uat: Boolean(input.use_uat ?? input.useUat) } : {}),
    algo_id: clean(input.algo_id || input.algoId),
  };
}

function validateMofslPayload(creds) {
  const required = [
    ['api_key', 'API Key'],
    ['access_token', 'Daily Access Token'],
    ['client_code', 'Client Code'],
    ['public_ip', 'Whitelisted Static Public IP'],
  ];
  const missing = required.filter(([k]) => !creds[k]).map(([, label]) => label);
  if (missing.length > 0) {
    throw new Error(`Missing required Motilal Oswal fields: ${missing.join(', ')}`);
  }
}

function saveUserBrokerCredentials(userId, broker = '5paisa', rawInput = {}, label = '') {
  const cleanBroker = String(broker || '5paisa').toLowerCase();
  if (!SUPPORTED_BROKERS.includes(cleanBroker)) {
    throw new Error(`Unsupported broker: ${cleanBroker}. Supported: ${SUPPORTED_BROKERS.join(', ')}`);
  }

  // Allow partial updates (keep existing secret field when user leaves it blank)
  const existingRow = db.get(
    'SELECT * FROM broker_credentials WHERE user_id = ? AND broker = ?',
    [userId, cleanBroker]
  );
  let merged = {};
  if (existingRow) {
    try {
      merged = decryptJson(existingRow.encrypted_payload, existingRow.iv, existingRow.auth_tag) || {};
    } catch {
      merged = {};
    }
  }

  const incoming = cleanBroker === 'mofsl'
    ? normalizeMofslPayload(rawInput)
    : normalize5PaisaPayload(rawInput);

  for (const [k, v] of Object.entries(incoming)) {
    if (typeof v === 'boolean' || typeof v === 'number') {
      merged[k] = v;
    } else if (v) {
      merged[k] = v;
    }
  }

  if (cleanBroker === 'mofsl') {
    if (merged.use_uat === undefined) merged.use_uat = true;
    if (merged.limit_buffer_pct === undefined) merged.limit_buffer_pct = 2.0;
    if (!merged.order_type) merged.order_type = 'LIMIT';
    if (!merged.product_type) merged.product_type = 'Normal';
    validateMofslPayload(merged);
  } else {
    validate5PaisaPayload(merged);
  }

  const encrypted = encryptJson(merged);
  const now = new Date().toISOString();
  const maskedClient = maskSecret(merged.client_code);
  const defaultLabel = cleanBroker === 'mofsl' ? 'My Motilal Oswal Account' : 'My 5paisa Account';
  const cleanLabel = String(label || rawInput.label || defaultLabel).trim().slice(0, 60);

  if (existingRow) {
    db.run(
      `UPDATE broker_credentials
       SET label = ?, client_code_masked = ?, encrypted_payload = ?, iv = ?, auth_tag = ?,
           status = 'saved', last_tested_at = NULL, last_error = NULL, updated_at = ?
       WHERE id = ?`,
      [cleanLabel, maskedClient, encrypted.encryptedPayload, encrypted.iv, encrypted.authTag, now, existingRow.id]
    );
  } else {
    db.run(
      `INSERT INTO broker_credentials
       (id, user_id, broker, label, client_code_masked, encrypted_payload, iv, auth_tag, status, updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'saved', ?)`,
      [generateId('cred'), userId, cleanBroker, cleanLabel, maskedClient, encrypted.encryptedPayload, encrypted.iv, encrypted.authTag, now]
    );
  }

  db.run(
    `INSERT INTO trade_events (id, user_id, mode, event_type, message, created_at)
     VALUES (?, ?, 'live', 'CRED_UPDATE', ?, ?)`,
    [generateId('evt'), userId, `Saved encrypted ${cleanBroker.toUpperCase()} credentials (${maskedClient}).`, now]
  );

  return getUserBrokerStatus(userId, cleanBroker);
}

function getUserBrokerStatus(userId, broker = '5paisa') {
  const cleanBroker = String(broker || '5paisa').toLowerCase();
  const row = db.get(
    `SELECT id, broker, label, client_code_masked, encrypted_payload, iv, auth_tag, status, last_tested_at, last_error, updated_at
     FROM broker_credentials
     WHERE user_id = ? AND broker = ?`,
    [userId, cleanBroker]
  );
  if (!row) {
    return {
      linked: false,
      broker: cleanBroker,
      status: 'disconnected',
      label: null,
      clientCodeMasked: null,
      hasApiKey: false,
      hasAccessToken: false,
      hasResponseToken: false,
      hasTotp: false,
      useUat: cleanBroker === 'mofsl',
      publicIp: null,
      productType: 'Normal',
      orderType: 'LIMIT',
      limitBufferPct: 2.0,
      lastTestedAt: null,
      lastError: null,
      updatedAt: null,
    };
  }

  // Only inspect boolean presence / non-secret config — NEVER return secret values
  let fieldFlags = {
    hasApiKey: false,
    hasAccessToken: false,
    hasResponseToken: false,
    hasTotp: false,
    hasAppCreds: false,
    useUat: false,
    publicIp: null,
    productType: 'Normal',
    orderType: 'LIMIT',
    limitBufferPct: 2.0,
  };
  try {
    const dec = decryptJson(row.encrypted_payload, row.iv, row.auth_tag) || {};
    if (cleanBroker === 'mofsl') {
      fieldFlags = {
        ...fieldFlags,
        hasApiKey: Boolean(dec.api_key),
        hasAccessToken: Boolean(dec.access_token),
        useUat: Boolean(dec.use_uat),
        publicIp: dec.public_ip || null,
        productType: dec.product_type || 'Normal',
        orderType: dec.order_type || 'LIMIT',
        limitBufferPct: Number(dec.limit_buffer_pct ?? 2.0),
      };
    } else {
      fieldFlags = {
        ...fieldFlags,
        hasAppCreds: Boolean(dec.app_name && dec.app_source && dec.user_id && dec.password && dec.user_key && dec.encryption_key),
        hasAccessToken: Boolean(dec.access_token),
        hasResponseToken: Boolean(dec.response_token),
        hasTotp: Boolean(dec.pin && dec.totp_secret),
      };
    }
  } catch {
    // decryption failure surfaced via status
  }

  return {
    linked: true,
    broker: row.broker,
    label: row.label,
    clientCodeMasked: row.client_code_masked,
    status: row.status,
    ...fieldFlags,
    lastTestedAt: row.last_tested_at,
    lastError: row.last_error,
    updatedAt: row.updated_at,
  };
}

function listUserBrokerStatuses(userId) {
  return BROKER_CATALOG.map((meta) => ({
    ...meta,
    ...getUserBrokerStatus(userId, meta.id),
  }));
}

function getUserExecutionBroker(userId) {
  const row = db.get('SELECT execution_broker FROM users WHERE id = ?', [userId]);
  const b = String(row?.execution_broker || '5paisa').toLowerCase();
  return SUPPORTED_BROKERS.includes(b) ? b : '5paisa';
}

function setUserExecutionBroker(userId, broker) {
  const clean = String(broker || '').toLowerCase();
  if (!SUPPORTED_BROKERS.includes(clean)) {
    throw new Error(`Unsupported execution broker: ${broker}. Supported: ${SUPPORTED_BROKERS.join(', ')}`);
  }
  db.run('UPDATE users SET execution_broker = ? WHERE id = ?', [clean, userId]);
  db.run('UPDATE auto_configs SET execution_broker = ?, updated_at = ? WHERE user_id = ?', [clean, new Date().toISOString(), userId]);
  return clean;
}

// Internal server-side helper ONLY — never expose result to HTTP responses
function getDecryptedBrokerCredentials(userId, broker = '5paisa') {
  const row = db.get(
    'SELECT encrypted_payload, iv, auth_tag FROM broker_credentials WHERE user_id = ? AND broker = ?',
    [userId, broker]
  );
  if (!row) return null;
  return decryptJson(row.encrypted_payload, row.iv, row.auth_tag);
}

function updateBrokerTestResult(userId, broker, { ok, error = null }) {
  const now = new Date().toISOString();
  db.run(
    `UPDATE broker_credentials
     SET status = ?, last_tested_at = ?, last_error = ?, updated_at = ?
     WHERE user_id = ? AND broker = ?`,
    [ok ? 'verified' : 'error', now, ok ? null : String(error || 'Connection test failed').slice(0, 300), now, userId, broker]
  );
}

const FIVEPAISA_ENV_KEYS = [
  'FIVEPAISA_APP_NAME', '5PAISA_APP_NAME', 'APP_NAME',
  'FIVEPAISA_APP_SOURCE', '5PAISA_APP_SOURCE', 'APP_SOURCE',
  'FIVEPAISA_USER_ID', '5PAISA_USER_ID', 'USER_ID',
  'FIVEPAISA_PASSWORD', '5PAISA_PASSWORD', 'PASSWORD',
  'FIVEPAISA_USER_KEY', '5PAISA_USER_KEY', 'USER_KEY',
  'FIVEPAISA_ENCRYPTION_KEY', '5PAISA_ENCRYPTION_KEY', 'ENCRYPTION_KEY',
  'FIVEPAISA_CLIENT_CODE', '5PAISA_CLIENT_ID',
  'FIVEPAISA_ACCESS_TOKEN', '5PAISA_RESPONSE_TOKEN',
  'FIVEPAISA_PIN', 'FIVEPAISA_MPIN',
  'FIVEPAISA_TOTP_SECRET', 'FIVEPAISA_TOTP',
];

function envFirst(...keys) {
  for (const k of keys) {
    const val = String(process.env[k] || '').trim();
    if (val) return val;
  }
  return '';
}

// Reads 5paisa credentials from process.env (.env) strictly in memory — NEVER expose in HTTP responses
function getEnv5PaisaCredentials() {
  const creds = {
    app_name: envFirst('FIVEPAISA_APP_NAME', '5PAISA_APP_NAME', 'APP_NAME'),
    app_source: envFirst('FIVEPAISA_APP_SOURCE', '5PAISA_APP_SOURCE', 'APP_SOURCE'),
    user_id: envFirst('FIVEPAISA_USER_ID', '5PAISA_USER_ID', 'USER_ID'),
    password: envFirst('FIVEPAISA_PASSWORD', '5PAISA_PASSWORD', 'PASSWORD'),
    user_key: envFirst('FIVEPAISA_USER_KEY', '5PAISA_USER_KEY', 'USER_KEY'),
    encryption_key: envFirst('FIVEPAISA_ENCRYPTION_KEY', '5PAISA_ENCRYPTION_KEY', 'ENCRYPTION_KEY'),
    client_code: envFirst('FIVEPAISA_CLIENT_CODE', '5PAISA_CLIENT_ID'),
    access_token: envFirst('FIVEPAISA_ACCESS_TOKEN'),
    response_token: envFirst('5PAISA_RESPONSE_TOKEN'),
    pin: envFirst('FIVEPAISA_PIN', 'FIVEPAISA_MPIN'),
    totp: envFirst('FIVEPAISA_TOTP'),
    totp_secret: envFirst('FIVEPAISA_TOTP_SECRET'),
  };
  const hasAppCreds = Boolean(
    creds.app_name && creds.app_source && creds.user_id && creds.password && creds.user_key && creds.encryption_key
  );
  const hasAuth = Boolean(creds.access_token || creds.response_token || (creds.pin && (creds.totp || creds.totp_secret)));
  if (!hasAppCreds || !hasAuth) return null;
  return creds;
}

function isEnv5PaisaConfigured() {
  return Boolean(getEnv5PaisaCredentials());
}

const { CONFIG } = require('./config');

function getShared5PaisaSetting() {
  try {
    const row = db.get(`SELECT value FROM app_settings WHERE key = 'shared_5paisa_mode'`);
    const fallback = 'off';
    const val = String(row?.value || fallback).toLowerCase();
    return ['auto', 'on', 'off'].includes(val) ? val : fallback;
  } catch {
    return 'off';
  }
}

function setShared5PaisaSetting(mode) {
  const clean = ['auto', 'on', 'off'].includes(String(mode || '').toLowerCase())
    ? String(mode).toLowerCase()
    : 'off';
  const now = new Date().toISOString();
  db.run(
    `INSERT INTO app_settings (key, value, updated_at) VALUES ('shared_5paisa_mode', ?, ?)
     ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at`,
    [clean, now]
  );
  return clean;
}

function decodeJwtExp(token) {
  const parts = String(token || '').split('.');
  if (parts.length < 2) return null;
  try {
    const b64 = parts[1].replace(/-/g, '+').replace(/_/g, '/');
    const padded = b64 + '='.repeat((4 - (b64.length % 4)) % 4);
    const payload = JSON.parse(Buffer.from(padded, 'base64').toString('utf8'));
    const exp = Number(payload?.exp);
    return Number.isFinite(exp) ? exp : null;
  } catch {
    return null;
  }
}

function isJwtTokenExpired(token, skewSec = 30) {
  const exp = decodeJwtExp(token);
  if (exp === null) return false;
  return (Date.now() / 1000) >= (exp - skewSec);
}

function hasCachedSessionForRequestToken(requestToken) {
  if (!requestToken) return false;
  const crypto = require('crypto');
  const fs = require('fs');
  const path = require('path');
  try {
    const cacheFile = path.join(__dirname, '..', 'data', '.5paisa_session.json');
    if (!fs.existsSync(cacheFile)) return false;
    const data = JSON.parse(fs.readFileSync(cacheFile, 'utf8'));
    const hash = crypto.createHash('sha256').update(String(requestToken).trim()).digest('hex');
    if (data?.request_token_sha256 !== hash) return false;
    const cachedTok = String(data?.access_token || '').trim();
    return Boolean(cachedTok && !isJwtTokenExpired(cachedTok));
  } catch {
    return false;
  }
}

function hasUsable5PaisaAuth(creds) {
  if (!creds || typeof creds !== 'object') return false;
  if (creds.pin && (creds.totp || creds.totp_secret)) return true;
  if (creds.access_token) {
    if (hasCachedSessionForRequestToken(creds.access_token)) return true;
    if (!isJwtTokenExpired(creds.access_token)) return true;
  }
  if (creds.response_token) {
    if (hasCachedSessionForRequestToken(creds.response_token)) return true;
    if (!isJwtTokenExpired(creds.response_token)) return true;
  }
  return false;
}

function resolveOwner5PaisaCredentials(ownerUserId = null) {
  let vaultCreds = null;
  if (ownerUserId) {
    try {
      vaultCreds = getDecryptedBrokerCredentials(ownerUserId, '5paisa');
    } catch {
      vaultCreds = null;
    }
  }
  const envCreds = getEnv5PaisaCredentials();
  if (vaultCreds) {
    // If vault holds only an expired token and .env has a fresh usable token/TOTP, use .env
    if (!hasUsable5PaisaAuth(vaultCreds) && hasUsable5PaisaAuth(envCreds)) {
      return { creds: envCreds, source: 'env' };
    }
    return { creds: vaultCreds, source: 'vault' };
  }
  if (envCreds) return { creds: envCreds, source: 'env' };
  return { creds: null, source: 'none' };
}

const MOFSL_ENV_KEYS = [
  'MOFSL_API_KEY',
  'MOFSL_ACCESS_TOKEN',
  'MOFSL_CLIENT_CODE',
  'MOFSL_PUBLIC_IP',
  'MOFSL_USE_UAT',
];

function build5PaisaChildEnv(creds = null, { allowHostEnv = false, source = null } = {}) {
  const childEnv = { ...process.env };
  for (const k of MOFSL_ENV_KEYS) {
    delete childEnv[k];
  }
  if (!allowHostEnv) {
    for (const k of FIVEPAISA_ENV_KEYS) {
      delete childEnv[k];
    }
    childEnv.MARKETSCOPE_MANAGED_5PAISA_ENV = '1';
    return childEnv;
  }
  if (creds && typeof creds === 'object') {
    const isEnvSource = source === 'env';
    if (!isEnvSource) {
      // Strip existing host keys so vault credentials cleanly override any stale .env token
      for (const k of FIVEPAISA_ENV_KEYS) {
        delete childEnv[k];
      }
      childEnv.MARKETSCOPE_MANAGED_5PAISA_ENV = '1';
    }
    const map = [
      ['FIVEPAISA_APP_NAME', creds.app_name],
      ['FIVEPAISA_APP_SOURCE', creds.app_source],
      ['FIVEPAISA_USER_ID', creds.user_id],
      ['FIVEPAISA_PASSWORD', creds.password],
      ['FIVEPAISA_USER_KEY', creds.user_key],
      ['FIVEPAISA_ENCRYPTION_KEY', creds.encryption_key],
      ['FIVEPAISA_CLIENT_CODE', creds.client_code],
      ['FIVEPAISA_ACCESS_TOKEN', creds.access_token],
      ['5PAISA_RESPONSE_TOKEN', creds.response_token],
      ['FIVEPAISA_PIN', creds.pin],
      ['FIVEPAISA_TOTP', creds.totp],
      ['FIVEPAISA_TOTP_SECRET', creds.totp_secret],
    ];
    for (const [k, v] of map) {
      if (v && (!isEnvSource || !childEnv[k])) {
        childEnv[k] = String(v);
      }
    }
  }
  return childEnv;
}

function buildMofslChildEnv(creds = null) {
  const childEnv = build5PaisaChildEnv(null, { allowHostEnv: false });
  if (creds && typeof creds === 'object') {
    if (creds.api_key) childEnv.MOFSL_API_KEY = String(creds.api_key);
    const tok = creds.access_token || creds.auth_token || '';
    if (tok) childEnv.MOFSL_ACCESS_TOKEN = String(tok);
    if (creds.client_code) childEnv.MOFSL_CLIENT_CODE = String(creds.client_code);
    if (creds.public_ip || creds.client_public_ip) {
      childEnv.MOFSL_PUBLIC_IP = String(creds.public_ip || creds.client_public_ip);
    }
    childEnv.MOFSL_USE_UAT = creds.use_uat ? '1' : '0';
  }
  return childEnv;
}

function getUserVerifiedBrokers(userId) {
  if (!userId) return [];
  const rows = db.all(
    `SELECT broker, status, last_tested_at, encrypted_payload, iv, auth_tag
     FROM broker_credentials
     WHERE user_id = ? AND status IN ('verified', 'connected') AND last_tested_at IS NOT NULL`,
    [userId]
  );
  const verified = [];
  for (const row of rows) {
    const broker = String(row.broker || '').toLowerCase();
    if (!SUPPORTED_BROKERS.includes(broker)) continue;
    try {
      const creds = decryptJson(row.encrypted_payload, row.iv, row.auth_tag);
      if (!creds) continue;
      if (broker === '5paisa' && !hasUsable5PaisaAuth(creds)) continue;
      if (broker === 'mofsl' && (!creds.api_key || !(creds.access_token || creds.auth_token))) continue;
      verified.push(broker);
    } catch {
      // ignore corrupted row
    }
  }
  return verified;
}

function deleteUserBrokerCredentials(userId, broker = '5paisa') {
  db.run('DELETE FROM broker_credentials WHERE user_id = ? AND broker = ?', [userId, broker]);
  db.run(
    `INSERT INTO trade_events (id, user_id, mode, event_type, message, created_at)
     VALUES (?, ?, 'live', 'CRED_UPDATE', ?, ?)`,
    [generateId('evt'), userId, `Removed ${broker} broker credentials.`, new Date().toISOString()]
  );
  return getUserBrokerStatus(userId, broker);
}

const ENV_VERIFICATION_KEY = 'fivepaisa_env_verification';

function fingerprint5PaisaCreds(creds) {
  if (!creds || typeof creds !== 'object') return '';
  const crypto = require('crypto');
  const raw = [
    creds.client_code || '',
    creds.user_key || '',
    creds.access_token || '',
    creds.response_token || '',
    creds.totp_secret || '',
    creds.pin || '',
  ].join('|');
  return crypto.createHash('sha256').update(raw).digest('hex');
}

function getEnv5PaisaVerification(creds) {
  if (!creds) return { verified: false, testedAt: null, error: null };
  const row = db.get('SELECT value FROM app_settings WHERE key = ?', [ENV_VERIFICATION_KEY]);
  if (!row?.value) return { verified: false, testedAt: null, error: null };
  try {
    const parsed = JSON.parse(row.value);
    const matches = parsed.fingerprint && parsed.fingerprint === fingerprint5PaisaCreds(creds);
    const verified = Boolean(matches && parsed.ok === true && hasUsable5PaisaAuth(creds));
    return {
      verified,
      testedAt: matches ? (parsed.testedAt || null) : null,
      error: matches ? (parsed.error || null) : null,
    };
  } catch {
    return { verified: false, testedAt: null, error: null };
  }
}

function setEnv5PaisaTestResult({ ok, creds, error = null }) {
  const now = new Date().toISOString();
  const payload = JSON.stringify({
    ok: Boolean(ok),
    fingerprint: fingerprint5PaisaCreds(creds),
    testedAt: now,
    error: ok ? null : String(error || 'Connection test failed').slice(0, 400),
  });
  db.run(
    `INSERT INTO app_settings (key, value, updated_at)
     VALUES (?, ?, ?)
     ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at`,
    [ENV_VERIFICATION_KEY, payload, now]
  );
  return getEnv5PaisaVerification(creds);
}

function hasLocalCachedMarketData() {
  const fs = require('fs');
  const path = require('path');
  const dataDir = path.join(__dirname, '..', 'data');
  try {
    const niftyDir = path.join(dataDir, 'nifty50');
    if (fs.existsSync(niftyDir)) {
      const files = fs.readdirSync(niftyDir).filter((f) => f.endsWith('.csv'));
      if (files.length > 0) return true;
    }
    const bhavDir = path.join(dataDir, 'bhavcopy_fo');
    if (fs.existsSync(bhavDir)) {
      const files = fs.readdirSync(bhavDir).filter((f) => !f.startsWith('.'));
      if (files.length > 0) return true;
    }
  } catch {
    // ignore fs read errors
  }
  return false;
}

function getDefaultDemoOrCachedSource() {
  return hasLocalCachedMarketData() ? 'eod_free' : 'sample';
}

function getShared5PaisaState(ownerUserId = null) {
  const sharedMode = getShared5PaisaSetting();
  const resolved = resolveOwner5PaisaCredentials(ownerUserId);
  const configured = Boolean(resolved.creds);
  let verified = false;
  let lastTestedAt = null;

  if (configured) {
    if (resolved.source === 'vault' && ownerUserId) {
      const row = db.get(
        'SELECT status, last_tested_at FROM broker_credentials WHERE user_id = ? AND broker = ?',
        [ownerUserId, '5paisa']
      );
      lastTestedAt = row?.last_tested_at || null;
      verified = Boolean(row && ['verified', 'connected'].includes(row.status) && row.last_tested_at && hasUsable5PaisaAuth(resolved.creds));
    } else if (resolved.source === 'env') {
      const envVer = getEnv5PaisaVerification(resolved.creds);
      verified = Boolean(envVer.verified);
      lastTestedAt = envVer.testedAt || null;
    }
  }

  // Only share owner's 5paisa with other users when explicitly turned ON ('on')
  const active = configured && sharedMode === 'on';
  return {
    configured,
    verified,
    active,
    shared: active,
    sharedMode,
    source: resolved.source,
    lastTestedAt,
  };
}

module.exports = {
  SUPPORTED_BROKERS,
  BROKER_CATALOG,
  saveUserBrokerCredentials,
  getUserBrokerStatus,
  listUserBrokerStatuses,
  getUserVerifiedBrokers,
  getUserExecutionBroker,
  setUserExecutionBroker,
  getDecryptedBrokerCredentials,
  updateBrokerTestResult,
  setEnv5PaisaTestResult,
  getEnv5PaisaVerification,
  deleteUserBrokerCredentials,
  getEnv5PaisaCredentials,
  isEnv5PaisaConfigured,
  getShared5PaisaSetting,
  setShared5PaisaSetting,
  resolveOwner5PaisaCredentials,
  build5PaisaChildEnv,
  buildMofslChildEnv,
  getShared5PaisaState,
  hasLocalCachedMarketData,
  getDefaultDemoOrCachedSource,
};
