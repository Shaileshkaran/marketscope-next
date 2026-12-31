const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const dns = require('dns');
const { EventEmitter } = require('events');
const { CONFIG } = require('./config');

const DEFAULT_WS_BASE_URL = 'wss://openfeed.5paisa.com/feeds/api/chat';
const DEFAULT_ACCESS_TOKEN_URL = 'https://Openapi.5paisa.com/VendorsAPI/Service1.svc/GetAccessToken';
const SESSION_CACHE_FILE = path.join(CONFIG.dataDir, '.5paisa_session.json');

// Matches engine/broker_5paisa.py KNOWN_INDICES
const KNOWN_INDEX_SCRIPS = {
  '^NSEI': { Exch: 'N', ExchType: 'C', ScripCode: 999920000, symbol: '^NSEI', name: 'NIFTY 50' },
  NIFTY: { Exch: 'N', ExchType: 'C', ScripCode: 999920000, symbol: '^NSEI', name: 'NIFTY 50' },
  NIFTY50: { Exch: 'N', ExchType: 'C', ScripCode: 999920000, symbol: '^NSEI', name: 'NIFTY 50' },
  '^NSEBANK': { Exch: 'N', ExchType: 'C', ScripCode: 999920005, symbol: '^NSEBANK', name: 'BANK NIFTY' },
  BANKNIFTY: { Exch: 'N', ExchType: 'C', ScripCode: 999920005, symbol: '^NSEBANK', name: 'BANK NIFTY' },
  FINNIFTY: { Exch: 'N', ExchType: 'C', ScripCode: 999920041, symbol: 'FINNIFTY', name: 'FINNIFTY' },
};

const SYMBOL_BY_TOKEN = {
  999920000: '^NSEI',
  999920005: '^NSEBANK',
  999920041: 'FINNIFTY',
};

const RECONNECT_DELAYS_MS = [2000, 4000, 8000, 15000, 30000];

// Prefer IPv4 egress by default so 5paisa matches Static IPv4 whitelist
if (!['0', 'false', 'no', 'off'].includes(String(process.env.FIVEPAISA_FORCE_IPV4 ?? '1').trim().toLowerCase())) {
  try {
    if (typeof dns.setDefaultResultOrder === 'function') {
      dns.setDefaultResultOrder('ipv4first');
    }
  } catch {
    // Best-effort only
  }
}

function decodeJwtPayload(token) {
  if (!token || typeof token !== 'string') return {};
  const parts = token.split('.');
  if (parts.length < 2) return {};
  try {
    let b64 = parts[1].replace(/-/g, '+').replace(/_/g, '/');
    const pad = b64.length % 4;
    if (pad) b64 += '='.repeat(4 - pad);
    const parsed = JSON.parse(Buffer.from(b64, 'base64').toString('utf8'));
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
}

function isJwtExpired(token, skewSeconds = 30) {
  const claims = decodeJwtPayload(token);
  const exp = Number(claims.exp);
  if (!Number.isFinite(exp) || exp <= 0) return false;
  return (Date.now() / 1000) >= (exp - skewSeconds);
}

function isRequestTokenJwt(token) {
  const claims = decodeJwtPayload(token);
  if (!claims || Object.keys(claims).length === 0) return false;
  if ('RedirectServer' in claims) return false;
  if ('State' in claims) return true;
  const iat = Number(claims.iat);
  const exp = Number(claims.exp);
  if (Number.isFinite(iat) && Number.isFinite(exp)) {
    return (exp - iat) > 0 && (exp - iat) <= 7200;
  }
  return false;
}

function loadCachedAccessToken(requestToken = '', expectedClientCode = '') {
  if (!fs.existsSync(SESSION_CACHE_FILE)) return null;
  try {
    const data = JSON.parse(fs.readFileSync(SESSION_CACHE_FILE, 'utf8'));
    const accessToken = String(data?.access_token || '').trim();
    const clientCode = String(data?.client_code || '').trim();
    if (!accessToken || isJwtExpired(accessToken)) return null;
    if (requestToken) {
      const reqHash = crypto.createHash('sha256').update(requestToken, 'utf8').digest('hex');
      if (data?.request_token_sha256 !== reqHash) return null;
    } else if (expectedClientCode && clientCode && clientCode !== expectedClientCode) {
      return null;
    }
    return { accessToken, clientCode };
  } catch {
    return null;
  }
}

function saveCachedAccessToken(requestToken, accessToken, clientCode) {
  if (!requestToken || !accessToken) return;
  try {
    const reqHash = crypto.createHash('sha256').update(requestToken, 'utf8').digest('hex');
    fs.mkdirSync(CONFIG.dataDir, { recursive: true });
    const tmp = `${SESSION_CACHE_FILE}.tmp`;
    fs.writeFileSync(
      tmp,
      JSON.stringify({
        request_token_sha256: reqHash,
        access_token: accessToken,
        client_code: clientCode || '',
        saved_at: new Date().toISOString(),
      }),
      { encoding: 'utf8', mode: 0o600 }
    );
    fs.renameSync(tmp, SESSION_CACHE_FILE);
    try {
      fs.chmodSync(SESSION_CACHE_FILE, 0o600);
    } catch {
      // Windows does not support POSIX chmod bits
    }
  } catch {
    // Non-fatal cache write failure
  }
}

async function exchangeRequestToken(creds, requestToken, fetchImpl = globalThis.fetch) {
  const cached = loadCachedAccessToken(requestToken);
  if (cached) return cached;

  const userKey = String(creds.user_key || creds.userKey || '').trim();
  const encKey = String(creds.encryption_key || creds.encryptionKey || '').trim();
  const userId = String(creds.user_id || creds.userId || '').trim();
  if (!userKey || !encKey || !userId) {
    throw new Error('5paisa RequestToken exchange requires user_key, encryption_key, and user_id.');
  }
  if (typeof fetchImpl !== 'function') {
    throw new Error('Global fetch is unavailable for 5paisa GetAccessToken exchange.');
  }

  const resp = await fetchImpl(DEFAULT_ACCESS_TOKEN_URL, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      head: { Key: userKey },
      body: {
        RequestToken: requestToken,
        EncryKey: encKey,
        UserId: userId,
      },
    }),
  });
  if (!resp.ok) {
    const txt = await resp.text().catch(() => '');
    throw new Error(`5paisa GetAccessToken HTTP ${resp.status}: ${txt.slice(0, 140)}`);
  }
  const data = await resp.json();
  const body = data?.body && typeof data.body === 'object' ? data.body : {};
  const accessToken = String(body.AccessToken || '').trim();
  const clientCode = String(body.ClientCode || creds.client_code || creds.clientCode || '').trim();
  const status = body.Status;
  if ((status !== undefined && status !== null && String(status) !== '0') || !accessToken) {
    throw new Error(`5paisa GetAccessToken failed (Status=${status}, Message=${body.Message || 'empty token'})`);
  }
  saveCachedAccessToken(requestToken, accessToken, clientCode);
  return { accessToken, clientCode };
}

async function resolve5PaisaWsAccessToken(creds, { fetchImpl = globalThis.fetch } = {}) {
  if (!creds || typeof creds !== 'object') {
    return { ok: false, error: '5paisa credentials are not configured.' };
  }
  const clientCode = String(creds.client_code || creds.clientCode || '').trim();
  const rawAccess = String(creds.access_token || creds.accessToken || '').trim();
  const rawResp = String(creds.response_token || creds.responseToken || '').trim();

  // Candidate tokens in priority order
  const candidates = [rawAccess, rawResp].filter(Boolean);
  let lastErr = null;

  for (const tok of candidates) {
    if (isJwtExpired(tok)) {
      lastErr = '5paisa token expired (refresh daily token in .env or My Broker).';
      continue;
    }
    if (!isRequestTokenJwt(tok)) {
      const claims = decodeJwtPayload(tok);
      const resolvedClient = clientCode || String(claims.ClientCode || claims.clientcode || '').trim();
      if (!resolvedClient) {
        lastErr = '5paisa client_code is missing.';
        continue;
      }
      return { ok: true, accessToken: tok, clientCode: resolvedClient, source: 'access_token' };
    }
    try {
      const exchanged = await exchangeRequestToken(creds, tok, fetchImpl);
      const resolvedClient = exchanged.clientCode || clientCode;
      if (!resolvedClient) {
        lastErr = '5paisa client_code is missing after token exchange.';
        continue;
      }
      return { ok: true, accessToken: exchanged.accessToken, clientCode: resolvedClient, source: 'request_token_exchanged' };
    } catch (err) {
      lastErr = err.message;
    }
  }

  // Fallback to freshly cached daily AccessToken (e.g. written by Python TOTP/OAuth login)
  const cached = loadCachedAccessToken('', clientCode);
  if (cached && cached.accessToken && (cached.clientCode || clientCode)) {
    return {
      ok: true,
      accessToken: cached.accessToken,
      clientCode: cached.clientCode || clientCode,
      source: 'session_cache',
    };
  }

  return {
    ok: false,
    error: lastErr || 'No active 5paisa AccessToken found for WebSocket feed (save a fresh daily token or test connection).',
  };
}

function subKey(item) {
  const exch = String(item?.Exch || item?.exch || 'N').toUpperCase();
  const exchType = String(item?.ExchType || item?.exchType || 'C').toUpperCase();
  const scripCode = Number(item?.ScripCode ?? item?.scripCode ?? item?.token);
  if (!Number.isFinite(scripCode) || scripCode <= 0) return null;
  return `${exch}:${exchType}:${Math.trunc(scripCode)}`;
}

function normalizeSubItem(item) {
  const key = subKey(item);
  if (!key) return null;
  const [Exch, ExchType, scStr] = key.split(':');
  return { Exch, ExchType, ScripCode: Number(scStr), _key: key };
}

function normalizeTick(raw) {
  if (!raw || typeof raw !== 'object') return null;
  const token = Number(raw.Token ?? raw.ScripCode ?? raw.token);
  const ltp = Number(raw.LastRate ?? raw.LTP ?? raw.ltp);
  if (!Number.isFinite(token) || token <= 0 || !Number.isFinite(ltp) || ltp <= 0) {
    return null;
  }
  const exch = String(raw.Exch || raw.exch || 'N').toUpperCase();
  const exchType = String(raw.ExchType || raw.exchType || (SYMBOL_BY_TOKEN[token] ? 'C' : 'D')).toUpperCase();
  const nowMs = Date.now();
  const numOrNull = (v) => {
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  };
  return {
    exch,
    exchType,
    token: Math.trunc(token),
    symbol: SYMBOL_BY_TOKEN[Math.trunc(token)] || null,
    ltp,
    high: numOrNull(raw.High),
    low: numOrNull(raw.Low),
    open: numOrNull(raw.OpenRate ?? raw.Open),
    prevClose: numOrNull(raw.PClose),
    bid: numOrNull(raw.BidRate),
    ask: numOrNull(raw.OffRate ?? raw.AskRate),
    bidSize: numOrNull(raw.BidQty ?? raw.BidSize ?? raw.bidQty),
    askSize: numOrNull(raw.OffQty ?? raw.AskQty ?? raw.AskSize ?? raw.offQty),
    lastQty: numOrNull(raw.LastQty ?? raw.lastQty),
    totalBidQty: numOrNull(raw.TBidQ ?? raw.TotalBidQty ?? raw.totalBidQty),
    totalAskQty: numOrNull(raw.TOffQ ?? raw.TotalAskQty ?? raw.TotalOffQty ?? raw.totalAskQty),
    chgPct: numOrNull(raw.ChgPcnt),
    volume: numOrNull(raw.TotalQty ?? raw.Volume),
    tickDt: raw.TickDt || null,
    receivedAtMs: nowMs,
    receivedAt: new Date(nowMs).toISOString(),
  };
}

class FivePaisaWsFeed extends EventEmitter {
  constructor() {
    super();
    this.on('error', (err) => {
      console.error('[5paisa-ws] WebSocket transport error:', err?.message || err);
    });
    this.ws = null;
    this.running = false;
    this.connecting = false;
    this.connected = false;
    this.creds = null;
    this.clientCode = '';
    this.wsUrlOverride = null;
    this.WebSocketImpl = null;
    this.fetchImpl = globalThis.fetch;
    this.desiredSubs = new Map(); // key -> { Exch, ExchType, ScripCode }
    this.activeSubs = new Set();  // keys sent over current open socket
    this.latestTicks = new Map(); // token (int) -> normalized tick
    this.reconnectAttempt = 0;
    this.reconnectTimer = null;
    this.connectedAt = null;
    this.lastTickAt = null;
    this.lastError = null;
    this.tickCount = 0;
    this.tokenSource = null;
  }

  async start(creds, { wsUrl = null, WebSocketImpl = null, fetchImpl = globalThis.fetch } = {}) {
    if (!CONFIG.fivePaisaWsEnabled && !wsUrl) {
      this.lastError = 'Disabled by FIVEPAISA_WS_ENABLED=false';
      return { ok: false, error: this.lastError };
    }
    const WsCtor = WebSocketImpl || globalThis.WebSocket;
    if (typeof WsCtor !== 'function') {
      this.lastError = 'Native WebSocket is unavailable in this Node.js runtime (requires Node 22+).';
      return { ok: false, error: this.lastError };
    }

    this.creds = creds || this.creds;
    this.wsUrlOverride = wsUrl || null;
    this.WebSocketImpl = WsCtor;
    this.fetchImpl = fetchImpl || globalThis.fetch;
    this.running = true;
    this.reconnectAttempt = 0;
    this._clearReconnectTimer();

    return this._connect();
  }

  async reconnect(creds, opts = {}) {
    this._closeSocket();
    return this.start(creds || this.creds, {
      wsUrl: opts.wsUrl ?? this.wsUrlOverride,
      WebSocketImpl: opts.WebSocketImpl ?? this.WebSocketImpl,
      fetchImpl: opts.fetchImpl ?? this.fetchImpl,
    });
  }

  stop() {
    this.running = false;
    this._clearReconnectTimer();
    this._closeSocket();
    this.connected = false;
    this.connecting = false;
    this.activeSubs.clear();
  }

  _clearReconnectTimer() {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  _closeSocket() {
    const sock = this.ws;
    this.ws = null;
    if (!sock) return;
    try {
      sock.onopen = null;
      sock.onmessage = null;
      sock.onerror = null;
      sock.onclose = null;
      if (sock.readyState === 0 || sock.readyState === 1) {
        sock.close();
      }
    } catch {
      // Ignore close errors during teardown
    }
  }

  async _connect() {
    if (!this.running) return { ok: false, error: 'Feed stopped.' };
    if (this.connecting) return { ok: true, status: 'connecting' };
    this.connecting = true;

    let accessToken = '';
    let clientCode = '';

    if (this.wsUrlOverride) {
      accessToken = String(this.creds?.access_token || 'test-token');
      clientCode = String(this.creds?.client_code || 'TESTCLIENT');
      this.tokenSource = 'override';
    } else {
      const resolved = await resolve5PaisaWsAccessToken(this.creds, { fetchImpl: this.fetchImpl });
      if (!resolved.ok) {
        this.connecting = false;
        this.connected = false;
        this.lastError = resolved.error;
        this.tokenSource = null;
        return { ok: false, error: resolved.error };
      }
      accessToken = resolved.accessToken;
      clientCode = resolved.clientCode;
      this.tokenSource = resolved.source;
    }

    this.clientCode = clientCode;
    const wsUrl = this.wsUrlOverride
      ? this.wsUrlOverride
      : `${DEFAULT_WS_BASE_URL}?Value1=${encodeURIComponent(accessToken)}|${encodeURIComponent(clientCode)}`;

    this._closeSocket();
    this.activeSubs.clear();

    try {
      const WsCtor = this.WebSocketImpl || globalThis.WebSocket;
      const sock = new WsCtor(wsUrl);
      this.ws = sock;

      sock.onopen = () => {
        if (this.ws !== sock) return;
        this.connecting = false;
        this.connected = true;
        this.reconnectAttempt = 0;
        this.connectedAt = new Date().toISOString();
        this.lastError = null;
        this._flushSubscriptions();
        this.emit('connected', { connectedAt: this.connectedAt, subscribedCount: this.activeSubs.size });
      };

      sock.onmessage = (event) => {
        if (this.ws !== sock) return;
        this._handleRawMessage(event?.data);
      };

      sock.onerror = (event) => {
        if (this.ws !== sock) return;
        const msg = event?.message || event?.error?.message || '5paisa WebSocket transport error';
        this.lastError = String(msg);
        this.emit('error', new Error(this.lastError));
      };

      sock.onclose = (event) => {
        if (this.ws !== sock) return;
        const wasConnected = this.connected;
        this.ws = null;
        this.connecting = false;
        this.connected = false;
        this.activeSubs.clear();
        if (event?.reason) {
          this.lastError = `Closed (${event.code}): ${event.reason}`;
        } else if (event?.code && event.code !== 1000) {
          this.lastError = `WebSocket closed (code ${event.code})`;
        }
        if (wasConnected) {
          this.emit('disconnected', { code: event?.code || null, reason: event?.reason || '' });
        }
        if (this.running) {
          this._scheduleReconnect();
        }
      };

      return { ok: true, status: 'connecting' };
    } catch (err) {
      this.connecting = false;
      this.connected = false;
      this.lastError = err.message;
      if (this.running) {
        this._scheduleReconnect();
      }
      return { ok: false, error: err.message };
    }
  }

  _scheduleReconnect() {
    if (!this.running || this.reconnectTimer) return;
    const idx = Math.min(this.reconnectAttempt, RECONNECT_DELAYS_MS.length - 1);
    const delayMs = RECONNECT_DELAYS_MS[idx];
    this.reconnectAttempt += 1;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (!this.running) return;
      this._connect().catch((err) => {
        this.lastError = err.message;
      });
    }, delayMs);
    this.reconnectTimer.unref?.();
  }

  _handleRawMessage(rawData) {
    let text = '';
    if (typeof rawData === 'string') {
      text = rawData;
    } else if (Buffer.isBuffer(rawData)) {
      text = rawData.toString('utf8');
    } else if (rawData instanceof ArrayBuffer) {
      text = Buffer.from(rawData).toString('utf8');
    } else if (ArrayBuffer.isView(rawData)) {
      text = Buffer.from(rawData.buffer, rawData.byteOffset, rawData.byteLength).toString('utf8');
    } else {
      return;
    }

    const trimmed = text.trim();
    if (!trimmed || trimmed === 'pong' || trimmed === 'heartbeat') return;

    let parsed = null;
    try {
      parsed = JSON.parse(trimmed);
    } catch {
      return;
    }

    const items = Array.isArray(parsed)
      ? parsed
      : (Array.isArray(parsed?.Data) ? parsed.Data : [parsed]);

    for (const rawItem of items) {
      const tick = normalizeTick(rawItem);
      if (!tick) continue;
      this.latestTicks.set(tick.token, tick);
      this.tickCount += 1;
      this.lastTickAt = tick.receivedAt;
      this.emit('tick', tick);
    }
  }

  setSubscriptions(items = []) {
    const nextDesired = new Map();
    for (const raw of items) {
      const norm = normalizeSubItem(raw);
      if (!norm) continue;
      nextDesired.set(norm._key, {
        Exch: norm.Exch,
        ExchType: norm.ExchType,
        ScripCode: norm.ScripCode,
      });
    }
    this.desiredSubs = nextDesired;
    if (this.connected && this.ws && this.ws.readyState === 1) {
      this._flushSubscriptions();
    }
  }

  _flushSubscriptions() {
    if (!this.ws || this.ws.readyState !== 1) return;

    const toSubscribe = [];
    for (const [key, item] of this.desiredSubs.entries()) {
      if (!this.activeSubs.has(key)) {
        toSubscribe.push(item);
        this.activeSubs.add(key);
      }
    }

    const toUnsubscribe = [];
    for (const key of Array.from(this.activeSubs)) {
      if (!this.desiredSubs.has(key)) {
        const [Exch, ExchType, scStr] = key.split(':');
        toUnsubscribe.push({ Exch, ExchType, ScripCode: Number(scStr) });
        this.activeSubs.delete(key);
      }
    }

    if (toUnsubscribe.length > 0) {
      this._sendFrame('Unsubscribe', toUnsubscribe);
    }
    if (toSubscribe.length > 0) {
      this._sendFrame('Subscribe', toSubscribe);
    }
  }

  _sendFrame(operation, marketFeedData) {
    if (!this.ws || this.ws.readyState !== 1 || !marketFeedData.length) return;
    const payload = {
      Method: 'MarketFeedV3',
      Operation: operation,
      ClientCode: this.clientCode || '',
      MarketFeedData: marketFeedData,
    };
    try {
      this.ws.send(JSON.stringify(payload));
    } catch (err) {
      this.lastError = `WS ${operation} send failed: ${err.message}`;
    }
  }

  getLatestTick(token, maxAgeMs = 15000) {
    const tokNum = Number(token);
    if (!Number.isFinite(tokNum) || tokNum <= 0) return null;
    const tick = this.latestTicks.get(Math.trunc(tokNum));
    if (!tick) return null;
    if (maxAgeMs > 0 && (Date.now() - tick.receivedAtMs) > maxAgeMs) {
      return null;
    }
    return tick;
  }

  getSpotTick(symbol, maxAgeMs = 15000) {
    const clean = String(symbol || '').toUpperCase().trim();
    const entry = KNOWN_INDEX_SCRIPS[clean];
    if (!entry) return null;
    return this.getLatestTick(entry.ScripCode, maxAgeMs);
  }

  getStatus() {
    const spotTicks = {};
    for (const [tokenStr, sym] of Object.entries(SYMBOL_BY_TOKEN)) {
      const t = this.latestTicks.get(Number(tokenStr));
      if (t) {
        spotTicks[sym] = {
          ltp: t.ltp,
          chgPct: t.chgPct,
          receivedAt: t.receivedAt,
          ageMs: Math.max(0, Date.now() - t.receivedAtMs),
        };
      }
    }
    return {
      enabled: CONFIG.fivePaisaWsEnabled,
      running: this.running,
      connected: this.connected,
      connecting: this.connecting,
      connectedAt: this.connectedAt,
      lastTickAt: this.lastTickAt,
      tickCount: this.tickCount,
      subscribedCount: this.activeSubs.size,
      desiredCount: this.desiredSubs.size,
      subscribedTokens: Array.from(this.desiredSubs.values()).map((s) => `${s.Exch}:${s.ExchType}:${s.ScripCode}`),
      tokenSource: this.tokenSource,
      lastError: this.lastError,
      spotTicks,
    };
  }
}

const fivePaisaWsFeed = new FivePaisaWsFeed();

module.exports = {
  KNOWN_INDEX_SCRIPS,
  SYMBOL_BY_TOKEN,
  decodeJwtPayload,
  isJwtExpired,
  isRequestTokenJwt,
  resolve5PaisaWsAccessToken,
  FivePaisaWsFeed,
  fivePaisaWsFeed,
};
