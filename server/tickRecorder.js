const fs = require('fs');
const path = require('path');
const { CONFIG } = require('./config');

const TICKS_ROOT = path.join(CONFIG.dataDir, 'ticks');
const CSV_HEADER = 'ts_iso,ts_ms,exch,exch_type,token,symbol,ltp,bid,ask,volume,chg_pct,tick_dt\n';
const FLUSH_INTERVAL_MS = 1000;
const FLUSH_BATCH_SIZE = 50;
const MAX_QUEUED_LINES = 10000;

function getIstDateKey(ms = Date.now()) {
  return new Intl.DateTimeFormat('en-CA', { timeZone: 'Asia/Kolkata' }).format(new Date(ms));
}

function sanitizeSegment(raw, fallback = 'unknown') {
  const cleaned = String(raw || '')
    .trim()
    .replace(/[^A-Za-z0-9._-]/g, '_')
    .replace(/\.{2,}/g, '_')
    .slice(0, 64);
  return cleaned || fallback;
}

function symbolFileKey(tick) {
  if (tick.symbol) {
    return sanitizeSegment(String(tick.symbol).replace(/^\^/, ''), 'IDX');
  }
  return sanitizeSegment(`${tick.exch || 'N'}_${tick.exchType || 'D'}_${tick.token || 0}`, 'OPT');
}

function csvCell(v) {
  if (v === null || v === undefined) return '';
  const s = String(v);
  if (/[",\n\r]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

function formatTickCsvRow(tick, nowMs) {
  const tsIso = tick.receivedAt || new Date(nowMs).toISOString();
  const tsMs = Date.parse(tsIso) || nowMs;
  const label = tick.symbol || `${tick.exch || 'N'}:${tick.exchType || 'D'}:${tick.token}`;
  return [
    tsIso,
    tsMs,
    tick.exch || 'N',
    tick.exchType || 'D',
    tick.token ?? '',
    label,
    tick.ltp ?? '',
    tick.bid ?? '',
    tick.ask ?? '',
    tick.volume ?? '',
    tick.chgPct ?? '',
    tick.tickDt ?? '',
  ].map(csvCell).join(',') + '\n';
}

class TickRecorder {
  constructor() {
    this.enabled = false;
    this.autoStarted = false;
    this.autoReason = null;
    this.dedupe = true;
    this.buffers = new Map(); // filePath -> string[]
    this.lastSigByToken = new Map(); // token -> "ltp|bid|ask|vol"
    this.sessionTickCount = 0;
    this.droppedCount = 0;
    this.bufferedLines = 0;
    this.lastWrittenAt = null;
    this.lastError = null;
    this.flushTimer = null;
    this.flushing = false;
  }

  ensureTimer() {
    if (this.flushTimer) return;
    this.flushTimer = setInterval(() => {
      this.flush().catch((err) => {
        this.lastError = err.message;
      });
    }, FLUSH_INTERVAL_MS);
    this.flushTimer.unref?.();
  }

  stopTimer() {
    if (this.flushTimer) {
      clearInterval(this.flushTimer);
      this.flushTimer = null;
    }
  }

  start({ auto = false, reason = null } = {}) {
    this.enabled = true;
    this.autoStarted = Boolean(auto);
    this.autoReason = reason || (auto ? 'auto_5paisa_live' : 'manual');
    this.lastError = null;
    this.ensureTimer();
    return this.getStatus();
  }

  async stop() {
    this.enabled = false;
    this.autoStarted = false;
    this.autoReason = null;
    await this.flush();
    this.stopTimer();
    return this.getStatus();
  }

  markSourceSelected(source) {
    const clean = String(source || '').trim().toLowerCase();
    if (clean === '5paisa' && !this.enabled) {
      return this.start({ auto: true, reason: 'auto_5paisa_live' });
    }
    return this.getStatus();
  }

  recordTick(tick) {
    if (!this.enabled || !tick || !Number.isFinite(Number(tick.ltp)) || Number(tick.ltp) <= 0) return false;
    if (this.bufferedLines >= MAX_QUEUED_LINES) {
      this.droppedCount += 1;
      return false;
    }
    if (this.dedupe && tick.token !== undefined) {
      const sig = `${tick.ltp}|${tick.bid ?? ''}|${tick.ask ?? ''}|${tick.volume ?? ''}`;
      if (this.lastSigByToken.get(tick.token) === sig) return false;
      this.lastSigByToken.set(tick.token, sig);
    }

    const nowMs = Date.now();
    const dateKey = getIstDateKey(nowMs);
    const fname = `${symbolFileKey(tick)}.csv`;
    const filePath = path.join(TICKS_ROOT, dateKey, fname);
    const row = formatTickCsvRow(tick, nowMs);

    let list = this.buffers.get(filePath);
    if (!list) {
      list = [];
      this.buffers.set(filePath, list);
    }
    list.push(row);
    this.bufferedLines += 1;
    this.sessionTickCount += 1;
    this.lastWrittenAt = tick.receivedAt || new Date(nowMs).toISOString();

    if (this.bufferedLines >= FLUSH_BATCH_SIZE) {
      this.flush().catch((err) => {
        this.lastError = err.message;
      });
    }
    return true;
  }

  async flush() {
    if (this.flushing || this.buffers.size === 0) return;
    this.flushing = true;
    const pending = Array.from(this.buffers.entries());
    this.buffers.clear();
    this.bufferedLines = 0;

    try {
      for (const [filePath, lines] of pending) {
        if (!lines.length) continue;
        const dir = path.dirname(filePath);
        await fs.promises.mkdir(dir, { recursive: true });
        let needsHeader = false;
        try {
          const st = await fs.promises.stat(filePath);
          needsHeader = st.size === 0;
        } catch {
          needsHeader = true;
        }
        const chunk = (needsHeader ? CSV_HEADER : '') + lines.join('');
        await fs.promises.appendFile(filePath, chunk, 'utf8');
      }
      this.lastError = null;
    } catch (err) {
      this.lastError = err.message;
    } finally {
      this.flushing = false;
    }
  }

  resolveSafeTickPath(dateKey, filename) {
    const safeDate = sanitizeSegment(dateKey, '');
    const safeFile = sanitizeSegment(filename, '');
    if (!/^\d{4}-\d{2}-\d{2}$/.test(safeDate) || !/\.csv$/i.test(safeFile)) {
      throw new Error('Invalid tick file identifier.');
    }
    const resolved = path.resolve(TICKS_ROOT, safeDate, safeFile);
    const rootResolved = path.resolve(TICKS_ROOT) + path.sep;
    if (!resolved.startsWith(rootResolved)) {
      throw new Error('Forbidden tick file path.');
    }
    if (!fs.existsSync(resolved)) {
      throw new Error('Tick file not found.');
    }
    return { resolved, date: safeDate, file: safeFile };
  }

  listFiles(limit = 100) {
    if (!fs.existsSync(TICKS_ROOT)) return [];
    const results = [];
    const dates = fs.readdirSync(TICKS_ROOT)
      .filter((d) => /^\d{4}-\d{2}-\d{2}$/.test(d))
      .sort()
      .reverse();
    for (const dateKey of dates) {
      const dir = path.join(TICKS_ROOT, dateKey);
      let entries = [];
      try { entries = fs.readdirSync(dir); } catch { continue; }
      for (const file of entries.filter((f) => f.endsWith('.csv')).sort()) {
        const full = path.join(dir, file);
        try {
          const st = fs.statSync(full);
          // Fast line-count estimate (~85 bytes/row) to keep listing O(1)
          const estTicks = Math.max(0, Math.round(Math.max(0, st.size - CSV_HEADER.length) / 88));
          results.push({
            date: dateKey,
            file,
            symbol: file.replace(/\.csv$/i, ''),
            bytes: st.size,
            estTicks,
            updatedAt: st.mtime.toISOString(),
          });
        } catch { /* skip unreadable */ }
        if (results.length >= limit) return results;
      }
    }
    return results;
  }

  async generateSampleFile({ symbol = 'NSEI_DEMO', ticks = 420 } = {}) {
    const cleanSym = sanitizeSegment(symbol, 'NSEI_DEMO');
    const n = Math.max(120, Math.min(2000, Number(ticks) || 420));
    const nowMs = Date.now();
    const dateKey = getIstDateKey(nowMs);
    const dir = path.join(TICKS_ROOT, dateKey);
    await fs.promises.mkdir(dir, { recursive: true });
    const file = `${cleanSym}.csv`;
    const filePath = path.join(dir, file);

    // Deterministic pseudo-random multi-regime tick path: Calm -> Trend Up -> High-Vol Shock -> Pullback
    let seed = 20261231;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    const gauss = () => {
      const u1 = Math.max(1e-7, rand());
      const u2 = rand();
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    };

    let px = 25200.0;
    let vol = 100000;
    const startMs = nowMs - n * 5000; // 5s ticks
    const rows = [CSV_HEADER];
    for (let i = 0; i < n; i++) {
      const frac = i / n;
      let drift = 0.0;
      let sigma = 0.00018;
      if (frac < 0.28) { drift = 0.0; sigma = 0.00014; }            // Calm range
      else if (frac < 0.58) { drift = 0.00012; sigma = 0.00024; }   // Bull trend
      else if (frac < 0.78) { drift = -0.00006; sigma = 0.00055; }  // High-vol shock
      else { drift = 0.00005; sigma = 0.00022; }                    // Recovery
      px = Math.max(100, px * Math.exp(drift + sigma * gauss()));
      vol += Math.floor(50 + rand() * 450);
      const tMs = startMs + i * 5000;
      const spread = 0.5 + rand() * 1.5;
      rows.push(formatTickCsvRow({
        exch: 'N',
        exchType: 'C',
        token: 999920000,
        symbol: cleanSym,
        ltp: Number(px.toFixed(2)),
        bid: Number((px - spread * 0.5).toFixed(2)),
        ask: Number((px + spread * 0.5).toFixed(2)),
        volume: vol,
        chgPct: Number((((px - 25200) / 25200) * 100).toFixed(3)),
        receivedAt: new Date(tMs).toISOString(),
      }, tMs));
    }
    await fs.promises.writeFile(filePath, rows.join(''), 'utf8');
    return { date: dateKey, file, symbol: cleanSym, ticks: n, path: filePath, synthetic: true };
  }

  getStatus() {
    return {
      enabled: Boolean(this.enabled),
      autoStarted: Boolean(this.autoStarted),
      autoReason: this.autoReason,
      dedupe: Boolean(this.dedupe),
      sessionTickCount: this.sessionTickCount,
      bufferedLines: this.bufferedLines,
      droppedCount: this.droppedCount,
      lastWrittenAt: this.lastWrittenAt,
      lastError: this.lastError,
      storageDir: 'data/ticks',
    };
  }
}

const tickRecorder = new TickRecorder();

module.exports = {
  TickRecorder,
  tickRecorder,
  TICKS_ROOT,
  sanitizeSegment,
};
