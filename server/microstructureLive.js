/**
 * O(1) real-time microstructure state tracker & entry gate for live trading.
 *
 * Implements online recursive updates matching `engine/microstructure_acd_hawkes.py`:
 *   - Lee-Ready aggressor side inference (quote rule -> tick rule -> carry)
 *   - ACD(1,1) normalized duration ratio psi_i (low = bursty, high = dead chop)
 *   - Univariate exponential Hawkes intensity lambda(t) & excitation ratio
 *   - Bivariate exponential Hawkes (buy/sell) intensities, spectral radius rho(B), flow imbalance
 *   - Competing-risks Weibull-PH direction odds P(up | OBI, spread, recent_vol)
 *
 * Auto-loads offline-calibrated parameters if `data/microstructure/params.json` or
 * `microstructure_out/summary.json` exists; otherwise uses conservative defaults.
 */

const fs = require('fs');
const path = require('path');
const { CONFIG } = require('./config');

const DEFAULT_PARAMS = {
  source: 'default_priors',
  acd: { omega: 0.08, alpha: 0.12, beta: 0.80 },
  uni: { mu: 0.60, alpha: 0.72, beta: 1.80 },
  biv: {
    muBuy: 0.32,
    muSell: 0.30,
    aBB: 0.65,
    aBS: 0.15,
    aSB: 0.15,
    aSS: 0.65,
    bBB: 1.70,
    bBS: 1.50,
    bSB: 1.50,
    bSS: 1.70,
  },
  cr: {
    b0Up: -0.35,
    bObiUp: 0.90,
    bSpreadUp: -0.25,
    bVolUp: 0.20,
    b0Down: -0.35,
    bObiDown: -0.90,
    bSpreadDown: -0.25,
    bVolDown: 0.20,
  },
  thresholds: {
    warmupTicks: 25,
    chopPsiHigh: 2.2,
    chopUniRatioLow: 1.15,
    conflictFlowImb: 0.25,
    conflictPUpBear: 0.40,
    conflictPUpBull: 0.60,
    staleMs: 60_000,
  },
};

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function spectralRadius2x2(b00, b01, b10, b11) {
  const disc = (b00 - b11) * (b00 - b11) + 4 * b01 * b10;
  return 0.5 * ((b00 + b11) + Math.sqrt(Math.max(0, disc)));
}

function parseSummaryJson(parsed) {
  const models = Array.isArray(parsed?.models) ? parsed.models : [];
  const byName = (frag) => models.find((m) => String(m?.name || '').toLowerCase().includes(frag))?.params || null;
  const out = structuredClone(DEFAULT_PARAMS);
  let loadedAny = false;

  const wacd = byName('acd(1,1) weibull');
  if (wacd && Number(wacd.omega) > 0 && (Number(wacd.alpha) + Number(wacd.beta)) < 0.999) {
    out.acd = { omega: Number(wacd.omega), alpha: Number(wacd.alpha), beta: Number(wacd.beta) };
    loadedAny = true;
  }
  const uni = byName('univariate hawkes');
  if (uni && Number(uni.mu) > 0 && Number(uni.beta) > 0 && Number(uni.alpha) / Number(uni.beta) < 0.999) {
    out.uni = { mu: Number(uni.mu), alpha: Number(uni.alpha), beta: Number(uni.beta) };
    loadedAny = true;
  }
  const biv = byName('bivariate hawkes');
  if (biv && Number(biv.mu_buy) > 0 && Number(biv.mu_sell) > 0) {
    const rho = spectralRadius2x2(
      Number(biv.alpha_bb) / Math.max(1e-6, Number(biv.beta_bb)),
      Number(biv.alpha_bs) / Math.max(1e-6, Number(biv.beta_bs)),
      Number(biv.alpha_sb) / Math.max(1e-6, Number(biv.beta_sb)),
      Number(biv.alpha_ss) / Math.max(1e-6, Number(biv.beta_ss)),
    );
    if (Number.isFinite(rho) && rho < 0.999) {
      out.biv = {
        muBuy: Number(biv.mu_buy),
        muSell: Number(biv.mu_sell),
        aBB: Number(biv.alpha_bb),
        aBS: Number(biv.alpha_bs),
        aSB: Number(biv.alpha_sb),
        aSS: Number(biv.alpha_ss),
        bBB: Number(biv.beta_bb),
        bBS: Number(biv.beta_bs),
        bSB: Number(biv.beta_sb),
        bSS: Number(biv.beta_ss),
      };
      loadedAny = true;
    }
  }
  const cr = byName('competing risks');
  if (cr && Number.isFinite(Number(cr.b0_up)) && Number.isFinite(Number(cr.b0_down))) {
    out.cr = {
      b0Up: Number(cr.b0_up),
      bObiUp: Number(cr.b_obi_up ?? 0),
      bSpreadUp: Number(cr.b_spread_up ?? 0),
      bVolUp: Number(cr.b_vol_up ?? 0),
      b0Down: Number(cr.b0_down),
      bObiDown: Number(cr.b_obi_down ?? 0),
      bSpreadDown: Number(cr.b_spread_down ?? 0),
      bVolDown: Number(cr.b_vol_down ?? 0),
    };
    loadedAny = true;
  }
  if (!loadedAny) return null;
  out.source = 'calibrated_summary_json';
  return out;
}

function loadCalibratedParams(explicitPaths = null) {
  const candidates = explicitPaths || [
    path.join(CONFIG.dataDir, 'microstructure', 'params.json'),
    path.join(CONFIG.dataDir, 'microstructure', 'summary.json'),
    path.join(path.dirname(CONFIG.dataDir), 'microstructure_out', 'summary.json'),
  ];
  for (const fp of candidates) {
    try {
      if (!fs.existsSync(fp)) continue;
      const parsed = JSON.parse(fs.readFileSync(fp, 'utf8'));
      const fromSummary = parseSummaryJson(parsed);
      if (fromSummary) {
        return { ...fromSummary, sourcePath: fp };
      }
      if (parsed?.acd && parsed?.uni && parsed?.biv) {
        return {
          ...structuredClone(DEFAULT_PARAMS),
          ...parsed,
          thresholds: { ...DEFAULT_PARAMS.thresholds, ...(parsed.thresholds || {}) },
          source: 'calibrated_params_json',
          sourcePath: fp,
        };
      }
    } catch { /* ignore unreadable/invalid optional calibration file */ }
  }
  return structuredClone(DEFAULT_PARAMS);
}

class LiveMicrostructureEngine {
  constructor(opts = {}) {
    this.params = opts.params || loadCalibratedParams(opts.calibrationPaths || null);
    this.states = new Map(); // tokenKey -> state
    this.tokenBySymbol = new Map(); // normalized symbol -> tokenKey
    this.lastKey = null;
    this.maxTokens = 64;
  }

  reloadParams(calibrationPaths = null) {
    this.params = loadCalibratedParams(calibrationPaths);
    return this.getCalibrationInfo();
  }

  getCalibrationInfo() {
    const b = this.params.biv;
    const rho = spectralRadius2x2(
      b.aBB / Math.max(1e-6, b.bBB),
      b.aBS / Math.max(1e-6, b.bBS),
      b.aSB / Math.max(1e-6, b.bSB),
      b.aSS / Math.max(1e-6, b.bSS),
    );
    return {
      source: this.params.source || 'default_priors',
      sourcePath: this.params.sourcePath || null,
      spectralRadius: Number(rho.toFixed(4)),
      thresholds: this.params.thresholds,
    };
  }

  _newState(key, symbol, ltp, tsMs, vol) {
    return {
      key,
      symbol: symbol || key,
      ticks: 1,
      lastTsMs: tsMs,
      lastLtp: ltp,
      prevDistinctLtp: null,
      lastSide: 'buy',
      lastRule: 'carry',
      lastVol: vol,
      emaDtSec: 1.0,
      emaVolDelta: 100.0,
      psi: 1.0,
      rUni: 0.0,
      rBB: 0.0,
      rBS: 0.0,
      rSB: 0.0,
      rSS: 0.0,
      lambdaUni: this.params.uni.mu,
      lambdaBuy: this.params.biv.muBuy,
      lambdaSell: this.params.biv.muSell,
      obi: 0.0,
      hasRealDepth: false,
      spreadBps: 0.0,
      lastSize: 0.0,
      pUp: 0.5,
      flowImb: 0.0,
    };
  }

  _inferSide(ltp, bid, ask, prevDistinctLtp, lastSide) {
    if (Number.isFinite(bid) && Number.isFinite(ask) && bid > 0 && ask > bid) {
      const mid = 0.5 * (bid + ask);
      const tol = 1e-9 * Math.max(1, mid);
      if (ltp > mid + tol) return { side: 'buy', rule: 'quote' };
      if (ltp < mid - tol) return { side: 'sell', rule: 'quote' };
    }
    if (prevDistinctLtp !== null && Number.isFinite(prevDistinctLtp)) {
      if (ltp > prevDistinctLtp) return { side: 'buy', rule: 'tick' };
      if (ltp < prevDistinctLtp) return { side: 'sell', rule: 'tick' };
    }
    return { side: lastSide, rule: 'carry' };
  }

  onTick(tick) {
    if (!tick) return null;
    const ltp = Number(tick.ltp);
    if (!Number.isFinite(ltp) || ltp <= 0) return null;
    const tsMs = Number(tick.receivedAtMs) || Date.parse(tick.receivedAt || '') || Date.now();
    const sym = tick.symbol ? String(tick.symbol).trim().toUpperCase() : null;
    const tokenKey = (tick.token !== undefined && tick.token !== null && Number(tick.token) > 0)
      ? String(Math.trunc(Number(tick.token)))
      : (sym || 'DEFAULT');

    const bid = Number.isFinite(Number(tick.bid)) ? Number(tick.bid) : null;
    const ask = Number.isFinite(Number(tick.ask)) ? Number(tick.ask) : null;
    const vol = Number.isFinite(Number(tick.volume)) ? Number(tick.volume) : null;
    const lastQty = Number.isFinite(Number(tick.lastQty)) && Number(tick.lastQty) > 0 ? Number(tick.lastQty) : null;
    const bidSize = Number.isFinite(Number(tick.bidSize)) && Number(tick.bidSize) >= 0 ? Number(tick.bidSize) : null;
    const askSize = Number.isFinite(Number(tick.askSize)) && Number(tick.askSize) >= 0 ? Number(tick.askSize) : null;
    const totalBidQty = Number.isFinite(Number(tick.totalBidQty)) && Number(tick.totalBidQty) >= 0 ? Number(tick.totalBidQty) : null;
    const totalAskQty = Number.isFinite(Number(tick.totalAskQty)) && Number(tick.totalAskQty) >= 0 ? Number(tick.totalAskQty) : null;

    let st = this.states.get(tokenKey);
    if (!st) {
      if (this.states.size >= this.maxTokens) {
        const oldestKey = this.states.keys().next().value;
        if (oldestKey) this.states.delete(oldestKey);
      }
      st = this._newState(tokenKey, sym, ltp, tsMs, vol);
      this.states.set(tokenKey, st);
      if (sym) this.tokenBySymbol.set(sym, tokenKey);
      this.lastKey = tokenKey;
      return this.formatSnapshot(st);
    }

    const dtSec = clamp((tsMs - st.lastTsMs) / 1000.0, 0.001, 300.0);
    st.ticks += 1;
    st.lastTsMs = Math.max(st.lastTsMs, tsMs);
    if (sym) {
      st.symbol = sym;
      this.tokenBySymbol.set(sym, tokenKey);
    }

    // Incremental trade size (reconnect-reset safe)
    let deltaVol = 0;
    if (vol !== null && vol >= 0) {
      if (st.lastVol === null) deltaVol = 0;
      else if (vol >= st.lastVol) deltaVol = vol - st.lastVol;
      else deltaVol = vol;
      st.lastVol = vol;
    }
    const size = lastQty !== null ? lastQty : deltaVol;
    st.lastSize = size;
    if (size > 0) st.emaVolDelta = 0.95 * st.emaVolDelta + 0.05 * size;

    // Order book imbalance & spread
    if (bidSize !== null && askSize !== null && (bidSize + askSize) > 0) {
      st.obi = clamp((bidSize - askSize) / (bidSize + askSize), -1, 1);
      st.hasRealDepth = true;
    } else if (totalBidQty !== null && totalAskQty !== null && (totalBidQty + totalAskQty) > 0) {
      st.obi = clamp((totalBidQty - totalAskQty) / (totalBidQty + totalAskQty), -1, 1);
      st.hasRealDepth = true;
    } else {
      st.hasRealDepth = false;
    }
    if (bid !== null && ask !== null && bid > 0 && ask >= bid) {
      const mid = 0.5 * (bid + ask);
      st.spreadBps = mid > 0 ? ((ask - bid) / mid) * 10_000 : 0;
    }

    // Lee-Ready side inference
    const inferred = this._inferSide(ltp, bid, ask, st.prevDistinctLtp, st.lastSide);
    if (ltp !== st.lastLtp) st.prevDistinctLtp = st.lastLtp;
    st.lastLtp = ltp;
    st.lastSide = inferred.side;
    st.lastRule = inferred.rule;

    // Online ACD(1,1) normalized duration ratio
    st.emaDtSec = 0.97 * st.emaDtSec + 0.03 * dtSec;
    const xNorm = clamp(dtSec / Math.max(0.05, st.emaDtSec), 0.02, 10.0);
    const { omega, alpha, beta } = this.params.acd;
    st.psi = clamp(omega + alpha * xNorm + beta * st.psi, 0.1, 8.0);

    // Online Univariate Hawkes O(1) recursion
    const u = this.params.uni;
    st.rUni = st.rUni * Math.exp(-u.beta * dtSec);
    st.lambdaUni = u.mu + u.alpha * st.rUni;
    st.rUni += 1.0;

    // Online Bivariate Hawkes O(1) recursion (0 = buy, 1 = sell)
    const b = this.params.biv;
    st.rBB *= Math.exp(-b.bBB * dtSec);
    st.rBS *= Math.exp(-b.bBS * dtSec);
    st.rSB *= Math.exp(-b.bSB * dtSec);
    st.rSS *= Math.exp(-b.bSS * dtSec);
    st.lambdaBuy = b.muBuy + b.aBB * st.rBB + b.aBS * st.rBS;
    st.lambdaSell = b.muSell + b.aSB * st.rSB + b.aSS * st.rSS;
    if (inferred.side === 'buy') {
      st.rBB += 1.0;
      st.rSB += 1.0;
    } else {
      st.rBS += 1.0;
      st.rSS += 1.0;
    }
    const lamTot = st.lambdaBuy + st.lambdaSell;
    st.flowImb = lamTot > 1e-9 ? clamp((st.lambdaBuy - st.lambdaSell) / lamTot, -1, 1) : 0;

    // Online Competing-Risks directional probability P(up before down | OBI, spread, vol)
    const cr = this.params.cr;
    const spreadZ = clamp((st.spreadBps - 2.0) / 3.0, -3, 3);
    const volZ = st.emaVolDelta > 0 ? clamp(Math.log1p(size) - Math.log1p(st.emaVolDelta), -3, 3) : 0;
    // Use OBI directly when depth exists; otherwise blend flowImb as a soft order-flow proxy
    const obiProxy = st.hasRealDepth ? st.obi : clamp(st.flowImb * 0.65, -1, 1);
    const etaUp = clamp(cr.b0Up + cr.bObiUp * obiProxy + cr.bSpreadUp * spreadZ + cr.bVolUp * volZ, -12, 12);
    const etaDn = clamp(cr.b0Down + cr.bObiDown * obiProxy + cr.bSpreadDown * spreadZ + cr.bVolDown * volZ, -12, 12);
    const eUp = Math.exp(etaUp);
    const eDn = Math.exp(etaDn);
    st.pUp = (eUp + eDn) > 1e-12 ? eUp / (eUp + eDn) : 0.5;

    this.lastKey = tokenKey;
    return this.formatSnapshot(st);
  }

  _pickState({ token = null, symbol = null } = {}) {
    if (token !== null && token !== undefined && Number(token) > 0) {
      const st = this.states.get(String(Math.trunc(Number(token))));
      if (st && st.ticks >= 5) return st;
    }
    if (symbol) {
      const sym = String(symbol).trim().toUpperCase().replace(/^\^/, '');
      for (const candidate of [String(symbol).trim().toUpperCase(), sym, `^${sym}`]) {
        const k = this.tokenBySymbol.get(candidate);
        if (k && this.states.has(k)) return this.states.get(k);
      }
    }
    if (this.lastKey && this.states.has(this.lastKey)) return this.states.get(this.lastKey);
    return null;
  }

  formatSnapshot(st) {
    if (!st) return null;
    const b = this.params.biv;
    const rho = spectralRadius2x2(
      b.aBB / Math.max(1e-6, b.bBB),
      b.aBS / Math.max(1e-6, b.bBS),
      b.aSB / Math.max(1e-6, b.bSB),
      b.aSS / Math.max(1e-6, b.bSS),
    );
    const uniRatio = this.params.uni.mu > 0 ? st.lambdaUni / this.params.uni.mu : 1;
    const ageMs = Math.max(0, Date.now() - st.lastTsMs);
    return {
      key: st.key,
      symbol: st.symbol,
      ticks: st.ticks,
      ageMs,
      warmedUp: st.ticks >= this.params.thresholds.warmupTicks && ageMs <= this.params.thresholds.staleMs,
      side: st.lastSide,
      sideRule: st.lastRule,
      hasRealDepth: st.hasRealDepth,
      obi: Number(st.obi.toFixed(3)),
      spreadBps: Number(st.spreadBps.toFixed(2)),
      psiRatio: Number(st.psi.toFixed(3)),
      lambdaUni: Number(st.lambdaUni.toFixed(3)),
      uniRatio: Number(uniRatio.toFixed(3)),
      lambdaBuy: Number(st.lambdaBuy.toFixed(3)),
      lambdaSell: Number(st.lambdaSell.toFixed(3)),
      flowImb: Number(st.flowImb.toFixed(3)),
      pUp: Number(st.pUp.toFixed(3)),
      spectralRadius: Number(rho.toFixed(3)),
      calibrationSource: this.params.source || 'default_priors',
    };
  }

  evaluateEntryGate({ side, token = null, symbol = null, mode = 'shadow' } = {}) {
    const cleanMode = String(mode || 'shadow').toLowerCase() === 'filter' ? 'filter' : 'shadow';
    const cleanSide = String(side || '').toUpperCase() === 'PE' ? 'PE' : 'CE';
    const snap = this.formatSnapshot(this._pickState({ token, symbol }));
    const th = this.params.thresholds;

    if (!snap) {
      return {
        allowed: true,
        mode: cleanMode,
        warmedUp: false,
        reason: null,
        snapshot: null,
        summary: 'μ-flow warming up (no live ticks yet)',
      };
    }

    const summary = `μ-flow[${snap.symbol}] ψ=${snap.psiRatio.toFixed(2)} λ=${snap.lambdaUni.toFixed(2)} (${snap.uniRatio.toFixed(2)}x) flow=${snap.flowImb >= 0 ? '+' : ''}${snap.flowImb.toFixed(2)} P(up)=${Math.round(snap.pUp * 100)}% ρ=${snap.spectralRadius.toFixed(2)}`;

    if (!snap.warmedUp) {
      return {
        allowed: true,
        mode: cleanMode,
        warmedUp: false,
        reason: null,
        snapshot: snap,
        summary: `${summary} (warming ${snap.ticks}/${th.warmupTicks})`,
      };
    }

    let blockReason = null;
    if (snap.psiRatio > th.chopPsiHigh && snap.uniRatio < th.chopUniRatioLow) {
      blockReason = `ACD/Hawkes dead-chop filter: ψ=${snap.psiRatio.toFixed(2)} > ${th.chopPsiHigh} & λ=${snap.uniRatio.toFixed(2)}x < ${th.chopUniRatioLow}x`;
    } else if (cleanSide === 'CE' && snap.flowImb < -th.conflictFlowImb && snap.pUp < th.conflictPUpBear) {
      blockReason = `Hawkes/CR bearish conflict vs CE: flow=${snap.flowImb.toFixed(2)}, P(up)=${Math.round(snap.pUp * 100)}%`;
    } else if (cleanSide === 'PE' && snap.flowImb > th.conflictFlowImb && snap.pUp > th.conflictPUpBull) {
      blockReason = `Hawkes/CR bullish conflict vs PE: flow=+${snap.flowImb.toFixed(2)}, P(up)=${Math.round(snap.pUp * 100)}%`;
    }

    const allowed = cleanMode === 'shadow' ? true : !blockReason;
    return {
      allowed,
      mode: cleanMode,
      warmedUp: true,
      reason: blockReason,
      wouldBlock: Boolean(blockReason),
      snapshot: snap,
      summary: blockReason ? `${summary} · ${cleanMode === 'shadow' ? 'SHADOW-FLAG' : 'BLOCKED'}: ${blockReason}` : summary,
    };
  }

  getStatus({ symbol = null, token = null } = {}) {
    const active = this.formatSnapshot(this._pickState({ token, symbol }));
    const streams = Array.from(this.states.values())
      .sort((a, b) => b.lastTsMs - a.lastTsMs)
      .slice(0, 8)
      .map((st) => this.formatSnapshot(st));
    return {
      ok: true,
      calibration: this.getCalibrationInfo(),
      active,
      streamCount: this.states.size,
      streams,
    };
  }
}

const microstructureEngine = new LiveMicrostructureEngine();

module.exports = {
  LiveMicrostructureEngine,
  microstructureEngine,
  DEFAULT_PARAMS,
  loadCalibratedParams,
  spectralRadius2x2,
};
