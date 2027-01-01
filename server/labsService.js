const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');
const { CONFIG } = require('./config');

const LAB_SCRIPT = path.join(CONFIG.rootDir, 'engine', 'intraday_vol_lab.py');
const BASELINE_PATH = path.join(CONFIG.rootDir, 'engine', 'labs_baseline_snapshot.json');
const ARTIFACT_PATH = path.join(CONFIG.rootDir, 'data', 'labs', 'intraday_vol_artifact.json');

let trainInProgress = false;
let lastTrainError = null;
let lastTrainAt = null;
let cachedArtifact = null;
let cachedMtimeMs = 0;

function loadArtifact() {
  const target = fs.existsSync(ARTIFACT_PATH) ? ARTIFACT_PATH : BASELINE_PATH;
  if (!fs.existsSync(target)) {
    throw new Error('Intraday Volatility Lab artifact not found. Run offline training first.');
  }
  const stat = fs.statSync(target);
  if (!cachedArtifact || stat.mtimeMs !== cachedMtimeMs) {
    cachedArtifact = JSON.parse(fs.readFileSync(target, 'utf8'));
    cachedMtimeMs = stat.mtimeMs;
  }
  return cachedArtifact;
}

// Fast deterministic PRNG (Mulberry32) so custom S/R queries are stable & instant (<5 ms)
function makeRng(seed = 2026) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeNormal(rng) {
  let spare = null;
  return () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    let u = 0;
    let v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    spare = mag * Math.sin(2.0 * Math.PI * v);
    return mag * Math.cos(2.0 * Math.PI * v);
  };
}

function sampleChiSquare(df, norm) {
  // Wilson-Hilferty approximation (very accurate for df >= 5, super fast in JS)
  const k = Math.max(2.5, df);
  const z = norm();
  const c = 2 / (9 * k);
  const w = Math.max(0.05, 1 - c + z * Math.sqrt(c));
  return k * w * w * w;
}

function computeTouchProbs(levelsInput = [], { nPaths = 1500 } = {}) {
  const art = loadArtifact();
  const spot = Number(art.spot);
  const remMult = Array.isArray(art.remaining_mult) && art.remaining_mult.length > 0
    ? art.remaining_mult
    : Array(65).fill(1.0);
  const H = remMult.length;
  const cv = art.current_volatility || {};
  const naiveSd = Number(cv.naive_std_5m_pct || 0.08);
  const seasSd = Number(cv.seas_deseas_std_5m_pct || 0.075);
  const ewmaSd = Number(cv.ewma_deseas_5m_pct || 0.06);
  const h0 = Number(cv.svt_filtered_h ?? -5.34);
  const sp = cv.svt_params || { omega: -5.34, phi: 0.917, sigma_eta: 0.229, nu: 24.8 };

  const cleanLevels = (Array.isArray(levelsInput) ? levelsInput : [])
    .slice(0, 20)
    .map((lv) => {
      const price = Number(lv?.price);
      if (!Number.isFinite(price) || price <= 0) return null;
      const side = lv?.side === 'upper' || lv?.side === 'lower'
        ? lv.side
        : (price >= spot ? 'upper' : 'lower');
      return {
        label: String(lv?.label || `${side === 'upper' ? 'Resistance' : 'Support'} ${price.toFixed(0)}`).slice(0, 40),
        price: Math.round(price * 100) / 100,
        side,
      };
    })
    .filter(Boolean);

  const levelsToScore = cleanLevels.length > 0 ? cleanLevels : (art.default_levels || []).map((l) => ({
    label: l.label,
    price: l.price,
    side: l.side,
  }));

  const t0 = Date.now();
  const rng = makeRng(20261224);
  const norm = makeNormal(rng);
  const M = Math.min(2500, Math.max(500, Number(nPaths) || 1500));

  const maxN = new Float64Array(M);
  const minN = new Float64Array(M);
  const maxS = new Float64Array(M);
  const minS = new Float64Array(M);
  const maxE = new Float64Array(M);
  const minE = new Float64Array(M);
  const maxV = new Float64Array(M);
  const minV = new Float64Array(M);

  const nu = Math.max(3.0, Number(sp.nu || 20));
  const om = Number(sp.omega ?? -5.34);
  const ph = Number(sp.phi ?? 0.917);
  const sg = Number(sp.sigma_eta ?? 0.22);

  for (let m = 0; m < M; m++) {
    let cN = 0, cS = 0, cE = 0, cV = 0;
    let mxN = 0, mnN = 0, mxS = 0, mnS = 0, mxE = 0, mnE = 0, mxV = 0, mnV = 0;
    let hc = h0;
    for (let step = 0; step < H; step++) {
      const rm = remMult[step];
      cN += (naiveSd * norm()) / 100.0;
      if (cN > mxN) mxN = cN;
      if (cN < mnN) mnN = cN;

      const zSE = norm();
      cS += (rm * seasSd * zSE) / 100.0;
      if (cS > mxS) mxS = cS;
      if (cS < mnS) mnS = cS;

      cE += (rm * ewmaSd * zSE) / 100.0;
      if (cE > mxE) mxE = cE;
      if (cE < mnE) mnE = cE;

      hc = om + ph * (hc - om) + sg * norm();
      const clampedH = Math.max(-12, Math.min(12, hc));
      const sc = rm * Math.exp(0.5 * clampedH);
      const td = norm() / Math.sqrt(sampleChiSquare(nu, norm) / nu);
      cV += (sc * td) / 100.0;
      if (cV > mxV) mxV = cV;
      if (cV < mnV) mnV = cV;
    }
    maxN[m] = spot * Math.exp(mxN);
    minN[m] = spot * Math.exp(mnN);
    maxS[m] = spot * Math.exp(mxS);
    minS[m] = spot * Math.exp(mnS);
    maxE[m] = spot * Math.exp(mxE);
    minE[m] = spot * Math.exp(mnE);
    maxV[m] = spot * Math.exp(mxV);
    minV[m] = spot * Math.exp(mnV);
  }

  const hitProb = (mx, mn, price, side) => {
    let hits = 0;
    if (side === 'upper') {
      for (let m = 0; m < M; m++) if (mx[m] >= price) hits++;
    } else {
      for (let m = 0; m < M; m++) if (mn[m] <= price) hits++;
    }
    return Math.round((hits / M) * 10000) / 10000;
  };

  const results = levelsToScore.map((lv) => {
    const pn = hitProb(maxN, minN, lv.price, lv.side);
    const ps = hitProb(maxS, minS, lv.price, lv.side);
    const pe = hitProb(maxE, minE, lv.price, lv.side);
    const pv = hitProb(maxV, minV, lv.price, lv.side);
    const spreadPp = Math.round(Math.abs(pv - pe) * 1000) / 10;
    return {
      label: lv.label,
      price: lv.price,
      distance_pct: Math.round(((lv.price - spot) / spot) * 100000) / 1000,
      side: lv.side,
      touch_prob: {
        naive_gaussian: pn,
        seasonal_gaussian: ps,
        seasonal_ewma: pe,
        svt_mcmc: pv,
      },
      model_spread_pp: spreadPp,
    };
  });

  return {
    as_of: art.as_of,
    spot,
    horizon_end: art.horizon_end,
    drift_mode: 'zero',
    n_paths: M,
    compute_ms: Date.now() - t0,
    levels: results,
  };
}

function getState() {
  const art = loadArtifact();
  return {
    ...art,
    training: {
      inProgress: trainInProgress,
      lastTrainAt,
      lastTrainError,
    },
  };
}

function getModelHealth() {
  const art = loadArtifact();
  return {
    symbol: art.symbol,
    source_kind: art.source_kind,
    ...art.model_health,
    training: {
      inProgress: trainInProgress,
      lastTrainAt,
      lastTrainError,
    },
  };
}

function runOfflineTraining(pythonBin, { symbol = '^NSEI', period = '60d', timeoutMs = 180000 } = {}) {
  if (trainInProgress) {
    return Promise.reject(new Error('Offline SV-t MCMC training is already running.'));
  }
  trainInProgress = true;
  lastTrainError = null;
  const allowedLabsSymbols = (() => {
    try {
      const catPath = path.join(CONFIG.rootDir, 'engine', 'instruments_catalog.json');
      const raw = JSON.parse(fs.readFileSync(catPath, 'utf8'));
      const set = new Set();
      for (const k of ['indices', 'nifty50', 'sensex30', 'us']) {
        for (const item of raw[k] || []) {
          if (item?.symbol) set.add(String(item.symbol).toUpperCase());
        }
      }
      if (set.size) return set;
    } catch (_err) { /* ignore */ }
    return new Set(['^NSEI', '^NSEBANK', '^BSESN', 'RELIANCE.NS', 'HDFCBANK.NS', 'TCS.NS', 'INFY.NS']);
  })();
  const upperSym = String(symbol || '^NSEI').toUpperCase().trim();
  const cleanSym = allowedLabsSymbols.has(upperSym) ? upperSym : '^NSEI';
  const cleanPeriod = ['30d', '60d'].includes(period) ? period : '60d';

  return new Promise((resolve, reject) => {
    const existingPyPath = process.env.PYTHONPATH || '';
    const pyPath = existingPyPath ? `${CONFIG.rootDir}${path.delimiter}${existingPyPath}` : CONFIG.rootDir;
    const child = spawn(pythonBin, [LAB_SCRIPT, '--train', '--symbol', cleanSym, '--period', cleanPeriod], {
      cwd: CONFIG.rootDir,
      stdio: ['ignore', 'pipe', 'pipe'],
      env: { ...process.env, PYTHONPATH: pyPath, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' },
    });
    let stdout = '';
    let stderr = '';
    let done = false;
    const timer = setTimeout(() => {
      if (!done) {
        done = true;
        trainInProgress = false;
        child.kill('SIGKILL');
        lastTrainError = 'Training timed out.';
        reject(new Error(lastTrainError));
      }
    }, timeoutMs);

    child.stdout.on('data', (c) => { stdout += c.toString(); });
    child.stderr.on('data', (c) => { stderr += c.toString(); });
    child.on('error', (err) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      trainInProgress = false;
      lastTrainError = err.message;
      reject(err);
    });
    child.on('close', (code) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      trainInProgress = false;
      lastTrainAt = new Date().toISOString();
      if (code !== 0) {
        let msg = stderr.trim() || `Python lab exited with code ${code}`;
        try { msg = JSON.parse(msg).error || msg; } catch { /* keep raw */ }
        lastTrainError = msg;
        return reject(new Error(msg));
      }
      try {
        cachedArtifact = JSON.parse(stdout);
        cachedMtimeMs = fs.existsSync(ARTIFACT_PATH) ? fs.statSync(ARTIFACT_PATH).mtimeMs : Date.now();
        resolve({ ok: true, state: cachedArtifact });
      } catch (err) {
        lastTrainError = `Invalid JSON from lab engine: ${err.message}`;
        reject(new Error(lastTrainError));
      }
    });
  });
}

module.exports = {
  getState,
  getModelHealth,
  computeTouchProbs,
  runOfflineTraining,
};
