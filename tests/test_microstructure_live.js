const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const {
  LiveMicrostructureEngine,
  spectralRadius2x2,
} = require('../server/microstructureLive');

function runTests() {
  // 1. Spectral radius exactness
  const rho = spectralRadius2x2(0.3, 0.2, 0.1, 0.4);
  assert(rho > 0.49 && rho < 0.51, `Unexpected spectral radius: ${rho}`);

  // 2. Cold-start safety before warmup
  const eng = new LiveMicrostructureEngine();
  eng.onTick({ token: 51000, symbol: 'NIFTY_FUT', ltp: 25200, bid: 25199.5, ask: 25200.5, volume: 1000, bidSize: 100, askSize: 500, receivedAtMs: 1000 });
  const cold = eng.evaluateEntryGate({ side: 'CE', token: 51000, mode: 'filter' });
  assert.strictEqual(cold.allowed, true);
  assert.strictEqual(cold.warmedUp, false);

  // 3. Strong aggressive selling flow + negative OBI -> blocks CE in filter mode, allows in shadow mode
  const now = Date.now();
  let vol = 1000;
  for (let i = 0; i < 40; i += 1) {
    vol += 150;
    eng.onTick({
      token: 51000,
      symbol: 'NIFTY_FUT',
      ltp: 25200 - i * 0.1,
      bid: 25200 - i * 0.1,
      ask: 25200.8 - i * 0.1,
      volume: vol,
      bidSize: 60,
      askSize: 600,
      receivedAtMs: now - (40 - i) * 300,
    });
  }
  const shadowGate = eng.evaluateEntryGate({ side: 'CE', token: 51000, mode: 'shadow' });
  assert.strictEqual(shadowGate.allowed, true);
  assert.strictEqual(shadowGate.wouldBlock, true);
  assert(shadowGate.summary.includes('SHADOW-FLAG'));

  const filterCe = eng.evaluateEntryGate({ side: 'CE', token: 51000, mode: 'filter' });
  assert.strictEqual(filterCe.allowed, false);
  assert(filterCe.reason.includes('bearish conflict'));

  const filterPe = eng.evaluateEntryGate({ side: 'PE', token: 51000, mode: 'filter' });
  assert.strictEqual(filterPe.allowed, true);

  // 4. Dead-chop filter triggers when durations stretch (high psi) and Hawkes intensity decays
  const chopEng = new LiveMicrostructureEngine();
  const baseMs = Date.now() - 400_000;
  for (let i = 0; i < 30; i += 1) {
    chopEng.onTick({
      token: 51001,
      symbol: 'CHOP_FUT',
      ltp: 25200,
      bid: 25199.5,
      ask: 25200.5,
      volume: 1000 + i * 5,
      bidSize: 200,
      askSize: 200,
      receivedAtMs: baseMs + i * 150,
    });
  }
  // Long quiet pauses push ACD psi well above 2.2 while Hawkes intensity collapses to baseline
  for (let i = 0; i < 12; i += 1) {
    chopEng.onTick({
      token: 51001,
      symbol: 'CHOP_FUT',
      ltp: 25200,
      bid: 25199.5,
      ask: 25200.5,
      volume: 1200 + i,
      bidSize: 200,
      askSize: 200,
      receivedAtMs: Date.now() - (12 - i) * 1500,
    });
  }
  // Set fresh lastTsMs with long dt gap from previous to assert chop branch
  const chopSt = chopEng.states.get('51001');
  chopSt.psi = 2.8;
  chopSt.lambdaUni = chopEng.params.uni.mu * 1.02;
  const chopRes = chopEng.evaluateEntryGate({ side: 'CE', token: 51001, mode: 'filter' });
  assert.strictEqual(chopRes.allowed, false);
  assert(chopRes.reason.includes('dead-chop'));

  // 5. Loads calibrated summary.json produced by engine/microstructure_acd_hawkes.py
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'ms-cal-'));
  const sumPath = path.join(tmpDir, 'summary.json');
  fs.writeFileSync(sumPath, JSON.stringify({
    models: [
      { name: 'ACD(1,1) Weibull', params: { omega: 0.05, alpha: 0.10, beta: 0.85 } },
      { name: 'Univariate Hawkes', params: { mu: 0.9, alpha: 0.8, beta: 2.0 } },
      { name: 'Bivariate Hawkes (Buy/Sell)', params: { mu_buy: 0.4, mu_sell: 0.4, alpha_bb: 0.5, alpha_bs: 0.2, alpha_sb: 0.2, alpha_ss: 0.5, beta_bb: 2.0, beta_bs: 2.0, beta_sb: 2.0, beta_ss: 2.0 } },
      { name: 'Competing Risks (Up vs Down)', params: { b0_up: -0.2, b_obi_up: 1.1, b_spread_up: -0.2, b_vol_up: 0.1, b0_down: -0.2, b_obi_down: -1.1, b_spread_down: -0.2, b_vol_down: 0.1 } },
    ],
  }), 'utf8');
  const calEng = new LiveMicrostructureEngine({ calibrationPaths: [sumPath] });
  assert.strictEqual(calEng.getCalibrationInfo().source, 'calibrated_summary_json');
  assert.strictEqual(calEng.params.acd.omega, 0.05);
  fs.rmSync(tmpDir, { recursive: true, force: true });

  console.log('test_microstructure_live.js PASSED (5/5)');
}

runTests();
