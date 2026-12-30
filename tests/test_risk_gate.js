const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const dbPath = path.join(os.tmpdir(), `marketscope-risk-gate-${process.pid}.db`);
process.env.DB_PATH = dbPath;

const db = require('../server/db');
const trading = require('../server/tradingService');

async function main() {
  await db.initDb();

  const config = trading.sanitizeConfigInput({
    maxDailyProfit: 2500,
    maxConsecutiveLosses: 3,
    maxPortfolioHeatPct: 12.5,
    maxDrawdownPct: 15,
  });
  assert.equal(config.max_daily_profit, 2500);
  assert.equal(config.max_consecutive_losses, 3);
  assert.equal(config.max_portfolio_heat_pct, 12.5);
  assert.equal(config.max_drawdown_pct, 15);

  const firstClaim = trading.claimOrderIdempotency('test-user', {
    key: 'retry-key',
    mode: 'paper',
    action: 'open',
  });
  assert.equal(firstClaim.claimed, true);
  assert.equal(trading.claimOrderIdempotency('test-user', {
    key: 'retry-key',
    mode: 'paper',
    action: 'open',
  }).status, 'IN_PROGRESS');
  trading.completeOrderIdempotency(firstClaim.key, { ok: true, positionId: 'position-1' });
  const retryClaim = trading.claimOrderIdempotency('test-user', {
    key: 'retry-key',
    mode: 'paper',
    action: 'open',
  });
  assert.equal(retryClaim.status, 'COMPLETED');
  assert.equal(retryClaim.response.positionId, 'position-1');

  const allowed = trading.evaluatePreTradeRiskGate({
    userId: 'test-user',
    cfg: { max_consecutive_losses: 0, max_portfolio_heat_pct: 20, max_drawdown_pct: 0 },
    mode: 'paper',
    candidateRiskRs: 1500,
    equity: 10000,
  });
  assert.equal(allowed.ok, true);

  const blocked = trading.evaluatePreTradeRiskGate({
    userId: 'test-user',
    cfg: { max_consecutive_losses: 0, max_portfolio_heat_pct: 10, max_drawdown_pct: 0 },
    mode: 'paper',
    candidateRiskRs: 1500,
    equity: 10000,
  });
  assert.equal(blocked.ok, false);
  assert.equal(blocked.checks[0].check, 'portfolio_heat');
  assert.match(blocked.summary, /Portfolio heat cap/);

  const pythonBin = process.platform === 'win32'
    ? path.join(__dirname, '..', '.venv', 'Scripts', 'python.exe')
    : 'python3';
  const review = await trading.getTradeReview(pythonBin, 'test-user', { mode: 'paper' });
  assert.equal(review.ok, true);
  assert.equal(review.summary, null);
  assert.ok(Array.isArray(review.breakdowns.strategy));

  const monteCarlo = await trading.runTradeMonteCarlo(pythonBin, 'test-user', { mode: 'paper' });
  assert.equal(monteCarlo.ok, false);
  assert.match(monteCarlo.error, /at least 5 closed trades/);
}

main()
  .then(() => console.log('Risk gate tests passed.'))
  .catch((err) => {
    console.error(err);
    process.exitCode = 1;
  })
  .finally(() => {
    if (fs.existsSync(dbPath)) fs.unlinkSync(dbPath);
  });
