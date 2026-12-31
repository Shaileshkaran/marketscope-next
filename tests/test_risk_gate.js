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

  const now = new Date().toISOString();
  db.run(
    `INSERT INTO users (id, email, name, password_hash, created_at)
     VALUES (?, ?, ?, ?, ?)`,
    ['restart-user', 'restart@example.test', 'Restart Test', 'not-used', now]
  );
  db.run(
    `INSERT INTO auto_configs (id, user_id, name, mode, is_enabled, created_at, updated_at)
     VALUES (?, ?, ?, ?, ?, ?, ?)`,
    ['old-config', 'restart-user', 'Old strategy', 'paper', 1, now, now]
  );
  db.run(
    `INSERT INTO auto_configs (id, user_id, name, mode, is_enabled, created_at, updated_at)
     VALUES (?, ?, ?, ?, ?, ?, ?)`,
    ['new-config', 'restart-user', 'Selected strategy', 'paper', 0, now, now]
  );
  db.run(
    `INSERT INTO auto_configs (id, user_id, name, mode, is_enabled, created_at, updated_at)
     VALUES (?, ?, ?, ?, ?, ?, ?)`,
    ['live-config', 'restart-user', 'Live strategy', 'live', 1, now, now]
  );
  db.run(
    `INSERT INTO positions (
       id, user_id, config_id, symbol, option_type, strike, quantity,
       entry_spot, entry_price, current_price, stop_loss_price, target_price,
       highest_price, opened_at, updated_at
     ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    ['open-position', 'restart-user', 'old-config', 'NIFTY', 'CE', 22000, 65,
      22000, 100, 105, 75, 145, 105, now, now]
  );
  const activation = trading.activateAutomationConfig('restart-user', 'new-config');
  assert.equal(activation.pausedCount, 1);
  assert.equal(db.get('SELECT is_enabled FROM auto_configs WHERE id = ?', ['old-config']).is_enabled, 0);
  assert.equal(db.get('SELECT is_enabled FROM auto_configs WHERE id = ?', ['new-config']).is_enabled, 1);
  assert.equal(db.get('SELECT is_enabled FROM auto_configs WHERE id = ?', ['live-config']).is_enabled, 1);
  assert.equal(db.get('SELECT status FROM positions WHERE id = ?', ['open-position']).status, 'OPEN');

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
