const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const dbPath = path.join(os.tmpdir(), `marketscope-first-breakout-${process.pid}.db`);
process.env.DB_PATH = dbPath;

const db = require('../server/db');
const trading = require('../server/tradingService');
const { detectBreakout } = require('../server/firstBreakout');

const venvPython = path.join(__dirname, '..', '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
const python = fs.existsSync(venvPython) ? venvPython : 'python';

const bar = (time, close, date = '2026-12-31') => ({ date: `${date} ${time}`, open: 100, high: 110, low: 90, close });
const range = ['09:15', '09:20', '09:25', '09:30', '09:35', '09:40'].map((t) => bar(t, 100));
const at = (hhmm) => Date.parse(`2026-12-31T${hhmm}:00+05:30`);
const signalAt = (close, now = '09:50') => detectBreakout([...range, bar('09:45', close)], at(now)).side;

async function main() {
  assert.equal(signalAt(111), 'CE');
  assert.equal(signalAt(89), 'PE');
  assert.equal(signalAt(110), null, 'touching the range is not a breakout');
  assert.equal(signalAt(111, '09:49'), null, 'forming candle must not signal');
  assert.equal(signalAt(111, '09:56'), null, 'stale candle must not signal');
  assert.equal(detectBreakout([...range.slice(1), bar('09:45', 111)], at('09:50')).side, null, 'needs 6 prior candles');

  await db.initDb();
  db.run(
    'INSERT INTO users (id, email, name, password_hash, created_at) VALUES (?, ?, ?, ?, ?)',
    ['u1', 'breakout@example.test', 'Breakout', 'not-used', new Date().toISOString()]
  );
  const { id } = trading.upsertFirstBreakoutConfig('u1', 'paper');

  // Picking the strategy saves the rules, but must never alter a running watcher.
  assert.equal(trading.saveFirstBreakoutConfig('u1', 'paper').is_enabled, 0);
  db.run('UPDATE auto_configs SET is_enabled = 1 WHERE id = ?', [id]);
  assert.equal(trading.saveFirstBreakoutConfig('u1', 'live').mode, 'paper');
  db.run('UPDATE auto_configs SET is_enabled = 0 WHERE id = ?', [id]);
  // Offline data, and no wall-clock square-off so the test runs at any hour.
  db.run("UPDATE auto_configs SET data_source = 'sample', enforce_square_off = 0 WHERE id = ?", [id]);
  const cfg = db.get('SELECT * FROM auto_configs WHERE id = ?', [id]);
  const sig = { intraday_bars: [...range, bar('09:45', 111)] };

  const results = await Promise.all([1, 2].map(() => trading.enterFirstBreakout(python, cfg, sig, at('09:50'))));
  assert.deepEqual(results.map((r) => r.action).sort(), ['BUY_CE', 'DONE_FOR_TODAY']);
  const positions = db.all('SELECT * FROM positions');
  assert.equal(positions.length, 1);
  const pos = positions[0];
  assert.equal(pos.lots, 1);
  assert.ok(Math.abs(pos.entry_price - pos.stop_loss_price - 20) < 0.02, 'stop is 20 points below fill');

  const entry = pos.entry_price;
  const mark = (ltp) => trading.applyPositionPriceUpdateAndCheckExits(
    python,
    db.get('SELECT * FROM positions WHERE id = ?', [pos.id]),
    cfg,
    { ltp, baseSpot: 24000, now: new Date().toISOString() }
  );
  // A large gain must not hit a target or profit lock; the stop only trails 30 points behind.
  const up = await mark(entry + 100);
  assert.equal(up.closedPos, null);
  assert.ok(Math.abs(up.updatedPos.stop_loss_price - (entry + 70)) < 0.02);
  assert.equal((await mark(entry + 71)).closedPos, null);
  assert.equal((await mark(entry + 69)).closedPos.status, 'CLOSED');
}

main()
  .then(() => console.log('First-breakout strategy tests passed.'))
  .catch((err) => {
    console.error(err);
    process.exitCode = 1;
  })
  .finally(() => {
    if (fs.existsSync(dbPath)) fs.unlinkSync(dbPath);
  });
