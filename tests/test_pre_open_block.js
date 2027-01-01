const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const dbPath = path.join(os.tmpdir(), `marketscope-pre-open-${process.pid}.db`);
process.env.DB_PATH = dbPath;

const db = require('../server/db');
const trading = require('../server/tradingService');
const { isPreOpenWindow } = require('../server/nseCalendar');

const at = (hhmmss) => `2026-12-31T${hhmmss}+05:30`;

async function main() {
  for (const [time, blocked] of [['08:59:59', false], ['09:00:00', true], ['09:14:59', true], ['09:15:00', false]]) {
    assert.equal(isPreOpenWindow(Date.parse(at(time))), blocked, time);
  }

  await db.initDb();
  const now = new Date().toISOString();
  db.run(
    `INSERT INTO users (id, email, name, password_hash, created_at) VALUES (?, ?, ?, ?, ?)`,
    ['u1', 'pre-open@example.test', 'Pre Open', 'not-used', now]
  );
  const cfg = trading.ensureDefaultConfig('u1');
  const entry = { userId: 'u1', configId: cfg.id, mode: 'paper', customTs: at('09:05:00') };

  await assert.rejects(trading.openPosition('python', { ...entry, forceOptionType: 'CE' }), /pre-open/);
  await assert.rejects(trading.openSpreadPosition('python', entry), /pre-open/);
  assert.equal(db.get('SELECT COUNT(*) AS cnt FROM positions').cnt, 0);
}

main()
  .then(() => console.log('Pre-open block tests passed.'))
  .catch((err) => {
    console.error(err);
    process.exitCode = 1;
  })
  .finally(() => {
    if (fs.existsSync(dbPath)) fs.unlinkSync(dbPath);
  });
