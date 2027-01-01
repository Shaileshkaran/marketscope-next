const fs = require('fs');
const path = require('path');
const initSqlJs = require('sql.js');
const { CONFIG } = require('./config');

let sqlDb = null;
let saveQueued = false;
let persistTimer = null;

const SCHEMA_SQL = `
CREATE TABLE IF NOT EXISTS users (
  id TEXT PRIMARY KEY,
  username TEXT UNIQUE,
  email TEXT NOT NULL UNIQUE,
  name TEXT NOT NULL,
  password_hash TEXT NOT NULL,
  role TEXT NOT NULL DEFAULT 'user',
  paper_cash REAL NOT NULL DEFAULT 100000,
  failed_login_attempts INTEGER NOT NULL DEFAULT 0,
  is_locked INTEGER NOT NULL DEFAULT 0,
  locked_at TEXT,
  lock_reason TEXT,
  is_active INTEGER NOT NULL DEFAULT 1,
  deactivated_at TEXT,
  deactivated_reason TEXT,
  created_at TEXT NOT NULL,
  last_login_at TEXT
);

CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  token_hash TEXT NOT NULL UNIQUE,
  expires_at TEXT NOT NULL,
  created_at TEXT NOT NULL,
  last_seen_at TEXT,
  ip TEXT,
  user_agent TEXT,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS password_reset_tokens (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  token_hash TEXT NOT NULL,
  expires_at TEXT NOT NULL,
  used_at TEXT,
  requested_by TEXT NOT NULL DEFAULT 'self',
  created_at TEXT NOT NULL,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS login_audit (
  id TEXT PRIMARY KEY,
  user_id TEXT,
  identifier TEXT NOT NULL,
  event_type TEXT NOT NULL,
  ip TEXT,
  user_agent TEXT,
  detail TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS subscriptions (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL UNIQUE,
  plan_id TEXT NOT NULL DEFAULT 'free',
  billing_cycle TEXT NOT NULL DEFAULT 'monthly',
  status TEXT NOT NULL DEFAULT 'active',
  current_period_start TEXT,
  current_period_end TEXT,
  razorpay_order_id TEXT,
  razorpay_payment_id TEXT,
  updated_at TEXT NOT NULL,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS payments (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  plan_id TEXT NOT NULL,
  billing_cycle TEXT NOT NULL,
  amount_paise INTEGER NOT NULL,
  currency TEXT NOT NULL DEFAULT 'INR',
  provider TEXT NOT NULL,
  razorpay_order_id TEXT,
  razorpay_payment_id TEXT,
  status TEXT NOT NULL,
  raw_meta TEXT,
  created_at TEXT NOT NULL,
  paid_at TEXT,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS broker_credentials (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  broker TEXT NOT NULL,
  label TEXT,
  client_code_masked TEXT,
  encrypted_payload TEXT NOT NULL,
  iv TEXT NOT NULL,
  auth_tag TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'connected',
  last_tested_at TEXT,
  last_error TEXT,
  updated_at TEXT NOT NULL,
  UNIQUE(user_id, broker),
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS auto_configs (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  name TEXT NOT NULL,
  symbol TEXT NOT NULL DEFAULT '^NSEI',
  mode TEXT NOT NULL DEFAULT 'paper',
  option_type TEXT NOT NULL DEFAULT 'AUTO',
  strike_mode TEXT NOT NULL DEFAULT 'ATM',
  lots INTEGER NOT NULL DEFAULT 1,
  lot_size INTEGER NOT NULL DEFAULT 65,
  stop_loss_pct REAL NOT NULL DEFAULT 25.0,
  target_pct REAL NOT NULL DEFAULT 45.0,
  trailing_sl_pct REAL NOT NULL DEFAULT 15.0,
  pnl_drop_exit_pct REAL NOT NULL DEFAULT 15.0,
  resistance_buffer_pct REAL NOT NULL DEFAULT 0.35,
  min_signal_score INTEGER NOT NULL DEFAULT 1,
  max_open_positions INTEGER NOT NULL DEFAULT 2,
  max_daily_loss REAL NOT NULL DEFAULT 10000.0,
  max_daily_profit REAL NOT NULL DEFAULT 0.0,
  max_consecutive_losses INTEGER NOT NULL DEFAULT 0,
  max_portfolio_heat_pct REAL NOT NULL DEFAULT 0.0,
  max_drawdown_pct REAL NOT NULL DEFAULT 0.0,
  cooldown_minutes INTEGER NOT NULL DEFAULT 15,
  data_source TEXT NOT NULL DEFAULT 'sample',
  strategy_mode TEXT NOT NULL DEFAULT 'AUTO_SWITCH_CE_PE',
  auto_switch_profile TEXT NOT NULL DEFAULT 'NEUTRAL',
  arena_tag TEXT,
  use_dynamic_thresholds INTEGER NOT NULL DEFAULT 1,
  breakout_buffer_pts REAL NOT NULL DEFAULT 15.0,
  rejection_drop_pts REAL NOT NULL DEFAULT 25.0,
  resistance_test_band_pts REAL NOT NULL DEFAULT 20.0,
  enable_direction_flip INTEGER NOT NULL DEFAULT 1,
  min_hold_sec INTEGER NOT NULL DEFAULT 45,
  max_hold_minutes INTEGER NOT NULL DEFAULT 0,
  max_trades_per_session INTEGER NOT NULL DEFAULT 8,
  square_off_hhmm TEXT NOT NULL DEFAULT '15:20',
  enforce_square_off INTEGER NOT NULL DEFAULT 0,
  use_news_filter INTEGER NOT NULL DEFAULT 0,
  use_regime_filter INTEGER NOT NULL DEFAULT 0,
  use_meta_labeling INTEGER NOT NULL DEFAULT 0,
  meta_min_prob REAL NOT NULL DEFAULT 0.55,
  use_triple_barrier INTEGER NOT NULL DEFAULT 0,
  tb_horizon_bars INTEGER NOT NULL DEFAULT 10,
  use_vol_sizing INTEGER NOT NULL DEFAULT 0,
  risk_per_trade_pct REAL NOT NULL DEFAULT 1.0,
  use_self_learning INTEGER NOT NULL DEFAULT 0,
  auto_retrain_hours INTEGER NOT NULL DEFAULT 24,
  auto_apply_learning INTEGER NOT NULL DEFAULT 0,
  use_dual_profile_routing INTEGER NOT NULL DEFAULT 0,
  use_microstructure_gate INTEGER NOT NULL DEFAULT 0,
  microstructure_mode TEXT NOT NULL DEFAULT 'shadow',
  learned_profiles_json TEXT,
  param_history_json TEXT,
  last_eod_learning_date TEXT,
  spread_wing_width_pts REAL NOT NULL DEFAULT 200.0,
  spread_short_delta REAL NOT NULL DEFAULT 0.22,
  spread_profit_target_pct REAL NOT NULL DEFAULT 55.0,
  spread_sl_credit_mult REAL NOT NULL DEFAULT 1.5,
  last_retrained_at TEXT,
  smoothed_resistance REAL,
  tested_resistance INTEGER NOT NULL DEFAULT 0,
  selected_strike REAL,
  selected_expiry TEXT,
  is_enabled INTEGER NOT NULL DEFAULT 0,
  kill_switch INTEGER NOT NULL DEFAULT 0,
  last_signal TEXT,
  last_run_at TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS positions (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  config_id TEXT,
  mode TEXT NOT NULL DEFAULT 'paper',
  broker TEXT NOT NULL DEFAULT 'paper',
  symbol TEXT NOT NULL,
  option_type TEXT NOT NULL,
  strike REAL NOT NULL,
  expiry TEXT,
  contract_symbol TEXT,
  side TEXT NOT NULL DEFAULT 'BUY',
  spread_group_id TEXT,
  spread_type TEXT,
  leg_role TEXT,
  net_credit REAL,
  max_loss_cap REAL,
  lots INTEGER NOT NULL DEFAULT 1,
  lot_size INTEGER NOT NULL DEFAULT 65,
  quantity INTEGER NOT NULL,
  entry_spot REAL NOT NULL,
  entry_price REAL NOT NULL,
  current_price REAL NOT NULL,
  exit_spot REAL,
  exit_price REAL,
  stop_loss_price REAL NOT NULL,
  target_price REAL NOT NULL,
  highest_price REAL NOT NULL,
  lowest_price REAL,
  mfe_pct REAL,
  mae_pct REAL,
  peak_reached_at TEXT,
  time_to_mfe_min REAL,
  post_exit_15m_price REAL,
  post_exit_15m_pct REAL,
  post_exit_checked_at TEXT,
  status TEXT NOT NULL DEFAULT 'OPEN',
  entry_reason TEXT,
  exit_reason TEXT,
  exit_event TEXT,
  entry_context_json TEXT,
  broker_order_id TEXT,
  exit_order_id TEXT,
  option_scrip_code INTEGER,
  unrealized_pnl REAL NOT NULL DEFAULT 0,
  realized_pnl REAL NOT NULL DEFAULT 0,
  fees REAL NOT NULL DEFAULT 0,
  opened_at TEXT NOT NULL,
  closed_at TEXT,
  updated_at TEXT NOT NULL,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS learning_states (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  symbol TEXT NOT NULL,
  mode TEXT NOT NULL DEFAULT 'paper',
  state_json TEXT NOT NULL,
  champion_auc REAL,
  champion_brier REAL,
  trade_model_samples INTEGER NOT NULL DEFAULT 0,
  last_retrained_at TEXT,
  updated_at TEXT NOT NULL,
  UNIQUE(user_id, symbol, mode),
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS pnl_snapshots (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  mode TEXT NOT NULL DEFAULT 'paper',
  timestamp TEXT NOT NULL,
  realized_pnl REAL NOT NULL DEFAULT 0,
  unrealized_pnl REAL NOT NULL DEFAULT 0,
  total_pnl REAL NOT NULL DEFAULT 0,
  open_positions INTEGER NOT NULL DEFAULT 0,
  equity REAL NOT NULL DEFAULT 100000,
  note TEXT,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS trade_events (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  config_id TEXT,
  position_id TEXT,
  mode TEXT NOT NULL DEFAULT 'paper',
  event_type TEXT NOT NULL,
  message TEXT NOT NULL,
  payload_json TEXT,
  created_at TEXT NOT NULL,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS advisor_config (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  interval_minutes INTEGER NOT NULL DEFAULT 15,
  days INTEGER NOT NULL DEFAULT 5,
  default_expiry TEXT,
  skip_news INTEGER NOT NULL DEFAULT 0,
  with_5paisa_eod INTEGER NOT NULL DEFAULT 0,
  subscribe_atm INTEGER NOT NULL DEFAULT 1,
  send_email INTEGER NOT NULL DEFAULT 0,
  send_whatsapp INTEGER NOT NULL DEFAULT 0,
  force_window INTEGER NOT NULL DEFAULT 0,
  is_schedule_active INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS advisor_subscriptions (
  user_id TEXT PRIMARY KEY,
  is_subscribed INTEGER NOT NULL DEFAULT 1,
  notify_email INTEGER NOT NULL DEFAULT 0,
  email_address TEXT,
  notify_whatsapp INTEGER NOT NULL DEFAULT 0,
  whatsapp_number TEXT,
  min_action TEXT NOT NULL DEFAULT 'ALL',
  preferred_expiry TEXT,
  updated_at TEXT NOT NULL,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS advisor_runs (
  id TEXT PRIMARY KEY,
  triggered_by_user_id TEXT,
  mode TEXT NOT NULL DEFAULT 'run_once',
  status TEXT NOT NULL,
  action_result TEXT,
  spot_used REAL,
  summary TEXT,
  duration_ms INTEGER,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fii_dii_flows (
  trade_date TEXT PRIMARY KEY,
  fii_buy_cr REAL NOT NULL DEFAULT 0,
  fii_sell_cr REAL NOT NULL DEFAULT 0,
  fii_net_cr REAL NOT NULL DEFAULT 0,
  dii_buy_cr REAL NOT NULL DEFAULT 0,
  dii_sell_cr REAL NOT NULL DEFAULT 0,
  dii_net_cr REAL NOT NULL DEFAULT 0,
  source TEXT,
  is_provisional INTEGER NOT NULL DEFAULT 1,
  fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS news_archive (
  id TEXT PRIMARY KEY,
  dedup_hash TEXT NOT NULL,
  symbol TEXT NOT NULL,
  fetched_at TEXT NOT NULL,
  published_at TEXT,
  publisher TEXT,
  feed TEXT,
  source_tier TEXT,
  event_type TEXT,
  is_recap INTEGER NOT NULL DEFAULT 0,
  title TEXT NOT NULL,
  link TEXT,
  compound_score REAL,
  label TEXT,
  spot_at_fetch REAL,
  UNIQUE(dedup_hash, symbol)
);

CREATE TABLE IF NOT EXISTS app_settings (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS invite_codes (
  code TEXT PRIMARY KEY,
  email TEXT,
  note TEXT,
  plan_id TEXT NOT NULL DEFAULT 'pro',
  max_uses INTEGER NOT NULL DEFAULT 1,
  uses_count INTEGER NOT NULL DEFAULT 0,
  created_by TEXT,
  expires_at TEXT,
  is_revoked INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  last_used_at TEXT
);

CREATE TABLE IF NOT EXISTS market_snapshots (
  symbol TEXT NOT NULL,
  source TEXT NOT NULL,
  as_of_date TEXT,
  data_freshness TEXT,
  option_chain_source TEXT,
  option_expiry TEXT,
  bars_loaded INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (symbol, source)
);

CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_payments_user ON payments(user_id);
CREATE INDEX IF NOT EXISTS idx_payments_rzp_order ON payments(razorpay_order_id);
CREATE INDEX IF NOT EXISTS idx_positions_user_mode ON positions(user_id, mode, status);
CREATE INDEX IF NOT EXISTS idx_pnl_user_mode_ts ON pnl_snapshots(user_id, mode, timestamp);
CREATE INDEX IF NOT EXISTS idx_events_user_ts ON trade_events(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_learning_user_sym ON learning_states(user_id, symbol, mode);
CREATE INDEX IF NOT EXISTS idx_advisor_runs_ts ON advisor_runs(created_at);
CREATE INDEX IF NOT EXISTS idx_news_archive_sym_ts ON news_archive(symbol, fetched_at);
CREATE INDEX IF NOT EXISTS idx_invite_codes_email ON invite_codes(email);

CREATE TABLE IF NOT EXISTS order_idempotency (
  idempotency_key TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  mode TEXT NOT NULL,
  action TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'IN_PROGRESS',
  response_json TEXT,
  created_at TEXT NOT NULL,
  expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reconciliation_alerts (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  config_id TEXT,
  mode TEXT NOT NULL,
  spread_group_id TEXT,
  severity TEXT NOT NULL DEFAULT 'CRITICAL',
  summary TEXT NOT NULL,
  detail_json TEXT,
  status TEXT NOT NULL DEFAULT 'OPEN',
  created_at TEXT NOT NULL,
  resolved_at TEXT,
  resolved_note TEXT
);
CREATE INDEX IF NOT EXISTS idx_reconciliation_alerts_user ON reconciliation_alerts(user_id, status, created_at);
`;

async function initDb() {
  if (sqlDb) return sqlDb;
  const SQL = await initSqlJs();
  fs.mkdirSync(path.dirname(CONFIG.dbPath), { recursive: true });
  if (fs.existsSync(CONFIG.dbPath)) {
    const fileBuf = fs.readFileSync(CONFIG.dbPath);
    sqlDb = new SQL.Database(fileBuf);
  } else {
    sqlDb = new SQL.Database();
  }
  sqlDb.run('PRAGMA foreign_keys = ON;');
  sqlDb.run(SCHEMA_SQL);
  migrateSchema(sqlDb);
  persistDbNow();
  return sqlDb;
}

function migrateSchema(dbInstance) {
  const res = dbInstance.exec('PRAGMA table_info(auto_configs);');
  const existingCols = new Set(res?.[0]?.values?.map((row) => String(row[1])) || []);
  const additions = [
    ['strategy_mode', "TEXT NOT NULL DEFAULT 'AUTO_SWITCH_CE_PE'"],
    ['auto_switch_profile', "TEXT NOT NULL DEFAULT 'NEUTRAL'"],
    ['arena_tag', 'TEXT'],
    ['use_dynamic_thresholds', 'INTEGER NOT NULL DEFAULT 1'],
    ['breakout_buffer_pts', 'REAL NOT NULL DEFAULT 15.0'],
    ['rejection_drop_pts', 'REAL NOT NULL DEFAULT 25.0'],
    ['resistance_test_band_pts', 'REAL NOT NULL DEFAULT 20.0'],
    ['enable_direction_flip', 'INTEGER NOT NULL DEFAULT 1'],
    ['min_hold_sec', 'INTEGER NOT NULL DEFAULT 45'],
    ['max_hold_minutes', 'INTEGER NOT NULL DEFAULT 0'],
    ['max_trades_per_session', 'INTEGER NOT NULL DEFAULT 8'],
    ['square_off_hhmm', "TEXT NOT NULL DEFAULT '15:20'"],
    ['enforce_square_off', 'INTEGER NOT NULL DEFAULT 0'],
    ['use_news_filter', 'INTEGER NOT NULL DEFAULT 0'],
    ['use_regime_filter', 'INTEGER NOT NULL DEFAULT 0'],
    ['use_meta_labeling', 'INTEGER NOT NULL DEFAULT 0'],
    ['meta_min_prob', 'REAL NOT NULL DEFAULT 0.55'],
    ['use_triple_barrier', 'INTEGER NOT NULL DEFAULT 0'],
    ['tb_horizon_bars', 'INTEGER NOT NULL DEFAULT 10'],
    ['use_vol_sizing', 'INTEGER NOT NULL DEFAULT 0'],
    ['risk_per_trade_pct', 'REAL NOT NULL DEFAULT 1.0'],
    ['use_self_learning', 'INTEGER NOT NULL DEFAULT 0'],
    ['auto_retrain_hours', 'INTEGER NOT NULL DEFAULT 24'],
    ['auto_apply_learning', 'INTEGER NOT NULL DEFAULT 0'],
    ['use_dual_profile_routing', 'INTEGER NOT NULL DEFAULT 0'],
    ['learned_profiles_json', 'TEXT'],
    ['param_history_json', 'TEXT'],
    ['last_eod_learning_date', 'TEXT'],
    ['spread_wing_width_pts', 'REAL NOT NULL DEFAULT 200.0'],
    ['spread_short_delta', 'REAL NOT NULL DEFAULT 0.22'],
    ['spread_profit_target_pct', 'REAL NOT NULL DEFAULT 55.0'],
    ['spread_sl_credit_mult', 'REAL NOT NULL DEFAULT 1.5'],
    ['last_retrained_at', 'TEXT'],
    ['smoothed_resistance', 'REAL'],
    ['tested_resistance', 'INTEGER NOT NULL DEFAULT 0'],
    ['selected_strike', 'REAL'],
    ['selected_expiry', 'TEXT'],
    ['pnl_drop_exit_pct', 'REAL NOT NULL DEFAULT 15.0'],
    ['max_daily_profit', 'REAL NOT NULL DEFAULT 0.0'],
    ['max_consecutive_losses', 'INTEGER NOT NULL DEFAULT 0'],
    ['max_portfolio_heat_pct', 'REAL NOT NULL DEFAULT 0.0'],
    ['max_drawdown_pct', 'REAL NOT NULL DEFAULT 0.0'],
    ['execution_broker', "TEXT NOT NULL DEFAULT '5paisa'"],
    ['use_microstructure_gate', 'INTEGER NOT NULL DEFAULT 0'],
    ['microstructure_mode', "TEXT NOT NULL DEFAULT 'shadow'"],
  ];
  for (const [col, defSql] of additions) {
    if (!existingCols.has(col)) {
      dbInstance.run(`ALTER TABLE auto_configs ADD COLUMN ${col} ${defSql};`);
    }
  }

  // One-time migration for NSE circular FAOP70616 lot size revision (NIFTY 75->65, FINNIFTY 65->60)
  const lotMig = dbInstance.exec("SELECT value FROM app_settings WHERE key = 'migrated_nse_lot_sizes_2026';");
  if (!lotMig?.[0]?.values?.length) {
    dbInstance.run("UPDATE auto_configs SET lot_size = 65 WHERE UPPER(symbol) IN ('^NSEI', 'NIFTY', 'NIFTY50') AND lot_size = 75;");
    dbInstance.run("UPDATE auto_configs SET lot_size = 60 WHERE UPPER(symbol) = 'FINNIFTY' AND lot_size = 65;");
    dbInstance.run(
      "INSERT OR REPLACE INTO app_settings (key, value, updated_at) VALUES ('migrated_nse_lot_sizes_2026', '1', ?);",
      [new Date().toISOString()]
    );
  }

  // Migrate positions table for self-learning entry context, exit labels, live WS scrip code, MFE/MAE & multi-leg spreads
  const posInfo = dbInstance.exec('PRAGMA table_info(positions);');
  const posCols = new Set(posInfo?.[0]?.values?.map((row) => String(row[1])) || []);
  for (const [col, defSql] of [
    ['exit_event', 'TEXT'],
    ['entry_context_json', 'TEXT'],
    ['option_scrip_code', 'INTEGER'],
    ['lowest_price', 'REAL'],
    ['mfe_pct', 'REAL'],
    ['mae_pct', 'REAL'],
    ['peak_reached_at', 'TEXT'],
    ['time_to_mfe_min', 'REAL'],
    ['post_exit_15m_price', 'REAL'],
    ['post_exit_15m_pct', 'REAL'],
    ['post_exit_checked_at', 'TEXT'],
    ['spread_group_id', 'TEXT'],
    ['spread_type', 'TEXT'],
    ['leg_role', 'TEXT'],
    ['net_credit', 'REAL'],
    ['max_loss_cap', 'REAL'],
  ]) {
    if (!posCols.has(col)) {
      dbInstance.run(`ALTER TABLE positions ADD COLUMN ${col} ${defSql};`);
    }
  }

  // Migrate users table for username, lockout, and per-user live broker access
  const userInfo = dbInstance.exec('PRAGMA table_info(users);');
  const userCols = new Set(userInfo?.[0]?.values?.map((row) => String(row[1])) || []);
  const userAdds = [
    ['username', 'TEXT'],
    ['failed_login_attempts', 'INTEGER NOT NULL DEFAULT 0'],
    ['is_locked', 'INTEGER NOT NULL DEFAULT 0'],
    ['locked_at', 'TEXT'],
    ['lock_reason', 'TEXT'],
    ['is_active', 'INTEGER NOT NULL DEFAULT 1'],
    ['deactivated_at', 'TEXT'],
    ['deactivated_reason', 'TEXT'],
    ['can_live_trade', 'INTEGER NOT NULL DEFAULT 0'],
    ['execution_broker', "TEXT NOT NULL DEFAULT '5paisa'"],
  ];
  for (const [col, defSql] of userAdds) {
    if (!userCols.has(col)) {
      dbInstance.run(`ALTER TABLE users ADD COLUMN ${col} ${defSql};`);
    }
  }
  dbInstance.run('CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username ON users(username);');

  // Migrate sessions table for live last_seen_at tracking
  const sessInfo = dbInstance.exec('PRAGMA table_info(sessions);');
  const sessCols = new Set(sessInfo?.[0]?.values?.map((row) => String(row[1])) || []);
  if (!sessCols.has('last_seen_at')) {
    dbInstance.run('ALTER TABLE sessions ADD COLUMN last_seen_at TEXT;');
  }

  dbInstance.run('CREATE INDEX IF NOT EXISTS idx_login_audit_user_ts ON login_audit(user_id, created_at);');
  dbInstance.run('CREATE INDEX IF NOT EXISTS idx_login_audit_ts ON login_audit(created_at);');
  dbInstance.run('CREATE INDEX IF NOT EXISTS idx_resets_user ON password_reset_tokens(user_id, created_at);');
}

function persistDbNow() {
  if (persistTimer) {
    clearTimeout(persistTimer);
    persistTimer = null;
  }
  if (!sqlDb) return;
  saveQueued = false;
  const data = sqlDb.export();
  const buf = Buffer.from(data);
  const tmpPath = `${CONFIG.dbPath}.tmp`;
  fs.mkdirSync(path.dirname(CONFIG.dbPath), { recursive: true });
  fs.writeFileSync(tmpPath, buf, { mode: 0o600 });
  fs.renameSync(tmpPath, CONFIG.dbPath);
}

function flushDb() {
  if (!saveQueued && !persistTimer) return;
  persistDbNow();
}

function schedulePersist() {
  if (saveQueued) return;
  saveQueued = true;
  const delay = Math.max(0, Number(CONFIG.dbPersistDebounceMs || 0));
  const doFlush = () => {
    persistTimer = null;
    try {
      persistDbNow();
    } catch (err) {
      saveQueued = false;
      console.error('Failed to persist SQLite DB:', err.message);
    }
  };
  if (delay === 0) {
    setImmediate(doFlush);
  } else {
    persistTimer = setTimeout(doFlush, delay);
    persistTimer.unref?.();
  }
}

function normalizeParams(params = []) {
  return params.map((v) => {
    if (v === undefined) return null;
    if (typeof v === 'boolean') return v ? 1 : 0;
    return v;
  });
}

function all(sql, params = []) {
  if (!sqlDb) throw new Error('Database not initialized');
  const stmt = sqlDb.prepare(sql);
  try {
    stmt.bind(normalizeParams(params));
    const rows = [];
    while (stmt.step()) {
      rows.push(stmt.getAsObject());
    }
    return rows;
  } finally {
    stmt.free();
  }
}

function get(sql, params = []) {
  const rows = all(sql, params);
  return rows[0] || null;
}

let inTransaction = false;

function run(sql, params = [], { sync = true } = {}) {
  if (!sqlDb) throw new Error('Database not initialized');
  sqlDb.run(sql, normalizeParams(params));
  if (inTransaction) return;
  if (sync) {
    persistDbNow();
  } else {
    schedulePersist();
  }
}

function transaction(fn) {
  if (!sqlDb) throw new Error('Database not initialized');
  sqlDb.run('BEGIN TRANSACTION;');
  inTransaction = true;
  try {
    const result = fn();
    sqlDb.run('COMMIT;');
    inTransaction = false;
    persistDbNow();
    return result;
  } catch (err) {
    inTransaction = false;
    try {
      sqlDb.run('ROLLBACK;');
    } catch {
      // ignore rollback errors
    }
    throw err;
  }
}

module.exports = {
  initDb,
  all,
  get,
  run,
  transaction,
  persistDbNow,
  flushDb,
};
