// First 30-minute breakout strategy: fixed rules, not editable from the generic config form.
const STRATEGY = 'FIRST_BREAKOUT_30M';
const ATTEMPT_EVENT = 'BREAKOUT_ENTRY_ATTEMPT';

const RULES = Object.freeze({
  name: 'First 30m Breakout',
  symbol: '^NSEI',
  lots: 1,
  lotSize: 65,
  stopPts: 20,
  trailPts: 30,
  lookbackBars: 6,
  entryFrom: '09:45',
  entryUntil: '15:00',
  squareOff: '15:15',
  maxDailyLoss: 1500,
});

const BAR_MS = 5 * 60 * 1000;

function isFirstBreakout(cfg) {
  return String(cfg?.strategy_mode || '') === STRATEGY;
}

/** Bars carry IST start times ("YYYY-MM-DD HH:MM"). Only a just-completed candle can signal. */
function detectBreakout(bars, nowMs = Date.now()) {
  const none = (reason) => ({ side: null, reason });
  const today = new Date(nowMs + 5.5 * 60 * 60 * 1000).toISOString().slice(0, 10);
  const done = (Array.isArray(bars) ? bars : [])
    .map((b) => ({ ...b, time: String(b.date).slice(11, 16), startMs: Date.parse(`${String(b.date).replace(' ', 'T')}:00+05:30`) }))
    .filter((b) => String(b.date).startsWith(today) && b.time >= '09:15' && b.startMs + BAR_MS <= nowMs)
    .sort((a, b) => a.startMs - b.startMs);
  const last = done[done.length - 1];
  if (!last) return none('Waiting for today\'s 5-minute candles.');
  if (nowMs - (last.startMs + BAR_MS) >= BAR_MS) return none(`Candle data is stale (latest ${last.time} IST).`);
  if (last.time < RULES.entryFrom) return none(`Building the range; entries start with the ${RULES.entryFrom} candle.`);
  if (last.time >= RULES.entryUntil) return none(`No new entries after ${RULES.entryUntil} IST.`);

  const prior = done.slice(-1 - RULES.lookbackBars, -1);
  if (prior.length < RULES.lookbackBars) return none('Not enough candles for a 30-minute range.');
  const high = Math.max(...prior.map((b) => Number(b.high)));
  const low = Math.min(...prior.map((b) => Number(b.low)));
  const close = Number(last.close);
  if (close > high) return { side: 'CE', reason: `${last.time} candle closed ${close.toFixed(2)} above 30m high ${high.toFixed(2)}.` };
  if (close < low) return { side: 'PE', reason: `${last.time} candle closed ${close.toFixed(2)} below 30m low ${low.toFixed(2)}.` };
  return none(`Inside 30m range ${low.toFixed(2)} – ${high.toFixed(2)} (last close ${close.toFixed(2)}).`);
}

module.exports = { STRATEGY, ATTEMPT_EVENT, RULES, isFirstBreakout, detectBreakout };
