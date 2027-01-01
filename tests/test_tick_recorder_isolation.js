const assert = require('assert');
const { TickRecorder } = require('../server/tickRecorder');

async function run() {
  const rec = new TickRecorder();

  // 1. Auto-starts on 5paisa and exposes pinned benchmark indices
  const st1 = rec.markSourceSelected('5paisa');
  assert.strictEqual(st1.enabled, true, 'should auto-enable on 5paisa');
  assert.strictEqual(st1.autoStarted, true);
  assert.deepStrictEqual(st1.pinnedSymbols, ['^NSEI', '^NSEBANK', 'FINNIFTY']);

  // 2. Switching source away does NOT stop recording
  const st2 = rec.markSourceSelected('sample');
  assert.strictEqual(st2.enabled, true, 'should keep recording when switching to sample');
  const st3 = rec.markSourceSelected('live');
  assert.strictEqual(st3.enabled, true, 'should keep recording when switching to live');

  // 3. Dedupe keys by exch:exchType:token so colliding tokens across segments are not dropped
  const baseTick = { token: 12345, ltp: 100.5, bid: 100.0, ask: 101.0, volume: 500, bidSize: 10, askSize: 20 };
  assert.strictEqual(rec.recordTick({ ...baseTick, exch: 'N', exchType: 'C' }), true, 'first N:C tick saved');
  assert.strictEqual(rec.recordTick({ ...baseTick, exch: 'N', exchType: 'C' }), false, 'duplicate N:C tick deduped');
  assert.strictEqual(rec.recordTick({ ...baseTick, exch: 'B', exchType: 'C' }), true, 'same token on B:C NOT dropped');
  assert.strictEqual(rec.recordTick({ ...baseTick, exch: 'N', exchType: 'D' }), true, 'same token on N:D NOT dropped');

  // Prevent timer from keeping process alive
  rec.stopTimer();
  rec.buffers.clear();
  rec.bufferedLines = 0;

  console.log('test_tick_recorder_isolation.js PASSED (3/3)');
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
