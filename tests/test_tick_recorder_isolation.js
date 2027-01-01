const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { TickRecorder } = require('../server/tickRecorder');

async function run() {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'ms-tick-rec-'));
  const stateFile = path.join(tmpDir, '.recorder_state.json');

  try {
    // 1. Default selection is NIFTY 50 (^NSEI) only — independent of Dashboard
    const rec = new TickRecorder({ stateFile });
    assert.deepStrictEqual(rec.getStatus().selectedSymbols, ['^NSEI'], 'default should be ^NSEI only');

    // 2. Auto-starts on 5paisa and persists state
    const st1 = rec.markSourceSelected('5paisa');
    assert.strictEqual(st1.enabled, true, 'should auto-enable on 5paisa');
    assert.strictEqual(st1.lastSource, '5paisa');

    // 3. Dedicated symbol selection filters spot indices & persists across restarts
    rec.setSelectedSymbols(['^NSEI']);
    assert.strictEqual(rec.recordTick({ exch: 'N', exchType: 'C', token: 999920005, symbol: '^NSEBANK', ltp: 52000 }), false, 'unselected index skipped');
    assert.strictEqual(rec.recordTick({ exch: 'N', exchType: 'C', token: 999920000, symbol: '^NSEI', ltp: 25200 }), true, 'default ^NSEI recorded');

    // 4. Dedupe keys by exch:exchType:token so colliding tokens across segments are not dropped
    const baseTick = { token: 12345, ltp: 100.5, bid: 100.0, ask: 101.0, volume: 500, bidSize: 10, askSize: 20 };
    assert.strictEqual(rec.recordTick({ ...baseTick, exch: 'N', exchType: 'C' }), true, 'first N:C tick saved');
    assert.strictEqual(rec.recordTick({ ...baseTick, exch: 'N', exchType: 'C' }), false, 'duplicate N:C tick deduped');
    assert.strictEqual(rec.recordTick({ ...baseTick, exch: 'B', exchType: 'C' }), true, 'same token on B:C NOT dropped');
    assert.strictEqual(rec.recordTick({ ...baseTick, exch: 'N', exchType: 'D' }), true, 'same token on N:D NOT dropped');

    // Change target to BANK NIFTY and verify persistence + simulated server restart auto-resume
    rec.setSelectedSymbols(['^NSEBANK']);
    rec.stopTimer();
    rec.buffers.clear();
    rec.bufferedLines = 0;

    // 5. Simulated restart with lastSource = '5paisa'
    const recBoot1 = new TickRecorder({ stateFile });
    assert.strictEqual(recBoot1.enabled, false, 'fresh instance starts paused before resumeOnBoot');
    assert.deepStrictEqual(recBoot1.getStatus().selectedSymbols, ['^NSEBANK'], 'persisted target loaded');
    const res1 = recBoot1.resumeOnBoot({ hasActive5PaisaConfig: false });
    assert.strictEqual(res1.resumed, true, 'auto-resumes on boot when 5paisa was last source');
    assert.strictEqual(recBoot1.enabled, true);
    assert.strictEqual(res1.status.autoReason, 'auto_resume_5paisa_live');
    recBoot1.stopTimer();

    // 6. Simulated restart when non-5paisa source & stopped, vs active 5paisa config in DB
    const stateFile2 = path.join(tmpDir, '.recorder_state_2.json');
    const rec2 = new TickRecorder({ stateFile: stateFile2 });
    rec2.markSourceSelected('sample');
    const resNo = rec2.resumeOnBoot({ hasActive5PaisaConfig: false });
    assert.strictEqual(resNo.resumed, false, 'stays paused when sample selected and no 5paisa config');
    const resYes = rec2.resumeOnBoot({ hasActive5PaisaConfig: true });
    assert.strictEqual(resYes.resumed, true, 'resumes when saved auto_config uses 5paisa');
    assert.deepStrictEqual(resYes.status.selectedSymbols, ['^NSEI'], 'defaults to NIFTY 50 on resume');
    rec2.stopTimer();

    console.log('test_tick_recorder_isolation.js PASSED (6/6)');
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
