const assert = require('assert');
const { FivePaisaWsFeed } = require('../server/fivePaisaWsFeed');

async function runTests() {
  const sockets = [];
  const loggedErrors = [];
  const originalConsoleError = console.error;

  class FakeWebSocket {
    constructor(url) {
      this.url = url;
      this.readyState = 0;
      sockets.push(this);
    }

    close() {
      this.readyState = 3;
    }
  }

  const feed = new FivePaisaWsFeed();
  console.error = (...args) => loggedErrors.push(args);
  try {
    const result = await feed.start({}, {
      wsUrl: 'ws://example.test/market-feed',
      WebSocketImpl: FakeWebSocket,
    });
    assert.strictEqual(result.ok, true);

    assert.doesNotThrow(() => sockets[0].onerror({ message: 'socket closed by peer' }));
    assert.strictEqual(feed.getStatus().lastError, 'socket closed by peer');
    assert(loggedErrors.some((args) => args[0] === '[5paisa-ws] WebSocket transport error:'
      && args[1] === 'socket closed by peer'));

    assert.doesNotThrow(() => sockets[0].onclose({ code: 1006, reason: 'transport lost' }));
    assert.strictEqual(feed.reconnectAttempt, 1);
  } finally {
    feed.stop();
    console.error = originalConsoleError;
  }

  console.log('test_fivepaisa_ws_feed.js PASSED');
}

runTests().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
