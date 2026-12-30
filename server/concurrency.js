const { CONFIG } = require('./config');

/**
 * Bounded FIFO concurrency semaphore to prevent spawning unbounded Python
 * subprocesses on a desktop/laptop host.
 */
function createSemaphore(maxConcurrent = 3, { maxQueue = 40 } = {}) {
  const limit = Math.max(1, Number.parseInt(maxConcurrent, 10) || 1);
  const queueLimit = Math.max(1, Number.parseInt(maxQueue, 10) || 40);
  let active = 0;
  let completed = 0;
  let rejected = 0;
  const waiters = [];

  function release() {
    active = Math.max(0, active - 1);
    const next = waiters.shift();
    if (next) {
      active += 1;
      next.resolve();
    }
  }

  function acquire() {
    if (active < limit) {
      active += 1;
      return Promise.resolve();
    }
    if (waiters.length >= queueLimit) {
      rejected += 1;
      const err = new Error('Server busy processing market analysis requests. Please retry in a few seconds.');
      err.status = 503;
      err.code = 'PYTHON_QUEUE_FULL';
      return Promise.reject(err);
    }
    return new Promise((resolve) => {
      waiters.push({ resolve });
    });
  }

  async function run(fn) {
    await acquire();
    try {
      const result = await fn();
      completed += 1;
      return result;
    } finally {
      release();
    }
  }

  function stats() {
    return {
      active,
      queued: waiters.length,
      maxConcurrent: limit,
      maxQueue: queueLimit,
      completed,
      rejected,
    };
  }

  return { run, stats };
}

/**
 * In-memory TTL cache with single-flight in-flight deduplication and
 * bounded LRU-style eviction.
 */
function createTtlCache({ ttlMs = 45000, maxEntries = 120 } = {}) {
  const defaultTtl = Math.max(0, Number.parseInt(ttlMs, 10) || 0);
  const limit = Math.max(10, Number.parseInt(maxEntries, 10) || 120);
  const store = new Map();
  const inflight = new Map();
  let hits = 0;
  let misses = 0;
  let deduped = 0;

  function pruneExpired(now = Date.now()) {
    for (const [k, entry] of store) {
      if (entry.expiresAt <= now) {
        store.delete(k);
      }
    }
  }

  function get(key) {
    if (defaultTtl <= 0) return null;
    const entry = store.get(key);
    if (!entry) return null;
    const now = Date.now();
    if (entry.expiresAt <= now) {
      store.delete(key);
      return null;
    }
    // Refresh recency for simple LRU eviction
    store.delete(key);
    store.set(key, entry);
    return entry;
  }

  function set(key, value, customTtlMs = defaultTtl) {
    const ttl = Math.max(0, Number.parseInt(customTtlMs, 10) || 0);
    if (ttl <= 0) return;
    const now = Date.now();
    if (store.size >= limit) {
      pruneExpired(now);
    }
    while (store.size >= limit) {
      const oldestKey = store.keys().next().value;
      if (oldestKey === undefined) break;
      store.delete(oldestKey);
    }
    store.set(key, {
      value,
      createdAt: now,
      expiresAt: now + ttl,
    });
  }

  function clear() {
    store.clear();
  }

  function clearByPrefix(prefix) {
    const pfx = String(prefix || '');
    if (!pfx) return 0;
    let removed = 0;
    for (const k of Array.from(store.keys())) {
      if (String(k).includes(pfx)) {
        store.delete(k);
        removed += 1;
      }
    }
    return removed;
  }

  async function getOrLoad(key, loader, { ttlMs: customTtl = defaultTtl, bypass = false, shouldCache = null } = {}) {
    if (!bypass) {
      const cached = get(key);
      if (cached) {
        hits += 1;
        return {
          value: cached.value,
          status: 'HIT',
          ageMs: Math.max(0, Date.now() - cached.createdAt),
        };
      }
      const existingPromise = inflight.get(key);
      if (existingPromise) {
        deduped += 1;
        const value = await existingPromise;
        return {
          value,
          status: 'DEDUP',
          ageMs: 0,
        };
      }
    }

    misses += 1;
    const loadPromise = Promise.resolve().then(loader);
    if (!bypass) {
      inflight.set(key, loadPromise);
    }

    try {
      const value = await loadPromise;
      const cacheValue = typeof shouldCache === 'function' ? Boolean(shouldCache(value)) : true;
      if (cacheValue) {
        set(key, value, customTtl);
      }
      return {
        value,
        status: cacheValue ? 'MISS' : 'BYPASS_FALLBACK',
        ageMs: 0,
      };
    } finally {
      if (!bypass && inflight.get(key) === loadPromise) {
        inflight.delete(key);
      }
    }
  }

  function stats() {
    pruneExpired();
    return {
      size: store.size,
      maxEntries: limit,
      ttlMs: defaultTtl,
      inflight: inflight.size,
      hits,
      misses,
      deduped,
    };
  }

  return { get, set, clear, clearByPrefix, getOrLoad, stats };
}

const pythonGate = createSemaphore(CONFIG.maxConcurrentPython, {
  maxQueue: CONFIG.maxPythonQueue,
});

const analyzeCache = createTtlCache({
  ttlMs: CONFIG.analyzeCacheTtlMs,
  maxEntries: CONFIG.analyzeCacheMaxEntries,
});

const newsCache = createTtlCache({
  ttlMs: CONFIG.newsCacheTtlMs,
  maxEntries: 60,
});

module.exports = {
  createSemaphore,
  createTtlCache,
  pythonGate,
  analyzeCache,
  newsCache,
};
