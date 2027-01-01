'use strict';

// Stops an already-running MarketScope server so the start scripts can launch a fresh one.
const { execFileSync } = require('child_process');
const fs = require('fs');
const path = require('path');
const { CONFIG } = require('../server/config');

const isWindows = process.platform === 'win32';
// Tells the old start_windows.bat window to close instead of waiting for a key press.
const marker = path.join(CONFIG.dataDir, '.restart');
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function run(cmd, args) {
  return execFileSync(cmd, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] });
}

function listeningPids(port) {
  if (!isWindows) {
    try {
      return run('lsof', ['-nP', `-iTCP:${port}`, '-sTCP:LISTEN', '-t']).split(/\s+/).filter(Boolean).map(Number);
    } catch (err) {
      if (err.status === 1) return [];
      throw err;
    }
  }
  const pids = run('netstat', ['-ano'])
    .split('\n')
    .map((line) => line.trim().split(/\s+/))
    .filter((c) => c[0] === 'TCP' && c[3] === 'LISTENING' && c[1].endsWith(`:${port}`))
    .map((c) => Number(c[4]));
  return [...new Set(pids)];
}

function commandLine(pid) {
  return isWindows
    ? run('powershell', ['-NoProfile', '-Command', `(Get-CimInstance Win32_Process -Filter 'ProcessId=${pid}').CommandLine`])
    : run('ps', ['-p', String(pid), '-o', 'command=']);
}

async function main() {
  const { port } = CONFIG;
  const pids = listeningPids(port);
  if (!pids.length) return;

  for (const pid of pids) {
    if (!/server[\\/]index\.js/.test(commandLine(pid))) {
      throw new Error(`Port ${port} is used by another program (PID ${pid}). Close it and start again.`);
    }
  }

  console.log(`Closing previous MarketScope instance on port ${port} ...`);
  fs.mkdirSync(CONFIG.dataDir, { recursive: true });
  fs.writeFileSync(marker, '');
  try {
    pids.forEach((pid) => process.kill(pid));
    for (let i = 0; i < 20 && listeningPids(port).length; i++) await sleep(250);
    if (listeningPids(port).length) throw new Error(`Previous instance on port ${port} did not stop.`);
    await sleep(1000);
  } finally {
    fs.rmSync(marker, { force: true });
  }
}

main().catch((err) => {
  console.error(err.message);
  process.exitCode = 1;
});
