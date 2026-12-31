#!/usr/bin/env python3
"""UTF-8 safe CLI entrypoint for engine.tick_analysis."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.tick_analysis import analyze_ticks


def main() -> int:
    raw = sys.stdin.buffer.read().decode("utf-8", "replace").strip()
    payload = json.loads(raw) if raw else {}
    res = analyze_ticks(payload)
    sys.stdout.write(json.dumps(res))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
