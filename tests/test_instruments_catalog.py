"""Pure-stdlib unit tests for engine/instruments_catalog.json and symbol sanitization."""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT_DIR / "engine" / "instruments_catalog.json"


class TestInstrumentsCatalog(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))

    def test_indices_include_nifty_banknifty_and_sensex(self) -> None:
        syms = [item["symbol"] for item in self.catalog["indices"]]
        self.assertEqual(syms, ["^NSEI", "^NSEBANK", "^BSESN"])
        for item in self.catalog["indices"]:
            self.assertEqual(item["currency"], "INR")
            self.assertEqual(item["asset_type"], "index")

    def test_nifty50_has_50_unique_nse_stocks(self) -> None:
        n50 = self.catalog["nifty50"]
        syms = [item["symbol"] for item in n50]
        self.assertEqual(len(n50), 50)
        self.assertEqual(len(set(syms)), 50)
        self.assertTrue(all(s.endswith(".NS") for s in syms))
        self.assertIn("BSE.NS", syms)
        self.assertIn("M&M.NS", syms)
        self.assertIn("BAJAJ-AUTO.NS", syms)
        self.assertIn("ETERNAL.NS", syms)
        self.assertIn("SHRIRAMFIN.NS", syms)

    def test_sensex30_has_30_unique_bse_stocks(self) -> None:
        sx = self.catalog["sensex30"]
        syms = [item["symbol"] for item in sx]
        self.assertEqual(len(sx), 30)
        self.assertEqual(len(set(syms)), 30)
        self.assertTrue(all(s.endswith(".BO") for s in syms))
        self.assertIn("SHRIRAMFIN.BO", syms)
        self.assertIn("ETERNAL.BO", syms)
        self.assertIn("M&M.BO", syms)
        self.assertNotIn("TRENT.BO", syms)

    def test_all_symbols_globally_unique_and_nonempty_metadata(self) -> None:
        all_items = [
            *self.catalog["indices"],
            *self.catalog["nifty50"],
            *self.catalog["sensex30"],
            *self.catalog["us"],
        ]
        syms = [item["symbol"] for item in all_items]
        self.assertEqual(len(syms), len(set(syms)))
        self.assertEqual(len(all_items), 84)
        for item in all_items:
            self.assertTrue(item.get("label"))
            self.assertTrue(item.get("name"))
            self.assertTrue(item.get("group"))
            self.assertIn(item.get("currency"), ("INR", "USD"))

    def test_js_sanitize_symbol_preserves_ampersand_hyphen_caret(self) -> None:
        script = (
            "const { sanitizeSymbol } = require('./server/security');"
            "const out = ['^BSESN', 'M&M.NS', 'M&M.BO', 'BAJAJ-AUTO.NS', 're li;ance.ns'].map(sanitizeSymbol);"
            "console.log(JSON.stringify(out));"
        )
        proc = subprocess.run(
            ["node", "-e", script],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
        result = json.loads(proc.stdout.strip())
        self.assertEqual(result, ["^BSESN", "M&M.NS", "M&M.BO", "BAJAJ-AUTO.NS", "RELIANCE.NS"])


if __name__ == "__main__":
    unittest.main()
