# MarketScope Next — Decision-Support & Options Automation Tool (Python + Node.js)

> **Security:** This separate project copy excludes local credentials and generated data. Keep it private unless you intend to publish it and have reviewed all code and dependencies. Never commit `.env`, `data/marketscope.db`, `data/.app_secrets.json`, or broker credentials.

A local desktop decision-support workbench for **stocks, Nifty 50, Bank Nifty, and options** combining six Python modules with a Node.js API and interactive web dashboard.

> **Shareable HTML Guide & Flowcharts:** Open [`docs/marketscope_guide.html`](docs/marketscope_guide.html) in any browser (works completely offline, includes Light/Dark mode and Print-to-PDF) for the full visual README, 3 architecture & trading flowcharts, feature catalog, subscription plans, and API reference.
>
> **Interactive Capability Showcase:** Open [`docs/marketscope_capabilities.html`](docs/marketscope_capabilities.html) offline to demo the 4-step workflow, live **Watcher & `tested=True` Trigger Simulator**, 5 strategies, option-chain safety gates, **Profit Drop Exit (`PROFIT_LOCK`) simulator**, and multi-user 5paisa architecture.

---

## Core Modules & Dashboard Tabs

1. **Support & Resistance Confluence Engine** ([`engine/levels.py`](engine/levels.py))
   - Daily & Weekly Classic, Camarilla, and Fibonacci Pivot Points
   - Clustered fractal swing highs/lows, dynamic EMAs (20 / 50 / 200), Bollinger Bands, ATR expected 1-day range, and psychological round numbers
   - Combines technical levels with Option Chain OI walls into scored **Confluence Resistance & Support Zones**

2. **Option Chain Analyzer** ([`engine/options_analyzer.py`](engine/options_analyzer.py))
   - Top Call OI walls (resistance) and Put OI walls (support)
   - Fresh writing vs. short-covering / unwinding classification (`Change in OI`)
   - Put-Call Ratio (overall & near-ATM), Max Pain strike, IV Skew, and ATM Straddle implied move

3. **5paisa OpenAPI Read-Only Adapter** ([`engine/broker_5paisa.py`](engine/broker_5paisa.py))
   - Fetches live NSE historical candles and nearest-expiry Option Chain OI/LTP/IV via official `py5paisa` SDK
   - **Strictly read-only:** never calls order placement, modification, or cancellation endpoints
   - Credentials loaded locally from `.env` (never hardcoded or sent anywhere except 5paisa's API)

4. **Financial News Sentiment Analyzer** ([`engine/news_sentiment.py`](engine/news_sentiment.py))
   - Ensemble scoring using **`vaderSentiment`** (`0.55×`), **`TextBlob`** (`0.20×`), and a curated **financial-domain lexicon** (`beat`, `upgrade`, `rally`, `order win`, `FII inflow`, `miss`, `downgrade`, `margin pressure`, `selloff`, `probe`, etc.)
   - Optional **`ProsusAI/finbert`** transformer upgrade (`--finbert` if `transformers` + `torch` are installed)
   - Pulls live headlines from **`yfinance`** (`Ticker.news`) and **Google News RSS** (`feedparser`, India locale for NSE tickers), falling back to clearly labeled offline demo headlines if unavailable
   - Votes as the 4th signal in **Signal Synthesis** alongside Technical Trend, Options PCR, and ML Ensemble

5. **Nifty 50 Bulk Downloader & Scanner** ([`engine/nifty50_downloader.py`](engine/nifty50_downloader.py))
   - Verified **December 2026** list of all **50 Nifty 50 constituents** across 20 sectors plus `^NSEI` and `^INDIAVIX`
   - Fast **`yfinance`** batch download with automatic per-ticker retry fallback
   - Saves individual OHLCV CSVs to `data/nifty50/<SYMBOL>.csv`, plus `_nifty50_snapshot.csv` and `_summary.json` breadth stats (advancers/decliners, above EMA 50, distance to 20d high, Daily Pivot `R1`, trend state)
   - Clicking any row in the **News & Nifty 50** scanner loads that stock from local cache (`nifty50_cache`)

6. **Walk-Forward ML & Backtesting Engine** ([`engine/ml_backtest.py`](engine/ml_backtest.py))
   - Chronological walk-forward validation purges each model's full forward-label horizon; folds with too little post-purge training data are skipped, including in the triple-barrier meta-model
   - Compares **Logistic Regression**, **Random Forest**, and **Gradient Boosting** (+ equal-weight 3-Model Ensemble)
   - Separate **Next Resistance Touch Probability** model (probability future High touches Daily Pivot `R1` within the horizon)
   - Non-overlapping out-of-sample backtest with transaction cost/slippage deduction (bps), equity curve vs. Buy & Hold, Sharpe ratio, max drawdown, profit factor, win rate, feature importance, and low-confidence warnings (e.g., when AUC is near 0.50)
   - When the optional news filter is enabled, unavailable or demo-only news blocks the signal rather than passing it through

**Dashboard Tabs (`http://localhost:3050`):**
- **Levels & Confluence** — Candlestick chart with hover crosshair, EMA 20/50, R1/R2/S1/S2 overlays, Signal Synthesis (4 votes), ATR range, and Pivot/Fibonacci matrix
- **Options & OI Walls** — Mirrored Call vs. Put OI bar chart, Max Pain marker, PCR/Straddle/Skew cards, top OI wall tables, and Option Chain CSV uploader
- **ML & Backtest** — Directional probability gauge, R1 touch probability, out-of-sample equity curve, model comparison table, feature importance bars, and trade log
- **News & Nifty 50** — Sentiment polarity meter, scored headlines table, Nifty 50 breadth KPIs, bulk downloader, search/sector filter, and clickable 50-stock scanner

## Trading Controls & Post-Trade Review

- Optional pre-trade guardrails cap same-day loss streaks, aggregate open-plus-new position risk, and equity drawdown; each is disabled at `0` until configured.
- The server uses the NSE holiday calendar for session-hours checks and adjusts calculated option expiries to the prior trading day when required.
- No new paper or live position is opened between 09:00 and 09:15 IST (pre-open session); exits and previews still work.
- 5paisa fills are checked against the broker order book when available. Unconfirmed live fills and incomplete spread rollbacks appear as persistent reconciliation alerts in the dashboard.
- Live open-position P&L uses the 5paisa derivative market feed for known ScripCodes, refreshes from the web client every 15 seconds when WebSocket ticks are unavailable, and retains the last confirmed mark rather than substituting a theoretical price when the live quote fails.
- The dashboard's trade review reports realized R-multiples, expectancy, SQN, drawdown, and coaching cues. Its Monte Carlo panel bootstraps the user's closed-trade R-multiples; it is a scenario simulation, not a forecast.
- Trade review also groups closed trades into 30-minute NSE entry windows and uses robust Student-t Bayesian MCMC to estimate strategy edge. It requires at least eight independent sessions per candidate and reports no recommendation when evidence is weak; it does not simulate from candle-only data or switch strategies automatically.
- Manual CE/PE entries now show a backend pre-trade preview of the selected contract, quote source/evaluation time, quantity, premium outlay, stop/target, estimated round-trip fees, and risk-gate results. Confirming submits through the normal live validation and idempotent order path; previews are estimates, not guaranteed fills.
- Manual single-position submissions accept an `Idempotency-Key` header so a retry can return the original result instead of placing a duplicate order.

### First 30m Breakout (Strategy Selector)

A separate fixed-rule strategy. Pick its card in **Strategy Selector & Trade Entry** (or in the Automation tab's Strategy Mode): the fixed values are saved to its own automation config without starting it. Start it in Paper or Live mode from Trade Entry or the Automation tab. It needs verified 5paisa market data.

- NIFTY, 1 lot, ATM, nearest expiry. Buys CE (PE) when a completed 5-minute candle closes above (below) the high (low) of the previous six candles. Signal candles run from 09:45 to before 15:00 IST.
- Stop 20 premium points below the fill, trailing 30 points below the highest premium seen. No target or profit lock. Square-off at 15:15.
- One entry attempt per day per mode, including a failed or unconfirmed order. New entries are blocked after a ₹1,500 daily loss.
- The stop is monitored by this app; no stop order is sent to the broker. The machine must stay awake and connected while a position is open.
- Starting it pauses other watchers in the same mode. A server restart stops it.

---

## Desktop Installation

### Prerequisites
- **Python 3.10+** — on Windows, check **"Add Python to PATH"** during installation
- **Node.js 18+ LTS**
- **Git** *(recommended so you can pull updates with one command)*

### Option A: Clone From GitHub (Recommended)
```bash
git clone https://github.com/Shaileshkaran/marketscope-next.git
cd marketscope-next
```

### Option B: Unzip Desktop Archive
Unzip `marketscope-next.zip` into a local folder (e.g., `C:\MarketScope\MarketScope-Next`).

### First-Time Setup & Launch

#### Windows (One-Click)
1. Double-click **`setup_windows.bat`**
   - Creates `.venv`
   - Installs Python dependencies from `engine\requirements.txt` (`numpy`, `pandas`, `scikit-learn`, `scipy`, `yfinance`, `requests`, `py5paisa`, `vaderSentiment`, `textblob`, `feedparser`)
   - Installs Node.js dependencies (`express`)
   - Copies `.env.example` → `.env` if missing
2. *(Optional, for live 5paisa data)* Edit `.env` in Notepad and add your credentials (see [5paisa Setup](#connecting-your-5paisa-account-read-only)).
3. Double-click **`start_windows.bat`** — starts the server and opens `http://localhost:3050` in your browser. Keep the console window open while using MarketScope. To restart, just run it again: the previous instance is closed automatically (no Ctrl+C or Y/N needed). `start_mac_linux.sh` does the same.

#### macOS / Linux
```bash
chmod +x setup_mac_linux.sh start_mac_linux.sh
./setup_mac_linux.sh
# (Optional) edit .env with your 5paisa credentials
./start_mac_linux.sh
```

### Pulling Future Updates
```bash
git pull origin main
```
If new dependencies were added, re-run `setup_windows.bat` (Windows) or `./setup_mac_linux.sh` (macOS/Linux). Your `.env` and `data/nifty50/` files are gitignored and will not be overwritten.

---

## Connecting Your 5paisa Account (Read-Only)

1. Open `.env` in the project root (created from `.env.example`).
2. Fill in your 5paisa OpenAPI credentials:
   ```env
   FIVEPAISA_APP_NAME=your_app_name
   FIVEPAISA_APP_SOURCE=your_app_source
   FIVEPAISA_USER_ID=your_user_id
   FIVEPAISA_PASSWORD=your_api_password
   FIVEPAISA_USER_KEY=your_user_key
   FIVEPAISA_ENCRYPTION_KEY=your_encryption_key
   FIVEPAISA_CLIENT_CODE=your_client_code

   # Option 1 (recommended): daily JWT AccessToken (expires daily at 11:59 PM IST)
   FIVEPAISA_ACCESS_TOKEN=your_daily_access_token

   # Option 2: 60-minute OAuth RequestToken (auto-exchanged & cached in data/.5paisa_session.json)
   # 5PAISA_RESPONSE_TOKEN=your_oauth_request_token

   # Option 3: TOTP login (requires TOTP enabled in 5paisa Security Settings; `pip install pyotp` for secret)
   # FIVEPAISA_PIN=your_4_digit_pin   # or FIVEPAISA_MPIN
   # FIVEPAISA_TOTP_SECRET=your_base32_totp_secret
   # FIVEPAISA_TOTP=current_6_digit_totp
   ```
   *(Both `FIVEPAISA_*` and `5PAISA_*` aliases such as `5PAISA_APP_NAME`, `5PAISA_USER_KEY`, and `5PAISA_CLIENT_ID` are supported.)*

   **Daily token without copy-paste (Windows):** stop MarketScope, then double-click `refresh_token_and_start.bat`. Sign in on the 5paisa page that opens; the RequestToken is captured, verified, saved to `.env`, and MarketScope starts. The default redirect is `http://127.0.0.1:5511/callback` (override with `FIVEPAISA_RESPONSE_URL`). If the redirect is not captured, paste the redirected URL into the terminal. On macOS / Linux run `.venv/bin/python engine/refresh_5paisa_token.py`.
3. Verify the connection (prints boolean status only — never prints secret values):
   - **macOS / Linux:** `.venv/bin/python engine/analyze.py --check-5paisa --pretty`
   - **Windows:** `.venv\Scripts\python.exe engine\analyze.py --check-5paisa --pretty`
4. In the dashboard, select **`5paisa Live (OHLCV + Option Chain)`** from the **Data Source** dropdown and click **Run Analysis**.

> **Security note:** `.env`, `data/5paisa_scrips_cache.csv`, and `data/.5paisa_session.json` are listed in `.gitignore` so they are never committed or pushed to GitHub.

---

## Direct Python CLI Usage

You can run every analytics script directly without the web UI.

### Engine validation tests

Run the focused Python regression tests from the project root:

```bash
python -m unittest discover -s tests -v
```

### macOS / Linux
```bash
# 1. Download 2y daily OHLCV CSVs for all 50 Nifty stocks + ^NSEI + ^INDIAVIX
.venv/bin/python engine/nifty50_downloader.py --period 2y --pretty

# Check cached Nifty 50 download summary / list all 50 tickers
.venv/bin/python engine/nifty50_downloader.py --status --pretty
.venv/bin/python engine/nifty50_downloader.py --list --pretty

# 2. Score live financial news sentiment (add --finbert if transformers/torch installed)
.venv/bin/python engine/news_sentiment.py --symbol "RELIANCE.NS" --pretty
.venv/bin/python engine/news_sentiment.py --symbol "^NSEI" --offline --pretty

# 3. Full analysis JSON across any source mode
.venv/bin/python engine/analyze.py --symbol "RELIANCE.NS" --source nifty50_cache --horizon 3 --pretty
.venv/bin/python engine/analyze.py --symbol "RELIANCE.NS" --source live --horizon 1 --pretty
.venv/bin/python engine/analyze.py --symbol "^NSEI" --source sample --horizon 3 --pretty
.venv/bin/python engine/analyze.py --symbol "^NSEI" --source 5paisa --horizon 1 --pretty
.venv/bin/python engine/analyze.py --symbol "^NSEI" --source csv --csv my_ohlcv.csv --options-csv my_chain.csv --pretty
```

### Windows (PowerShell / CMD)
Replace `.venv/bin/python` with `.venv\Scripts\python.exe`:
```bat
.venv\Scripts\python.exe engine\nifty50_downloader.py --period 2y --pretty
.venv\Scripts\python.exe engine\news_sentiment.py --symbol "RELIANCE.NS" --pretty
.venv\Scripts\python.exe engine\analyze.py --symbol "RELIANCE.NS" --source nifty50_cache --horizon 3 --pretty
.venv\Scripts\python.exe engine\analyze.py --check-5paisa --pretty
```

### Optional FinBERT Upgrade (Deep-Learning Sentiment)
The default stack (`vaderSentiment` + `textblob` + custom financial lexicon) is lightweight and fast on CPU. If you want `ProsusAI/finbert` transformer scoring too (~500 MB–2 GB download):
```bash
# macOS / Linux
.venv/bin/pip install transformers torch
.venv/bin/python engine/news_sentiment.py --symbol "RELIANCE.NS" --finbert --pretty

# Windows
.venv\Scripts\python.exe -m pip install transformers torch
.venv\Scripts\python.exe engine\news_sentiment.py --symbol "RELIANCE.NS" --finbert --pretty
```
If `transformers`/`torch` are not installed, `--finbert` automatically falls back to VADER + TextBlob + Finance Lexicon.

---

## Expected CSV Formats

- **OHLCV CSV:** `date,open,high,low,close,volume` (minimum 35 rows; 250+ recommended for walk-forward ML CV)
- **Option Chain CSV:** `strike,call_oi,call_chg_oi,call_iv,call_ltp,put_oi,put_chg_oi,put_iv,put_ltp` (flexible headers such as `Strike Price`, `CE OI`, `PE OI`, `CE Chng in OI`, `PE Chng in OI` are also accepted)
- Download starter templates directly from the running dashboard at `http://localhost:3050/api/template/ohlcv` and `http://localhost:3050/api/template/options`.

## Node.js API Endpoints

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | Node.js & Python `.venv` status |
| `GET /api/presets` | Preset ticker list |
| `GET /api/5paisa/status` | Boolean presence of 5paisa `.env` vars (no secrets exposed) |
| `GET /api/nifty50/status` | Cached Nifty 50 breadth summary & stock table |
| `POST /api/nifty50/download` | Run `yfinance` bulk download for all 50 stocks (`{ period, interval }`) |
| `GET /api/news?symbol=...` | Refresh news sentiment for a ticker (add `&finbert=1` optionally) |
| `POST /api/analyze` | Full technical + options + news + ML walk-forward analysis |
| `GET /api/auto/review?mode=paper&days=0` | Closed-trade expectancy, risk statistics, breakdowns, and coaching |
| `POST /api/auto/montecarlo` | Bootstrap equity paths from closed-trade R-multiples |
| `POST /api/auto/time-machine` | Shadow-only pre-entry replay of the rest of the 5m session (CE/PE target vs stop odds) |
| `POST /api/auto/reconciliation/:id/resolve` | Mark a broker reconciliation alert as manually verified |
| `POST /api/auto/open` | Open a position; supports `Idempotency-Key` for safe request retries |

---

## Project Layout

```text
MarketScope-Next/
├── engine/
│   ├── analyze.py             # Unified JSON CLI entry point
│   ├── data_loader.py         # Demo, Yahoo Finance, and CSV loaders
│   ├── broker_5paisa.py       # Read-only 5paisa OpenAPI adapter
│   ├── levels.py              # Pivots, Fibonacci, swing clusters, confluence zones
│   ├── options_analyzer.py    # OI walls, PCR, Max Pain, IV skew, straddle move
│   ├── news_sentiment.py      # VADER + TextBlob + lexicon (+ optional FinBERT)
│   ├── nifty50_downloader.py  # All 50 Nifty constituents yfinance bulk downloader
│   ├── ml_backtest.py         # Walk-forward ML direction, R1 touch, backtester
│   ├── walk_forward.py        # Shared purged chronological fold generator
│   ├── nse_calendar.py        # NSE holidays and trading-day expiry adjustment
│   ├── nse_holidays.json      # Official NSE trading holiday calendar
│   ├── trade_review.py        # Trade review metrics and Monte Carlo simulator
│   ├── auto_trader.py         # Stdin/stdout CLI and backwards-compatible exports
│   ├── trading_pricing.py     # Option pricing, expiry, and contract metadata
│   ├── trading_market_data.py # Market snapshots and 5paisa market-data helpers
│   ├── trading_strategy.py    # Regime, meta-label, news, and risk-sizing logic
│   ├── trading_options.py     # Contract analysis and defined-risk spreads
│   ├── trading_decision.py    # Signal evaluation and strategy orchestration
│   ├── trading_orders.py      # Quotes, order execution, and learning actions
│   └── requirements.txt
├── server/
│   └── index.js               # Cross-platform Express server & Python bridge
├── public/
│   ├── index.html             # 4-tab dashboard UI
│   ├── styles.css
│   └── app.js                 # Inline SVG charts, scanner, and API client
├── .env.example               # Local 5paisa credentials template
├── .gitignore                 # Excludes .env, .venv, node_modules, data/nifty50/
├── setup_windows.bat / start_windows.bat
└── setup_mac_linux.sh / start_mac_linux.sh
```

---

## Troubleshooting

- **Windows says `python` or `node` not found:** Re-install Python checking **"Add Python to PATH"** and Node.js LTS, then reopen Command Prompt and run `setup_windows.bat`.
- **5paisa live fetch falls back to demo:** `FIVEPAISA_ACCESS_TOKEN` expires every day at **11:59 PM IST**. Generate a fresh token, update `.env`, and re-run `--check-5paisa`.
- **`yfinance` times out on 1–2 Nifty stocks:** The downloader automatically retries missed stocks individually; if Yahoo rate-limits temporarily, wait 1–2 minutes and click **Download All 50 Stocks** again.
- **ML warnings about weak AUC (~0.50):** Short or noisy price histories can behave close to a coin flip. Do not force trades on low-confidence probabilities; inspect ROC-AUC, Brier score, and net return after costs.

---

## Subscriptions (Razorpay), User Accounts & Paper Testing

MarketScope now includes self-hosted user accounts (SQLite via pure-WASM `sql.js` — zero native C++ build tools required), subscription plans powered by **Razorpay**, an **AES-256-GCM encrypted per-user broker vault**, and an **automated CE/PE options execution engine** ([`engine/auto_trader.py`](engine/auto_trader.py)).

Signal evaluation also returns a `strategy_candidates.vwap_reversion` shadow result when 5m data is available. It only considers RANGE_BOUND sessions with a confirmed VWAP/TWAP stretch and reversal, skips confirmed trend days, and does not change the main action or place orders.

### Subscription Tiers
| Plan | Price | Included Features |
| --- | --- | --- |
| **Free** | ₹0 | Levels & Confluence, News Sentiment, **Paper Trading Sandbox (₹1,00,000 virtual wallet)** & Paper PnL Graph |
| **Pro** | ₹999/mo · ₹9,990/yr | Everything in Free + Options & OI Walls, ML & Backtest, Nifty 50 Scanner, Live Yahoo/5paisa Data, CSV Uploads |
| **Auto-Trade** | ₹2,499/mo · ₹24,990/yr | Everything in Pro + **Link Your Own 5paisa Credentials**, Live Automated CE/PE Execution, Risk Guardrails & Kill Switch |

### First-Time Desktop Testing (No Live Keys Required)
1. Start the server (`./start_mac_linux.sh` or `start_windows.bat` or `npm start`).
2. Click **Sign In / Register** and create an account. *(The **first** registered user on a fresh database automatically becomes **Admin** unless `ADMIN_EMAIL` is set in `.env`.)*
3. Open **Auto-Trade & PnL** to test paper trading immediately:
   - Choose `AUTO` (CE/PE by spot direction & resistance/support), `CE Only`, or `PE Only`
   - Configure strike offset (`ATM` / `ITM1` / `OTM1` / `OTM2`), lots, SL %, Target %, Trailing SL %, resistance buffer %, max daily loss, and cooldown
   - Click **Evaluate Signal**, then **Preview CE Trade** / **Preview PE Trade** to inspect the contract, estimated exposure, exit levels, and risk checks before choosing **Confirm & Open**; or use **Simulate Tick (Paper)** / **Run 1-Day Replay (Paper)** to see the interactive **PnL Over Time** SVG graph
   - Click **Kill Switch (Close All)** to pause automation and flatten all open positions
4. Open **Broker & Billing** to test **Razorpay Sandbox Checkout** (enabled automatically when `RAZORPAY_KEY_ID` / `RAZORPAY_KEY_SECRET` are blank in `.env`) and the **Self-Hosted Admin Console**.

### Switching to Live Razorpay Billing
Add your keys in `.env` and restart the server:
```env
RAZORPAY_KEY_ID=rzp_live_xxxxxxxxxxxx
RAZORPAY_KEY_SECRET=your_razorpay_secret
RAZORPAY_WEBHOOK_SECRET=your_webhook_secret
RAZORPAY_SANDBOX_FALLBACK=false
```
Point your Razorpay Dashboard webhook to `https://yourdomain.com/api/webhooks/razorpay` for `payment.captured`, `order.paid`, and `payment.failed`.

### Per-User Broker Credentials Vault (5paisa)
- Auto-Trade subscribers can link their own 5paisa OpenAPI credentials under **Broker & Billing**.
- Secrets are encrypted at rest with **AES-256-GCM**, never returned in API responses (masked client code only), and passed to [`engine/auto_trader.py`](engine/auto_trader.py) strictly over **stdin JSON** — never via CLI arguments or logs.

### Checklist Before Going Public
- [ ] Run behind an HTTPS reverse proxy (Nginx, Caddy, or Cloudflare Tunnel)
- [ ] Set `HOST=0.0.0.0`, `NODE_ENV=production`, `SECURE_COOKIES=true`, and `ALLOWED_ORIGINS=https://yourdomain.com` in `.env`
- [ ] Set explicit strong values for `APP_SESSION_SECRET` and `APP_ENCRYPTION_KEY` (64 hex chars) and back up `data/marketscope.db`
- [ ] Disable `RAZORPAY_SANDBOX_FALLBACK=false` and configure live Razorpay keys + webhook secret
- [ ] Verify end-to-end paper + minimal-lot live testing and confirm applicable SEBI / exchange compliance requirements before accepting public trading users

---

## Disclaimer

This tool is for **research, decision-support, and self-hosted automation testing only — not financial advice**. Markets are noisy, options trading carries substantial risk of loss, and past out-of-sample backtests do not guarantee future results. Always test thoroughly in **Paper Trading mode** first, treat resistance as a price **zone** rather than an exact number, and pair any setup with explicit stop-losses and daily loss limits.
