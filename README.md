<div align="center">
  <h1>🏀 Fresh Start NBA Prop Predictor</h1>
  <p><strong>A First-Principles Machine Learning System for NBA Player Props</strong></p>

  <img src="https://img.shields.io/badge/Python-3.11+-blue.svg" alt="Python Version">
  <img src="https://img.shields.io/badge/ML-scikit--learn-orange.svg" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Picks_Graded-1%2C281-informational.svg" alt="Picks Graded">
  <img src="https://img.shields.io/badge/Win_Rate-54.1%25-success.svg" alt="Win Rate">
  <img src="https://img.shields.io/badge/Status-Active-brightgreen.svg" alt="Status">
  <img src="https://img.shields.io/badge/Dashboard-Command_Center-red.svg" alt="Command Center">
</div>

---

> **Fresh Start NBA** is a fully automated, first-principles NBA player prop prediction engine. It runs every morning on Windows via Task Scheduler — fetching last night's box scores, scraping today's PrizePicks lines, grading yesterday's picks, and generating a ranked list of today's best prop bets. No manual input required.

---

## 📊 Live Performance (as of April 5, 2026)

| Metric | Value |
|---|---|
| **Overall Pick Win Rate** | **54.1%** (693 W / 588 L) |
| **Total Graded Picks** | 1,281 |
| **Betslip Win Rate** | **26.1%** (12 W / 34 L) |
| **Total Graded Betslips** | 46 |
| **Data Coverage** | 77,890 player-game rows · 800 unique players · 3 seasons |
| **PrizePicks Lines Tracked** | 29,986 rows · 364 players |
| **Last Box Score Date** | 2026-04-04 |

### Model Accuracy (Regression — MAE / Over-Under Accuracy)

| Prop | MAE | O/U Accuracy |
|---|---:|---:|
| **PTS** | 4.08 | 71.4% |
| **TRB** | 1.75 | 64.4% |
| **AST** | 1.31 | 60.6% |
| **STL** | 0.69 | 53.4% |
| **TOV** | 0.87 | 56.0% |
| **BLK** | 0.49 | 33.0% |

### Advanced Model Snapshot (Market-Scoring AUC)

| Prop | Real-Line Hit Rate | Market Sign Accuracy | Meta AUC |
|---|---:|---:|---:|
| **BLK** | 74.3% | 74.0% | **0.846** |
| **STL** | 71.8% | 64.9% | 0.548 |
| **AST** | 58.0% | 51.4% | 0.558 |
| **TRB** | 55.6% | 49.1% | 0.527 |
| **TOV** | 56.3% | 50.9% | 0.476 |
| **PTS** | 50.5% | 49.6% | 0.488 |

---

## ⚙️ How It Works — The 5-Layer Engine

The prediction engine is built on five stacked analytical layers. Each one removes a specific source of noise from the raw data.

| Layer | Module | What It Does |
|---|---|---|
| **L1 — PBP Foundation** | `pbp_fetcher.py` | Fetches and caches possession-level play-by-play data from the NBA API |
| **L2 — PPP Engine** | `ppp_engine.py` | Converts PBP into Pace-adjusted PPP using Ridge Regression to isolate true talent from opponent quality |
| **L3 — Usage & Injury** | `usage_injury_model.py` | Redistributes usage/minutes when stars sit out; applies efficiency penalties for forced shots |
| **L4 — Luck Regression** | `luck_regression_model.py` | Regresses opponent FT% and 3PT% to league average; uses expected eFG% instead of hot/cold streaks |
| **L5 — Blowout Discount** | `blowout_discount_model.py` | Filters garbage time from training data (≥25pt Q3, ≥15pt Q4, ≥10pt final 3 min) |

### The Daily Pipeline (`run_daily.py`)

```
NBA API (box scores)  →  nba_data.csv
                              ↓
                       pbp_fetcher.py  →  hist_cache/pbp_dates/
                              ↓
                       ppp_engine.py  (Ridge Regression)
                              ↓
               usage_injury_model.py + minutes_model.py
                              ↓
                    luck_regression_model.py
                              ↓
                  blowout_discount_model.py
                              ↓
              feature_pipeline.py  →  trained models (models/)
                              ↓
                     nba_props.py predict
                              ↓
         picks_latest.csv + betslips_latest.csv (HTML built separately)
```

---

Overview shows one logged-picks record: existing saved history, continued from Nov 25 with the highest 10 original-model confidence scores from the first retained daily morning snapshot at/after 07:30 Chicago. Lines, confidence and source timestamps are retained before tip; future quotes and post-tip rows are excluded. Betting-export flags do not control this metric. Earlier historical daily counts varied. Replacement-model experiments are excluded. Dec 3 independent verification: 152-95 plus 13 DNP, 10 pending, with a complete source-linked ledger (DEC-126).

## 🖥️ Operator Entry Points

Use the scheduled pipeline or the local dashboard:

DailySafe runs at 07:30 Central. After generation, step 10 persists the graded season record in `output/tracked_picks_history.csv`, update status in `output/tracked_record_status.json`, and a dated receipt in `output/record_runs/`. The page shows the last results update and graded slate, warns about missed updates/incomplete results, and checks every five minutes for a new published version (also when returning to an open tab). Direct-file HTML remains a snapshot. Refresh an already-open pre-DEC-127 page once to load this behavior.

**1. Automated Morning Pipeline (Production)**
```bat
run_morning.bat  →  run_daily.py
```
Scheduled via Windows Task Scheduler at ~9am. Runs the full pipeline: game logs, auto-grading, PrizePicks lines, all 5 modeling layers, projection merge, optional weekly retrain, and live pick generation.

**2. Command Center (Manual Control)**
```bat
run_dashboard.bat
```
Builds `output/dashboard_pro.html`, starts a server at `http://127.0.0.1:8765`, and opens the new dashboard. Keep the console window open. Click **Generate today's picks** to run the existing protected `PicksNow` action: refresh FanDuel lines, grade/update daily data, and generate predictions using cached modeling layers, with weekly retraining skipped. This uses the configured Odds API credentials and its normal credits. The button shows progress, exposes a retained run log, rejects duplicate active runs, and rebuilds/reloads the dashboard afterward. Research mode and all existing publication gates still apply; a successful run can produce zero betting picks. Commands run locally; the hosted page and directly opened HTML remain viewable snapshots and explain how to launch local controls. Both manual PicksNow and scheduled DailySafe rebuild and publish the hosted page. Direct `python run_daily.py` prepares data; use `run_morning.bat` or the operator actions for automatic page delivery.

`run_gui.bat` and `python vegas_gui.py` now open this same dashboard; the Streamlit console is retired. `nba_props.py predict` no longer generates `dashboard_latest.html` or dated legacy HTML reports. Existing reports in `output/archive/` are retained. The old latest HTML is archived once and replaced by a link to the new page. The desktop dashboard shortcut opens `run_dashboard.bat` to enable command controls.

Builds one self-contained HTML page (no server, no libraries) from the existing history, summary, model and log files, with circular dials, pie/donut charts and official NBA team logos (embedded from `scripts/dashboard_assets/logos/<ABBR>.svg`, so the page works offline; a team whose file is missing or invalid loads from the NBA's CDN when you are online and shows a team-coloured badge offline, and the page's warning banner says so): season record and equity curve, today's card with the gate board, results analytics, a searchable pick explorer, gate and CLV audits, the model lab, betslips, system health, and the decision log. It only reads project files and writes the single HTML file; it never touches `data/`, `models/` or any history file. It is rebuilt automatically at the end of the scheduled `DailySafe` run (a failure there is logged and never affects the run), and `run_dashboard.bat` rebuilds it on demand; the page shows its own age and turns red after 26 hours. An optional wallpaper (`scripts/dashboard_assets/wallpaper.jpg`, embedded when present) shows through the glass panels; the image button next to the theme toggle switches it off. On a desktop browser the side-menu icons are animated 3D icons (they tilt toward the pointer; the phone layout keeps flat icons). The page uses the Dime City Data street-poster look: the graffiti logo in the header (`scripts/dashboard_assets/brand.webp`, embedded; if the file is missing or not a real image the header shows the text title and the banner says so), only red, black and white with green reserved for positive figures (a test pins this), graffiti panel titles in Sedgwick Ave Display (SIL Open Font License; `scripts/dashboard_assets/SedgwickAveDisplay-Regular.ttf` and `OFL.txt`, embedded so the page works offline) and a heavy italic face for every number (DEC-112). The Models tab also shows the paper-only shadow results (the market-anchored probability model's evaluation and prospective record, and the two UNDER lanes; DEC-108/109/110); they read `output/market_probability_shadow.json`, its evaluation file and the two shadow history files, and say "collecting" until those history files exist. Integrity problems it finds (orphan rows, all-DNP dates, duplicate slip labels) are flagged on the page, never silently fixed. A desktop shortcut named "Jake's NBA Dashboard" opens `run_dashboard.bat` (icon: `scripts/dashboard_assets/dashboard.ico`); to recreate it, make a shortcut to that batch file and point its icon at the `.ico`. An opt-in step at the end of `DailySafe` (`Invoke-DashboardPublish` in `scripts/project_operator.ps1`) can also upload the page to a free, public Cloudflare Pages link. Its settings live in the git-ignored `scripts/dashboard_publish.local.json` (template: `scripts/dashboard_publish.example.json`), because the link's unguessable name must not be pushed to this public repo. It uploads only a copy of the page, a tiny version descriptor and `noindex` headers, skips a page that was not rebuilt in that run, and never affects the run; set `"enabled": false` to stop it. Anyone with the link sees the whole page, including stake amounts. **Cloudflare login:** the 07:30 scheduled task must be able to read the login, and the Claude desktop app is a packaged app that redirects everything it writes under `AppData` into a private folder the scheduled task cannot see (DEC-102). So the login is kept in `%USERPROFILE%\.fresh_start_nba\cloudflare` (named by `wranglerConfigHome` in the settings file) and is created by double-clicking `scripts\cloudflare_login.bat` from a normal window, never from inside the Claude app. Run it again only if the log says the login is missing or expired.

---

## 🚀 Quick Start

### 1. Install Requirements
```bash
pip install pandas numpy scikit-learn requests nba_api playwright openpyxl
playwright install chromium
```

### 2. Configure PrizePicks (One-Time Setup)
PrizePicks uses Cloudflare bot detection. The scraper tries a **direct API call first** (works most days). If that fails, it falls back to your Chrome profile.

```bash
# Windows — set your Chrome profile path
set PRIZEPICKS_CHROME_PROFILE=C:\Users\<YourUsername>\AppData\Local\Google\Chrome\User Data
```

### 3. Run Daily Operations

The Odds API key is read from the `ODDS_API_KEY` environment variable; do not put
the key in source code or commit it. In Windows, add a user environment variable
named `ODDS_API_KEY` with your rotated key under **Edit environment variables for
your account**, then restart the terminal before running the pipeline.

```bash
# Full morning run (recommended)
python run_daily.py

# Full refresh — re-pull all seasons from scratch
python run_daily.py --full-refresh

# Only update prop lines
python run_daily.py --lines-only

# Only update game logs
python run_daily.py --logs-only

# Skip the 5-layer modeling (data fetch only)
python run_daily.py --skip-layers

# Generate predictions only
python nba_props.py predict

# Retrain all models
python nba_props.py train
```

### 4. Launch the Dashboard
```bash
run_dashboard.bat
# run_gui.bat is a compatibility launcher for the same dashboard
```

### 5. Automate via Windows Task Scheduler
Double-click or schedule `run_morning.bat` at ~9am daily. All output is appended to `logs/morning_task.log`.

---

## 📂 Project Structure

```text
Fresh_Start_NBA/
│
├── run_daily.py              # Master daily orchestrator — runs everything in order
├── nba_props.py              # Prediction engine (train / predict / backtest)
├── vegas_gui.py              # Compatibility launcher for the local Command Center
│
├── ppp_engine.py             # Layer 2: Pace/PPP opponent-adjusted ratings
├── pbp_fetcher.py            # Layer 1: Fetches and caches PBP data
├── usage_injury_model.py     # Layer 3: Usage rate and injury replacement model
├── luck_regression_model.py  # Layer 4: Luck regression / variance removal
├── blowout_discount_model.py # Layer 5: Garbage time filtering
│
├── feature_pipeline.py       # Modular feature engineering class
├── train_advanced_models.py  # Advanced model training script
├── calibrate_confidence.py   # Confidence score calibration
├── prizepicks_scraper.py     # PrizePicks prop line scraper
├── nba_scraper.py            # NBA.com game log scraper (via nba_api)
├── minutes_model.py          # Minutes projection model
├── minutes_deviation.py      # Minutes deviation tracker
│
├── run_morning.bat           # Windows batch launcher for Task Scheduler
├── run_gui.bat               # Compatibility launcher for run_dashboard.bat
│
├── data/
│   ├── nba_data.csv                  # Master box score dataset (77k+ rows)
│   ├── historical_lines.csv          # All PrizePicks lines ever scraped (30k+ rows)
│   ├── player_projections_today.csv  # Today's merged projection file (consumed by picker)
│   ├── projection_archive/           # Archived daily projection snapshots
│   └── hist_cache/pbp_dates/         # Cached PBP CSVs by date
│
├── models/
│   ├── bias.json                     # Per-prop bias correction values
│   ├── bias_advanced.json            # Advanced model bias corrections
│   ├── results.json                  # Regression MAE + O/U accuracy metrics
│   ├── training_results.json         # Advanced training metrics + AUC scores
│   ├── confidence_calibrator.pkl     # Isotonic regression confidence calibrator
│   └── [per-prop XGB + meta .pkl files]
│
├── output/
│   ├── picks_latest.csv              # Today's filtered live picks
│   ├── picks_history.csv             # All historical picks (graded WIN/LOSS/PUSH)
│   ├── betslips_latest.csv           # Current betslips
│   ├── betslips_history.csv          # All betslips with graded results
│   ├── dashboard_latest.html         # Retired dashboard redirect (archives retained)
│   └── archive/                      # Dated output snapshots
│
├── colab_notebooks/                  # Jupyter notebooks for EDA and model training
├── logs/                             # Daily execution logs
├── .streamlit/config.toml            # Streamlit theme configuration
│
├── CLAUDE.md                         # AI assistant context — read first
├── ARCHITECTURE.md                   # Deep-dive first-principles model architecture
├── PROJECT_STATE.md                  # Current performance metrics and known issues
├── CHANGELOG.md                      # Version history
├── feature_cols.json                 # Active feature column list
└── feature_cols_advanced.json        # Advanced feature column list
```

---

## 🛠 Tech Stack

| Component | Technology |
|---|---|
| **Language** | Python 3.11+ |
| **ML Models** | scikit-learn (GradientBoosting, RandomForest, Ridge, Isotonic Calibration) |
| **Advanced Models** | XGBoost (per-prop edge models + meta classifiers) |
| **Data Sources** | `nba_api`, PrizePicks public API |
| **Dashboard** | HTML Command Center with local Python command server |
| **Automation** | Windows Task Scheduler + `.bat` launchers |
| **Output** | CSV, Excel, HTML dashboard |

---

## 📋 Known Issues

- No real-time injury/status feed — the system relies on detected absences and usage/minutes modeling as a proxy. Live injury feed integration is the highest-priority improvement.
- BLK model has strong AUC (0.846) but low raw O/U accuracy (33%) — high variance stat.
- Betslip win rate reflects parlay math; individual pick win rate is the more meaningful signal.
- **PrizePicks 403/429:** PrizePicks blocks direct API access via Cloudflare. The scraper falls back through three strategies: (1) direct API, (2) session cookie, (3) Playwright with real Chrome profile. When all fail, picks are generated against Odds API lines — a `LINE SOURCE WARNING` is printed to the log. Always check this warning before betting.
- **Step 1.6 betslip grading gap:** Betslip grading has no live NBA API fallback. If Step 1 missed a game date, betslips from that date stay UNGRADED until the next successful data fetch.

## 📊 picks_history.csv Column Reference

| Column | Description |
|---|---|
| `game_date` | Date picks were generated |
| `player`, `prop`, `line` | Player, stat type, and line used |
| `prediction`, `direction` | Model's projected value and OVER/UNDER call |
| `confidence` | Model confidence (0–100) |
| `actual`, `result` | Box score result and WIN/LOSS/PUSH grade |
| `pick_source` | `'market_model'`, `'structural_micro'`, or `'volume_fill'` |
| `line_source` | `'prizepicks'` or `'odds_api'` — track this for grading validity |

**`volume_fill` picks** are generated by a relaxed second pass when the primary filter produces fewer than 10 candidates. They are confidence-capped at 63% and should not be used as betslip legs.

---

## ⚠️ Disclaimer

This project is for **educational and research purposes only**. Sports betting involves risk, and past performance does not guarantee future results. Always gamble responsibly and within your means.

---

<div align="center">
  <i>Built by Jake — Fresh Start NBA · Last updated April 5, 2026</i>
</div>
