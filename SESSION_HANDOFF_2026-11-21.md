# Session handoff, written 2026-11-21 about 11:00 CST

Use this to continue in a new Claude window with full context. It is a summary; the project's own notes are the source of truth.

## Paste this into the new window

> Read `SESSION_HANDOFF_2026-11-21.md` and `CLAUDE.md`, then the live notes `output/STATUS.md`, `output/TASKS.md` and `output/DECISIONS.md` (newest entries are DEC-104 to DEC-114). Summarize the current state in bullets, then wait for my instruction. Do not commit or push unless I ask. Keep replies short and in plain language.

(Your saved memory also loads automatically: the never-delete-data rule, the CodeRabbit path, and the dashboard design rules.)

## What this project is

Jake's automated NBA player-prop system. Real money is bet from its output. It runs from Windows Task Scheduler at 07:30 (`FreshStartNBA-DailySafe`), plus TrainingRefresh (09:30), FanDuelClosing (11:00) and WeeklyCandidate (Sundays 14:00). Strict anti-leakage rules are in `CLAUDE.md`.

## Where things stand right now

- **Git:** branch `fix/dec-078-082-review-fixes`. HEAD equals GitHub's branch tip, `3b7a535` (pushed). GitHub `master` is untouched (`26c9d3b`). The repo is **public**. No pull request is open.
- **Uncommitted (waiting for Jake's go-ahead):** the DEC-113 and DEC-114 notes and my updates to `output/STATUS.md` and `TASKS.md`, the rebuilt `output/dashboard_pro.html`, the daily-run outputs (picks, candidates, CLV, gate runs, a training receipt) and the two new shadow history CSVs. `output/.write_locks/*.lock` are transient lock files: **do not commit them**.
- **This morning's 07:30 run (2026-11-21): worked.** Rebuild OK, upload OK (30 s for the 2.7 MB page), run completed 07:47. The scheduled read-only check (`check-restyled-dashboard-2026-11-21`) reported PASS. So `[VERIFY — DEC-112]` is done.
- **Shadow logs now exist:** `output/shadow_lanes_history.csv` has 41 offers (3 PRA, 38 PTS) and `output/market_probability_history.csv` has 356 offers, all for 2026-11-21 and all **ungraded**. They are graded after games finish (daily Step 1.9), so the first results should show after the 2026-11-22 run. The review minimums (300 settled offers, and 30 settled dates for the market model) are far away and are counts only, never a promotion.
- **Tests:** `python -m pytest -q` passed 456 at the last full run (no code changed after that, only notes). `tests/test_build_dashboard.py` alone: 104.

## What was done in this long session (decision numbers are in `output/DECISIONS.md`)

1. **Dashboard** (`scripts/build_dashboard.py` plus `scripts/dashboard_assets/`): 30 NBA logos embedded offline; daily rebuild at the end of the 07:30 run (DEC-083 to 088); traded-player team fix and a staleness banner (age shown, red after 26 hours); optional wallpaper (DEC-089); 3D menu icons on desktop only (DEC-090); renamed "Jake's NBA Dashboard" (DEC-098); desktop shortcut with an icon (DEC-099).
2. **Public hosting:** free Cloudflare Pages link, uploaded by `Invoke-DashboardPublish` in `scripts/project_operator.ps1` after each rebuild (DEC-100). The link did not change. Find it in `scripts/dashboard_publish.local.json` (git-ignored): `https://<project>.pages.dev`. Do not write the project name into any tracked file.
3. **Why it went stale once, and the fix (DEC-102):** the Claude desktop app is a packaged Windows app that redirects `AppData` writes to a private folder, so a Cloudflare login made inside it was invisible to Task Scheduler. The login now lives in `C:\Users\jakep\.fresh_start_nba\cloudflare` (setting `wranglerConfigHome`, narrow scopes). To redo it: double-click `scripts\cloudflare_login.bat` from a normal window, never from inside the Claude app.
4. **Git history cleanup (DEC-101):** a 138 MB backup file was removed from the unpushed history in a throwaway clone; the file is still on disk and in `C:\Users\jakep\Downloads\Fresh_Start_NBA-backups\pre-rewrite-20261117.bundle`.
5. **Models tab shadow section (DEC-110):** shows the market-anchored probability model (DEC-109: tiny gain over the market, not a betting edge) and the two paper-only UNDER lanes (DEC-108). Read-only.
6. **Dime City Data restyle (DEC-111, DEC-112):** graffiti logo (`brand.webp`), red/black/white look, graffiti title font (Sedgwick Ave Display, SIL OFL, with `OFL.txt`, embedded), heavy italic number face. Full suite passed.
7. **Scheduled read-only checks** of the 07:30 run were created for 11-20 and 11-21 (DEC-103, DEC-113). A manual upload of the restyled page was done at 01:05 on 11-21 (DEC-114).
8. **Kaggle dataset question (no changes made):** the notebook `nba-closing-lines-and-ats-results-8744-parameters` trains a network to predict the game winner from the market's own odds. It scores 63% on 263 games, below the 69.1% you get by picking the closing favorite. The dataset (2024-25 only, game-level consensus lines, CC BY 4.0) has no props and no FanDuel prices, and closing lines would be leakage at 9 AM. Verdict: skip the notebook; the data is marginal.

## Open items, in rough priority

1. **Commit and push** the uncommitted notes and rebuilt page, when Jake says so. Do not include `output/.write_locks/`.
2. **Pending question for Jake:** should I check whether the training data already has historical game spreads? Training code defaults `team_spread` to 0.0 when absent (`train_advanced_models.py` near line 531; the live value comes from ESPN in `nba_props.py` near lines 3585 to 3703). It decides whether any backfill is worth considering. A better long-term idea: log ESPN game spread and total daily into an append-only file with timestamps.
3. **Jake's calls (not decided):** the browser-tab title and menu tooltip still say "Jake's NBA Dashboard"; the desktop shortcut icon (`dashboard.ico`) still has the old colours; the grayscale wallpaper; the logo's own cyan highlights (left untouched); the break-and-restore checks for the logo and restyle safeguards were never run.
4. **After the 2026-11-22 run:** confirm the first shadow results are graded and appear on the Models tab.
5. **Cloudflare follow-ups:** Pages is Cloudflare's legacy path, so if uploads ever fail with a delegation notice, move the step to Workers static assets. The private Claude page (claude.ai artifact `H3JPDxtcMjHGAUdJYvZzKG`) is now redundant and can be deleted. Manual `PicksNow` and `PredictCached` runs do not republish the page; only the 07:30 run does.
6. **Merging:** the branch has not been merged or turned into a pull request; that is Jake's call. Other open items from the other session are in `output/TASKS.md`.

## Working rules and Jake's preferences

- **Never delete or overwrite saved data** (history files are append-only; deletion is Jake's decision only, DEC-070). Plan first for anything that touches features, schemas, splits, odds merges, grading or models.
- **Commit and push only when asked.** Before pushing, scan for large files (GitHub rejects over 100 MB) and secrets. The upload is slow (about 0.25 MB per second), so push big changes in steps.
- **Ask before downloading any file** (name, source, size). Jake approved the Sedgwick Ave Display font; a plain `curl` download was blocked earlier.
- **Dashboard design rules (saved in memory):** red, black and white; **green only on positive figures**; numbers must be easy to read; team logos keep their NBA colours. A test (`PaletteTests`) enforces the palette.
- **Jake's style:** wants to *see* results, dislikes repeated or padded replies, prefers short plain language. A project Stop hook re-prompts whenever work is open; answer it once, briefly, and do not loop. Do not change hook or settings files without asking.
- **Never break the morning run.** Test risky changes in a scratch copy first. The dashboard and upload steps are non-fatal by design; keep them that way.

## Practical notes for working here

- Use the Bash tool; the PowerShell tool is sometimes disabled. Call `powershell.exe` from Bash when needed. Git Bash rewrites `/create`-style switches, so run `MSYS_NO_PATHCONV=1 schtasks ...`.
- Scheduled-run logs mix ASCII and UTF-16 lines: strip NUL bytes before searching `logs/scheduled_dailysafe.log`.
- Working-tree text files are CRLF (git autocrlf). Python helpers that read with `Path.read_text` drop that, so keep line endings when editing.
- To preview the dashboard: build to a scratch path with `python scripts/build_dashboard.py --root . --out <path>`, serve that folder with a temporary `.claude/launch.json`, and delete the launch file afterwards.
- Session scratch folders (scripts, backups of pre-restyle files) live under `%TEMP%\claude\...` and can be cleared by a reboot. Anything worth keeping belongs in the project.
- Key files: `scripts/build_dashboard.py`, `scripts/dashboard_assets/` (`app.js`, `style.css`, `charts.js`, `template.html`, `brand.webp`, font, `logos/`), `scripts/project_operator.ps1`, `scripts/cloudflare_login.bat`, `tests/test_build_dashboard.py`, `tests/test_dashboard_rebuild_step.py`, `tests/test_dashboard_publish_step.py`, `output/dashboard_pro.html`.
