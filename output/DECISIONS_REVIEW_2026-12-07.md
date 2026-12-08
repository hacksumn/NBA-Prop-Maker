# Open-Items Review — 2026-12-07

- **Status:** Decided; none of the items below are implemented yet
- **Decision owner:** Jake
- **Scope:** Walkthrough of the 17 open items (NEEDS JAKE, BLOCKER, RESEARCH, DATA CHECK, VERIFY, PROSPECTIVE, PRIORITY, REVIEW, YELLOW, MONITOR, GAP).
- **Merge note:** The GitHub copy of `DECISIONS.md` is behind the local one (ends at DEC-062). This file is standalone so it cannot conflict. Fold each entry into the local `DECISIONS.md` under its existing DEC number and update `TASKS.md` / `STATUS.md` there.
- **Source caveat:** Several source lines were cut off in the exported list (end of DEC-087, DEC-117, DEC-118, DEC-104, DEC-109, DEC-108, DEC-105, the DEC-123 receipt filename, and the "BLOCKER before enabling live_fet…" heading). Nothing below depends on the missing text, but check the full local entries.

---

## Decisions

| # | Item | Decision | Action owner |
|---|------|----------|--------------|
| 1 | DEC-087 — retire other dashboards | Keep the hosted dashboard only. Retire `output/dashboard_latest.html` generation and the Streamlit console (`vegas_gui.py`, `run_gui.bat`). The run-a-command buttons are given up. Keep `output/archive/`. | Code change pending |
| 2 | BLOCKER — `_select_best_contract_lines` | Fix before enabling the live feature: recompute every line-dependent field (edge, support flags, sanity result) for the alternate line and rerun the gates. Live feature stays off until then; main line only in the meantime. | Code change pending |
| 3 | DEC-082 — published price in candidate ROI | Look up the published price from `picks_history.csv` during grading. No schema change to `candidates_history.csv`. Needs a reliable join key. | Code change pending |
| 4 | DEC-128 — AST-only and availability/minutes candidates | Forward shadow test only. Production models unchanged. No promotion without Jake's approval. | Pending |
| 5 | DEC-123 — Dec 1 actuals mismatch | Verify all eight against the official NBA final box score. Rewrite only values the official source confirms, keep a receipt, then re-confirm selected W/L and profits are unchanged. | Pending |
| 6 | DEC-119 — verify shadow lanes | Jake checks after the next 07:30 run (bundled in the checklist below). | Jake |
| 7 | DEC-119 — PRA/PR UNDER lane review | Keep criteria as written: at least 30 new settled dates and 300 binary outcomes per lane, date-clustered intervals, vs always-UNDER and market, correlated lanes. No automatic promotion. Must be reconciled with DEC-118 before any live use. | Scheduled review |
| 8 | DEC-118 — two-sided replacement | Frozen, research mode. No live betting until at least 30 new dates and 300 selected binary paper outcomes show whole-date 95% intervals supporting lower log loss than market and positive ROI. | Monitoring |
| 9 | DEC-117 — direction-biased selection | Stays open as the umbrella for DEC-118. Live policy (including the OVER ban) unchanged until DEC-118 clears. Separate audit of the six-family hard bans and OVER/UNDER eligibility asymmetry, evaluated apart from probability accuracy. | Audit pending |
| 10 | 2026-11-23 review — live calibration/abstention | No threshold tuning. Log fixed, same-offer market-offset EV for every live pick. Staking level on live picks is **left open** (Jake has not decided). | Jake (stake level) |
| 11 | YELLOW — missed cards (11/13, 11/18) | Apply four fixes: (1) task "wake the computer to run this task", (2) run as soon as possible after a missed start, (3) review power-plan sleep timers, (4) write smoke-check failure output to a log. Cause is unconfirmed; "machine asleep at 07:30" is an inference. | Jake / pending |
| 12 | YELLOW — smaller items | (a) `generate_predictions(use_feature_cache=False)` must not save the shared cache (`nba_props.py` ~6594). (b) DEC-092 guard prints an explicit PASS and stops hashing `ppp_ridge_model.pkl` (rewritten by Layer 2 every run). (c) Gitignore the 97.6 MB weekly candidate OOF CSV (GitHub limit 100 MB); assumes it is regenerable by the weekly run. | Code change pending |
| 13 | DEC-109 — market probability history | Continue prospective monitoring as written. | Monitoring |
| 14 | DEC-108 — PRA/PTS bands | Continue per-lane monitoring, both bands frozen. Recheck the PRA offers-per-slate rate in a few weeks (first snapshot had only 3 PRA offers, so 300 outcomes may not be reachable). | Review in a few weeks |
| 15 | DEC-106 — game-total coverage, scaling OFF | Bundled into the post-run checklist. Game-environment scaling stays OFF; not to be enabled without a separate chronological evaluation. | Jake |
| 16 | DEC-105 — freeze A at 0.10 | Keep A frozen at 0.10. Review after at least 30 newly completed dates (from 2026-11-21) and 300 new binary candidates, retaining rejected offers, prop splits and date-cluster uncertainty. | Monitoring |
| 17 | DEC-104 — weekly retrain audit gap | Build a 2026-27 forward comparison of candidate vs production using the same pre-game information. Production unchanged until it shows evidence. The audit currently only scores rows where production OOF exists (ends 2026-05-18). | Code change pending |

## Post-run checklist (after the 07:30 run on 2026-12-08)

- **DEC-119:** log shows `Shadow lane pra_under_ev01_gap10` / `pr_under_ev01_gap10` lines; `shadow_lanes_history.csv` only grew; hosted Models tab shows the season-forward table and the two new lanes.
- **DEC-106:** run reports actual game-total coverage and scaling OFF.
- **DEC-105:** run logs the cutoff and retains it.

## Still open

- Live staking level while calibration is unresolved (item 10).
- Full text of the truncated source lines listed above.
