# Two-sided replacement (DEC-118, November 24, 2026)

The workspace is in **research mode**. Daily collection/grading continues. Legacy
cards are research, not current betting suggestions. `picks_latest.csv` is empty;
the prior snapshot is preserved as `legacy_research_latest.csv` and in retention.
Historical picks, outcomes and staking preferences are unchanged.

## Selection

The new selector reads every supported FanDuel paired main-line offer directly,
before legacy prop/direction gates. It evaluates OVER and UNDER with complementary
probabilities, a shared +1% EV minimum, -200 favorite limit, and a maximum positive
model-market probability gap of 10 percentage points. There is no 50% probability
floor, forced pick count, or direction quota. At most one contract per player/prop/
slate survives, ranked by EV. Pending team reports and uncertain player availability
exclude both sides. Missing team/player context also blocks selection.

Only valid pre-tip, nonfuture quotes at most 24 hours old, on the Chicago slate
date, are scored. Half-point main lines are supported; integer contracts are
excluded until the model can estimate push probability. Old PrizePicks behavior
is outside this change. Legacy hard bans remain only in the comparison path.

## Model and replay

`market_probability_v3.py` learns a shared, regularized linear correction to the
fixed FanDuel logit, with prop intercepts and 19 prior-history distribution/minutes/
rest features. Training-only scaling is clipped to +/-3; corrections to +/-0.5
logits. Ten prior appearances are required; missing history falls back to the
market. The market logit is not duplicated as a learned input.

Reproduce in a NEW directory:

```powershell
python scripts/train_two_sided.py --features output/model_improvement_20261124/features.csv --output-dir output/two_sided_<new_run>
```

Add `--install-research` to replace only `output/two_sided_model.json`, with
retention. It refuses installation while mode is live. It never modifies the
production model directory or activates betting.

Training ends April 19; tuning April 20-May 4 chooses among market, v1, and shared
linear penalties 0.02/0.2/2.0. Calibration uses May 5-31 (available rows end May 18).
Settings are then frozen and evaluated on October 21-November 23. The selected
penalty is 0.02. Research model training ends May 18; prospective start is Nov 25.

On 9,857 season contracts, log loss is 0.688290 versus market 0.688177; the paired
date-cluster difference interval crosses zero. On the identical 8,467 incumbent
offers: new 0.687712, incumbent 0.690309, market 0.687779. The complete price-rule
replay selects 858 offers (5 OVER, 853 UNDER), loses 38.7284 flat units, ROI -4.51%.
Historical availability was not recorded reliably, so that replay omits availability
filters rather than inventing past statuses. November was already inspected;
this is retrospective and does not establish a profitable edge. No betting promotion.

`output/two_sided_20261124/` contains the predeclared specification, evaluation,
model and complete per-offer replay. The Nov 24 cached-receipt smoke recorded 195
offers per side, with 14 UNDER paper selections. Its quotes/injury context were
cached: this verifies wiring, not executable prices or prospective performance.

## Records, dashboard and release

`two_sided_history.csv` keeps the first pre-tip offer per player/prop/direction/
slate/model/runtime version; reruns do not alter it. Both selected and rejected
sides are stored, including exact prices and reasons. `two_sided_latest.csv`
is a retained snapshot. Grading uses the existing WIN/LOSS/PUSH/DNP settlement
rules, separately from real published history. The old shadow histories remain
unchanged; the replacement's log provides the two-sided comparison.

Today and Models display separate OVER/UNDER counts, rejection reasons, calibration
and selected-only paper returns, separated by model and runtime version. Every
dashboard tab shows research-only status; no stake plan is generated. Staking
preferences remain $100 per single, one $60-$100 all-picks parlay, no daily cap.

Daily Step 1.9 grades the new history and writes a release review. Manual review:

```powershell
python scripts/review_two_sided.py --output output/two_sided_<new_review>.json
```

Only the exact frozen model/runtime, valid pre-tip captures on/after its prospective
start, and binary outcomes count. Both sides contribute calibration evidence once
per contract; only selected bets contribute ROI. Release requires 30 completed
dates, 300 selected binary bets, an upper whole-date 95% log-loss-difference bound
below zero, and a lower 95% ROI bound above zero. Bootstrap: 10,000 draws, seed 118.
Failing or insufficient evidence never activates betting.

After a reviewed passing report, retain/copy it to `two_sided_release.json` and
explicitly set `selection_mode.json` to `{"schema_version":1,"mode":"live",
"model_sha256":"<exact reviewed artifact SHA-256>"}`. Counts alone are insufficient.
Missing/malformed metadata, mismatched model/runtime hashes, failed scoring, or
invalid prices fail closed. Setting mode back to research pauses publication
immediately; prior models and historical records remain available. Do not restore
the old UNDER-only selector as an automatic fallback.

Verification: full suite 489 tests/134 subtests passed (330 existing warnings),
followed by 31 focused tests/10 subtests after final source/half-point guards.
Desktop 1440px/mobile 390px Today/Models render with no browser errors or page
overflow. The 74 root production model artifacts match the pre-research hashes.
No commit or push was performed.

