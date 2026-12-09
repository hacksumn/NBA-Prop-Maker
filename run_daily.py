#!/usr/bin/env python3
"""
run_daily.py — NBA Prop Model Daily Orchestrator
=================================================
Runs the full 5-layer model stack every morning in sequence, then merges
all layer outputs into a single enriched projection file ready for betting.

Pipeline Execution Order:
    STEP 1   — NBA Game Logs          (nba_scraper → data/nba_data.csv)
    STEP 1.5 — Auto-grade picks       (picks_history.csv)
    STEP 1.6 — Auto-grade betslips    (betslips_history.csv)
    STEP 1.7 — CLV report             (scripts/clv_report.py → output/clv_summary.json)
    STEP 2   — PrizePicks Snapshot    (history only; Step 9 fetches sportsbook lines)
    STEP 3   — Layer 5: Blowout Index (blowout_discount_model → game_blowout_index.csv)
    STEP 4   — Layer 1: PBP Fetch     (pbp_fetcher → pbp_possessions_master.csv)
    STEP 5   — Layer 2: PPP Engine    (ppp_engine → team_ratings.csv, player_adj_ppp.csv)
    STEP 6   — Layer 3: Usage/Injury  (usage_injury_model → player_profiles.csv)
    STEP 7   — Layer 4: Luck Model    (luck_regression_model → player_luck_scores.csv)
    STEP 8   — Merge & Output         (→ data/player_projections_today.csv)

Usage:
    python3 run_daily.py                    # full daily run incl. grading, lines, layers, picks
    python3 run_daily.py --full-refresh     # re-pull all seasons from scratch
    python3 run_daily.py --lines-only       # only update PrizePicks lines
    python3 run_daily.py --logs-only        # only update NBA game logs
    python3 run_daily.py --skip-layers      # skip layers 1-5, only fetch data
    python3 run_daily.py --layers-only      # skip data fetch, only run layers
    python3 run_daily.py --skip-picks       # run pipeline but do not generate today's picks
    python3 run_daily.py --skip-pp-closing-capture  # do not start the T-60/T-5 watcher
    python3 run_daily.py --skip-weekly-retrain  # skip Sunday model maintenance
    python3 run_daily.py --seasons 2024-25  # custom season list
"""

import argparse
import contextlib
import hashlib
import io
import json
import logging
import os
import re
import subprocess
import sys
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from injury_feed import fetch_injury_data
from artifact_retention import install_retention
install_retention()

# Force UTF-8 output on Windows so Unicode chars in log messages don't crash
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# ── Paths ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR    = Path(__file__).parent.resolve()
DATA_DIR      = SCRIPT_DIR / "data"
FILES_DIR     = SCRIPT_DIR / "files"
OUTPUT_DIR    = SCRIPT_DIR / "output"
LOG_DIR       = SCRIPT_DIR / "logs"
MODEL_DIR     = SCRIPT_DIR / "models"

GAME_LOG_CSV  = DATA_DIR / "nba_data.csv"
LINES_CSV     = DATA_DIR / "historical_lines.csv"
PICKS_LATEST  = OUTPUT_DIR / "picks_latest.csv"
BETSLIPS_LATEST = OUTPUT_DIR / "betslips_latest.csv"
LOG_FILE      = LOG_DIR / f"run_{datetime.now().strftime('%Y%m%d')}.log"
LIVE_BOX_SCORE_SEASON_TYPES = ("Regular Season", "PlayIn", "Playoffs")

# Layer output files (all written to data/)
BLOWOUT_INDEX   = DATA_DIR / "game_blowout_index.csv"
CLEAN_BASELINES = DATA_DIR / "player_clean_baselines.csv"
PBP_MASTER      = DATA_DIR / "pbp_possessions_master.csv"
TEAM_RATINGS    = DATA_DIR / "team_ratings.csv"
PLAYER_ADJ_PPP  = DATA_DIR / "player_adj_ppp.csv"
PLAYER_PROFILES = DATA_DIR / "player_profiles.csv"
PLAYER_LUCK     = DATA_DIR / "player_luck_scores.csv"
LIVE_INJURY_JSON = DATA_DIR / "live_injury_status.json"
LIVE_INJURY_CSV  = DATA_DIR / "live_injury_status.csv"

# Final merged output — this is what your prediction model reads every day
PROJECTIONS_TODAY = DATA_DIR / "player_projections_today.csv"
PROJECTIONS_ARCHIVE_DIR = DATA_DIR / "projection_archive"
LAYER_SNAPSHOT_DIR = DATA_DIR / "season_snapshots"
MAX_LUCK_SNAPSHOT_AGE_HOURS = 168.0

# ── Logging setup ──────────────────────────────────────────────────────────────
LOG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
PROJECTIONS_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
LAYER_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

sys.path.insert(0, str(SCRIPT_DIR))


# ── Helpers ────────────────────────────────────────────────────────────────────

def _atomic_csv(df, path):
    """Write DataFrame to CSV atomically so an open Excel lock on the target
    file doesn't cause a PermissionError.  Writes to a .tmp file first, then
    uses os.replace() which is atomic on Windows (renames over the target)."""
    import tempfile
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _atomic_json(payload, path):
    """Write JSON atomically to avoid partial files on interrupted runs."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _normalize_player_name(name: object) -> str:
    """ASCII-normalized player name key for cross-artifact joins."""
    normalized = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii")
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized.lower()).strip()
    return re.sub(r"\s+", " ", normalized)


def _flatten_live_injury_status(injury_data: dict, fetched_at: Optional[str] = None):
    """Flatten nested team injury payload into a CSV-friendly row contract."""
    import pandas as pd

    fetched_at = fetched_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    for team_abbr, team_data in sorted((injury_data or {}).items()):
        base = {
            "team_abbr": str(team_abbr or "").upper(),
            "team_status_pending": bool(team_data.get("not_yet_submitted", False)),
            "report_label": team_data.get("report_label", ""),
            "report_url": team_data.get("report_url", ""),
            "fetched_at": fetched_at,
        }
        status_map = team_data.get("status_map", {}) or {}
        if not status_map:
            rows.append({
                **base,
                "player_norm": "",
                "injury_bucket": "",
                "injury_status": "",
                "injury_comment": "",
                "injury_source": "",
            })
            continue
        for player_norm, detail in sorted(status_map.items()):
            rows.append({
                **base,
                "player_norm": str(player_norm or ""),
                "injury_bucket": detail.get("bucket", ""),
                "injury_status": detail.get("status", ""),
                "injury_comment": detail.get("comment", ""),
                "injury_source": detail.get("source", ""),
            })
    return pd.DataFrame(
        rows,
        columns=[
            "team_abbr",
            "player_norm",
            "injury_bucket",
            "injury_status",
            "injury_comment",
            "injury_source",
            "team_status_pending",
            "report_label",
            "report_url",
            "fetched_at",
        ],
    )


def _apply_pending_team_status_fallback(proj_df):
    """Mark unresolved rows on pending-report teams with an explicit live status."""
    import pandas as pd

    proj = proj_df.copy()
    pending_mask = proj.get("live_team_status_pending", pd.Series(False, index=proj.index)).fillna(False).astype(bool)
    live_bucket = proj.get("live_injury_bucket", pd.Series(pd.NA, index=proj.index))
    live_bucket = live_bucket.fillna("").astype(str).str.strip()
    unresolved_mask = pending_mask & live_bucket.eq("")
    if not unresolved_mask.any():
        return proj, 0

    proj.loc[unresolved_mask, "live_injury_bucket"] = "team_pending"
    proj.loc[unresolved_mask, "live_injury_status"] = "Team Status Pending"
    proj.loc[unresolved_mask, "live_injury_comment"] = (
        "Official NBA injury report pending and no player-level ESPN status found"
    )
    proj.loc[unresolved_mask, "live_injury_source"] = "team_pending"
    return proj, int(unresolved_mask.sum())


def _banner():
    print("""
==============================================================
     NBA PROP MODEL -- 5-LAYER DAILY PIPELINE
     L1:PBP  L2:PPP  L3:Usage  L4:Luck  L5:Blowout -> Picks
==============================================================""")



def _section(title: str):
    logger.info("=" * 65)
    logger.info(f"  {title}")
    logger.info("=" * 65)


def _summarise_csv(path: Path, label: str):
    if not path.exists():
        logger.warning(f"{label}: file not found at {path}")
        return
    import pandas as pd
    try:
        df = pd.read_csv(path, low_memory=False)
        logger.info(f"  {label}: {len(df):,} rows × {len(df.columns)} cols — {path.name}")
        if "game_date" in df.columns:
            logger.info(f"  Latest game_date: {df['game_date'].max()}")
        if "player" in df.columns:
            logger.info(f"  Unique players: {df['player'].nunique():,}")
    except Exception as exc:
        logger.warning(f"Could not summarise {path}: {exc}")


def _summarise_live_pick_outputs():
    """Summarise the live-card artifacts produced by Step 9."""
    import pandas as pd

    if not PICKS_LATEST.exists():
        _warn(f"Live picks file not found at {PICKS_LATEST}")
        return

    try:
        picks = pd.read_csv(PICKS_LATEST, low_memory=False)
    except Exception as exc:
        _warn(f"Could not read {PICKS_LATEST.name}: {exc}")
        return

    if len(picks) == 0:
        logger.info("  Betting export: 0 filtered picks. The logged confidence card and record follow in Step 10.")
    else:
        _ok(f"Live card: {len(picks)} picks -> {PICKS_LATEST.name}")
        if "publish_tier" in picks.columns:
            tier_counts = picks["publish_tier"].fillna("missing").astype(str).value_counts().to_dict()
            logger.info(f"  Publish tiers: {tier_counts}")
        if "pick_source" in picks.columns:
            # Display-only relabel. The stored value 'market_model' is the legacy name for the
            # production edge model's picks and is matched by the live gates, so it is not renamed.
            source_counts = (
                picks["pick_source"].fillna("missing").astype(str)
                .replace({"market_model": "production_edge_model"})
                .value_counts().to_dict()
            )
            logger.info(f"  Pick sources: {source_counts}")
            if "production_edge_model" in source_counts:
                logger.info(
                    "    (stored as pick_source='market_model', the production edge model; "
                    "the DEC-109 market-probability shadow model never publishes picks)"
                )

        # Print a clean fixed-width summary (avoids mangled wide-DataFrame log output)
        logger.info("  ── Live card ─────────────────────────────────────────────────────")
        logger.info(f"  {'PLAYER':<22} {'PROP':<5} {'DIR':<6} {'LINE':>5} {'MODE':<8} {'SRC':<10} {'SIG':>5} {'CONF':>5} {'HIST':>5}  TIER")
        logger.info("  " + "-" * 91)
        for _, r in picks.iterrows():
            player = str(r.get("player", ""))[:22]
            prop   = str(r.get("prop",   ""))
            dirn   = str(r.get("direction", ""))
            line   = r.get("line", "")
            mode   = str(r.get("projection_type", "standard"))[:8]
            source = str(r.get("line_source", ""))[:10]
            signal = r.get("signal_score", "")
            conf   = r.get("confidence", "")
            hit    = r.get("estimated_hit_rate", "")
            tier   = str(r.get("publish_tier", r.get("pick_source", "")))[:16]
            try:
                line_s = f"{float(line):>5.1f}"
                signal_s = f"{float(signal):>4.0f}" if signal is not None and str(signal) not in ("", "nan") else "  --"
                conf_s = f"{float(conf):>4.0f}%"
                if hit is not None and str(hit) not in ("", "nan"):
                    hit_val = float(hit)
                    if 0.0 <= hit_val <= 1.0:
                        hit_val *= 100.0
                    hit_s = f"{hit_val:>4.0f}%"
                else:
                    hit_s = "  -- "
            except Exception:
                line_s = signal_s = conf_s = hit_s = "  ?  "
            logger.info(f"  {player:<22} {prop:<5} {dirn:<6} {line_s} {mode:<8} {source:<10} {signal_s} {conf_s} {hit_s}  {tier}")
        logger.info("  " + "-" * 91)

    if not BETSLIPS_LATEST.exists():
        _warn(f"Live betslips file not found at {BETSLIPS_LATEST}")
        return

    try:
        slips = pd.read_csv(BETSLIPS_LATEST, low_memory=False)
    except Exception as exc:
        _warn(f"Could not read {BETSLIPS_LATEST.name}: {exc}")
        return

    if len(slips) == 0:
        logger.info("  No betting slips exported from the filtered betting card")
    else:
        _ok(f"Live betslips: {len(slips)} slips -> {BETSLIPS_LATEST.name}")
        if "slip_type" in slips.columns:
            logger.info(f"  Slip types: {slips['slip_type'].fillna('missing').astype(str).value_counts().to_dict()}")


def _step_header(n: int, title: str):
    logger.info(f"\n{'─'*65}")
    logger.info(f"  STEP {n} — {title}")
    logger.info(f"{'─'*65}")


def _ok(msg: str):
    logger.info(f"  [OK] {msg}")


def _warn(msg: str):
    logger.warning(f"  ⚠ {msg}")


def _fail(msg: str):
    logger.error(f"  [FAIL] {msg}")


def _save_timestamped_snapshot(df, stem: str):
    """Keep a never-overwritten, timestamped copy of a 'latest' file (DEC-070).

    ``data/<stem>.csv`` is replaced each run for downstream readers; this preserves
    every observation under ``data/snapshots/<stem>/<stem>_<YYYYMMDD_HHMMSS>.csv``.
    Failure only warns; it never blocks the run.
    """
    try:
        if df is None or len(df) == 0:
            return None
        folder = DATA_DIR / "snapshots" / stem
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{stem}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.csv"
        _atomic_csv(df, path)
        return path
    except Exception as exc:
        logger.warning(f"  Could not save {stem} snapshot: {exc}")
        return None


class _StdoutToLog(io.TextIOBase):
    """File-like sink that forwards each complete printed line to the run logger.

    In-process helpers (e.g. ``nba_props.fetch_vegas_lines``) report credits,
    event counts and empty-slate reasons with ``print``; without this they reach
    the console only and never appear in ``logs/run_*.log``. Lines containing
    ``!!!`` are logged at WARNING so credit alarms stand out.
    """

    def __init__(self):
        super().__init__()
        self._pending = ""

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        self._pending += text
        while "\n" in self._pending:
            line, self._pending = self._pending.split("\n", 1)
            self._emit(line)
        return len(text)

    def flush(self) -> None:
        if self._pending:
            self._emit(self._pending)
            self._pending = ""

    @staticmethod
    def _emit(line: str) -> None:
        if not line.strip():
            return
        text = f"  {line.rstrip()}"
        if "!!!" in line:
            logger.warning(text)
        else:
            logger.info(text)


def _call_with_logged_stdout(func, *args, **kwargs):
    """Call ``func`` with its ``print`` output routed to the run log, line by line."""
    sink = _StdoutToLog()
    try:
        with contextlib.redirect_stdout(sink):
            return func(*args, **kwargs)
    finally:
        sink.flush()


def _file_age_hours(path: Path) -> Optional[float]:
    """Return the file age in hours, or None when the file does not exist."""
    path = Path(path)
    if not path.exists():
        return None
    return (time.time() - path.stat().st_mtime) / 3600.0


def _retry_step_call(label: str, fn, attempts: int = 2, delay_s: float = 10.0):
    """Retry transient network-bound steps before falling back to cached outputs."""
    last_exc = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= attempts:
                raise
            wait_s = delay_s * attempt
            _warn(f"{label} attempt {attempt}/{attempts} failed: {exc}. Retrying in {wait_s:.0f}s")
            time.sleep(wait_s)
    raise last_exc


def _archive_projection_snapshot(df, archive_dir: Path, stamp: str):
    """Save a projection snapshot to the archive directory using a stable stamp."""
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_path = archive_dir / f"player_projections_{stamp}.csv"
    _atomic_csv(df, archive_path)
    return archive_path


def _run_python_step(step_no, title: str, script_args, errors, error_label: str,
                     success_msg: str, skip_msg: Optional[str] = None) -> bool:
    """Run a Python subprocess, stream output into the daily log, and track failures."""
    _step_header(step_no, title)
    cmd = [sys.executable, "-u", str(SCRIPT_DIR / "artifact_retention.py"), "--run", *script_args]
    logger.info(f"  Running: {' '.join(str(part) for part in cmd)}")
    try:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(
            cmd,
            cwd=str(SCRIPT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            logger.info(f"  {line.rstrip()}")
        rc = proc.wait()
    except Exception as exc:
        _fail(f"{error_label} failed to start: {exc}")
        logger.debug(exc, exc_info=True)
        errors.append(f"{error_label}: {exc}")
        return False

    if rc == 0:
        _ok(success_msg)
        return True

    msg = skip_msg or f"{error_label} exited with code {rc}"
    _fail(msg)
    errors.append(f"{error_label}: exit code {rc}")
    return False


def _production_model_hashes(model_dir: Optional[Path] = None) -> dict[str, str]:
    """Hash the top-level production bundle so maintenance cannot mutate it silently."""
    model_dir = MODEL_DIR if model_dir is None else model_dir
    hashes: dict[str, str] = {}
    if not model_dir.exists():
        return hashes
    for path in sorted(item for item in model_dir.iterdir() if item.is_file()):
        if path.suffix == ".tmp":
            # In-flight atomic-write temp files (atomic_io) are not artifacts.
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        hashes[path.name] = digest.hexdigest()
    return hashes


# Top-level model files that the separate TrainingRefresh job legitimately
# rewrites. A change to one of these is excused only by a matching receipt.
TRAINING_REFRESH_OWNED = frozenset({
    "availability_minutes_model.pkl",
    "availability_minutes_policy.json",
})
# A receipt is written just before its swap, so allow one written shortly
# before the guard's "before" snapshot whose swap landed after it.
_RECEIPT_SLACK = timedelta(minutes=15)


def _receipt_excused_changes(
    changed: list[str], after: dict[str, str], started_utc, context: str,
) -> dict[str, str]:
    """Map each changed file excused by a TrainingRefresh receipt to that receipt's name.

    A file is excused only if it is TrainingRefresh-owned, still exists, and its
    current hash equals a hash named in a receipt written during this window by
    a process outside this run's own maintenance context.
    """
    from atomic_io import load_training_receipts

    if started_utc is None:
        return {}
    receipts = load_training_receipts(
        MODEL_DIR, since_utc=started_utc - _RECEIPT_SLACK, exclude_context=context,
    )
    excused: dict[str, str] = {}
    for name in changed:
        current = after.get(name)
        if name not in TRAINING_REFRESH_OWNED or current is None:
            continue
        for receipt in receipts:
            if receipt["artifacts"].get(name) == current:
                excused[name] = receipt["_receipt"]
                break
    return excused


def _record_production_immutability_failure(
    before: dict[str, str], errors: list[str], started_utc=None, context: str = "",
) -> bool:
    """Fail loudly if an isolated weekly candidate changed production artifacts.

    Changes to TrainingRefresh-owned files that match a receipt from that job are
    logged as expected and do not fail the run (DEC-092). Anything else fails.
    """
    after = _production_model_hashes()
    if after == before:
        return True
    changed = sorted(
        name for name in set(before) | set(after)
        if before.get(name) != after.get(name)
    )
    excused = _receipt_excused_changes(changed, after, started_utc, context)
    unexplained = [name for name in changed if name not in excused]
    for name, receipt in sorted(excused.items()):
        _warn(
            f"{name} was updated by the TrainingRefresh job during weekly maintenance "
            f"(hash matches receipt models/training_receipts/{receipt}); expected, not an error"
        )
    if not unexplained:
        return True
    message = (
        "Weekly maintenance mutated the production model bundle: "
        + ", ".join(unexplained[:12])
    )
    _fail(message)
    errors.append(message)
    return False


# ── Step 1: NBA Game Logs ──────────────────────────────────────────────────────

def _blank_text_mask(series):
    return series.fillna("").astype(str).str.strip() == ""


def _normalize_game_date_series(series):
    import pandas as pd
    return pd.to_datetime(series, errors="coerce").dt.strftime("%Y-%m-%d")


def _season_from_game_date(date_value) -> str:
    """Infer NBA season label from a played game date."""
    import pandas as pd

    ts = pd.to_datetime(date_value, errors="coerce")
    if pd.isna(ts):
        return ""
    start_year = ts.year if ts.month >= 10 else ts.year - 1
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def _active_season(args=None, as_of=None) -> str:
    """Resolve one season contract for every daily modeling layer."""
    requested = list(getattr(args, "seasons", None) or [])
    if requested:
        def _valid_season(value):
            match = re.fullmatch(r"(20\d{2})-(\d{2})", str(value))
            return bool(
                match
                and int(match.group(2)) == (int(match.group(1)) + 1) % 100
            )

        invalid = [value for value in requested if not _valid_season(value)]
        if invalid:
            raise ValueError(f"Invalid NBA season labels: {invalid}")
        return max((str(value) for value in requested), key=lambda value: int(value.split("-")[0]))
    season = _season_from_game_date(as_of or datetime.now())
    if not season:
        raise ValueError(f"Could not derive active NBA season from {as_of!r}")
    return season


def _prepare_box_score_frame(df, normalize_name_fn):
    """Standardize raw/local box score rows into the grading schema."""
    import pandas as pd

    box = df.copy()
    box = box.rename(columns={
        "PLAYER_NAME": "player",
        "GAME_DATE": "game_date",
        "PTS": "pts",
        "REB": "trb",
        "AST": "ast",
        "STL": "stl",
        "BLK": "blk",
        "TOV": "tov",
    })

    if "player" not in box.columns:
        box["player"] = ""
    if "game_date" not in box.columns:
        box["game_date"] = ""

    box["player"] = box["player"].fillna("").astype(str)
    box["game_date"] = pd.to_datetime(box["game_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    box = box.dropna(subset=["game_date"]).copy()

    for col in ["pts", "trb", "ast", "stl", "blk", "tov"]:
        if col not in box.columns:
            box[col] = 0
        box[col] = pd.to_numeric(box[col], errors="coerce").fillna(0)

    box["pra"] = box["pts"] + box["trb"] + box["ast"]
    box["pr"]  = box["pts"] + box["trb"]
    box["pa"]  = box["pts"] + box["ast"]
    box["ra"]  = box["trb"] + box["ast"]
    box["player_norm"] = box["player"].apply(normalize_name_fn)

    if {"GAME_ID", "player_norm"}.issubset(box.columns):
        box = box.drop_duplicates(subset=["GAME_ID", "player_norm"], keep="last")
    else:
        box = box.drop_duplicates(subset=["game_date", "player_norm"], keep="last")
    return box


def _fetch_live_box_scores_for_date(game_date,
                                    normalize_name_fn,
                                    fetcher_cls=None,
                                    sleep_fn=None):
    """Fetch one day's player box scores, trying regular season then postseason phases."""
    import pandas as pd

    if fetcher_cls is None:
        from nba_api.stats.endpoints import leaguegamelog
        fetcher_cls = leaguegamelog.LeagueGameLog
    if sleep_fn is None:
        sleep_fn = time.sleep

    season = _season_from_game_date(game_date)
    request_date = pd.to_datetime(game_date, errors="coerce")
    if not season or pd.isna(request_date):
        return pd.DataFrame(), None

    for idx, season_type in enumerate(LIVE_BOX_SCORE_SEASON_TYPES):
        try:
            response = fetcher_cls(
                season=season,
                season_type_all_star=season_type,
                date_from_nullable=request_date.strftime("%m/%d/%Y"),
                date_to_nullable=request_date.strftime("%m/%d/%Y"),
                player_or_team_abbreviation="P",
            )
            live_box = _prepare_box_score_frame(response.get_data_frames()[0], normalize_name_fn)
        except Exception as exc:
            logger.warning(f"    Live fetch failed for {game_date} [{season_type}]: {exc}")
            live_box = pd.DataFrame()

        if not live_box.empty:
            return live_box, season_type

        if idx < len(LIVE_BOX_SCORE_SEASON_TYPES) - 1:
            sleep_fn(0.25)

    return pd.DataFrame(), None


def _hydrate_live_box_scores(box, target_dates, normalize_name_fn, context_label=""):
    """Fill missing box-score dates from nba_api across regular/play-in/playoff phases."""
    import pandas as pd

    prepared = _prepare_box_score_frame(box, normalize_name_fn)
    available_dates = set(prepared["game_date"].dropna().astype(str).unique())
    missing_dates = sorted(
        set(str(date) for date in target_dates if str(date).strip()) - available_dates
    )

    for missing_date in missing_dates:
        logger.info(f"  {context_label}nba_data.csv missing {missing_date} — fetching live from nba_api...")
        live_box, season_type = _fetch_live_box_scores_for_date(missing_date, normalize_name_fn)
        if live_box.empty:
            continue
        prepared = pd.concat([prepared, live_box], ignore_index=True)
        if {"GAME_ID", "player_norm"}.issubset(prepared.columns):
            prepared = prepared.drop_duplicates(subset=["GAME_ID", "player_norm"], keep="last")
        else:
            prepared = prepared.drop_duplicates(subset=["game_date", "player_norm"], keep="last")
        available_dates.update(live_box["game_date"].dropna().astype(str).tolist())
        logger.info(
            f"    Fetched {len(live_box)} player rows for {missing_date} [{season_type}]"
        )

    return prepared, available_dates


def _sync_betslip_views_from_history(slips_df,
                                     latest_path: Optional[Path] = None,
                                     archive_root: Optional[Path] = None):
    """Refresh stable betslip views from betslips_history.csv after grading."""
    import pandas as pd

    latest_path = latest_path or BETSLIPS_LATEST
    archive_root = archive_root or (OUTPUT_DIR / "archive")

    if slips_df is None or len(slips_df) == 0 or "game_date" not in slips_df.columns:
        return [], False

    working = slips_df.copy()
    working["game_date"] = _normalize_game_date_series(working["game_date"])
    working = working.dropna(subset=["game_date"]).copy()
    if len(working) == 0:
        return [], False

    synced_dates = []
    for game_date, day_df in working.groupby("game_date", sort=True):
        day_dir = Path(archive_root) / str(game_date)
        day_dir.mkdir(parents=True, exist_ok=True)
        daily_path = day_dir / f"betslips_{game_date}.csv"
        _atomic_csv(day_df.reset_index(drop=True), daily_path)
        synced_dates.append(str(game_date))

    latest_synced = False
    try:
        preferred_dates = working.loc[~_blank_text_mask(working.get("result", pd.Series("", index=working.index))), "game_date"]
        if len(preferred_dates) > 0:
            latest_target_date = max(preferred_dates.astype(str))
        else:
            latest_target_date = max(working["game_date"].astype(str))

        safe_to_overwrite = True
        if latest_path.exists():
            latest_df = pd.read_csv(latest_path, dtype=str, low_memory=False)
            if "game_date" in latest_df.columns and len(latest_df) > 0:
                latest_df["game_date"] = _normalize_game_date_series(latest_df["game_date"])
                latest_dates = set(latest_df["game_date"].dropna().astype(str).unique())
                if latest_dates and latest_dates != {latest_target_date}:
                    safe_to_overwrite = False

        if safe_to_overwrite:
            latest_slice = working[working["game_date"].astype(str) == latest_target_date].copy()
            _atomic_csv(latest_slice.reset_index(drop=True), latest_path)
            latest_synced = True
    except Exception as exc:
        logger.warning(f"  Could not sync betslips_latest.csv from history: {exc}")

    return synced_dates, latest_synced


def step1_game_logs(args, errors):
    _step_header(1, "NBA Game Logs  (nba_api → data/nba_data.csv)")
    try:
        from nba_scraper import save_game_logs
        save_game_logs(
            output_path=str(GAME_LOG_CSV),
            incremental=not args.full_refresh,
            seasons=args.seasons,
        )
        _summarise_csv(GAME_LOG_CSV, "nba_data.csv")
        _ok("Game logs updated")
    except Exception as exc:
        _fail(f"Game log fetch failed: {exc}")
        logger.debug(exc, exc_info=True)
        errors.append(f"Game logs: {exc}")


def step1_1_team_game_logs(args, errors):
    """Refresh the exact team-game source required by canonical live features."""
    return _run_python_step(
        "1.1",
        "Exact NBA Team Game Logs  (OREB + possession inputs)",
        ["scripts/fetch_nba_team_game_logs.py", "--seasons", _active_season(args)],
        errors,
        "Exact team game logs",
        "Exact team game logs updated",
    )


# ── Step 1.5: Auto-grade picks ─────────────────────────────────────────────────

def step1_5_grade_picks(errors):
    _step_header("1.5", "Auto-grade picks  (picks_history.csv)")
    try:
        import pandas as pd, unicodedata, re

        picks_history = OUTPUT_DIR / "picks_history.csv"
        if not picks_history.exists() or not GAME_LOG_CSV.exists():
            _warn("picks_history.csv or nba_data.csv not found — skipping")
            return

        from datetime import datetime as _dt
        hist = pd.read_csv(picks_history, dtype=str, low_memory=False)
        if "result"    not in hist.columns: hist["result"]    = ""
        if "actual"    not in hist.columns: hist["actual"]    = ""
        if "graded_at" not in hist.columns: hist["graded_at"] = ""
        if "game_date" not in hist.columns:
            _warn("picks_history.csv is missing game_date â€” skipping")
            return

        hist["game_date"] = _normalize_game_date_series(hist["game_date"])
        if "prop" in hist.columns:
            hist["prop"] = hist["prop"].fillna("").astype(str).str.strip().str.upper()
        if "direction" in hist.columns:
            hist["direction"] = hist["direction"].fillna("").astype(str).str.strip().str.upper()

        # ── Archive-gap backfill ──────────────────────────────────────────────
        # Scan output/archive/ for dated folders whose picks were never written
        # to picks_history.csv (e.g. predict step crashed before the append).
        # Backfill any missing dates so the normal grading loop below can grade them.
        archive_root = OUTPUT_DIR / "archive"
        today_str_pre = pd.Timestamp.now().strftime("%Y-%m-%d")
        if archive_root.is_dir():
            history_dates = set(hist["game_date"].dropna().unique())
            backfilled_count = 0
            for folder in sorted(archive_root.iterdir()):
                if not folder.is_dir():
                    continue
                folder_date = folder.name
                # Only process YYYY-MM-DD folders for past dates not in history
                try:
                    pd.Timestamp(folder_date)
                except Exception:
                    continue
                if folder_date >= today_str_pre:
                    continue
                if folder_date in history_dates:
                    continue
                # Find all picks CSVs for this slate date (picks_<date>*.csv)
                picks_files = sorted(folder.glob(f"picks_{folder_date}*.csv"))
                if not picks_files:
                    continue
                # Use the latest file (highest sort = latest timestamp)
                src = picks_files[-1]
                try:
                    bf = pd.read_csv(src, dtype=str, low_memory=False)
                    if bf.empty:
                        continue
                    bf.insert(0, "game_date", folder_date)
                    # Normalise columns to match history schema
                    bf["game_date"] = _normalize_game_date_series(bf["game_date"])
                    if "prop" in bf.columns:
                        bf["prop"] = bf["prop"].fillna("").astype(str).str.strip().str.upper()
                    if "direction" in bf.columns:
                        bf["direction"] = bf["direction"].fillna("").astype(str).str.strip().str.upper()
                    for col in ("result", "actual", "graded_at"):
                        if col not in bf.columns:
                            bf[col] = ""
                    # Align columns to existing history (add missing cols as empty)
                    for col in hist.columns:
                        if col not in bf.columns:
                            bf[col] = ""
                    bf = bf[[c for c in hist.columns if c in bf.columns] +
                             [c for c in bf.columns if c not in hist.columns]]
                    hist = pd.concat([hist, bf], ignore_index=True)
                    history_dates.add(folder_date)
                    backfilled_count += len(bf)
                    logger.warning(
                        f"  !!! ARCHIVE BACKFILL: {folder_date} had {len(bf)} picks in archive "
                        f"but was missing from picks_history.csv — restored from {src.name}"
                    )
                except Exception as e:
                    logger.warning(f"  Archive backfill failed for {folder_date}: {e}")
            if backfilled_count > 0:
                _atomic_csv(hist, picks_history)
                logger.warning(
                    f"  !!! Backfilled {backfilled_count} missing pick rows into picks_history.csv — "
                    f"they will now be graded below"
                )
        # ─────────────────────────────────────────────────────────────────────

        ungraded = hist[_blank_text_mask(hist["result"])]
        if len(ungraded) == 0:
            _ok("All picks already graded")
            _log_last_slate_results(hist)
            return

        def _norm(name):
            n = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
            return re.sub(r"[^a-z0-9 ]", "", n.lower()).strip()

        box = pd.read_csv(GAME_LOG_CSV, low_memory=False)
        box = _prepare_box_score_frame(box, _norm)
        available_dates = set(box["game_date"].dropna().astype(str).unique())

        prop_map = {
            "PTS": "pts", "TRB": "trb", "AST": "ast", "STL": "stl",
            "BLK": "blk", "TOV": "tov", "PRA": "pra", "PR": "pr", "PA": "pa"
        }
        today_str = pd.Timestamp.now().strftime("%Y-%m-%d")
        gradeable = ungraded[ungraded["game_date"].fillna("").astype(str) < today_str].copy()

        box, available_dates = _hydrate_live_box_scores(
            box,
            gradeable["game_date"].dropna().astype(str).unique(),
            _norm,
        )

        wins = losses = pushes = graded_count = 0
        newly_graded_rows = []  # track only picks graded in this run
        # Dates that are stale (>3 days old) and still have no box scores = no games that day → DNP
        _stale_cutoff = (pd.Timestamp.now() - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
        for date, group in gradeable.groupby("game_date"):
            if date not in available_dates:
                if date <= _stale_cutoff:
                    # Missing box scores are not proof the games did not happen: a data
                    # gap or API outage once turned all 2026-04-11 picks into permanent
                    # DNPs. Leave them pending so a later run (or a backfill) grades them.
                    logger.warning(
                        f"  !!! No box scores for {date} (>3 days old) even after the live API check — "
                        f"leaving {len(group)} pick(s) UNGRADED. Backfill box scores for {date} "
                        f"in data/nba_data.csv; do not assume DNP."
                    )
                else:
                    logger.info(f"  No box score data for {date} yet — skipping")
                continue
            day_box = box[box["game_date"] == date]
            for idx, pick in group.iterrows():
                stat = prop_map.get(str(pick.get("prop", "")).strip().upper())
                if not stat:
                    continue
                pnorm = _norm(str(pick.get("player", "")))
                match = day_box[day_box["player_norm"] == pnorm]
                if match.empty:
                    # Player not in box score = DNP — mark and exclude from W/L counting
                    hist.at[idx, "result"]    = "DNP"
                    hist.at[idx, "actual"]    = ""
                    hist.at[idx, "graded_at"] = _dt.now().strftime("%Y-%m-%d %H:%M:%S")
                    graded_count += 1
                    newly_graded_rows.append(idx)
                    continue
                actual = float(match.iloc[0][stat])
                line = float(pick.get("line", 0))
                direction = str(pick.get("direction", "")).strip().upper()
                if actual == line:
                    result = "PUSH"; pushes += 1
                elif (actual > line and direction == "OVER") or (actual < line and direction == "UNDER"):
                    result = "WIN"; wins += 1
                else:
                    result = "LOSS"; losses += 1
                hist.at[idx, "result"]    = result
                hist.at[idx, "actual"]    = str(actual)
                hist.at[idx, "graded_at"] = _dt.now().strftime("%Y-%m-%d %H:%M:%S")
                graded_count += 1
                newly_graded_rows.append(idx)

        if graded_count > 0:
            _atomic_csv(hist, picks_history)
            total = wins + losses
            pct = wins / total * 100 if total > 0 else 0

            # ── Print only picks graded in THIS run (exclude DNPs from display) ─
            newly_graded_df = hist.loc[newly_graded_rows]
            scored_df = newly_graded_df[newly_graded_df["result"].isin(["WIN", "LOSS", "PUSH"])]
            dnp_count = (newly_graded_df["result"] == "DNP").sum()
            if not scored_df.empty:
                print()
                print("=" * 72)
                print(f"  NEWLY GRADED PICKS ({len(scored_df)} scored, {dnp_count} DNP)")
                print("=" * 72)
                print(f"  {'PLAYER':<22} {'PROP':<5} {'DIR':<6} {'LINE':>6} {'ACTUAL':>7} {'RESULT'}")
                print("  " + "-" * 68)
                for date in sorted(scored_df["game_date"].unique()):
                    day_graded = scored_df[scored_df["game_date"] == date].sort_values("prop")
                    if day_graded.empty:
                        continue
                    print(f"  --- {date} ---")
                    for _, row in day_graded.iterrows():
                        player = str(row.get("player", ""))[:22]
                        prop   = str(row.get("prop", ""))
                        dirn   = str(row.get("direction", ""))
                        line   = row.get("line", "")
                        actual = row.get("actual", "")
                        result = str(row.get("result", ""))
                        marker = "+" if result == "WIN" else ("-" if result == "LOSS" else "=")
                        print(f"  [{marker}] {player:<22} {prop:<5} {dirn:<6} {line:>6} {actual:>7}   {result}")
                print("  " + "-" * 68)
                print(f"  TOTAL: {wins}W / {losses}L / {pushes}P  ({pct:.1f}%)")
                print("=" * 72)
                print()
            # ─────────────────────────────────────────────────────────────────

            # ── All-time record ───────────────────────────────────────────────
            all_graded = hist[hist["result"].isin(["WIN", "LOSS", "PUSH"])]
            at_wins  = (all_graded["result"] == "WIN").sum()
            at_loss  = (all_graded["result"] == "LOSS").sum()
            at_push  = (all_graded["result"] == "PUSH").sum()
            at_total = at_wins + at_loss
            at_pct   = at_wins / at_total * 100 if at_total > 0 else 0
            _ok(f"Graded {graded_count} new picks: {wins}W / {losses}L / {pushes}P  ({pct:.1f}%)  |  All-time: {at_wins}W / {at_loss}L / {at_push}P  ({at_pct:.1f}%)")
        else:
            if len(gradeable) == 0:
                _ok("No completed-slate picks pending grading")
            else:
                _ok("No ungraded picks with available box scores")

        # ── Diagnostic: pipeline health report ───────────────────────────────
        today_picks = hist[hist["game_date"] == today_str]
        still_ungraded = hist[_blank_text_mask(hist["result"])]
        overdue_ungraded = still_ungraded[still_ungraded["game_date"].fillna("").astype(str) < today_str]
        pending_ungraded = still_ungraded[still_ungraded["game_date"].fillna("").astype(str) >= today_str]
        overdue_by_date = overdue_ungraded.groupby("game_date").size()
        pending_by_date = pending_ungraded.groupby("game_date").size()

        logger.info("  ── Pick pipeline health ──────────────────────────────")
        logger.info(f"  Picks generated today ({today_str}): {len(today_picks)}")
        if len(overdue_ungraded) > 0:
            logger.info(f"  Overdue ungraded: {len(overdue_ungraded)} picks across {len(overdue_by_date)} completed dates")
            for date, cnt in sorted(overdue_by_date.items()):
                in_box = date in available_dates
                logger.info(f"    {date}: {cnt} ungraded  [box score {'available' if in_box else 'NOT FOUND'}]")
        else:
            logger.info("  All completed-slate picks graded — no gaps")
        if len(pending_ungraded) > 0:
            logger.info(f"  Pending current/future slates: {len(pending_ungraded)} picks across {len(pending_by_date)} dates")
            for date, cnt in sorted(pending_by_date.items()):
                logger.info(f"    {date}: {cnt} pending (not gradeable yet)")
        logger.info("  ─────────────────────────────────────────────────────")
        _log_last_slate_results(hist)

    except Exception as exc:
        _warn(f"Auto-grading picks failed (non-fatal): {exc}")


def _log_last_slate_results(hist):
    """Log the most recent completed slate's picks with W/L/P/DNP beside each one.

    Display only: reads the in-memory history and never writes or changes anything.
    "Most recent completed slate" is the latest game_date before today, so an off
    day still shows the last slate that was played. Ungraded picks show "?".
    Any failure is logged as a warning and never affects grading or later steps.
    """
    try:
        import pandas as pd

        today_str = pd.Timestamp.now().strftime("%Y-%m-%d")
        dates = hist["game_date"].fillna("").astype(str)
        past_dates = sorted(d for d in dates.unique() if d and d < today_str)
        if not past_dates:
            logger.info("  No completed slate in picks_history.csv yet - nothing to show")
            return
        last_date = past_dates[-1]
        day = hist[dates == last_date].copy()
        if "prop" in day.columns:
            day = day.sort_values(["prop", "player"] if "player" in day.columns else ["prop"])

        marks = {"WIN": "W", "LOSS": "L", "PUSH": "P", "DNP": "DNP"}
        results = day["result"].fillna("").astype(str).str.strip().str.upper()
        n_w, n_l = int((results == "WIN").sum()), int((results == "LOSS").sum())
        n_p, n_dnp = int((results == "PUSH").sum()), int((results == "DNP").sum())
        n_open = int((~results.isin(list(marks))).sum())
        decided = n_w + n_l
        pct = f"{n_w / decided * 100:.1f}%" if decided else "n/a"

        logger.info("")
        logger.info(f"  ── Last published betting card: {last_date} ({len(day)} picks) ─────────────")
        logger.info(f"  {'W/L':<4} {'PLAYER':<24} {'PROP':<5} {'DIR':<6} {'LINE':>6} {'ACTUAL':>7}")
        for (_, row), res in zip(day.iterrows(), results):
            mark = marks.get(res, "?")
            player = str(row.get("player", ""))[:24]
            line = str(row.get("line", "") if pd.notna(row.get("line", "")) else "")
            actual = row.get("actual", "")
            actual = "" if pd.isna(actual) else str(actual)
            logger.info(
                f"  {mark:<4} {player:<24} {str(row.get('prop', '')):<5} "
                f"{str(row.get('direction', '')):<6} {line:>6} {actual:>7}"
            )
        summary = f"  Published card {last_date}: {n_w}W / {n_l}L / {n_p}P ({pct})"
        if n_dnp:
            summary += f", {n_dnp} DNP"
        if n_open:
            summary += f", {n_open} not graded yet (?)"
        logger.info(summary)
        logger.info("  ─────────────────────────────────────────────────────")
    except Exception as exc:
        logger.warning(f"  Could not print last slate's picks (display only, grading unaffected): {exc}")


# ── Step 1.6: Auto-grade betslips ─────────────────────────────────────────────

def step1_7_clv_report():
    """Refresh closing-line value for picks and model leans (DEC-066).

    Diagnostic only: a failure is logged as a warning and never blocks the run or
    counts as a pipeline error.
    """
    diagnostic_errors = []
    ok = _run_python_step(
        "1.7",
        "CLV report  (scripts/clv_report.py)",
        ["scripts/clv_report.py"],
        diagnostic_errors,
        "CLV report",
        "CLV report refreshed -> output/clv_summary.json",
    )
    if not ok:
        _warn(f"CLV report did not refresh ({'; '.join(diagnostic_errors)}); picks are unaffected")


_CANDIDATE_PROP_MAP = {
    "PTS": "pts", "TRB": "trb", "AST": "ast", "STL": "stl",
    "BLK": "blk", "TOV": "tov", "PRA": "pra", "PR": "pr", "PA": "pa",
}
_CANDIDATE_BUCKET_LABELS = {
    "published": "Published (bet)",
    "blocked_price": "Blocked by price gate",
    "blocked_other": "Blocked by other gates",
}


def _candidate_profit_units(result, side_decimal_odds, side_price):
    """Return profit per 1-unit stake at the recorded FanDuel side price, or None if unpriced."""
    decimal = None
    try:
        decimal = float(side_decimal_odds)
    except (TypeError, ValueError):
        try:
            american = float(side_price)
            if american > 0:
                decimal = 1.0 + american / 100.0
            elif american < 0:
                decimal = 1.0 + 100.0 / abs(american)
        except (TypeError, ValueError):
            decimal = None
    if decimal is None or decimal != decimal or decimal <= 1.0:
        return None
    if result == "WIN":
        return round(decimal - 1.0, 4)
    if result == "LOSS":
        return -1.0
    if result == "PUSH":
        return 0.0
    return None


def _grade_candidate_rows(hist, box, available_dates, today_str, stale_cutoff, now_str, norm_fn):
    """Grade ungraded candidate rows in place against prepared box scores.

    Same rules as Step 1.5: player absent from that date's box score = DNP; a date
    with no box scores at all stays ungraded (a data gap is not proof of DNP).
    Returns the graded row indexes.
    """
    graded = []
    ungraded = hist[_blank_text_mask(hist["result"]) & (hist["game_date"] < today_str)]
    for date, group in ungraded.groupby("game_date"):
        if date not in available_dates:
            if date <= stale_cutoff:
                logger.warning(
                    f"  !!! No box scores for {date} (>3 days old) — leaving {len(group)} "
                    f"candidate row(s) ungraded; backfill data/nba_data.csv for {date}."
                )
            continue
        day_box = box[box["game_date"] == date]
        for idx, row in group.iterrows():
            stat = _CANDIDATE_PROP_MAP.get(str(row.get("prop", "")).strip().upper())
            if not stat:
                continue
            try:
                float(row.get("line"))
            except (TypeError, ValueError):
                logger.warning(f"  Candidate row {idx} has no numeric line ({row.get('line')!r}); left ungraded")
                continue
            match = day_box[day_box["player_norm"] == norm_fn(row.get("player", ""))]
            if match.empty or stat not in match.columns or pd_isna(match.iloc[0][stat]):
                result, actual = "DNP", ""
            else:
                actual_val = float(match.iloc[0][stat])
                line_val = float(row.get("line"))
                direction = str(row.get("direction", "")).strip().upper()
                if actual_val == line_val:
                    result = "PUSH"
                elif (actual_val > line_val) == (direction == "OVER"):
                    result = "WIN"
                else:
                    result = "LOSS"
                actual = f"{actual_val:g}"
            profit = _candidate_profit_units(
                result, row.get("side_decimal_odds"), row.get("side_price")
            )
            hist.at[idx, "result"] = result
            hist.at[idx, "actual"] = actual
            hist.at[idx, "profit_units"] = "" if profit is None else f"{profit:g}"
            hist.at[idx, "graded_at"] = now_str
            graded.append(idx)
    return graded


def step1_9_grade_shadow_lanes(errors, history_name='shadow_lanes_history.csv'):
    """Grade DEC-108 paper-only lanes and report progress; never promote a lane."""
    _step_header('1.9', f'Grade shadow probabilities [NOT BET] ({history_name})')
    try:
        import pandas as pd
        from artifact_retention import artifact_lock

        if history_name not in {'shadow_lanes_history.csv', 'market_probability_history.csv', 'two_sided_history.csv'}:
            raise ValueError('Unsupported shadow history filename')
        path = OUTPUT_DIR / history_name
        if not path.exists():
            logger.info('  %s not created yet; waiting for the next FanDuel prediction run', history_name)
            return
        # Keep the append-only logger from racing this read/grade/write cycle.
        with artifact_lock(path):
            hist = pd.read_csv(path, dtype=str, keep_default_na=False)
            today = pd.Timestamp.now(tz='America/Chicago')
            today_str = today.strftime('%Y-%m-%d')

            def norm(name):
                value = unicodedata.normalize('NFKD', str(name)).encode('ascii', 'ignore').decode('ascii')
                return re.sub(r'[^a-z0-9 ]', '', value.lower()).strip()

            pending = hist[_blank_text_mask(hist.result) & hist.game_date.lt(today_str)]
            graded = []
            if not pending.empty:
                if not GAME_LOG_CSV.exists():
                    _warn('No nba_data.csv; shadow lanes remain ungraded [NOT BET]')
                    return
                box = _prepare_box_score_frame(pd.read_csv(GAME_LOG_CSV, low_memory=False), norm)
                box, available = _hydrate_live_box_scores(
                    box, pending.game_date.unique(), norm, context_label='[shadow lanes] ')
                graded = _grade_candidate_rows(
                    hist, box, set(available), today_str,
                    (today - pd.Timedelta(days=3)).strftime('%Y-%m-%d'), today.isoformat(), norm)
                if graded:
                    _atomic_csv(hist, path)
        for lane, group in hist.groupby('shadow_lane'):
            binary = group[group.result.isin(['WIN', 'LOSS'])]
            wins = int(binary.result.eq('WIN').sum())
            profits = pd.to_numeric(binary.profit_units, errors='coerce').dropna()
            hit = f'{wins / len(binary):.1%}' if len(binary) else 'n/a'
            roi = f'{profits.mean():+.1%}' if len(profits) else 'n/a'
            review_minimum = len(binary) >= 300 and (
                history_name != 'market_probability_history.csv' or binary.game_date.nunique() >= 30)
            logger.info(
                '  [NOT BET] %s: %s/300 binary outcomes, %s dates, hit %s, '
                'paper units %+.2f on %s priced, ROI %s; PUSH %s, DNP %s, pending %s; '
                'review minimum reached=%s (no automatic promotion)',
                lane, len(binary), binary.game_date.nunique(), hit, profits.sum(), len(profits), roi,
                int(group.result.eq('PUSH').sum()), int(group.result.eq('DNP').sum()),
                int(_blank_text_mask(group.result).sum()), review_minimum)
            if history_name == 'market_probability_history.csv' and not binary.empty:
                import numpy as np
                actual_over = binary.result.eq('LOSS').astype(float)
                q = pd.to_numeric(binary.nv_over, errors='coerce')

                def log_loss(prob):
                    prob = prob.clip(1e-9, 1 - 1e-9)
                    y = actual_over.loc[prob.index]
                    return -(y * np.log(prob) + (1 - y) * np.log1p(-prob))

                for label, column in [('market-offset', 'anchored_over'), ('incumbent', 'production_cal')]:
                    if column in binary:
                        p = pd.to_numeric(binary[column], errors='coerce')
                        valid = p.between(0, 1) & q.between(0, 1)
                        delta = log_loss(p[valid]) - log_loss(q[valid])
                        logger.info('  [NOT BET] %s vs market: %s comparable rows, mean log-loss difference %s',
                                    label, len(delta), f'{delta.mean():+.6f}' if len(delta) else 'n/a')
                logger.info('  Market model prospective review minima: >=30 dates and >=300 binary rows; reached=%s; '
                            'no automatic promotion', binary.game_date.nunique() >= 30 and len(binary) >= 300)
        logger.info('  Shadow-lane grading: %s newly graded; live card unaffected [NOT BET]', len(graded))
        if history_name == 'two_sided_history.csv':
            from scripts.review_two_sided import review
            report = review(hist, (OUTPUT_DIR/'two_sided_model.json').read_bytes())
            _atomic_json(report, OUTPUT_DIR/'two_sided_release.json')
            logger.info('  Two-sided prospective review: %s dates, %s qualifying outcomes, passed=%s; no automatic activation',
                        report['prospective_dates'], report['qualified_binary'], report['passed'])
    except Exception as exc:
        _warn(f'Shadow-lane grading failed ({type(exc).__name__}: {exc}); picks are unaffected')
        logger.debug(exc, exc_info=True)


def pd_isna(value):
    """Scalar NaN/None check without importing pandas at module import time."""
    try:
        return value is None or value != value
    except Exception:
        return False


def _summarize_candidate_record(hist, since=None):
    """Return {bucket: dict(w, l, p, dnp, hit_pct, priced_n, units, roi_pct)} for graded rows."""
    rows = hist[hist["result"].isin(["WIN", "LOSS", "PUSH", "DNP"])]
    if since:
        rows = rows[rows["game_date"] >= since]
    summary = {}
    for bucket in ("published", "blocked_price", "blocked_other"):
        part = rows[rows["gate_bucket"] == bucket]
        w = int((part["result"] == "WIN").sum())
        l = int((part["result"] == "LOSS").sum())
        p = int((part["result"] == "PUSH").sum())
        dnp = int((part["result"] == "DNP").sum())
        units = []
        for value in part.loc[part["result"].isin(["WIN", "LOSS", "PUSH"]), "profit_units"]:
            try:
                units.append(float(value))
            except (TypeError, ValueError):
                continue
        summary[bucket] = {
            "w": w, "l": l, "p": p, "dnp": dnp,
            "hit_pct": round(100.0 * w / (w + l), 1) if (w + l) else None,
            "priced_n": len(units),
            "units": round(sum(units), 2),
            "roi_pct": round(100.0 * sum(units) / len(units), 1) if units else None,
        }
    return summary


def step1_8_grade_candidates(errors):
    """Grade every final candidate (published or gated out) in candidates_history.csv.

    Tracking only: this never touches picks_history, betslips, or the live card.
    It answers "would the gated-out candidates have won?" so the gates can be
    judged on forward results. ROI is at the exact FanDuel side price recorded
    when the candidate was logged; unpriced rows count toward hit rate only.
    """
    _step_header("1.8", "Grade final candidates incl. gated-out  (candidates_history.csv)")
    try:
        import pandas as pd, unicodedata, re
        from datetime import datetime as _dt

        path = OUTPUT_DIR / "candidates_history.csv"
        if not path.exists():
            logger.info("  candidates_history.csv not created yet (first logged by Step 9) - nothing to grade")
            return
        if not GAME_LOG_CSV.exists():
            _warn("nba_data.csv not found - skipping candidate grading")
            return
        hist = pd.read_csv(path, dtype=str, keep_default_na=False)
        for col in ("result", "actual", "profit_units", "graded_at", "gate_bucket"):
            if col not in hist.columns:
                hist[col] = ""
        hist["game_date"] = _normalize_game_date_series(hist["game_date"]).fillna("").astype(str)

        def _norm(name):
            n = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
            return re.sub(r"[^a-z0-9 ]", "", n.lower()).strip()

        today_str = pd.Timestamp.now().strftime("%Y-%m-%d")
        pending = hist[_blank_text_mask(hist["result"]) & (hist["game_date"] < today_str)]
        graded_idx = []
        if len(pending) > 0:
            box = _prepare_box_score_frame(pd.read_csv(GAME_LOG_CSV, low_memory=False), _norm)
            box, available_dates = _hydrate_live_box_scores(
                box, pending["game_date"].dropna().astype(str).unique(), _norm,
                context_label="[candidates] ",
            )
            stale_cutoff = (pd.Timestamp.now() - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
            graded_idx = _grade_candidate_rows(
                hist, box, set(available_dates), today_str, stale_cutoff,
                _dt.now().strftime("%Y-%m-%d %H:%M:%S"), _norm,
            )
            if graded_idx:
                _atomic_csv(hist, path)

        if graded_idx:
            newly = hist.loc[graded_idx]
            logger.info(f"  Newly graded candidates: {len(newly)}")
            for _, r in newly[newly["result"] != "DNP"].sort_values(["game_date", "gate_bucket"]).iterrows():
                marker = {"WIN": "+", "LOSS": "-", "PUSH": "="}.get(r["result"], " ")
                logger.info(
                    f"    [{marker}] {r['game_date']} {str(r['player'])[:22]:<22} {r['prop']:<4} "
                    f"{r['direction']:<5} {r['line']:>5} actual {r['actual']:>5}  "
                    f"{_CANDIDATE_BUCKET_LABELS.get(r['gate_bucket'], r['gate_bucket'])}"
                    + (f"  ({r['price_gate_reason']})" if r["gate_bucket"] == "blocked_price" and r.get("price_gate_reason") else "")
                )

        since_14 = (pd.Timestamp.now() - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
        for label, since in (("Last 14 days", since_14), ("All time", None)):
            summary = _summarize_candidate_record(hist, since)
            logger.info(f"  Candidate record - {label}:")
            for bucket, s in summary.items():
                n = s["w"] + s["l"] + s["p"]
                hit = f"{s['hit_pct']:.1f}%" if s["hit_pct"] is not None else "n/a"
                roi = (
                    f"{s['units']:+.2f}u on {s['priced_n']} priced ({s['roi_pct']:+.1f}% ROI)"
                    if s["roi_pct"] is not None else "no priced results"
                )
                logger.info(
                    f"    {_CANDIDATE_BUCKET_LABELS[bucket]:<24} {s['w']}W-{s['l']}L-{s['p']}P "
                    f"(n={n}, DNP {s['dnp']})  hit {hit}  |  {roi}"
                )
        waiting = int((_blank_text_mask(hist["result"]) & (hist["game_date"] < today_str)).sum())
        if waiting:
            logger.info(f"  {waiting} past candidate(s) still waiting on box scores")
        _ok(f"Candidate grading complete ({len(graded_idx)} newly graded, {len(hist)} tracked)")
        from scripts.evaluate_gate_experiment import evaluate as evaluate_gate_experiment
        gate_summary = evaluate_gate_experiment()
        from scripts.reconcile_grade_evidence import reconcile as reconcile_grade_evidence
        reconciliation = reconcile_grade_evidence()
        logger.info("  Grade reconciliation: %s local source conflicts, %s outcome conflicts",
                    reconciliation["current_conflicts"], reconciliation["outcome_conflicts"])
        logger.info("  Future gate review: %s dates, %s binary contracts, review eligible=%s",
                    gate_summary.get("completed_dates", 0), gate_summary.get("binary_contracts", 0),
                    gate_summary.get("review_eligible", False))
    except Exception as exc:
        # Tracking only: never block the run or count as a pipeline error.
        _warn(f"Candidate grading failed ({type(exc).__name__}: {exc}); picks are unaffected")
        logger.debug(exc, exc_info=True)


def step1_6_grade_betslips(errors):
    _step_header("1.6", "Auto-grade betslips  (betslips_history.csv)")
    try:
        import pandas as pd, unicodedata, re

        betslips_path = OUTPUT_DIR / "betslips_history.csv"
        if not betslips_path.exists() or not GAME_LOG_CSV.exists():
            _warn("betslips_history.csv or nba_data.csv not found — skipping")
            return

        slips = pd.read_csv(betslips_path, dtype=str)
        if "result" not in slips.columns:
            slips["result"] = ""
        if "actual_payout" not in slips.columns:
            slips["actual_payout"] = ""
        # Normalize game_date to ISO format (betslips may be stored as M/D/YYYY)
        slips["game_date"] = _normalize_game_date_series(slips["game_date"])
        ungraded = slips[_blank_text_mask(slips["result"])]
        if len(ungraded) == 0:
            synced_dates, latest_synced = _sync_betslip_views_from_history(slips)
            if synced_dates:
                logger.info(
                    f"  Synced betslip daily archives for {len(synced_dates)} dates"
                    f"{' and refreshed betslips_latest.csv' if latest_synced else ''}"
                )
            _ok("All betslips already graded")
            return
        today_str = pd.Timestamp.now().strftime("%Y-%m-%d")
        gradeable = ungraded[ungraded["game_date"].fillna("").astype(str) < today_str].copy()
        if len(gradeable) == 0:
            synced_dates, latest_synced = _sync_betslip_views_from_history(slips)
            if synced_dates:
                logger.info(
                    f"  Synced betslip daily archives for {len(synced_dates)} dates"
                    f"{' and refreshed betslips_latest.csv' if latest_synced else ''}"
                )
            _ok("No completed-slate betslips pending grading")
            return

        def _norm(name):
            n = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
            return re.sub(r"[^a-z0-9 ]", "", n.lower()).strip()

        box = pd.read_csv(GAME_LOG_CSV, low_memory=False)
        box = _prepare_box_score_frame(box, _norm)
        box, available_dates = _hydrate_live_box_scores(
            box,
            gradeable["game_date"].dropna().astype(str).unique(),
            _norm,
            context_label="[1.6] ",
        )

        prop_map = {
            "PTS": "pts", "TRB": "trb", "AST": "ast", "STL": "stl",
            "BLK": "blk", "TOV": "tov", "PRA": "pra", "PR": "pr",
            "PA": "pa", "RA": "ra"
        }
        PP_MULT = {2: 3.0, 3: 5.0, 4: 10.0, 5: 20.0}
        MAX_LEGS = 4

        def _grade_leg(player_name, prop_abbr, direction, line_val, day_box):
            stat = prop_map.get(str(prop_abbr).strip().upper())
            if not stat:
                return None
            pnorm = _norm(str(player_name))
            match = day_box[day_box["player_norm"] == pnorm]
            if match.empty:
                return None
            actual = float(match.iloc[0][stat])
            try:
                line = float(line_val)
            except (ValueError, TypeError):
                return None
            if actual == line:
                return "PUSH"
            elif (actual > line and str(direction).strip().upper() == "OVER") or (actual < line and str(direction).strip().upper() == "UNDER"):
                return "WIN"
            else:
                return "LOSS"

        newly_graded = 0
        for idx, slip in gradeable.iterrows():
            slip_date = str(slip.get("game_date", ""))
            if slip_date not in available_dates:
                continue
            day_box = box[box["game_date"] == slip_date]

            # Support both new column-per-pick format AND legacy pipe-delimited format
            all_results = []

            if "Pick_1_Player" in slips.columns:
                # New format: individual columns
                for i in range(1, MAX_LEGS + 1):
                    player = slip.get(f"Pick_{i}_Player", "")
                    prop   = slip.get(f"Pick_{i}_Prop", "")
                    dirn   = slip.get(f"Pick_{i}_Dir", "")
                    line   = slip.get(f"Pick_{i}_Line", "")
                    if not str(player).strip() or str(player).strip().lower() == "nan":
                        continue
                    result = _grade_leg(player, prop, dirn, line, day_box)
                    all_results.append(result)
            elif "picks" in slips.columns:
                # Legacy format: pipe-delimited string
                picks_str = str(slip.get("picks", ""))
                for part in picks_str.split("|"):
                    tokens = part.strip().rsplit(" ", 3)
                    if len(tokens) < 4:
                        all_results.append(None)
                        continue
                    result = _grade_leg(tokens[0], tokens[1], tokens[2], tokens[3], day_box)
                    all_results.append(result)

            n_picks = len(all_results)
            if n_picks == 0:
                continue
            # None = player not found in box scores (DNP) — treat as PUSH leg per PP policy
            graded = [r for r in all_results if r is not None]
            dnp_count = all_results.count(None)
            effective_picks = len(graded)
            if effective_picks == 0:
                continue  # All players DNP — can't grade yet

            leg_prices = [
                pd.to_numeric(slip.get(f"Pick_{i}_Price", ""), errors="coerce")
                for i in range(1, len(all_results) + 1)
            ]
            fanduel_priced = (
                "Pick_1_Player" in slips.columns
                and len(leg_prices) == len(all_results)
                and all(pd.notna(p) and abs(p) >= 100 for p in leg_prices)
            )

            if any(r == "LOSS" for r in graded):
                slip_result = "LOSS"
                actual_payout = 0.0
            elif fanduel_priced and any(r == "WIN" for r in graded):
                # FanDuel parlay: pushed/void (DNP) legs drop out and the slip pays
                # the product of the remaining winning legs' decimal odds.
                slip_result = "WIN"
                wager = float(slip.get("wager", 20))
                mult = 1.0
                for result, price in zip(all_results, leg_prices):
                    if result == "WIN":
                        mult *= 1.0 + (price / 100.0 if price > 0 else 100.0 / -price)
                actual_payout = round(wager * mult, 2)
            elif all(r == "WIN" for r in graded):
                # All active legs won — pay at effective (DNP-reduced) tier
                slip_result = "WIN"
                wager = float(slip.get("wager", 20))
                mult = PP_MULT.get(effective_picks, effective_picks * 2.0)
                actual_payout = round(wager * mult, 2)
            else:
                slip_result = "PUSH"
                actual_payout = float(slip.get("wager", 20))

            slips.at[idx, "result"] = slip_result
            slips.at[idx, "actual_payout"] = str(actual_payout)
            newly_graded += 1

        if newly_graded > 0:
            _atomic_csv(slips, betslips_path)
            synced_dates, latest_synced = _sync_betslip_views_from_history(slips)
            if synced_dates:
                logger.info(
                    f"  Synced betslip daily archives for {len(synced_dates)} dates"
                    f"{' and refreshed betslips_latest.csv' if latest_synced else ''}"
                )
            graded_now = slips[~_blank_text_mask(slips["result"])]
            wins = (graded_now["result"] == "WIN").sum()
            total = len(graded_now)
            _ok(f"Betslips: {wins}/{total} all-time | {newly_graded} newly graded")
        else:
            synced_dates, latest_synced = _sync_betslip_views_from_history(slips)
            if synced_dates:
                logger.info(
                    f"  Synced betslip daily archives for {len(synced_dates)} dates"
                    f"{' and refreshed betslips_latest.csv' if latest_synced else ''}"
                )
            _ok("No betslips could be graded (box scores unavailable)")
    except Exception as exc:
        _warn(f"Betslip grading failed (non-fatal): {exc}")


# ── Step 2: PrizePicks Lines ───────────────────────────────────────────────────

def _recent_bookmaker_snapshot(
    bookmaker: str,
    slate_date: Optional[str] = None,
    max_age_minutes: int = 30,
    now: Optional[object] = None,
) -> dict:
    """Describe a recent exact-date sportsbook snapshot without mutating it."""
    import pandas as pd

    target = slate_date or datetime.now().strftime("%Y-%m-%d")
    result = {
        "usable": False,
        "slate_date": target,
        "bookmaker": str(bookmaker).strip().lower(),
        "age_minutes": None,
        "rows": 0,
    }
    if not LINES_CSV.exists():
        return result
    try:
        lines = pd.read_csv(
            LINES_CSV,
            usecols=lambda column: column in {"game_date", "source", "snapshot_ts"},
            low_memory=False,
        )
    except Exception:
        return result
    required = {"game_date", "source", "snapshot_ts"}
    if not required.issubset(lines.columns):
        return result
    dates = pd.to_datetime(lines["game_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    source = lines["source"].fillna("").astype(str).str.lower()
    subset = lines.loc[
        dates.eq(target) & source.str.contains(result["bookmaker"], regex=False)
    ].copy()
    if subset.empty:
        return result
    timestamps = pd.to_datetime(subset["snapshot_ts"], errors="coerce", utc=True, format="mixed")
    latest = timestamps.max()
    if pd.isna(latest):
        return result
    current = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    else:
        current = current.tz_convert("UTC")
    age_minutes = max(0.0, float((current - latest).total_seconds() / 60.0))
    result.update(
        {
            "usable": age_minutes <= float(max_age_minutes),
            "age_minutes": age_minutes,
            "rows": int(timestamps.eq(latest).sum()),
            "latest_snapshot_ts": latest.isoformat(),
        }
    )
    return result


def step2_prizepicks(args, errors):
    _RUN_STATE["live_lines_step_failed"] = False
    from nba_props import CONFIG as MODEL_CONFIG
    source_mode = str(MODEL_CONFIG.get("live_line_source_mode", "fanduel") or "fanduel").strip().lower()
    bookmaker = str(MODEL_CONFIG.get("live_sportsbook_key", "fanduel") or "fanduel").strip().lower()
    source_label = "PrizePicks" if source_mode == "prizepicks" else bookmaker.title()
    _step_header(2, f"{source_label} Snapshot  (authoritative live card source + history)")
    try:
        if source_mode == "prizepicks":
            from prizepicks_scraper import save_lines
            save_lines(output_path=str(LINES_CSV))
        else:
            from nba_props import fetch_vegas_lines, save_lines_snapshot
            cooldown = int(MODEL_CONFIG.get("live_line_refresh_cooldown_minutes", 30) or 0)
            cached = _recent_bookmaker_snapshot(bookmaker, max_age_minutes=cooldown)
            if cached["usable"]:
                _warn(
                    f"Reusing {cached['rows']:,} {bookmaker} rows from the exact-date "
                    f"snapshot captured {cached['age_minutes']:.1f} minutes ago; "
                    "duplicate paid refresh suppressed"
                )
                _summarise_csv(LINES_CSV, "historical_lines.csv")
                _ok(f"{source_label} lines already fresh")
                return
            live_lines, fetched_source = _call_with_logged_stdout(
                fetch_vegas_lines,
                prefer_prizepicks=False,
                preferred_bookmaker=bookmaker,
                allow_prizepicks_fallback=False,
            )
            if live_lines is None or len(live_lines) == 0:
                logger.warning(
                    f"  Zero-pick reason: {bookmaker} returned no lines at "
                    f"{datetime.now().strftime('%Y-%m-%d %H:%M')} local time. Live picks need "
                    "pre-game lines; see the Odds API message above for the event count, "
                    "listed dates and provider credits."
                )
                raise RuntimeError(f"no current {bookmaker} player-prop lines returned")
            if str(fetched_source).strip().lower() != bookmaker:
                raise RuntimeError(
                    f"expected {bookmaker} lines but received {fetched_source!r}; refusing substitution"
                )
            save_lines_snapshot(live_lines, source=f"odds_api_{bookmaker}")
        _summarise_csv(LINES_CSV, "historical_lines.csv")
        _ok(f"{source_label} lines updated")
    except Exception as exc:
        _RUN_STATE["live_lines_step_failed"] = True
        _fail(f"{source_label} fetch failed: {exc}")
        logger.debug(exc, exc_info=True)
        errors.append(f"{source_label} lines: {exc}")


def step2_5_start_prizepicks_closing_capture(args, errors):
    """Start the detached T-60/T-5 PrizePicks watcher for today's slate."""
    from nba_props import CONFIG as MODEL_CONFIG
    source_mode = str(MODEL_CONFIG.get("live_line_source_mode", "fanduel") or "fanduel").strip().lower()
    if source_mode != "prizepicks":
        logger.info(
            "Skipping PrizePicks T-60/T-5 watcher because the configured live source is %s",
            source_mode,
        )
        return
    if args.skip_pp_closing_capture:
        logger.info("Skipping PrizePicks T-60/T-5 watcher (--skip-pp-closing-capture)")
        return
    watcher = SCRIPT_DIR / "scripts" / "capture_prizepicks_closing_snapshots.py"
    watcher_log = LOG_DIR / "prizepicks_snapshot_watcher.log"
    try:
        log_handle = watcher_log.open("a", encoding="utf-8")
        popen_kwargs = {
            "cwd": str(SCRIPT_DIR),
            "stdout": log_handle,
            "stderr": subprocess.STDOUT,
            "stdin": subprocess.DEVNULL,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS
        else:
            popen_kwargs["start_new_session"] = True
        command = [
            sys.executable,
            str(watcher),
            "--watch",
            "--date",
            datetime.now().strftime("%Y-%m-%d"),
        ]
        pair_requested = bool(getattr(args, "pair_sportsbook_t60", False))
        if pair_requested:
            from nba_props import CONFIG as MODEL_CONFIG
            spend_allowed = bool(MODEL_CONFIG.get("allow_live_odds_api_spend", False))
            credit_budget = int(MODEL_CONFIG.get("odds_api_credit_reserve", 0) or 0)
            if not spend_allowed:
                _warn(
                    "Sportsbook T-60 pairing requested but blocked because "
                    "CONFIG['allow_live_odds_api_spend'] is False"
                )
            elif credit_budget <= 0:
                _warn("Sportsbook T-60 pairing requested but the configured credit budget is zero")
            else:
                command.extend([
                    "--pair-sportsbook-t60",
                    "--odds-credit-budget",
                    str(credit_budget),
                ])
                logger.warning(
                    "  PAID sportsbook T-60 pairing explicitly enabled; lifetime cap=%s credits",
                    credit_budget,
                )
        else:
            logger.info("  Sportsbook T-60 pairing disabled by default (PrizePicks-only watcher)")
        subprocess.Popen(command, **popen_kwargs)
        log_handle.close()
        _ok(f"PrizePicks T-60/T-5 watcher started (log: {watcher_log.name})")
    except Exception as exc:
        _warn(f"PrizePicks closing watcher did not start: {exc}")
        logger.debug(exc, exc_info=True)
        errors.append(f"PrizePicks closing watcher: {exc}")


# ── Step 3: Layer 5 — Blowout Discount Index ──────────────────────────────────

def step3_blowout_index(args, errors):
    _step_header(3, "Layer 5 — Blowout Discount Index")
    try:
        from blowout_discount_model import build_game_blowout_index

        active_season = _active_season(args)

        # Rebuild index daily — it's fast (one API call for the full game log)
        logger.info("  Building game blowout index...")
        blowout_index = build_game_blowout_index(season=active_season)
        if blowout_index is None or len(blowout_index) == 0:
            raise ValueError(
                f"blowout index returned 0 games for {active_season}; "
                f"preserving the existing {BLOWOUT_INDEX.name}"
            )
        _atomic_csv(blowout_index, BLOWOUT_INDEX)
        _atomic_csv(
            blowout_index,
            LAYER_SNAPSHOT_DIR / f"game_blowout_index_{active_season}.csv",
        )

        tier_counts = blowout_index["blowout_tier"].value_counts()
        _ok(
            f"Blowout index: {len(blowout_index)} games — "
            f"FULL={tier_counts.get('FULL', 0)} | "
            f"PARTIAL={tier_counts.get('PARTIAL', 0)} | "
            f"HEAVY={tier_counts.get('HEAVY', 0)} | "
            f"EXCLUDE={tier_counts.get('EXCLUDE', 0)}"
        )

        # Build clean player baselines (top active players, last 20 games)
        # Only rebuild if the file is older than 12 hours to save API calls
        rebuild_baselines = True
        if CLEAN_BASELINES.exists():
            age_hours = (time.time() - CLEAN_BASELINES.stat().st_mtime) / 3600
            if age_hours < 12 and _csv_has_rows(CLEAN_BASELINES):
                rebuild_baselines = False
                _ok(f"Clean baselines are fresh ({age_hours:.1f}h old) — skipping rebuild")

        if rebuild_baselines:
            from blowout_discount_model import build_clean_baselines
            import pandas as pd
            from nba_api.stats.endpoints import leaguedashplayerstats

            player_log_delay = float(os.getenv("NBA_PLAYER_LOG_DELAY", "1.5"))
            player_log_retries = int(os.getenv("NBA_PLAYER_LOG_RETRIES", "3"))
            player_log_retry_backoff = float(os.getenv("NBA_PLAYER_LOG_RETRY_BACKOFF", "4.0"))
            player_log_failure_cooldown = float(os.getenv("NBA_PLAYER_LOG_FAILURE_COOLDOWN", "6.0"))

            # Minimum games played to qualify for blowout-corrected baseline.
            # 5 GP is enough for meaningful sample while including injured returners
            # and callups who may have had blowout-distorted numbers in limited games.
            # 15 GP (old threshold) was excluding 40%+ of active players with props.
            MIN_GP_FOR_BASELINE = 5

            logger.info("  Fetching active player list for clean baselines...")
            time.sleep(0.65)
            player_df = leaguedashplayerstats.LeagueDashPlayerStats(
                season=active_season,
                per_mode_detailed="PerGame",
                measure_type_detailed_defense="Base"
            ).get_data_frames()[0]
            n_total_active = len(player_df)
            active = player_df[player_df["GP"] >= MIN_GP_FOR_BASELINE].copy()
            n_excluded = n_total_active - len(active)
            player_ids = list(zip(
                active["PLAYER_ID"].astype(str),
                active["PLAYER_NAME"],
                active["TEAM_ABBREVIATION"]
            ))
            logger.info(
                f"  Active players this season: {n_total_active} total | "
                f"{len(active)} with GP≥{MIN_GP_FOR_BASELINE} | "
                f"{n_excluded} excluded (fewer than {MIN_GP_FOR_BASELINE} games)"
            )
            logger.info(f"  Building clean baselines for {len(player_ids)} players...")
            logger.info(
                "  Clean baseline throttle: %.2fs between player logs | %s retries | %.2fs retry backoff | %.2fs failure cooldown",
                player_log_delay,
                player_log_retries,
                player_log_retry_backoff,
                player_log_failure_cooldown,
            )
            baselines = build_clean_baselines(
                player_ids,
                blowout_index,
                active_season,
                last_n=20,
                request_delay=player_log_delay,
                request_retries=player_log_retries,
                retry_backoff=player_log_retry_backoff,
                failure_cooldown=player_log_failure_cooldown,
            )
            if baselines is None or len(baselines) == 0:
                _warn(
                    f"No players qualify for clean baselines yet (need GP>={MIN_GP_FOR_BASELINE}); "
                    f"keeping existing {CLEAN_BASELINES.name} - not overwritten with an empty file"
                )
                return
            _atomic_csv(baselines, CLEAN_BASELINES)
            _atomic_csv(
                baselines,
                LAYER_SNAPSHOT_DIR / f"player_clean_baselines_{active_season}.csv",
            )
            coverage_pct = 100.0 * len(baselines) / len(active) if len(active) > 0 else 0.0
            _ok(
                f"Clean baselines: {len(baselines)}/{len(active)} qualifying players "
                f"({coverage_pct:.0f}% coverage) → {CLEAN_BASELINES.name}"
            )

    except Exception as exc:
        _fail(f"Layer 5 (Blowout) failed: {exc}")
        logger.debug(exc, exc_info=True)
        errors.append(f"Layer 5 Blowout: {exc}")


# ── Step 4: Layer 1 — PBP Fetch (incremental, last 7 days) ───────────────────

def step4_pbp_fetch(args, errors):
    _step_header(4, "Layer 1 — Play-by-Play Fetch  (last 7 days, incremental)")
    try:
        from pbp_fetcher import fetch_season

        active_season = _active_season(args)

        # Only fetch the last 7 days of PBP — full season fetch is too slow for daily use
        end_date = datetime.now().strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")

        if args.full_refresh:
            logger.info(f"  Full refresh: fetching entire {active_season} PBP season (slow)...")
            fetch_season(active_season)
        else:
            logger.info(f"  Incremental: fetching PBP for {start_date} -> {end_date}")
            fetch_season(active_season, start_date=start_date, end_date=end_date)

        # Always rebuild master from all available per-game files
        from pbp_fetcher import merge_possession_summaries
        import pandas as pd
        master = merge_possession_summaries(output_path=str(PBP_MASTER))
        if not master.empty:
            _ok(f"PBP master: {len(master):,} player-game rows -> {PBP_MASTER.name}")
        else:
            _warn("No PBP possession files found yet — run with --full-refresh to backfill")

    except Exception as exc:
        _fail(f"Layer 1 (PBP Fetch) failed: {exc}")
        logger.debug(exc, exc_info=True)
        errors.append(f"Layer 1 PBP: {exc}")


# ── Step 5: Layer 2 — PPP Engine (team ratings + player adj_ppp) ──────────────

def step5_ppp_engine(errors):
    _step_header(5, "Layer 2 — Opponent-Adjusted PPP Engine")
    try:
        if not PBP_MASTER.exists():
            _warn("PBP master not found — skipping Layer 2. Run --full-refresh first.")
            return

        from ppp_engine import build
        logger.info("  Running Ridge Regression for team ratings...")
        build(possession_master_path=str(PBP_MASTER))

        if TEAM_RATINGS.exists():
            import pandas as pd
            ratings = pd.read_csv(TEAM_RATINGS)
            best_def = ratings.nsmallest(1, "def_rtg").iloc[0]
            worst_def = ratings.nlargest(1, "def_rtg").iloc[0]
            _ok(
                f"Team ratings: {len(ratings)} teams | "
                f"Best defense: {best_def['team']} ({best_def['def_rtg']:.1f}) | "
                f"Worst: {worst_def['team']} ({worst_def['def_rtg']:.1f})"
            )
        if PLAYER_ADJ_PPP.exists():
            import pandas as pd
            adj = pd.read_csv(PLAYER_ADJ_PPP)
            _ok(f"Player adj_ppp: {len(adj)} players → {PLAYER_ADJ_PPP.name}")

    except Exception as exc:
        _fail(f"Layer 2 (PPP Engine) failed: {exc}")
        logger.debug(exc, exc_info=True)
        errors.append(f"Layer 2 PPP: {exc}")


# ── Step 6: Layer 3 — Usage & Injury Model ────────────────────────────────────

def step6_usage_injury(errors, season=None):
    _step_header(6, "Layer 3 — Usage & Injury Model")
    try:
        from usage_injury_model import (
            build_player_profiles,
            detect_recent_absences,
        )
        import pandas as pd

        active_season = season or _active_season()

        # Rebuild profiles only if stale (>12 hours old)
        rebuild = True
        if PLAYER_PROFILES.exists():
            age_hours = _file_age_hours(PLAYER_PROFILES) or 0.0
            if age_hours < 12 and _csv_has_rows(PLAYER_PROFILES):
                rebuild = False
                _ok(f"Player profiles are fresh ({age_hours:.1f}h old) — skipping rebuild")

        if rebuild:
            logger.info("  Building player usage profiles...")
            try:
                profiles = _retry_step_call(
                    "Player profile rebuild",
                    lambda: build_player_profiles(season=active_season),
                    attempts=2,
                    delay_s=12.0,
                )
                if profiles is None or len(profiles) == 0:
                    raise ValueError("profile build returned 0 players (too early in the season); not overwriting")
                _atomic_csv(profiles, PLAYER_PROFILES)
                _atomic_csv(
                    profiles,
                    LAYER_SNAPSHOT_DIR / f"player_profiles_{active_season}.csv",
                )
                _ok(f"Player profiles: {len(profiles)} players → {PLAYER_PROFILES.name}")
            except Exception as exc:
                if not _csv_has_rows(PLAYER_PROFILES):
                    raise
                age_hours = _file_age_hours(PLAYER_PROFILES) or 0.0
                _warn(
                    f"Player profile rebuild failed ({exc}); "
                    f"reusing cached {PLAYER_PROFILES.name} ({age_hours:.1f}h old)"
                )

        # Always run absence detection — this catches today's injuries
        logger.info("  Detecting recent absences (potential injuries)...")
        profiles = pd.read_csv(PLAYER_PROFILES)
        teams = profiles["team_abbr"].unique().tolist()

        all_absences = []
        for team in teams:
            try:
                absences = detect_recent_absences(profiles, team, season=active_season)
                if absences:
                    all_absences.extend(absences)
                time.sleep(0.3)
            except Exception:
                pass

        if all_absences:
            absence_df = pd.DataFrame(all_absences)
            absence_out = DATA_DIR / "detected_absences.csv"
            absence_df.to_csv(absence_out, index=False)
            _save_timestamped_snapshot(absence_df, "detected_absences")
            _ok(f"Detected {len(absence_df)} potential absences/injuries → {absence_out.name}")
        else:
            _ok("No new absences detected")

        logger.info("  Fetching live injury report (NBA official + ESPN fallback)...")
        live_injuries = {}
        try:
            live_injuries = fetch_injury_data() or {}
        except Exception as exc:
            logger.warning(f"  Live injury feed unavailable: {exc}")

        fetched_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        live_injury_df = _flatten_live_injury_status(live_injuries, fetched_at=fetched_at)
        _atomic_json(live_injuries, LIVE_INJURY_JSON)
        _atomic_csv(live_injury_df, LIVE_INJURY_CSV)
        _save_timestamped_snapshot(live_injury_df, "live_injury_status")
        player_rows = int((live_injury_df["player_norm"] != "").sum()) if len(live_injury_df) > 0 else 0
        team_rows = int(live_injury_df["team_abbr"].nunique()) if len(live_injury_df) > 0 else 0
        pending_teams = int(
            live_injury_df.loc[live_injury_df["team_status_pending"] == True, "team_abbr"].nunique()
        ) if len(live_injury_df) > 0 else 0
        if player_rows > 0 or pending_teams > 0:
            _ok(
                f"Live injury feed: {player_rows} player statuses across {team_rows} teams "
                f"({pending_teams} pending official reports) → {LIVE_INJURY_CSV.name}"
            )
        else:
            _warn("Live injury feed returned no statuses; Step 8 will fall back to the absence proxy only")

    except Exception as exc:
        _fail(f"Layer 3 (Usage/Injury) failed: {exc}")
        logger.debug(exc, exc_info=True)
        errors.append(f"Layer 3 Usage: {exc}")


# ── Step 7: Layer 4 — Luck & Regression Model ─────────────────────────────────

def step7_luck_model(errors, season=None):
    _step_header(7, "Layer 4 — Luck & Regression Model")
    try:
        import pandas as pd
        from luck_regression_model import build_player_luck_scores
        active_season = season or _active_season()
        luck_snapshot = LAYER_SNAPSHOT_DIR / f"player_luck_scores_{active_season}.csv"
        # Layer 3 makes 30+ API calls — give the NBA API a cooldown before hitting it again
        logger.info("  Waiting 15s for API rate-limit cooldown after Layer 3...")
        time.sleep(15)
        logger.info("  Computing player luck scores (3PT%, eFG% vs xeFG%, FT%)...")
        try:
            luck_df = _retry_step_call(
                "Luck model rebuild",
                lambda: build_player_luck_scores(season=active_season),
                attempts=2,
                delay_s=15.0,
            )
            if luck_df.empty:
                _warn(
                    f"No {active_season} players meet the luck model's minimum-games contract; "
                    "the luck layer is disabled rather than reusing a prior-season cache"
                )
                return
            _atomic_csv(luck_df, PLAYER_LUCK)
            _atomic_csv(luck_df, luck_snapshot)
        except Exception as exc:
            snapshot_age = _file_age_hours(luck_snapshot)
            if (
                _csv_has_rows(luck_snapshot)
                and snapshot_age is not None
                and snapshot_age <= MAX_LUCK_SNAPSHOT_AGE_HOURS
            ):
                _warn(
                    f"Luck model refresh failed ({exc}); reusing the same-season snapshot "
                    f"({snapshot_age:.1f}h old)"
                )
                luck_df = pd.read_csv(luck_snapshot)
            else:
                _warn(
                    f"Luck model refresh failed ({exc}); no fresh same-season snapshot is "
                    "available, so the luck layer is disabled"
                )
                return

        very_lucky = (luck_df["luck_label"] == "VERY LUCKY").sum()
        very_unlucky = (luck_df["luck_label"] == "VERY UNLUCKY").sum()
        _ok(
            f"Luck scores: {len(luck_df)} players | "
            f"Very Lucky: {very_lucky} | Very Unlucky: {very_unlucky}"
        )

    except Exception as exc:
        _fail(f"Layer 4 (Luck Model) failed: {exc}")
        logger.debug(exc, exc_info=True)
        errors.append(f"Layer 4 Luck: {exc}")


# ── Step 8: Merge All Layers → player_projections_today.csv ──────────────────

# Set when required live inputs fail, so step 9 cannot publish from stale state.
_RUN_STATE = {
    "projections_step_failed": False,
    "live_lines_step_failed": False,
}
STALE_PROJECTIONS_BLOCK_HOURS = 48


def _csv_has_rows(path) -> bool:
    """True only if the CSV exists and holds at least one data row.

    An empty or header-only file (e.g. early season, before any player has enough games)
    is not usable as a layer input and must not count as 'fresh' or 'present'.
    """
    try:
        if not path.exists() or path.stat().st_size < 2:
            return False
        import pandas as pd

        return len(pd.read_csv(path, nrows=1)) > 0
    except Exception:
        return False


def _apply_current_roster_team(proj, season):
    """Set team_abbr from the official current-season roster.

    Base projections take team_abbr from each player's last logged game, which is stale
    for anyone traded or signed since (all offseason, and until the player logs a game
    this season). The official roster (data/reference/official_rosters) is current.
    Matches on player_id first, then on normalized name. Players not on the roster file
    keep their existing team_abbr. Fails soft: any problem leaves proj unchanged.
    """
    import pandas as pd

    path = DATA_DIR / "reference" / "official_rosters" / f"official_roster_{season}.csv"
    if not path.exists():
        logger.warning(f"  Roster team override skipped: {path.name} not found")
        return proj
    try:
        roster = pd.read_csv(path, low_memory=False)
        need = {"player_name", "player_id", "team_abbr"}
        if roster.empty or not need.issubset(roster.columns):
            logger.warning(f"  Roster team override skipped: {path.name} empty or missing columns")
            return proj
        roster = roster.dropna(subset=list(need)).copy()
        roster["player_id"] = pd.to_numeric(roster["player_id"], errors="coerce")
        roster = roster.dropna(subset=["player_id"])
        roster["player_id"] = roster["player_id"].astype(int)
        roster["team_abbr"] = roster["team_abbr"].astype(str).str.upper().str.strip()
        roster["_norm"] = roster["player_name"].apply(_normalize_player_name)

        by_id = dict(zip(roster["player_id"], roster["team_abbr"]))
        uniq = roster.drop_duplicates("_norm", keep=False)  # ambiguous names are not matched
        by_name = dict(zip(uniq["_norm"], uniq["team_abbr"]))

        new_team = pd.Series(index=proj.index, dtype=object)
        if "player_id" in proj.columns:
            ids = pd.to_numeric(proj["player_id"], errors="coerce")
            new_team = ids.map(lambda v: by_id.get(int(v)) if pd.notna(v) else None)
        missing = new_team.isna()
        if missing.any():
            fallback = proj.loc[missing, "player"].apply(_normalize_player_name).map(by_name)
            new_team.loc[missing] = fallback

        old_team = proj["team_abbr"].astype(str).str.upper().str.strip()
        changed = new_team.notna() & (new_team != old_team)
        matched = int(new_team.notna().sum())
        if changed.any():
            sample = ", ".join(
                f"{p} {o}->{n}" for p, o, n in zip(
                    proj.loc[changed, "player"].head(5), old_team[changed].head(5), new_team[changed].head(5)
                )
            )
            logger.info(f"  Roster team override: {int(changed.sum())} players updated (e.g. {sample})")
        else:
            logger.info("  Roster team override: no team changes found")
        logger.info(f"  Roster match: {matched}/{len(proj)} players on {path.name}")
        proj = proj.copy()
        proj.loc[new_team.notna(), "team_abbr"] = new_team[new_team.notna()]
        return proj
    except Exception as exc:
        logger.warning(f"  Roster team override failed ({exc}); keeping last-game teams")
        return proj


def step8_merge_projections(errors, season=None):
    _step_header(8, "Merge All Layers → player_projections_today.csv")
    try:
        import pandas as pd

        active_season = season or _active_season()

        # Preserve the current working file before overwriting it, if it was never archived.
        if PROJECTIONS_TODAY.exists():
            try:
                existing = pd.read_csv(PROJECTIONS_TODAY, low_memory=False)
                if "generated_at" in existing.columns and len(existing) > 0:
                    existing_ts = pd.to_datetime(existing["generated_at"], errors="coerce").dropna()
                    if not existing_ts.empty:
                        existing_day = existing_ts.max().strftime("%Y-%m-%d")
                        existing_archive = PROJECTIONS_ARCHIVE_DIR / f"player_projections_{existing_day}.csv"
                        if not existing_archive.exists():
                            _archive_projection_snapshot(existing, PROJECTIONS_ARCHIVE_DIR, existing_day)
                            logger.info(f"  Archived prior working projections → {existing_archive.name}")
            except Exception as exc:
                logger.warning(f"  Could not preserve prior projection snapshot: {exc}")

        # Load the base game log (raw rolling averages)
        if not GAME_LOG_CSV.exists():
            _warn("nba_data.csv not found — cannot build projections")
            return

        logger.info("  Loading base game log...")
        base = pd.read_csv(GAME_LOG_CSV, low_memory=False)
        base["game_date"] = pd.to_datetime(base["game_date"])

        # Build per-player rolling averages from last 20 games
        logger.info("  Computing L20 rolling averages per player...")
        stat_cols = ["pts", "trb", "ast", "stl", "blk", "tov", "mp"]
        for col in stat_cols:
            base[col] = pd.to_numeric(base[col], errors="coerce").fillna(0)

        base = base.sort_values(["player", "game_date"])
        # Normalize player_id column name (nba_data.csv uses PLAYER_ID)
        if "PLAYER_ID" in base.columns and "player_id" not in base.columns:
            base["player_id"] = base["PLAYER_ID"]
        player_summaries = []
        for player, grp in base.groupby("player"):
            recent = grp.tail(20)
            row = {"player": player}
            for col in stat_cols:
                row[f"raw_l20_{col}"] = round(recent[col].mean(), 2)
            row["team_abbr"] = recent["team"].iloc[-1] if "team" in recent.columns else ""
            row["games_l20"] = len(recent)
            if "player_id" in recent.columns:
                row["player_id"] = recent["player_id"].iloc[-1]
            player_summaries.append(row)

        proj = pd.DataFrame(player_summaries)
        logger.info(f"  Base projections: {len(proj)} players")

        # Add normalized name key to proj once — used for all name-based merges below
        proj["player_norm"] = proj["player"].apply(_normalize_player_name)

        # Use the current official roster for team_abbr (traded players keep a stale team otherwise)
        proj = _apply_current_roster_team(proj, active_season)

        # ── Merge Layer 5: Blowout-clean baselines ────────────────────────────
        if _csv_has_rows(CLEAN_BASELINES):
            logger.info("  Merging Layer 5 (blowout-clean baselines)...")
            bl = pd.read_csv(CLEAN_BASELINES)[
                ["player_name", "clean_pts", "clean_reb", "clean_ast",
                 "pts_delta", "reb_delta", "ast_delta",
                 "n_full", "n_partial", "n_heavy", "n_exclude"]
            ].rename(columns={"player_name": "player"})
            bl["player_norm"] = bl["player"].apply(_normalize_player_name)
            bl = bl.drop_duplicates(subset=["player_norm"], keep="first")
            # Merge on normalized name to handle diacritics (e.g. Jokić vs Jokic)
            proj = proj.merge(bl.drop(columns=["player"]), on="player_norm", how="left")
            merged_count = proj["clean_pts"].notna().sum()
            _ok(f"Layer 5 merged: {merged_count} players have blowout-clean baselines")
        else:
            _warn("Clean baselines missing or empty — Layer 5 not merged (projections fall back to raw L20)")

        # ── Merge Layer 2: Opponent-adjusted PPP ─────────────────────────────
        if PLAYER_ADJ_PPP.exists():
            logger.info("  Merging Layer 2 (opponent-adjusted PPP)...")
            adj = pd.read_csv(PLAYER_ADJ_PPP)
            adj_cols = [c for c in ["adj_ppp", "raw_ppp", "avg_opp_def_rtg",
                                     "total_possessions"] if c in adj.columns]
            # Merge on player_id (most reliable — not affected by diacritics)
            if "player_id" in adj.columns and "player_id" in proj.columns:
                adj["player_id"] = pd.to_numeric(adj["player_id"], errors="coerce")
                proj["player_id"] = pd.to_numeric(proj["player_id"], errors="coerce")
                adj = adj.drop_duplicates(subset=["player_id"], keep="first")
                proj = proj.merge(adj[["player_id"] + adj_cols], on="player_id", how="left")
            else:
                # fallback: normalized name match
                adj["player_norm"] = (adj["player_name"] if "player_name" in adj.columns else adj.get("player", pd.Series(dtype=str))).apply(_normalize_player_name)
                adj = adj.drop_duplicates(subset=["player_norm"], keep="first")
                proj = proj.merge(adj[["player_norm"] + adj_cols], on="player_norm", how="left")
            merged_count = proj["adj_ppp"].notna().sum() if "adj_ppp" in proj.columns else 0
            _ok(f"Layer 2 merged: {merged_count} players have adj_ppp")
        else:
            _warn("player_adj_ppp.csv not found — Layer 2 not merged")

        # ── Merge Layer 3: Usage profiles ─────────────────────────────────────
        if _csv_has_rows(PLAYER_PROFILES):
            logger.info("  Merging Layer 3 (usage profiles)...")
            prof = pd.read_csv(PLAYER_PROFILES)
            # profiles uses player_name (lowercase); normalize for diacritic-safe merge
            if "player_name" in prof.columns:
                prof = prof.rename(columns={"player_name": "player"})
            elif "PLAYER_NAME" in prof.columns:
                prof = prof.rename(columns={"PLAYER_NAME": "player"})
            prof["player_norm"] = prof["player"].apply(_normalize_player_name)
            prof = prof.drop_duplicates(subset=["player_norm"], keep="first")
            usage_cols = [c for c in ["player_norm", "usg_pct", "ts_pct", "role_tier",
                                       "pts_per_poss", "ast_per_poss"] if c in prof.columns]
            proj = proj.merge(prof[usage_cols], on="player_norm", how="left")
            merged_count = proj["usg_pct"].notna().sum() if "usg_pct" in proj.columns else 0
            _ok(f"Layer 3 merged: {merged_count} players have usage profiles")
        else:
            _warn("player_profiles.csv not found — Layer 3 not merged")

        # ── Merge Layer 4: Luck scores ─────────────────────────────────────────
        luck_snapshot = LAYER_SNAPSHOT_DIR / f"player_luck_scores_{active_season}.csv"
        luck_age = _file_age_hours(luck_snapshot)
        if (
            _csv_has_rows(luck_snapshot)
            and luck_age is not None
            and luck_age <= MAX_LUCK_SNAPSHOT_AGE_HOURS
        ):
            logger.info("  Merging Layer 4 (luck scores)...")
            luck = pd.read_csv(luck_snapshot)
            # player_luck_scores.csv uses "player_name" (lowercase)
            for col in ["player_name", "PLAYER_NAME", "player"]:
                if col in luck.columns:
                    luck["player"] = luck[col]
                    break
            luck["player_norm"] = luck["player"].apply(_normalize_player_name)
            luck = luck.drop_duplicates(subset=["player_norm"], keep="first")
            luck_cols = [c for c in ["player_norm", "total_luck_score", "luck_label",
                                      "pts_luck_adj", "fg3_luck_score", "ft_luck_score",
                                      "efg_luck_score"] if c in luck.columns]
            proj = proj.merge(luck[luck_cols], on="player_norm", how="left")
            merged_count = proj["total_luck_score"].notna().sum() if "total_luck_score" in proj.columns else 0
            _ok(f"Layer 4 merged: {merged_count} players have luck scores")
        else:
            _warn(
                f"No fresh {active_season} luck snapshot is available - "
                "Layer 4 is neutralized instead of using stale or prior-season values"
            )

        # Dedup: merges can produce multiple rows per player if source data has duplicates
        proj = proj.drop_duplicates(subset=["player"], keep="first").reset_index(drop=True)
        logger.info(f"  After dedup: {len(proj)} unique players")

        # ── Merge detected absences (Step 6 output) ──────────────────────────
        detected_absences_path = DATA_DIR / "detected_absences.csv"
        if detected_absences_path.exists():
            logger.info("  Merging detected absences (Layer 3 absence scan)...")
            absences = pd.read_csv(detected_absences_path)
            if "player_id" in absences.columns and "player_id" in proj.columns:
                absences["player_id"] = pd.to_numeric(absences["player_id"], errors="coerce")
                proj["player_id"] = pd.to_numeric(proj["player_id"], errors="coerce")
                proj = proj.merge(
                    absences[["player_id", "recent_gp"]].rename(columns={"recent_gp": "absence_recent_gp"}),
                    on="player_id", how="left"
                )
                flagged = proj["absence_recent_gp"].notna().sum()
                _ok(f"Absence data merged: {flagged} players flagged with recent absence data")
            else:
                proj["absence_recent_gp"] = float("nan")
        else:
            proj["absence_recent_gp"] = float("nan")

        # Merge live injury report data captured in Step 6 so the projection
        # artifact has current availability context, not just a recent-games proxy.
        proj["live_team_status_pending"] = False
        if LIVE_INJURY_CSV.exists():
            logger.info("  Merging live injury feed (NBA official + ESPN fallback)...")
            live_inj = pd.read_csv(LIVE_INJURY_CSV)
            if len(live_inj) > 0:
                live_inj["team_abbr"] = live_inj["team_abbr"].astype(str).str.upper()
                live_inj["player_norm"] = live_inj["player_norm"].fillna("").astype(str)
                proj["team_abbr"] = proj["team_abbr"].astype(str).str.upper()
                proj["player_norm"] = proj["player"].apply(_normalize_player_name)

                pending_teams = set(
                    live_inj.loc[live_inj["team_status_pending"] == True, "team_abbr"].astype(str).tolist()
                )
                live_player_rows = live_inj[live_inj["player_norm"] != ""].copy()
                if len(live_player_rows) > 0:
                    live_player_rows = live_player_rows.drop_duplicates(
                        subset=["team_abbr", "player_norm"], keep="first"
                    )
                    proj = proj.merge(
                        live_player_rows[
                            [
                                "team_abbr",
                                "player_norm",
                                "injury_bucket",
                                "injury_status",
                                "injury_comment",
                                "injury_source",
                            ]
                        ].rename(columns={
                            "injury_bucket": "live_injury_bucket",
                            "injury_status": "live_injury_status",
                            "injury_comment": "live_injury_comment",
                            "injury_source": "live_injury_source",
                        }),
                        on=["team_abbr", "player_norm"],
                        how="left",
                    )
                proj["live_team_status_pending"] = proj["team_abbr"].isin(pending_teams)
                merged_count = int(proj["live_injury_bucket"].notna().sum())
                _ok(
                    f"Live injury feed merged: {merged_count} player statuses "
                    f"across {len(pending_teams)} pending-report teams"
                )
            else:
                _warn("Live injury status file is empty — Step 8 is using the absence proxy only")
        else:
            _warn("Live injury status file not found — Step 8 is using the absence proxy only")

        for col in ["live_injury_bucket", "live_injury_status", "live_injury_comment", "live_injury_source"]:
            if col not in proj.columns:
                proj[col] = pd.NA
        proj, pending_fallback_count = _apply_pending_team_status_fallback(proj)
        if pending_fallback_count > 0:
            _warn(
                f"Marked {pending_fallback_count} players as TEAM STATUS PENDING "
                f"(pending official report with no player-level live entry)"
            )

        # Suppress luck-driven signals for players flagged by the recent-absence scan.
        # These historical luck metrics remain valid in the standalone Layer 4 artifact,
        # but they are misleading in today's projection output when availability is uncertain.
        absence_recent_gp = pd.to_numeric(proj.get("absence_recent_gp"), errors="coerce")
        absence_risk_mask = absence_recent_gp.notna() & absence_recent_gp.le(2)
        live_injury_bucket = proj.get("live_injury_bucket", pd.Series(pd.NA, index=proj.index))
        live_injury_bucket = live_injury_bucket.fillna("").astype(str).str.lower()
        live_report_risk_mask = live_injury_bucket.isin(
            ["out", "doubtful", "questionable", "day_to_day", "team_pending"]
        )
        suppress_luck_mask = absence_risk_mask | live_report_risk_mask
        if suppress_luck_mask.any():
            numeric_luck_cols = [
                c for c in [
                    "total_luck_score", "pts_luck_adj", "fg3_luck_score", "ft_luck_score",
                    "efg_luck_score", "fg3_pts_luck_adj", "fg3_regressed", "ft_regressed",
                ]
                if c in proj.columns
            ]
            if numeric_luck_cols:
                proj.loc[suppress_luck_mask, numeric_luck_cols] = float("nan")
            if "luck_label" in proj.columns:
                proj.loc[suppress_luck_mask, "luck_label"] = pd.NA
            _ok(
                f"Suppressed luck adjustments for {int(suppress_luck_mask.sum())} players with "
                f"absence-risk or live injury flags"
            )

        # ── Compute final composite projection ────────────────────────────────
        logger.info("  Computing final composite projections...")

        # Best available points projection (prefer clean over raw)
        if "clean_pts" in proj.columns:
            proj["proj_pts"] = proj["clean_pts"].fillna(proj["raw_l20_pts"])
        else:
            proj["proj_pts"] = proj["raw_l20_pts"]

        # Apply luck adjustment if available
        if "pts_luck_adj" in proj.columns:
            proj["proj_pts_luck_adj"] = proj["pts_luck_adj"].fillna(proj["proj_pts"])
        else:
            proj["proj_pts_luck_adj"] = proj["proj_pts"]

        # Apply adj_ppp scaling if available
        # adj_ppp gives us a multiplier relative to league average (115 pts/100 poss)
        if "adj_ppp" in proj.columns:
            league_avg_ppp = 1.15  # 115 pts / 100 possessions
            proj["ppp_scale"] = (proj["adj_ppp"] / league_avg_ppp).fillna(1.0).clip(0.7, 1.3)
            proj["proj_pts_final"] = round(proj["proj_pts_luck_adj"] * proj["ppp_scale"], 2)
        else:
            proj["proj_pts_final"] = proj["proj_pts_luck_adj"]

        # Best available rebounds and assists projections
        proj["proj_reb"] = proj.get("clean_reb", proj["raw_l20_trb"]).fillna(proj["raw_l20_trb"])
        proj["proj_ast"] = proj.get("clean_ast", proj["raw_l20_ast"]).fillna(proj["raw_l20_ast"])

        # Composite PRA projection
        proj["proj_pra"] = round(
            proj["proj_pts_final"] + proj["proj_reb"] + proj["proj_ast"], 2
        )

        # Add metadata
        run_dt = datetime.now()
        proj["generated_at"] = run_dt.strftime("%Y-%m-%d %H:%M:%S")
        proj["season"] = active_season

        # Sort by projected points descending
        proj = proj.sort_values("proj_pts_final", ascending=False)
        proj = proj.drop(columns=["player_norm"], errors="ignore")

        # Save current working file plus archived snapshots.
        _atomic_csv(proj, PROJECTIONS_TODAY)
        archive_day = run_dt.strftime("%Y-%m-%d")
        archive_stamp = run_dt.strftime("%Y-%m-%d_%H%M%S")
        daily_archive = _archive_projection_snapshot(proj, PROJECTIONS_ARCHIVE_DIR, archive_day)
        run_archive = _archive_projection_snapshot(proj, PROJECTIONS_ARCHIVE_DIR, archive_stamp)
        _ok(f"Final projections: {len(proj)} players → {PROJECTIONS_TODAY.name}")
        logger.info(f"  Archived daily snapshot: {daily_archive.name}")
        logger.info(f"  Archived run snapshot:   {run_archive.name}")

        # Print top 10 projected scorers — skip players with 0 recent games (fully absent)
        top10_scope = (
            "live-line snapshot failed: not filtered to today's slate; active players only"
            if _RUN_STATE.get("live_lines_step_failed")
            else "active players only"
        )
        logger.info(f"\n  ── Top 10 Projected Scorers Today ({top10_scope}) ──────────────")
        display_rows = []
        skipped_absent = []
        skipped_live_out = []
        skipped_team_pending = []
        for _, row in proj.iterrows():
            live_bucket = str(row.get("live_injury_bucket") or "").strip().lower()
            if live_bucket in {"out", "doubtful"}:
                skipped_live_out.append(f"{row['player']} ({live_bucket.upper()})")
                continue
            if live_bucket == "team_pending":
                skipped_team_pending.append(row["player"])
                continue
            recent_gp = row.get("absence_recent_gp")
            if pd.notna(recent_gp) and int(recent_gp) == 0:
                skipped_absent.append(row["player"])
                continue
            display_rows.append(row)
            if len(display_rows) >= 10:
                break
        top10 = pd.DataFrame(display_rows) if display_rows else proj.head(10)
        for _, row in top10.iterrows():
            luck_tag = ""
            if "luck_label" in row and pd.notna(row.get("luck_label")):
                luck_tag = f"  [{row['luck_label']}]"
            absence_tag = ""
            recent_gp = row.get("absence_recent_gp")
            if pd.notna(recent_gp) and int(recent_gp) <= 2:
                absence_tag = f"  [ABSENCE RISK: {int(recent_gp)}/5 games]"
            injury_tag = ""
            live_bucket = str(row.get("live_injury_bucket") or "").strip().lower()
            if live_bucket in {"questionable", "day_to_day", "probable"}:
                injury_tag = f"  [{live_bucket.replace('_', ' ').upper()}]"
            elif bool(row.get("live_team_status_pending", False)) and not live_bucket:
                injury_tag = "  [TEAM STATUS PENDING]"
            logger.info(
                f"  {row['player']:<28} "
                f"Pts: {row['proj_pts_final']:>5.1f}  "
                f"Reb: {row.get('proj_reb', 0):>4.1f}  "
                f"Ast: {row.get('proj_ast', 0):>4.1f}  "
                f"PRA: {row.get('proj_pra', 0):>5.1f}"
                f"{injury_tag}{luck_tag}{absence_tag}"
            )
        if skipped_absent:
            logger.info(
                f"\n  [Suppressed from top-10 (0/5 recent games): "
                f"{', '.join(skipped_absent[:8])}{'...' if len(skipped_absent) > 8 else ''}]"
            )
        if skipped_live_out:
            logger.info(
                f"  [Suppressed from top-10 (official OUT/DOUBTFUL): "
                f"{', '.join(skipped_live_out[:8])}{'...' if len(skipped_live_out) > 8 else ''}]"
            )
        if skipped_team_pending:
            logger.info(
                f"  [Suppressed from top-10 (team status pending): "
                f"{', '.join(skipped_team_pending[:8])}{'...' if len(skipped_team_pending) > 8 else ''}]"
            )

    except Exception as exc:
        _fail(f"Merge step failed: {exc}")
        logger.debug(exc, exc_info=True)
        errors.append(f"Step 8 Merge: {exc}")
        _RUN_STATE["projections_step_failed"] = True


def step8_5_weekly_maintenance(args, errors):
    if args.skip_weekly_retrain:
        logger.info("Skipping weekly maintenance (--skip-weekly-retrain)")
        return
    if datetime.now().weekday() != 6:
        logger.info("Skipping weekly maintenance (runs automatically on Sunday only)")
        return

    from atomic_io import PIPELINE_CONTEXT_ENV

    _section("WEEKLY ISOLATED MODEL MAINTENANCE")
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Child steps inherit this context, so a receipt written by one of OUR steps
    # can never excuse a production change; only an outside TrainingRefresh can.
    context = f"run_daily_weekly_{run_stamp}_{os.getpid()}"
    previous_context = os.environ.get(PIPELINE_CONTEXT_ENV)
    os.environ[PIPELINE_CONTEXT_ENV] = context
    try:
        _weekly_maintenance_steps(args, errors, run_stamp, context)
    finally:
        if previous_context is None:
            os.environ.pop(PIPELINE_CONTEXT_ENV, None)
        else:
            os.environ[PIPELINE_CONTEXT_ENV] = previous_context


def _weekly_maintenance_steps(args, errors, run_stamp: str, context: str):
    """Run steps 8.5a-f and verify the production bundle afterwards."""
    started_utc = datetime.now().astimezone(timezone.utc)
    production_before = _production_model_hashes()
    candidate_dir = MODEL_DIR / "weekly_candidates" / run_stamp
    comparison_detail = OUTPUT_DIR / f"weekly_candidate_{run_stamp}_same_row_oof.csv"
    comparison_summary = OUTPUT_DIR / f"weekly_candidate_{run_stamp}_same_row_oof_summary.json"

    def _stop(message: str) -> None:
        _warn(message)
        _record_production_immutability_failure(production_before, errors, started_utc, context)

    team_logs_ok = _run_python_step(
        "8.5a",
        "Weekly Team-Game Log Refresh",
        ["scripts/fetch_nba_team_game_logs.py", "--seasons", _active_season(args)],
        errors,
        "Weekly team-game log refresh",
        "Weekly team-game log refresh complete",
    )
    if not team_logs_ok:
        _stop("Skipping weekly candidate build because team-game logs did not refresh")
        return

    features_ok = _run_python_step(
        "8.5b",
        "Weekly Feature Pipeline Rebuild",
        ["feature_pipeline.py"],
        errors,
        "Weekly feature rebuild",
        "Weekly feature rebuild complete",
    )
    if not features_ok:
        _stop("Skipping weekly candidate build because the feature rebuild failed")
        return

    ratings_ok = _run_python_step(
        "8.5c",
        "Weekly Point-in-Time Defense Rebuild",
        ["scripts/build_pointintime_team_defense.py"],
        errors,
        "Weekly point-in-time defense rebuild",
        "Weekly point-in-time defense rebuild complete",
    )
    if not ratings_ok:
        _stop("Skipping weekly candidate build because point-in-time defense failed")
        return

    joined_ok = _run_python_step(
        "8.5d",
        "Weekly Defense Training Join",
        ["scripts/build_prop_defense_rating_training_data.py"],
        errors,
        "Weekly defense training join",
        "Weekly defense training join complete",
    )
    if not joined_ok:
        _stop("Skipping weekly candidate build because the defense join failed")
        return

    retrain_ok = _run_python_step(
        "8.5e",
        "Weekly Isolated Advanced Candidate",
        [
            "train_advanced_models.py",
            "--input", "data/model_data_defenserating_advanced.csv",
            "--model-dir", str(candidate_dir),
            "--require-defense-rating-features",
            "--no-auto-build-features",
        ],
        errors,
        "Weekly isolated advanced candidate",
        "Weekly isolated advanced candidate complete",
    )
    if not retrain_ok:
        _stop("Weekly candidate training failed; production remains unchanged")
        return

    comparison_ok = _run_python_step(
        "8.5f",
        "Weekly Candidate Same-Row OOF Audit",
        [
            "scripts/evaluate_defense_rating_retrain.py",
            "--production", "models/probability_oof_advanced.csv",
            "--candidate", str(candidate_dir / "probability_oof_advanced.csv"),
            "--production-features", "models/selected_features_advanced.json",
            "--candidate-features", str(candidate_dir / "selected_features_advanced.json"),
            "--detail", str(comparison_detail),
            "--summary", str(comparison_summary),
        ],
        errors,
        "Weekly candidate OOF audit",
        "Weekly candidate OOF audit complete",
    )
    if not comparison_ok:
        _stop("Weekly candidate audit failed; production remains unchanged")
        return

    if not _record_production_immutability_failure(production_before, errors, started_utc, context):
        return
    logger.info(f"  Candidate retained for review: {candidate_dir}")
    logger.info(f"  Comparison retained for review: {comparison_summary}")
    logger.info("  Production models were not promoted or recalibrated")


def step9_generate_picks(args, errors):
    if args.skip_picks:
        logger.info("Skipping live pick generation (--skip-picks)")
        return

    if _RUN_STATE["live_lines_step_failed"]:
        _warn(
            "Skipping live pick generation because the authoritative live-line snapshot failed; "
            "no stale or substitute line source will be published"
        )
        return

    if _RUN_STATE["projections_step_failed"]:
        proj_age = _file_age_hours(PROJECTIONS_TODAY)
        if proj_age is None or proj_age > STALE_PROJECTIONS_BLOCK_HOURS:
            age_text = "missing" if proj_age is None else f"{proj_age:.0f}h old"
            msg = (
                f"Step 8 failed and {PROJECTIONS_TODAY.name} is {age_text} - "
                f"NOT generating picks from stale projections"
            )
            _fail(msg)
            errors.append(f"Live pick generation: {msg}")
            return
        _warn(f"Step 8 failed; picks will use projections from {proj_age:.1f}h ago")

    ok = _run_python_step(
        9,
        "Generate Today's Picks  (nba_props.py predict)",
        ["nba_props.py", "predict"],
        errors,
        "Live pick generation",
        "Today's pick generation complete",
    )
    if ok:
        _summarise_live_pick_outputs()


# ── Main ───────────────────────────────────────────────────────────────────────

def _run_pipeline() -> int:
    _banner()

    parser = argparse.ArgumentParser(
        description="NBA Prop Model — 5-Layer Daily Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--full-refresh",  action="store_true",
                        help="Re-pull all seasons from scratch (slow). Use once or after a long gap.")
    parser.add_argument("--lines-only",    action="store_true",
                        help="Only update the PrizePicks history snapshot; skip game logs, layers, and picks.")
    parser.add_argument("--logs-only",     action="store_true",
                        help="Only update NBA game logs; skip PrizePicks lines.")
    parser.add_argument("--skip-layers",   action="store_true",
                        help="Skip all 5 model layers; only fetch data.")
    parser.add_argument("--layers-only",   action="store_true",
                        help="Skip data fetch; only run the 5 model layers.")
    parser.add_argument("--skip-picks",    action="store_true",
                        help="Skip live pick generation at the end of the daily run.")
    parser.add_argument("--skip-pp-closing-capture", action="store_true",
                        help="Do not launch the background PrizePicks T-60/T-5 watcher.")
    parser.add_argument("--pair-sportsbook-t60", action="store_true",
                        help="Explicitly request paid sportsbook pairing at T-60; also requires allow_live_odds_api_spend=True.")
    parser.add_argument("--skip-weekly-retrain", action="store_true",
                        help="Skip automatic Sunday feature/model/calibration refresh.")
    parser.add_argument("--seasons",       nargs="+", default=None, metavar="SEASON",
                        help="Override default seasons, e.g. --seasons 2023-24 2024-25")
    args = parser.parse_args()

    start_time = time.time()
    errors = []
    _RUN_STATE["projections_step_failed"] = False
    _RUN_STATE["live_lines_step_failed"] = False
    active_season = _active_season(args)
    logger.info(f"Active NBA season contract: {active_season}")

    # ── Data Fetch Phase ──────────────────────────────────────────────────────
    if not args.layers_only:
        if not args.lines_only:
            step1_game_logs(args, errors)
            step1_1_team_game_logs(args, errors)
            step1_5_grade_picks(errors)
            step1_6_grade_betslips(errors)
            step1_7_clv_report()
            step1_8_grade_candidates(errors)
            step1_9_grade_shadow_lanes(errors)
            step1_9_grade_shadow_lanes(errors, history_name='market_probability_history.csv')
            step1_9_grade_shadow_lanes(errors, history_name='two_sided_history.csv')
        else:
            logger.info("Skipping game logs (--lines-only mode)")

        if not args.logs_only:
            step2_prizepicks(args, errors)
            step2_5_start_prizepicks_closing_capture(args, errors)
        else:
            logger.info("Skipping PrizePicks lines (--logs-only mode)")

    # ── 5-Layer Model Phase ───────────────────────────────────────────────────
    if not args.skip_layers and not args.lines_only and not args.logs_only:
        step3_blowout_index(args, errors)
        step4_pbp_fetch(args, errors)
        step5_ppp_engine(errors)
        step6_usage_injury(errors, season=active_season)
        step7_luck_model(errors, season=active_season)
        step8_merge_projections(errors, season=active_season)
        step8_5_weekly_maintenance(args, errors)

    if not args.lines_only and not args.logs_only:
        step9_generate_picks(args, errors)
        _run_python_step(
            "10", "Save and check daily logged-pick results",
            ["scripts/update_tracked_record.py"] + (["--upstream-failed"] if errors else []), errors,
            "Daily logged-pick results", "Daily logged-pick results saved and checked",
        )

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    logger.info("\n" + "=" * 65)
    logger.info(f"  Pipeline complete in {elapsed:.1f}s")
    logger.info(f"  Log saved to: {LOG_FILE}")

    if PROJECTIONS_TODAY.exists():
        logger.info(f"  Projections ready: {PROJECTIONS_TODAY}")

    if errors:
        logger.warning(f"\n  Pipeline completed with {len(errors)} error(s):")
        for e in errors:
            logger.warning(f"    [FAIL] {e}")
    else:
        logger.info("  All steps completed successfully")

    logger.info("=" * 65)
    return 1 if errors else 0


def main() -> int:
    """Run at most one full/partial daily pipeline per workspace."""
    from single_run import AlreadyRunningError, single_run_lock
    try:
        with single_run_lock(SCRIPT_DIR / 'logs' / 'run_daily.lock') as owner:
            logger.info('Single-run lock acquired (PID %s)', owner['pid'])
            return _run_pipeline()
    except AlreadyRunningError as exc:
        logger.error('%s', exc)
        return 75  # Temporary failure; do not report a duplicate run as success.


if __name__ == "__main__":
    raise SystemExit(main())
