#!/usr/bin/env python3
"""
NBA LOGIC ENGINE -- MASTER DAILY PIPELINE ORCHESTRATOR (V2.0)
Usage:
  python run_pipeline.py --date YYYY-MM-DD                  # Full daily NBA stats + live odds + picks
  python run_pipeline.py --retrain --date YYYY-MM-DD        # Full daily run + retrain V3.6 two-stage brains
  python run_pipeline.py --skip-nba --date YYYY-MM-DD       # Live odds + injuries + decision board + parlays
  python run_pipeline.py --offline --date YYYY-MM-DD        # Zero Odds API quota: injuries + cached/manual props + picks
  python run_pipeline.py --close-only --date YYYY-MM-DD     # Archive pre-tip closing odds only (preserves morning slate for CLV)
"""

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

BASE_DIR = Path(__file__).resolve().parent
PY = sys.executable
NY_TZ = ZoneInfo("America/New_York")


def run_step(label: str, cmd: list[str]) -> None:
    print(f"\n>>> [{label}] Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(BASE_DIR), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA Logic Engine Master Pipeline Orchestrator")
    parser.add_argument("--retrain", action="store_true", help="Retrain V3.6 two-stage MIN + quantile XGBoost models.")
    parser.add_argument("--skip-nba", action="store_true", help="Skip NBA.com stat/log downloads and use cached CSVs.")
    parser.add_argument("--offline", action="store_true", help="Zero Odds API calls: refresh injuries/refs, merge cached + manual William Hill props, and print decision board.")
    parser.add_argument("--date", type=str, default="", help="Target slate date (YYYY-MM-DD in America/New_York).")
    parser.add_argument("--side", choices=["over", "both"], default="both", help="Evaluate both sides or Overs only.")
    parser.add_argument("--min-ev", type=float, default=0.025, help="Minimum no-vig EV edge threshold.")
    parser.add_argument("--books", type=str, default="", help="Optional comma-separated bookmaker keys override (up to 10 = 1 region).")
    parser.add_argument("--close-only", action="store_true", help="Capture and archive closing odds only (preserves morning APEX_SLATE for CLV).")
    args = parser.parse_args()

    op_date = args.date or datetime.now(NY_TZ).strftime("%Y-%m-%d")

    if not args.skip_nba and not args.close_only and not args.offline:
        run_step("1/6 Player Season & Tracking Stats", [PY, "ingestion/extract_player_stats.py"])
        run_step("2/6 Game Logs & Team Advanced Ratings", [PY, "process/audit_league_forensics.py"])
        run_step("2.5/6 Play-by-Play Situational Harvester", [PY, "ingestion/extract_play_by_play.py", "--days-back", "5"])
        run_step("3/6 Rolling Feature Refinery", [PY, "process/prepare_quantum_intel.py"])

    if args.retrain and not args.close_only:
        run_step("3.5/6 Two-Stage Quantile XGBoost Retraining", [PY, "process/train_prop_models.py"])

    if not args.offline:
        odds_cmd = [
            PY,
            "ingestion/fetch_dual_book_props.py",
            "--markets",
            "player_points,player_rebounds,player_assists,player_threes",
            "--date",
            op_date,
        ]
        if args.books:
            odds_cmd.extend(["--books", args.books])
        run_step("4/6 Multi-Book Two-Way Props Ingress", odds_cmd)
        run_step("4.2/6 Archive Market Odds Snapshot", [PY, "ingestion/archive_market_snapshot.py", "--mode", "props"])
        if args.close_only:
            print("\n[+] Closing-line snapshot archived cleanly (APEX_SLATE preserved for CLV).")
            return

    run_step("4.5/6 Daily Injury & Referee Sync", [PY, "ingestion/update_daily_context.py", "--date", op_date])
    run_step(
        "5/6 Two-Stage Quantile Apex EV Simulation",
        [PY, "Scripts/run_daily_apex_ev.py", "--side", args.side, "--min-ev", str(args.min_ev), "--date", op_date],
    )
    if not args.offline:
        run_step("5.2/6 Archive Simulation Snapshot", [PY, "ingestion/archive_market_snapshot.py", "--mode", "sim"])
    run_step(
        "5.5/6 Player Prop Conviction Decision Board",
        [PY, "Scripts/player_prop_decision_board.py", "--date", op_date, "--top", "15"],
    )
    run_step(
        "6/6 Performance-Aligned Same-Book Parlays",
        [PY, "Scripts/optimize_parlays.py", "--date", op_date, "--haircut", "0.02"],
    )
    run_step(
        "6.5/6 Counterfactual Resilient Combos",
        [PY, "Scripts/build_resilient_combos.py", "--date", op_date, "--haircut", "0.02", "--same-book"],
    )
    print("\n[+] Pipeline finished cleanly.")


if __name__ == "__main__":
    main()
