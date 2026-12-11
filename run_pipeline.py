#!/usr/bin/env python3
"""
NBA LOGIC ENGINE — MASTER DAILY PIPELINE ORCHESTRATOR
Usage:
  python run_pipeline.py                                  # Today's full slate
  python run_pipeline.py --skip-nba --date 2026-12-10     # Tomorrow's odds + EV only
  python run_pipeline.py --retrain                        # Full run + retrain quantile models
"""

import argparse
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PY = sys.executable


def run_step(label: str, cmd: list[str]) -> None:
    print(f"\n>>> [{label}] Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(BASE_DIR), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA Logic Engine Master Pipeline Orchestrator")
    parser.add_argument("--retrain", action="store_true", help="Retrain quantile XGBoost models before simulation.")
    parser.add_argument("--skip-nba", action="store_true", help="Skip NBA.com stat/log downloads and use cached CSVs.")
    parser.add_argument("--date", type=str, default="", help="Target slate date (YYYY-MM-DD in America/New_York).")
    parser.add_argument("--side", choices=["over", "both"], default="both", help="Evaluate both sides or Overs only.")
    parser.add_argument("--min-ev", type=float, default=0.025, help="Minimum no-vig EV edge threshold.")
    parser.add_argument("--books", type=str, default="", help="Optional comma-separated bookmaker keys override (up to 10 = 1 region).")
    parser.add_argument("--close-only", action="store_true", help="Capture and archive closing odds only (preserves morning APEX_SLATE for CLV).")
    args = parser.parse_args()

    if not args.skip_nba and not args.close_only:
        run_step("1/5 Player Season & Tracking Stats", [PY, "ingestion/extract_player_stats.py"])
        run_step("2/5 Game Logs & Team Advanced Ratings", [PY, "process/audit_league_forensics.py"])
        run_step("2.5/5 Play-by-Play Situational Harvester", [PY, "ingestion/extract_play_by_play.py", "--days-back", "5"])
        run_step("3/5 Rolling Feature Refinery", [PY, "process/prepare_quantum_intel.py"])

    if args.retrain and not args.close_only:
        run_step("3.5/5 Quantile XGBoost Retraining", [PY, "process/train_prop_models.py"])

    odds_cmd = [
        PY,
        "ingestion/fetch_dual_book_props.py",
        "--markets",
        "player_points,player_rebounds,player_assists,player_threes",
    ]
    if args.books:
        odds_cmd.extend(["--books", args.books])
    if args.date:
        odds_cmd.extend(["--date", args.date])

    run_step("4/5 Dual-Book Two-Way Props Ingress", odds_cmd)
    run_step("4.2/5 Archive Market Odds Snapshot", [PY, "ingestion/archive_market_snapshot.py", "--mode", "props"])
    if args.close_only:
        print("\n[+] Closing-line snapshot archived cleanly (APEX_SLATE preserved for CLV).")
        return
    ctx_cmd = [PY, "ingestion/update_daily_context.py"]
    if args.date:
        ctx_cmd.extend(["--date", args.date])
    run_step("4.5/5 Daily Injury & Referee Sync", ctx_cmd)

    sim_cmd = [PY, "Scripts/run_daily_apex_ev.py", "--side", args.side, "--min-ev", str(args.min_ev)]
    if args.date:
        sim_cmd.extend(["--date", args.date])
    run_step("5/5 Quantile Apex EV Simulation", sim_cmd)
    run_step("5.2/5 Archive Simulation Snapshot", [PY, "ingestion/archive_market_snapshot.py", "--mode", "sim"])
    print("\n[+] Pipeline finished cleanly.")


if __name__ == "__main__":
    main()