#!/usr/bin/env python3
"""
NBA LOGIC ENGINE — POST-SLATE CALIBRATION & ROI GRADER
Usage:
  python Scripts/grade_slate.py --date 2026-12-08
"""

import argparse
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_PATH = BASE_DIR / "Logs" / "Forensic_Game_Logs.csv"
SIM_DIR = BASE_DIR / "Logs" / "Simulations"


def sanitize_name(val) -> str:
    if pd.isna(val):
        return ""
    ascii_str = unicodedata.normalize("NFKD", str(val)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[.\s'\-]+", "", ascii_str.upper().strip())


def grade_date(slate_date: str) -> None:
    slate_path = SIM_DIR / f"APEX_SLATE_{slate_date}.csv"
    if not slate_path.exists():
        print(f"[!] Slate file not found: {slate_path}")
        return
    if not LOGS_PATH.exists():
        print(f"[!] Game logs file not found: {LOGS_PATH}")
        return

    slate = pd.read_csv(slate_path, encoding="utf-8-sig")
    logs = pd.read_csv(LOGS_PATH, encoding="utf-8-sig", low_memory=False)
    day_logs = logs[logs["GAME_DATE"].astype(str).str.strip() == slate_date].copy()
    if day_logs.empty:
        print(f"[!] No box scores found in Forensic_Game_Logs.csv for {slate_date}. Run audit_league_forensics.py first.")
        return

    day_logs["P_KEY"] = day_logs["PLAYER_NAME"].apply(sanitize_name)
    slate["P_KEY"] = slate["Player"].apply(sanitize_name)

    merged = slate.merge(day_logs[["P_KEY", "MIN", "PTS", "REB", "AST", "FG3M"]], on="P_KEY", how="inner")
    if merged.empty:
        print(f"[!] Zero player matches between {slate_path.name} and {slate_date} box scores.")
        return

    merged["Actual"] = merged.apply(lambda r: float(r[r["Market"]]), axis=1)
    merged["Won"] = np.where(
        merged["Side"] == "OVER",
        (merged["Actual"] > merged["Milestone"]).astype(int),
        (merged["Actual"] < merged["Milestone"]).astype(int),
    )
    merged["Abs_Err"] = (merged["Actual"] - merged["Expected_Target"]).abs()
    merged["Brier"] = ((merged["Model_Prob_%"] / 100.0) - merged["Won"]) ** 2

    def calc_pnl(row) -> float:
        o = float(row["Odds"])
        if row["Won"] == 1:
            return (o / 100.0) if o > 0 else (100.0 / abs(o))
        return -1.0

    merged["PnL_1u"] = merged.apply(calc_pnl, axis=1)

    out_path = SIM_DIR / f"GRADED_SLATE_{slate_date}.csv"
    merged.drop(columns=["P_KEY"]).to_csv(out_path, index=False, encoding="utf-8-sig")

    buys = merged[merged["Action"].str.startswith("BUY", na=False)]
    print("=" * 78)
    print(f"POST-SLATE CALIBRATION AUDIT — {slate_date} (Matched {len(merged)}/{len(slate)} lines)")
    print("=" * 78)
    print(f"  Overall MAE:   {merged['Abs_Err'].mean():.2f} | Overall Brier Score: {merged['Brier'].mean():.4f}")
    if not buys.empty:
        print(
            f"  BUY Picks:     {int(buys['Won'].sum())}/{len(buys)} ({buys['Won'].mean():.1%}) | "
            f"Flat 1u PnL: {buys['PnL_1u'].sum():+.2f}u (ROI: {buys['PnL_1u'].mean():.1%})"
        )
    print(f"[+] Saved detailed grade sheet -> {out_path}")
    print("=" * 78)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grade simulated slate against actual box scores.")
    parser.add_argument("--date", required=True, help="Slate date (YYYY-MM-DD).")
    args = parser.parse_args()
    grade_date(args.date)
