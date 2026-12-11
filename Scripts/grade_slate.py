#!/usr/bin/env python3
"""
NBA LOGIC ENGINE — POST-SLATE CALIBRATION, CLV & ROI GRADER (V2.3)
Usage:
  python Scripts/grade_slate.py --date 2026-12-10
"""

import argparse
import math
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_PATH = BASE_DIR / "Logs" / "Forensic_Game_Logs.csv"
SIM_DIR = BASE_DIR / "Logs" / "Simulations"
HIST_LEDGER = BASE_DIR / "Logs" / "History" / "market_odds_history.csv"


def sanitize_name(val) -> str:
    if pd.isna(val):
        return ""
    ascii_str = unicodedata.normalize("NFKD", str(val)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[.\s'\-]+", "", ascii_str.upper().strip())


def american_to_imp(odds_val) -> float | None:
    if odds_val is None or (isinstance(odds_val, float) and math.isnan(odds_val)):
        return None
    try:
        o = float(odds_val)
        return 100.0 / (o + 100.0) if o > 0 else abs(o) / (abs(o) + 100.0)
    except (ValueError, TypeError):
        return None


def power_novig_over(over_odds, under_odds) -> float | None:
    po = american_to_imp(over_odds)
    pu = american_to_imp(under_odds)
    if po is None or pu is None or (po + pu) <= 0:
        return None
    if (po + pu) <= 1.0:
        return po / (po + pu)
    try:
        k = float(brentq(lambda exp: (po ** exp) + (pu ** exp) - 1.0, 0.1, 5.0))
        return float(po ** k)
    except Exception:
        return po / (po + pu)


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
    p_clip = np.clip(merged["Model_Prob_%"] / 100.0, 1e-6, 1.0 - 1e-6)
    merged["Brier"] = (p_clip - merged["Won"]) ** 2
    merged["LogLoss"] = -(merged["Won"] * np.log(p_clip) + (1.0 - merged["Won"]) * np.log(1.0 - p_clip))

    def calc_pnl(row) -> float:
        o = float(row["Odds"])
        if row["Won"] == 1:
            return (o / 100.0) if o > 0 else (100.0 / abs(o))
        return -1.0

    merged["PnL_1u"] = merged.apply(calc_pnl, axis=1)

    if HIST_LEDGER.exists():
        hist = pd.read_csv(HIST_LEDGER, encoding="utf-8-sig", low_memory=False)
        if "Game_Date" in hist.columns and "Captured_At_UTC" in hist.columns:
            day_hist = hist[hist["Game_Date"].astype(str).str.strip() == slate_date].copy()
            if "Commence_Time_UTC" in day_hist.columns:
                cap_dt = pd.to_datetime(day_hist["Captured_At_UTC"], utc=True, errors="coerce")
                com_dt = pd.to_datetime(day_hist["Commence_Time_UTC"], utc=True, errors="coerce")
                day_hist = day_hist[com_dt.isna() | (cap_dt < com_dt)].copy()
            if not day_hist.empty:
                day_hist["P_KEY"] = day_hist["Player"].apply(sanitize_name)
                day_hist = day_hist.sort_values("Captured_At_UTC")
                mkt_rev = {"POINTS": "PTS", "REBOUNDS": "REB", "ASSISTS": "AST", "THREES": "FG3M"}
                day_hist["Market"] = day_hist["Prop Type"].astype(str).str.upper().map(lambda x: mkt_rev.get(x, x))
                clv_vals = []
                for _, r in merged.iterrows():
                    player_hist = day_hist[(day_hist["P_KEY"] == r["P_KEY"]) & (day_hist["Market"] == r["Market"])]
                    clv = np.nan
                    target_ms = float(r["Milestone"])
                    b_key = str(r.get("Book", "")).strip().lower()
                    for _, hrow in player_hist.iloc[::-1].iterrows():
                        b2_key = str(hrow.get("Book2_Key", "")).strip().lower()
                        book_candidates = []
                        if b_key == "betmgm":
                            book_candidates.append(("BetMGM_Milestone", "BetMGM_Odds", "BetMGM_Under_Odds"))
                        elif b_key and b_key == b2_key:
                            book_candidates.append(("Book2_Milestone", "Book2_Odds", "Book2_Under_Odds"))
                        else:
                            book_candidates.extend([
                                ("BetMGM_Milestone", "BetMGM_Odds", "BetMGM_Under_Odds"),
                                ("Book2_Milestone", "Book2_Odds", "Book2_Under_Odds"),
                            ])
                        matched = False
                        for ms_col, o_col, u_col in book_candidates:
                            ms_val = pd.to_numeric(hrow.get(ms_col), errors="coerce")
                            if pd.isna(ms_val) or abs(float(ms_val) - target_ms) > 1e-6:
                                continue
                            fair_o = power_novig_over(hrow.get(o_col), hrow.get(u_col))
                            if fair_o is not None:
                                close_p = fair_o if r["Side"] == "OVER" else (1.0 - fair_o)
                                clv = round((close_p * 100.0) - float(r["NoVig_Prob_%"]), 2)
                                matched = True
                                break
                        if matched:
                            break
                    clv_vals.append(clv)
                merged["CLV_Prob_Pts"] = clv_vals

    out_path = SIM_DIR / f"GRADED_SLATE_{slate_date}.csv"
    merged.drop(columns=["P_KEY"]).to_csv(out_path, index=False, encoding="utf-8-sig")

    buys = merged[merged["Action"].str.startswith("BUY", na=False)]
    print("=" * 78)
    print(f"POST-SLATE CALIBRATION AUDIT — {slate_date} (Matched {len(merged)}/{len(slate)} lines)")
    print("=" * 78)
    print(
        f"  Overall MAE:   {merged['Abs_Err'].mean():.2f} | Overall Brier: {merged['Brier'].mean():.4f} | "
        f"LogLoss: {merged['LogLoss'].mean():.4f}"
    )
    if "CLV_Prob_Pts" in merged.columns and merged["CLV_Prob_Pts"].notna().any():
        print(f"  Mean CLV:      {merged['CLV_Prob_Pts'].mean():+.2f} prob pts")
    if not buys.empty:
        print(
            f"  BUY Picks:     {int(buys['Won'].sum())}/{len(buys)} ({buys['Won'].mean():.1%}) | "
            f"BUY Brier: {buys['Brier'].mean():.4f} | BUY LogLoss: {buys['LogLoss'].mean():.4f} | "
            f"Flat 1u PnL: {buys['PnL_1u'].sum():+.2f}u (ROI: {buys['PnL_1u'].mean():.1%})"
        )
        print("\n  --- Breakdown by Market ---")
        print(buys.groupby("Market")[["Won", "Brier", "PnL_1u"]].agg(count=("Won", "count"), hit_rate=("Won", "mean"), brier=("Brier", "mean"), pnl_1u=("PnL_1u", "sum")).to_string())
        print("\n  --- Breakdown by Side ---")
        print(buys.groupby("Side")[["Won", "Brier", "PnL_1u"]].agg(count=("Won", "count"), hit_rate=("Won", "mean"), brier=("Brier", "mean"), pnl_1u=("PnL_1u", "sum")).to_string())
        buys_cal = buys.copy()
        buys_cal["Prob_Bin"] = pd.cut(buys_cal["Model_Prob_%"], bins=[50.0, 57.0, 60.0, 100.0], labels=["54-57%", "57-60%", "60%+"])
        cal_tbl = buys_cal.groupby("Prob_Bin", observed=True).agg(
            count=("Won", "count"),
            pred_prob=("Model_Prob_%", "mean"),
            hit_rate=("Won", lambda s: s.mean() * 100.0),
            brier=("Brier", "mean"),
            pnl_1u=("PnL_1u", "sum"),
        )
        if not cal_tbl.empty:
            cal_tbl["cal_err_pts"] = (cal_tbl["hit_rate"] - cal_tbl["pred_prob"]).round(2)
            cal_tbl["pred_prob"] = cal_tbl["pred_prob"].round(2)
            cal_tbl["hit_rate"] = cal_tbl["hit_rate"].round(2)
            cal_tbl["brier"] = cal_tbl["brier"].round(4)
            cal_tbl["pnl_1u"] = cal_tbl["pnl_1u"].round(2)
            print("\n  --- BUY Calibration Reliability ---")
            print(cal_tbl.to_string())
    print(f"[+] Saved detailed grade sheet -> {out_path}")
    print("=" * 78)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grade simulated slate against actual box scores.")
    parser.add_argument("--date", required=True, help="Slate date (YYYY-MM-DD).")
    args = parser.parse_args()
    grade_date(args.date)
