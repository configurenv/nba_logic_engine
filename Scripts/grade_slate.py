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
import requests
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



def fetch_espn_day_boxscores(slate_date: str) -> pd.DataFrame:
    """Fallback box-score fetcher for Cup Final / Play-In games excluded from NBA Regular Season logs."""
    date_compact = slate_date.replace("-", "")
    sb_url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
    sum_url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
    rows = []
    try:
        sb = requests.get(sb_url, params={"dates": date_compact}, timeout=15)
        if sb.status_code != 200:
            return pd.DataFrame()
        events = [
            ev.get("id")
            for ev in sb.json().get("events", [])
            if ev.get("status", {}).get("type", {}).get("state") == "post" and ev.get("id")
        ]
        for eid in events:
            resp = requests.get(sum_url, params={"event": eid}, timeout=15)
            if resp.status_code != 200:
                continue
            for team_blk in resp.json().get("boxscore", {}).get("players", []):
                for grp in team_blk.get("statistics", []):
                    labels = [str(l).upper() for l in grp.get("labels", [])]
                    idx = {lbl: i for i, lbl in enumerate(labels)}
                    for ath in grp.get("athletes", []):
                        name = ath.get("athlete", {}).get("displayName", "")
                        stats = ath.get("stats", [])
                        if not name or not stats or ath.get("didNotPlay"):
                            continue
                        def _val(key: str, split_dash: bool = False) -> float:
                            i = idx.get(key)
                            if i is None or i >= len(stats):
                                return 0.0
                            raw = str(stats[i]).strip()
                            if split_dash and "-" in raw:
                                raw = raw.split("-", 1)[0]
                            try:
                                return float(raw)
                            except ValueError:
                                return 0.0
                        rows.append({
                            "PLAYER_NAME": name,
                            "MIN": _val("MIN"),
                            "PTS": _val("PTS"),
                            "REB": _val("REB"),
                            "AST": _val("AST"),
                            "FG3M": _val("3PT", split_dash=True),
                        })
    except Exception as exc:
        print(f"[!] ESPN box-score fallback warning: {exc}")
    return pd.DataFrame(rows)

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
        print(f"[*] No regular-season logs for {slate_date} in Forensic_Game_Logs.csv; querying ESPN box-score fallback...")
        day_logs = fetch_espn_day_boxscores(slate_date)
        if day_logs.empty:
            print(f"[!] No completed box scores found for {slate_date} (Regular Season or ESPN). Run after final buzzer.")
            return
        print(f"[+] Loaded {len(day_logs)} player box-score rows from ESPN for {slate_date}.")

    day_logs["P_KEY"] = day_logs["PLAYER_NAME"].apply(sanitize_name)
    slate["P_KEY"] = slate["Player"].apply(sanitize_name)

    merged = slate.merge(day_logs[["P_KEY", "MIN", "PTS", "REB", "AST", "FG3M"]], on="P_KEY", how="inner")
    if merged.empty:
        print(f"[!] Zero player matches between {slate_path.name} and {slate_date} box scores.")
        return

    merged["Actual"] = merged.apply(lambda r: float(r[r["Market"]]), axis=1)
    is_push = (merged["Actual"] - merged["Milestone"]).abs() < 1e-9
    merged["Push"] = is_push.astype(int)
    raw_won = np.where(
        merged["Side"] == "OVER",
        (merged["Actual"] > merged["Milestone"]).astype(float),
        (merged["Actual"] < merged["Milestone"]).astype(float),
    )
    merged["Won"] = np.where(is_push, np.nan, raw_won)
    merged["Abs_Err"] = (merged["Actual"] - merged["Expected_Target"]).abs()
    p_clip = np.clip(merged["Model_Prob_%"] / 100.0, 1e-6, 1.0 - 1e-6)
    m_clip = np.clip(merged["NoVig_Prob_%"] / 100.0, 1e-6, 1.0 - 1e-6)
    merged["Brier"] = np.where(is_push, np.nan, (p_clip - merged["Won"]) ** 2)
    merged["Market_Brier"] = np.where(is_push, np.nan, (m_clip - merged["Won"]) ** 2)
    merged["LogLoss"] = np.where(
        is_push,
        np.nan,
        -(merged["Won"] * np.log(p_clip) + (1.0 - merged["Won"]) * np.log(1.0 - p_clip)),
    )
    merged["Market_LogLoss"] = np.where(
        is_push,
        np.nan,
        -(merged["Won"] * np.log(m_clip) + (1.0 - merged["Won"]) * np.log(1.0 - m_clip)),
    )

    def calc_pnl(row) -> float:
        if row["Push"] == 1 or pd.isna(row["Won"]):
            return 0.0
        o = float(row["Odds"])
        if row["Won"] == 1.0:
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
                clv_vals, close_ms_vals, line_move_vals = [], [], []
                slate_n_snaps = int(day_hist["Captured_At_UTC"].nunique())
                day_hist["_cap_dt"] = pd.to_datetime(day_hist["Captured_At_UTC"], utc=True, errors="coerce")
                for _, r in merged.iterrows():
                    player_hist = day_hist[(day_hist["P_KEY"] == r["P_KEY"]) & (day_hist["Market"] == r["Market"])]
                    clv, close_ms, line_mv = np.nan, np.nan, np.nan
                    has_close = False
                    if not player_hist.empty:
                        hrow = player_hist.iloc[-1]
                        if "Props_Captured_UTC" in merged.columns and pd.notna(r.get("Props_Captured_UTC")):
                            bet_dt = pd.to_datetime(r["Props_Captured_UTC"], utc=True, errors="coerce")
                            has_close = pd.notna(bet_dt) and pd.notna(hrow["_cap_dt"]) and (hrow["_cap_dt"] > bet_dt)
                        else:
                            has_close = slate_n_snaps >= 2 and player_hist["Captured_At_UTC"].nunique() >= 2
                    if has_close:
                        target_ms = float(r["Milestone"])
                        b_key = str(r.get("Book", "")).strip().lower()
                        b2_key = str(hrow.get("Book2_Key", "")).strip().lower()
                        book_candidates = []
                        if b_key == "betmgm":
                            book_candidates.append(("BetMGM_Milestone", "BetMGM_Odds", "BetMGM_Under_Odds"))
                        elif b_key and b_key == b2_key:
                            book_candidates.append(("Book2_Milestone", "Book2_Odds", "Book2_Under_Odds"))
                        book_candidates.extend([
                            ("BetMGM_Milestone", "BetMGM_Odds", "BetMGM_Under_Odds"),
                            ("Book2_Milestone", "Book2_Odds", "Book2_Under_Odds"),
                        ])
                        for ms_col, o_col, u_col in book_candidates:
                            ms_val = pd.to_numeric(hrow.get(ms_col), errors="coerce")
                            fair_o = power_novig_over(hrow.get(o_col), hrow.get(u_col))
                            if pd.isna(ms_val) or fair_o is None:
                                continue
                            close_ms = float(ms_val)
                            line_mv = round((close_ms - target_ms) if r["Side"] == "OVER" else (target_ms - close_ms), 2)
                            if abs(close_ms - target_ms) <= 1e-6:
                                close_p = fair_o if r["Side"] == "OVER" else (1.0 - fair_o)
                                clv = round((close_p * 100.0) - float(r["NoVig_Prob_%"]), 2)
                            break
                    clv_vals.append(clv)
                    close_ms_vals.append(close_ms)
                    line_move_vals.append(line_mv)
                merged["Close_Milestone"] = close_ms_vals
                merged["CLV_Line_Move"] = line_move_vals
                merged["CLV_Prob_Pts"] = clv_vals

    out_path = SIM_DIR / f"GRADED_SLATE_{slate_date}.csv"
    merged.drop(columns=["P_KEY"]).to_csv(out_path, index=False, encoding="utf-8-sig")

    buys = merged[merged["Action"].str.startswith("BUY", na=False)]
    print("=" * 78)
    print(f"POST-SLATE CALIBRATION AUDIT — {slate_date} (Matched {len(merged)}/{len(slate)} lines)")
    print("=" * 78)
    mod_b = float(merged["Brier"].mean())
    mkt_b = float(merged["Market_Brier"].mean())
    bss = (1.0 - (mod_b / mkt_b)) if mkt_b > 0 else float("nan")
    print(
        f"  Overall MAE:   {merged['Abs_Err'].mean():.2f} | Model Brier: {mod_b:.4f} (Mkt: {mkt_b:.4f}, BSS: {bss:+.4f}) | "
        f"LogLoss: {merged['LogLoss'].mean():.4f} (Mkt: {merged['Market_LogLoss'].mean():.4f})"
    )
    if "CLV_Prob_Pts" in merged.columns and merged["CLV_Prob_Pts"].notna().any():
        n_clv = int(merged["CLV_Prob_Pts"].notna().sum())
        mv_str = (
            f" | Mean Line Move: {merged['CLV_Line_Move'].mean():+.2f} pts"
            if "CLV_Line_Move" in merged.columns and merged["CLV_Line_Move"].notna().any()
            else ""
        )
        print(f"  Mean CLV:      {merged['CLV_Prob_Pts'].mean():+.2f} prob pts (n={n_clv}){mv_str}")
    mkt_all = merged.groupby("Market").agg(
        count=("Won", "count"),
        mae=("Abs_Err", "mean"),
        model_brier=("Brier", "mean"),
        mkt_brier=("Market_Brier", "mean"),
    )
    mkt_all["bss"] = 1.0 - (mkt_all["model_brier"] / mkt_all["mkt_brier"])
    print("\n  --- Full-Slate Skill by Market (All Lines) ---")
    print(mkt_all.round({"mae": 2, "model_brier": 4, "mkt_brier": 4, "bss": 4}).to_string())
    if not buys.empty:
        decided = buys[buys["Won"].notna()]
        n_dec = len(decided)
        n_push = int(buys["Push"].sum())
        buy_mb = float(buys["Brier"].mean())
        buy_kb = float(buys["Market_Brier"].mean())
        buy_bss = (1.0 - (buy_mb / buy_kb)) if buy_kb > 0 else float("nan")
        push_tag = f" ({n_push}P)" if n_push else ""
        print(
            f"  BUY Picks:     {int(decided['Won'].sum())}/{n_dec}{push_tag} ({decided['Won'].mean():.1%}) | "
            f"BUY Brier: {buy_mb:.4f} (Mkt: {buy_kb:.4f}, BSS: {buy_bss:+.4f}) | "
            f"Flat 1u PnL: {buys['PnL_1u'].sum():+.2f}u (ROI: {buys['PnL_1u'].mean():.1%})"
        )
        print("\n  --- Breakdown by Market ---")
        print(buys.groupby("Market")[["Won", "Brier", "PnL_1u"]].agg(count=("Won", "count"), hit_rate=("Won", "mean"), brier=("Brier", "mean"), pnl_1u=("PnL_1u", "sum")).to_string())
        print("\n  --- Breakdown by Side ---")
        print(buys.groupby("Side")[["Won", "Brier", "PnL_1u"]].agg(count=("Won", "count"), hit_rate=("Won", "mean"), brier=("Brier", "mean"), pnl_1u=("PnL_1u", "sum")).to_string())
        buys_cal = buys.copy()
        buys_cal["Prob_Bin"] = pd.cut(
            buys_cal["Model_Prob_%"],
            bins=[40.0, 50.0, 54.0, 57.0, 60.0, 100.0],
            labels=["40-50%", "50-54%", "54-57%", "57-60%", "60%+"],
        )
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
    leans = merged[merged["Action"].str.startswith("LEAN", na=False)]
    if not leans.empty:
        l_dec = leans[leans["Won"].notna()]
        l_mb = float(leans["Brier"].mean())
        l_kb = float(leans["Market_Brier"].mean())
        l_bss = (1.0 - (l_mb / l_kb)) if l_kb > 0 else float("nan")
        print(
            f"  LEAN Picks:    {int(l_dec['Won'].sum())}/{len(l_dec)} ({l_dec['Won'].mean():.1%}) | "
            f"LEAN Brier: {l_mb:.4f} (Mkt: {l_kb:.4f}, BSS: {l_bss:+.4f}) | "
            f"Flat 1u PnL: {leans['PnL_1u'].sum():+.2f}u (ROI: {leans['PnL_1u'].mean():.1%})"
        )
    print(f"[+] Saved detailed grade sheet -> {out_path}")
    print("=" * 78)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grade simulated slate against actual box scores.")
    parser.add_argument("--date", required=True, help="Slate date (YYYY-MM-DD).")
    args = parser.parse_args()
    grade_date(args.date)
