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
from scipy.stats import norm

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

def grade_date(slate_date: str, dry_run: bool = False) -> None:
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
    slate["P_KEY"] = slate["Player"].apply(sanitize_name)
    if day_logs.empty:
        print(f"[*] No regular-season logs for {slate_date} in Forensic_Game_Logs.csv; querying ESPN box-score fallback...")
        day_logs = fetch_espn_day_boxscores(slate_date)
        if day_logs.empty:
            print(f"[!] No completed box scores found for {slate_date} (Regular Season or ESPN). Run after final buzzer.")
            return
        print(f"[+] Loaded {len(day_logs)} player box-score rows from ESPN for {slate_date}.")
    else:
        day_logs["P_KEY"] = day_logs["PLAYER_NAME"].apply(sanitize_name)
        matched_keys = set(day_logs["P_KEY"].unique())
        slate_keys = set(slate["P_KEY"].unique())
        missing_keys = slate_keys - matched_keys
        if len(missing_keys) >= max(5, int(0.10 * len(slate_keys))):
            print(
                f"[*] Partial logs for {slate_date} ({len(missing_keys)}/{len(slate_keys)} slate players missing); "
                f"querying ESPN box-score supplement..."
            )
            espn_logs = fetch_espn_day_boxscores(slate_date)
            if not espn_logs.empty:
                espn_logs["P_KEY"] = espn_logs["PLAYER_NAME"].apply(sanitize_name)
                espn_extra = espn_logs[espn_logs["P_KEY"].isin(missing_keys)].copy()
                if not espn_extra.empty:
                    keep_cols = ["PLAYER_NAME", "P_KEY", "MIN", "PTS", "REB", "AST", "FG3M"]
                    day_logs = pd.concat(
                        [day_logs[keep_cols], espn_extra[keep_cols]],
                        ignore_index=True,
                    )
                    print(f"[+] Supplemented {len(espn_extra)} missing player box-score rows from ESPN.")

    day_logs["MIN"] = pd.to_numeric(day_logs["MIN"], errors="coerce").fillna(0.0)
    day_logs = day_logs[day_logs["MIN"] > 0.0].copy()
    if "P_KEY" not in day_logs.columns:
        day_logs["P_KEY"] = day_logs["PLAYER_NAME"].apply(sanitize_name)
    day_logs = day_logs.drop_duplicates(subset=["P_KEY"], keep="last")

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
    merged["Err_AE"] = merged["Actual"] - merged["Expected_Target"]
    merged["Abs_Err"] = merged["Err_AE"].abs()
    p_clip = np.clip(merged["Model_Prob_%"] / 100.0, 1e-6, 1.0 - 1e-6)
    m_clip = np.clip(merged["NoVig_Prob_%"] / 100.0, 1e-6, 1.0 - 1e-6)
    merged["Brier"] = np.where(is_push, np.nan, (p_clip - merged["Won"]) ** 2)
    merged["Market_Brier"] = np.where(is_push, np.nan, (m_clip - merged["Won"]) ** 2)
    if "Prior_Prob_%" in merged.columns:
        pr_clip = np.clip(pd.to_numeric(merged["Prior_Prob_%"], errors="coerce") / 100.0, 1e-6, 1.0 - 1e-6)
        merged["Prior_Brier"] = np.where(is_push | pr_clip.isna(), np.nan, (pr_clip - merged["Won"]) ** 2)
        merged["Prior_LogLoss"] = np.where(
            is_push | pr_clip.isna(),
            np.nan,
            -(merged["Won"] * np.log(pr_clip) + (1.0 - merged["Won"]) * np.log(1.0 - pr_clip)),
        )
        merged["Alpha_Edge"] = np.where(pr_clip.notna(), p_clip - pr_clip, np.nan)
        merged["Shop_Edge"] = np.where(pr_clip.notna(), pr_clip - m_clip, np.nan)
    if "Raw_Model_Prob_%" in merged.columns:
        raw_clip = np.clip(pd.to_numeric(merged["Raw_Model_Prob_%"], errors="coerce") / 100.0, 1e-6, 1.0 - 1e-6)
        merged["Raw_Brier"] = np.where(is_push | raw_clip.isna(), np.nan, (raw_clip - merged["Won"]) ** 2)
        merged["Raw_LogLoss"] = np.where(
            is_push | raw_clip.isna(),
            np.nan,
            -(merged["Won"] * np.log(raw_clip) + (1.0 - merged["Won"]) * np.log(1.0 - raw_clip)),
        )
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
                day_hist["_cap_dt"] = pd.to_datetime(day_hist["Captured_At_UTC"], utc=True, errors="coerce")
                day_hist = day_hist.dropna(subset=["_cap_dt"]).sort_values("_cap_dt")
                mkt_rev = {
                    "POINTS": "PTS", "PLAYER_POINTS": "PTS", "PTS": "PTS",
                    "REBOUNDS": "REB", "PLAYER_REBOUNDS": "REB", "REB": "REB",
                    "ASSISTS": "AST", "PLAYER_ASSISTS": "AST", "AST": "AST",
                    "THREES": "FG3M", "PLAYER_THREES": "FG3M", "THREES_MADE": "FG3M",
                    "3PM": "FG3M", "3P_MADE": "FG3M", "3PT_MADE": "FG3M",
                    "3PT_FG": "FG3M", "3P_FG": "FG3M", "3PT_FGM": "FG3M", "FG3M": "FG3M",
                }
                day_hist["Market"] = (
                    day_hist["Prop Type"].astype(str).str.upper().str.strip()
                    .str.replace(r"[\s\-]+", "_", regex=True)
                    .map(lambda x: mkt_rev.get(x, x))
                )
                clv_vals, clv_est_vals, clv_prior_vals, clv_ev_vals, close_ms_vals, line_move_vals = [], [], [], [], [], []
                min_close_gap = pd.Timedelta(minutes=15)
                for _, r in merged.iterrows():
                    player_hist = day_hist[(day_hist["P_KEY"] == r["P_KEY"]) & (day_hist["Market"] == r["Market"])]
                    clv, clv_est, clv_prior, clv_ev, close_ms, line_mv = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
                    has_close = False
                    if not player_hist.empty:
                        cap_raw = (
                            r.get("First_Captured_UTC")
                            if ("First_Captured_UTC" in merged.columns and pd.notna(r.get("First_Captured_UTC")))
                            else r.get("Props_Captured_UTC")
                        )
                        ref_dt = (
                            pd.to_datetime(cap_raw, utc=True, errors="coerce")
                            if pd.notna(cap_raw)
                            else player_hist.iloc[0]["_cap_dt"]
                        )
                        if pd.notna(ref_dt):
                            valid_close = player_hist[(player_hist["_cap_dt"] - ref_dt) >= min_close_gap]
                            if not valid_close.empty:
                                has_close = True
                                hrow = valid_close.iloc[-1]
                                if {"Consensus_Milestone", "Consensus_NoVig_Over"}.issubset(valid_close.columns):
                                    c_ms_s = pd.to_numeric(valid_close["Consensus_Milestone"], errors="coerce")
                                    c_fo_s = pd.to_numeric(valid_close["Consensus_NoVig_Over"], errors="coerce")
                                    cons_valid = valid_close[c_ms_s.notna() & c_fo_s.between(0.01, 0.99)]
                                    if not cons_valid.empty:
                                        hrow = cons_valid.iloc[-1]
                    if has_close:
                        target_ms = float(r["Milestone"])
                        # Priority 1: Sharp multi-book consensus closing line; Priority 2: Book-specific close
                        close_offers = []
                        cons_ms = pd.to_numeric(hrow.get("Consensus_Milestone"), errors="coerce")
                        cons_fo = pd.to_numeric(hrow.get("Consensus_NoVig_Over"), errors="coerce")
                        if pd.notna(cons_ms) and pd.notna(cons_fo) and 0.01 <= float(cons_fo) <= 0.99:
                            close_offers.append((float(cons_ms), float(cons_fo)))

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
                            if pd.notna(ms_val) and fair_o is not None:
                                close_offers.append((float(ms_val), float(fair_o)))

                        if close_offers:
                            # Prefer exact milestone match first (Consensus before single-book), else Priority-1 Consensus
                            exact_matches = [co for co in close_offers if abs(co[0] - target_ms) <= 1e-6]
                            close_ms, fair_o = exact_matches[0] if exact_matches else close_offers[0]
                            line_mv = round((close_ms - target_ms) if r["Side"] == "OVER" else (target_ms - close_ms), 2)
                            close_p = fair_o if r["Side"] == "OVER" else (1.0 - fair_o)
                            open_p_pct = float(r["NoVig_Prob_%"])
                            prior_open_pct = float(r["Prior_Prob_%"]) if ("Prior_Prob_%" in merged.columns and pd.notna(r.get("Prior_Prob_%"))) else open_p_pct
                            if abs(close_ms - target_ms) <= 1e-6:
                                p_close_at_target = close_p
                                clv = round((p_close_at_target * 100.0) - open_p_pct, 2)
                                clv_est = clv
                            else:
                                sigma = max(0.65, float(r.get("Proj_Std", 2.0)))
                                z_close = float(norm.ppf(max(1e-4, min(1.0 - 1e-4, close_p))))
                                p_close_at_target = float(norm.cdf(z_close + (line_mv / sigma)))
                                clv_est = round((p_close_at_target * 100.0) - open_p_pct, 2)
                            clv_prior = round((p_close_at_target * 100.0) - prior_open_pct, 2)
                            exec_o = float(r["Odds"])
                            exec_dec = (exec_o / 100.0 + 1.0) if exec_o > 0 else (100.0 / abs(exec_o) + 1.0)
                            clv_ev = round((p_close_at_target * exec_dec - 1.0) * 100.0, 2)
                    clv_vals.append(clv)
                    clv_est_vals.append(clv_est)
                    clv_prior_vals.append(clv_prior)
                    clv_ev_vals.append(clv_ev)
                    close_ms_vals.append(close_ms)
                    line_move_vals.append(line_mv)
                merged["Close_Milestone"] = close_ms_vals
                merged["CLV_Line_Move"] = line_move_vals
                merged["CLV_Prob_Pts"] = clv_vals
                merged["CLV_Est_Prob_Pts"] = clv_est_vals
                merged["CLV_Prior_Pts"] = clv_prior_vals
                merged["CLV_EV_%"] = clv_ev_vals

    out_path = SIM_DIR / f"GRADED_SLATE_{slate_date}.csv"
    if not dry_run:
        merged.drop(columns=["P_KEY"]).to_csv(out_path, index=False, encoding="utf-8-sig")

    buys = merged[merged["Action"].str.startswith("BUY", na=False)]
    print("=" * 78)
    print(f"POST-SLATE CALIBRATION AUDIT — {slate_date} (Matched {len(merged)}/{len(slate)} lines)")
    print("=" * 78)
    mod_b = float(merged["Brier"].mean())
    mkt_b = float(merged["Market_Brier"].mean())
    bss = (1.0 - (mod_b / mkt_b)) if mkt_b > 0 else float("nan")
    prior_str = ""
    prior_ll_str = ""
    raw_str = ""
    if "Prior_Brier" in merged.columns and merged["Prior_Brier"].notna().any():
        pb = float(merged["Prior_Brier"].mean())
        pbss = (1.0 - (mod_b / pb)) if pb > 0 else float("nan")
        prior_str = f" | SharpPrior: {pb:.4f} (BSS_Prior: {pbss:+.4f})"
    if "Prior_LogLoss" in merged.columns and merged["Prior_LogLoss"].notna().any():
        prior_ll_str = f" | Prior: {merged['Prior_LogLoss'].mean():.4f}"
    if "Raw_Brier" in merged.columns and merged["Raw_Brier"].notna().any():
        raw_str = f" | RawOnly: {merged['Raw_Brier'].mean():.4f}"
    print(
        f"  Overall MAE:   {merged['Abs_Err'].mean():.2f} | Model Brier: {mod_b:.4f} (Mkt: {mkt_b:.4f}, BSS: {bss:+.4f}){prior_str}{raw_str}"
    )
    print(
        f"  LogLoss:       {merged['LogLoss'].mean():.4f} (Mkt: {merged['Market_LogLoss'].mean():.4f}{prior_ll_str})"
    )
    if "CLV_Est_Prob_Pts" in merged.columns and merged["CLV_Est_Prob_Pts"].notna().any():
        n_est = int(merged["CLV_Est_Prob_Pts"].notna().sum())
        n_ex = int(merged["CLV_Prob_Pts"].notna().sum()) if "CLV_Prob_Pts" in merged.columns else 0
        ex_str = f"Exact: {merged['CLV_Prob_Pts'].mean():+.2f} (n={n_ex}) | " if n_ex > 0 else ""
        mv_str = (
            f" | Mean Line Move: {merged['CLV_Line_Move'].mean():+.2f} pts"
            if "CLV_Line_Move" in merged.columns and merged["CLV_Line_Move"].notna().any()
            else ""
        )
        buy_clv_str = ""
        if not buys.empty and buys["CLV_Est_Prob_Pts"].notna().any():
            n_bclv = int(buys["CLV_Est_Prob_Pts"].notna().sum())
            b_prior_clv = f", PriorCLV: {buys['CLV_Prior_Pts'].mean():+.2f}" if "CLV_Prior_Pts" in buys.columns and buys["CLV_Prior_Pts"].notna().any() else ""
            b_ev_clv = f", CLV_EV: {buys['CLV_EV_%'].mean():+.2f}%" if "CLV_EV_%" in buys.columns and buys["CLV_EV_%"].notna().any() else ""
            buy_clv_str = f" | BUY CLV: {buys['CLV_Est_Prob_Pts'].mean():+.2f}{b_prior_clv}{b_ev_clv} (n={n_bclv})"
        print(f"  Mean CLV:      {ex_str}All-Lines Est: {merged['CLV_Est_Prob_Pts'].mean():+.2f} prob pts (n={n_est}){mv_str}{buy_clv_str}")
    agg_spec = {
        "count": ("Won", "count"),
        "mae": ("Abs_Err", "mean"),
        "bias_ae": ("Err_AE", "mean"),
        "model_brier": ("Brier", "mean"),
        "mkt_brier": ("Market_Brier", "mean"),
    }
    if "Prior_Brier" in merged.columns and merged["Prior_Brier"].notna().any():
        agg_spec["prior_brier"] = ("Prior_Brier", "mean")
    if "Raw_Brier" in merged.columns and merged["Raw_Brier"].notna().any():
        agg_spec["raw_brier"] = ("Raw_Brier", "mean")
    mkt_all = merged.groupby("Market").agg(**agg_spec)
    mkt_all["bss_mkt"] = 1.0 - (mkt_all["model_brier"] / mkt_all["mkt_brier"])
    if "prior_brier" in mkt_all.columns:
        mkt_all["bss_prior"] = 1.0 - (mkt_all["model_brier"] / mkt_all["prior_brier"])
    print("\n  --- Full-Slate Skill by Market (All Lines) ---")
    print(mkt_all.round({"mae": 2, "bias_ae": 3, "model_brier": 4, "prior_brier": 4, "raw_brier": 4, "mkt_brier": 4, "bss_prior": 4, "bss_mkt": 4}).to_string())
    if not buys.empty:
        decided = buys[buys["Won"].notna()]
        n_dec = len(decided)
        n_push = int(buys["Push"].sum())
        buy_mb = float(buys["Brier"].mean())
        buy_kb = float(buys["Market_Brier"].mean())
        buy_bss = (1.0 - (buy_mb / buy_kb)) if buy_kb > 0 else float("nan")
        buy_prior_str = ""
        if "Prior_Brier" in buys.columns and buys["Prior_Brier"].notna().any():
            buy_pb = float(buys["Prior_Brier"].mean())
            buy_pbss = (1.0 - (buy_mb / buy_pb)) if buy_pb > 0 else float("nan")
            buy_prior_str = f" | Prior: {buy_pb:.4f}, BSS_Prior: {buy_pbss:+.4f}"
        edge_decomp_str = ""
        if {"Alpha_Edge", "Shop_Edge"}.issubset(buys.columns) and buys["Alpha_Edge"].notna().any():
            edge_decomp_str = (
                f" | AlphaEdge: {buys['Alpha_Edge'].mean()*100:+.2f}% | "
                f"ShopEdge: {buys['Shop_Edge'].mean()*100:+.2f}%"
            )
        push_tag = f" ({n_push}P)" if n_push else ""
        print(
            f"  BUY Picks:     {int(decided['Won'].sum())}/{n_dec}{push_tag} ({decided['Won'].mean():.1%}) | "
            f"BUY Brier: {buy_mb:.4f} (Mkt: {buy_kb:.4f}, BSS: {buy_bss:+.4f}{buy_prior_str}){edge_decomp_str} | "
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
    if dry_run:
        print(f"[DRY-RUN] Verified grade metrics without mutating {out_path}")
    else:
        print(f"[+] Saved detailed grade sheet -> {out_path}")
    print("=" * 78)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grade simulated slate against actual box scores.")
    parser.add_argument("--date", required=True, help="Slate date (YYYY-MM-DD).")
    parser.add_argument("--dry-run", action="store_true", help="Print full calibration/CLV audit without overwriting GRADED_SLATE_<DATE>.csv.")
    args = parser.parse_args()
    grade_date(args.date, dry_run=args.dry_run)
