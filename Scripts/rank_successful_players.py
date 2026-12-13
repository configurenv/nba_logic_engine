#!/usr/bin/env python3
"""
NBA LOGIC ENGINE -- MOST SUCCESSFUL & PREDICTABLE PLAYERS LEADERBOARD (V1.1)
Zero external API calls. Read-only against historic ledgers.
Aggregates four quantitative views of player success:
  1. Realized Graded Slates (GRADED_SLATE_*.csv): BUY PnL, Hit%, paired Brier & BSS vs Market
  2. V3.7 Out-of-Sample Walk-Forward Predictability (WALKFORWARD_OU_REPORT.csv):
     Empirical Bayes shrunk O/U Acc, Wilson 90% LB, Brier, LogLoss, MAE
  3. Season Low-Variance Consistency Anchors (QUANTUM_STABILIZED_INTEL.csv):
     Stable minutes (MIN_L10 >= 24), low MIN_CV, low stat CV, low Q1 foul risk
  4. Active Slate Cross-Match (APEX_SLATE_<DATE>.csv): Joins today's BUY/Watchlist
     picks against unfiltered (n >= 1) V3.7 predictability & graded track record
"""
from __future__ import annotations

import argparse
import math
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = BASE_DIR / "Logs"
SIM_DIR = LOGS_DIR / "Simulations"
WF_PATH = SIM_DIR / "WALKFORWARD_OU_REPORT.csv"
INTEL_PATH = LOGS_DIR / "QUANTUM_STABILIZED_INTEL.csv"


def sanitize_name(val) -> str:
    if pd.isna(val):
        return ""
    s = unicodedata.normalize("NFKD", str(val)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Z0-9]+", "", s.upper().strip())


def wilson_lb(wins: float, n: int, z: float = 1.64485) -> float:
    if n <= 0:
        return 0.0
    p = max(0.0, min(1.0, float(wins) / float(n)))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    rad = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return max(0.0, (center - rad) / denom)


def eb_rate(wins: float, n: int, prior_mu: float, prior_k: float) -> float:
    return (float(wins) + prior_k * prior_mu) / (float(n) + prior_k)


def _paired_bss(grp: pd.DataFrame) -> tuple[float, float, float]:
    """Computes matched-pair mean Model Brier, Market Brier, and BSS over identical non-null rows."""
    mb_all = float(grp["Brier"].mean())
    paired = grp.dropna(subset=["Brier", "Market_Brier"])
    if paired.empty:
        return mb_all, float("nan"), float("nan")
    mb_p = float(paired["Brier"].mean())
    kb_p = float(paired["Market_Brier"].mean())
    bss = (1.0 - (mb_p / kb_p)) if kb_p > 0.0 else float("nan")
    return mb_all, kb_p, bss


def rank_graded_players(market_filter: str, min_n: int, top_n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    files = sorted(SIM_DIR.glob("GRADED_SLATE_*.csv"))
    print("=" * 120)
    print(f"1. REALIZED GRADED-SLATE TOP PLAYERS ({len(files)} slates | Market: {market_filter})")
    print("=" * 120)
    if not files:
        print("  [!] No GRADED_SLATE_*.csv files found.")
        return pd.DataFrame(), pd.DataFrame()

    full = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in files], ignore_index=True)
    full = full[full["Won"].notna()].copy()
    if market_filter != "ALL":
        full = full[full["Market"].astype(str).str.upper() == market_filter].copy()
    if full.empty:
        print("  [!] No decided graded rows match filter.")
        return pd.DataFrame(), pd.DataFrame()

    # Backfill Market_Brier deterministically from NoVig_Prob_% on legacy pre-43d8da0 slates for exact paired BSS
    if "Market_Brier" not in full.columns:
        full["Market_Brier"] = np.nan
    if "NoVig_Prob_%" in full.columns:
        nv = pd.to_numeric(full["NoVig_Prob_%"], errors="coerce") / 100.0
        nv_clip = nv.clip(1e-6, 1.0 - 1e-6)
        calc_mb = (nv_clip - pd.to_numeric(full["Won"], errors="coerce")) ** 2
        full["Market_Brier"] = pd.to_numeric(full["Market_Brier"], errors="coerce").fillna(calc_mb)

    full["P_KEY"] = full["Player"].apply(sanitize_name)
    base_mu = float(full["Won"].mean())

    # 1A. Realized BUY picks leaderboard
    buys = full[full["Action"].astype(str).str.startswith("BUY")].copy()
    buy_df = pd.DataFrame()
    if not buys.empty:
        buy_mu = float(buys["Won"].mean())
        rows = []
        for pk, grp in buys.groupby("P_KEY"):
            n = len(grp)
            wins = float(grp["Won"].sum())
            pnl = float(grp["PnL_1u"].sum())
            mb, _, bss = _paired_bss(grp)
            mkts = "/".join(sorted(grp["Market"].astype(str).str.upper().unique()))
            rows.append({
                "P_KEY": pk,
                "Player": str(grp["Player"].iloc[-1]),
                "Markets": mkts,
                "BUY_N": n,
                "Wins": int(wins),
                "Hit%": round(100.0 * wins / n, 1),
                "EB_Hit%": round(100.0 * eb_rate(wins, n, buy_mu, prior_k=4.0), 1),
                "PnL_1u": round(pnl, 2),
                "ROI%": round(100.0 * pnl / n, 1),
                "Brier": round(mb, 4),
                "BSS": round(bss, 4) if math.isfinite(bss) else np.nan,
            })
        buy_df = pd.DataFrame(rows).sort_values(
            by=["PnL_1u", "EB_Hit%", "Brier"], ascending=[False, False, True]
        )
        print(f"\n  --- 1A. Realized BUY Picks Leaderboard ({len(buys)} decided BUY picks | Pool Hit: {buy_mu:.1%}) ---")
        disp_b = ["Player", "Markets", "BUY_N", "Wins", "Hit%", "EB_Hit%", "PnL_1u", "ROI%", "Brier", "BSS"]
        print(buy_df[disp_b].head(top_n).to_string(index=False))

    # 1B. All-Lines Graded Skill leaderboard (paired BSS + EB Hit% composite, excludes sub-45% PASS traps)
    all_rows = []
    for pk, grp in full.groupby("P_KEY"):
        n = len(grp)
        if n < min_n:
            continue
        wins = float(grp["Won"].sum())
        eb_h = eb_rate(wins, n, base_mu, prior_k=6.0)
        mb, kb, bss = _paired_bss(grp)
        b_sub = grp[grp["Action"].astype(str).str.startswith("BUY")]
        all_rows.append({
            "P_KEY": pk,
            "Player": str(grp["Player"].iloc[-1]),
            "Lines": n,
            "BUY_N": len(b_sub),
            "Wins": int(wins),
            "Hit%": round(100.0 * wins / n, 1),
            "EB_Hit%": round(100.0 * eb_h, 1),
            "BUY_PnL": round(float(b_sub["PnL_1u"].sum()), 2) if not b_sub.empty else 0.0,
            "MAE": round(float(grp["Abs_Err"].mean()), 2),
            "Brier": round(mb, 4),
            "Mkt_Brier": round(kb, 4) if math.isfinite(kb) else np.nan,
            "BSS": round(bss, 4) if math.isfinite(bss) else np.nan,
        })
    all_df = pd.DataFrame(all_rows)
    if not all_df.empty:
        # Rank positive-skill, winning-direction players first (Hit% >= 50% and paired BSS > 0)
        win_skill = all_df[(all_df["Hit%"] >= 50.0) & (all_df["BSS"].fillna(-1.0) > 0.0)].sort_values(
            by=["EB_Hit%", "BSS", "Brier"], ascending=[False, False, True]
        )
        show_df = win_skill if not win_skill.empty else all_df.sort_values(by=["BSS", "Brier"], ascending=[False, True])
        print(f"\n  --- 1B. Highest Graded Winning Skill vs Market (All Lines, N >= {min_n}, Hit% >= 50%, Paired BSS > 0) ---")
        disp_a = ["Player", "Lines", "BUY_N", "Wins", "Hit%", "EB_Hit%", "BUY_PnL", "MAE", "Brier", "Mkt_Brier", "BSS"]
        print(show_df[disp_a].head(top_n).to_string(index=False))
    return buy_df, all_df


def rank_walkforward_players(market_filter: str, min_wf_n: int, top_n: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("\n" + "=" * 120)
    print(f"2. V3.7 OUT-OF-SAMPLE WALK-FORWARD PREDICTABILITY LEADERS (WALKFORWARD_OU_REPORT.csv | N >= {min_wf_n})")
    print("=" * 120)
    if not WF_PATH.exists():
        print(f"  [!] Missing {WF_PATH}. Run: ./nbanv/bin/python Scripts/walkforward_ou_backtest.py --block-days 7 --start-frac 0.65")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    wf = pd.read_csv(WF_PATH, encoding="utf-8-sig")
    if market_filter != "ALL":
        wf = wf[wf["Market"].astype(str).str.upper() == market_filter].copy()
    if wf.empty:
        print("  [!] No walk-forward rows match filter.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    wf["P_KEY"] = wf["Player"].apply(sanitize_name)
    mu0 = float(wf["Won"].mean())

    # 2A. Overall Player OOS Predictability
    p_rows = []
    for pk, grp in wf.groupby("P_KEY"):
        n = len(grp)
        if n < min_wf_n:
            continue
        wins = float(grp["Won"].sum())
        eb = eb_rate(wins, n, mu0, prior_k=10.0)
        wlb = wilson_lb(wins, n, z=1.64485)
        p_rows.append({
            "P_KEY": pk,
            "Player": str(grp["Player"].iloc[0]),
            "OOS_N": n,
            "Wins": int(wins),
            "Raw_Acc%": round(100.0 * wins / n, 1),
            "EB_Acc%": round(100.0 * eb, 1),
            "Wilson90_LB%": round(100.0 * wlb, 1),
            "Brier": round(float(grp["Brier"].mean()), 4),
            "LogLoss": round(float(grp["LogLoss"].mean()), 4),
            "Avg_MIN_HAT": round(float(grp["MIN_HAT"].mean()), 1),
        })
    wf_player = pd.DataFrame(p_rows)
    if not wf_player.empty:
        wf_player = wf_player.sort_values(by=["EB_Acc%", "Brier", "OOS_N"], ascending=[False, True, False])
        print(f"\n  --- 2A. Top Overall Predictable Players (Pool OOS Acc: {mu0:.1%} | Prior k=10) ---")
        disp_p = ["Player", "OOS_N", "Wins", "Raw_Acc%", "EB_Acc%", "Wilson90_LB%", "Brier", "LogLoss", "Avg_MIN_HAT"]
        print(wf_player[disp_p].head(top_n).to_string(index=False))

    # 2B. Unfiltered (Player, Market) table for active-slate cross-match + filtered specialist leaderboard
    pm_min = max(5, min_wf_n // 2)
    pm_rows = []
    for (pk, mkt), grp in wf.groupby(["P_KEY", "Market"]):
        n = len(grp)
        wins = float(grp["Won"].sum())
        eb = eb_rate(wins, n, mu0, prior_k=6.0)
        wlb = wilson_lb(wins, n, z=1.64485)
        mae = float(np.mean(np.abs(grp["Actual"] - grp["Exp_Target"])))
        pm_rows.append({
            "P_KEY": pk,
            "Player": str(grp["Player"].iloc[0]),
            "Market": str(mkt),
            "OOS_N": n,
            "Wins": int(wins),
            "Raw_Acc%": round(100.0 * wins / n, 1),
            "EB_Acc%": round(100.0 * eb, 1),
            "Wilson90_LB%": round(100.0 * wlb, 1),
            "Brier": round(float(grp["Brier"].mean()), 4),
            "MAE": round(mae, 2),
            "Avg_Line": round(float(grp["Line_Synth"].mean()), 1),
        })
    wf_pm_all = pd.DataFrame(pm_rows)
    wf_pm = pd.DataFrame()
    if not wf_pm_all.empty:
        wf_pm = wf_pm_all[wf_pm_all["OOS_N"] >= pm_min].sort_values(
            by=["EB_Acc%", "Brier", "OOS_N"], ascending=[False, True, False]
        )
        print(f"\n  --- 2B. Top (Player, Market) V3.7 Specialists (OOS N >= {pm_min} | Prior k=6) ---")
        disp_pm = ["Player", "Market", "OOS_N", "Wins", "Raw_Acc%", "EB_Acc%", "Wilson90_LB%", "Brier", "MAE", "Avg_Line"]
        print(wf_pm[disp_pm].head(top_n).to_string(index=False))
    return wf_player, wf_pm, wf_pm_all


def rank_consistency_anchors(market_filter: str, top_n: int) -> pd.DataFrame:
    print("\n" + "=" * 120)
    print("3. SEASON LOW-VARIANCE CONSISTENCY ANCHORS (QUANTUM_STABILIZED_INTEL.csv | MIN_L10 >= 24, GP >= 10)")
    print("=" * 120)
    if not INTEL_PATH.exists():
        print(f"  [!] Missing {INTEL_PATH}")
        return pd.DataFrame()

    intel = pd.read_csv(INTEL_PATH, encoding="utf-8-sig")
    intel.columns = [str(c).strip().upper() for c in intel.columns]
    intel["P_KEY"] = intel["PLAYER_NAME"].apply(sanitize_name)
    rot = intel[(pd.to_numeric(intel["GP_LOGS"], errors="coerce") >= 10) & (pd.to_numeric(intel["MIN_L10"], errors="coerce") >= 24.0)].copy()
    if rot.empty:
        return pd.DataFrame()

    mkts = [market_filter] if market_filter != "ALL" else ["PTS", "REB", "AST", "FG3M"]
    rows = []
    for _, r in rot.iterrows():
        min_l10 = float(r.get("MIN_L10", 24.0))
        min_std = float(r.get("MIN_STD_10", 4.5)) if pd.notna(r.get("MIN_STD_10")) else 4.5
        min_cv = min_std / max(1.0, min_l10)
        q1_foul = float(r.get("EARLY_FOUL_RATE_PIT", 0.06)) if pd.notna(r.get("EARLY_FOUL_RATE_PIT")) else 0.06
        for m in mkts:
            l10 = pd.to_numeric(r.get(f"{m}_L10"), errors="coerce")
            std10 = pd.to_numeric(r.get(f"{m}_STD_10"), errors="coerce")
            floor_min = 1.5 if m == "FG3M" else (3.5 if m in ("AST", "REB") else 10.0)
            if pd.isna(l10) or pd.isna(std10) or float(l10) < floor_min:
                continue
            stat_cv = float(std10) / max(0.5, float(l10))
            stability = 100.0 / (1.0 + 1.8 * stat_cv + 1.2 * min_cv + 2.0 * q1_foul)
            rows.append({
                "P_KEY": r["P_KEY"],
                "Player": str(r["PLAYER_NAME"]),
                "Team": str(r.get("TEAM_ABBR", "")),
                "Market": m,
                "GP": int(float(r.get("GP_LOGS", 0))),
                "MIN_L10": round(min_l10, 1),
                "MIN_STD": round(min_std, 2),
                "L10": round(float(l10), 1),
                "STD10": round(float(std10), 2),
                "Stat_CV": round(stat_cv, 3),
                "Q1Foul%": round(q1_foul * 100.0, 1),
                "Stability": round(stability, 1),
            })
    cdf = pd.DataFrame(rows)
    if not cdf.empty:
        cdf = cdf.sort_values(by=["Stability", "Stat_CV"], ascending=[False, True])
        disp_c = ["Player", "Team", "Market", "GP", "MIN_L10", "MIN_STD", "L10", "STD10", "Stat_CV", "Q1Foul%", "Stability"]
        print(cdf[disp_c].head(top_n).to_string(index=False))
    return cdf


def cross_match_active_slate(slate_date: str, wf_pm_all: pd.DataFrame, graded_all: pd.DataFrame, cons_df: pd.DataFrame) -> None:
    if not slate_date:
        slates = sorted(SIM_DIR.glob("APEX_SLATE_*.csv"))
        if not slates:
            return
        slate_path = slates[-1]
    else:
        slate_path = SIM_DIR / f"APEX_SLATE_{slate_date}.csv"
    if not slate_path.exists():
        return

    print("\n" + "=" * 120)
    print(f"4. ACTIVE SLATE CROSS-MATCH ({slate_path.name} -- Today's BUY & Top EV Lines Scored by Historical Success)")
    print("=" * 120)
    slate = pd.read_csv(slate_path, encoding="utf-8-sig")
    slate["P_KEY"] = slate["Player"].apply(sanitize_name)
    slate["Market"] = slate["Market"].astype(str).str.upper()

    focus = slate[slate["Action"].astype(str).str.startswith("BUY") | (slate["EV_Return"] >= 0.005)].copy()
    if focus.empty:
        print("  [!] No BUY or positive-EV lines on active slate.")
        return

    if not wf_pm_all.empty:
        focus = focus.merge(
            wf_pm_all[["P_KEY", "Market", "OOS_N", "EB_Acc%", "Brier"]].rename(columns={"Brier": "WF_Brier"}),
            on=["P_KEY", "Market"],
            how="left",
        )
    if not graded_all.empty:
        focus = focus.merge(
            graded_all[["P_KEY", "Lines", "EB_Hit%", "BSS"]].rename(columns={"Lines": "Grd_N", "EB_Hit%": "Grd_Hit%", "BSS": "Grd_BSS"}),
            on="P_KEY",
            how="left",
        )
    if not cons_df.empty:
        focus = focus.merge(
            cons_df[["P_KEY", "Market", "Stat_CV", "Stability"]],
            on=["P_KEY", "Market"],
            how="left",
        )

    focus["_is_buy"] = focus["Action"].astype(str).str.startswith("BUY").astype(int)
    focus["EV_Ret%"] = (pd.to_numeric(focus["EV_Return"], errors="coerce") * 100.0).round(2)
    focus = focus.sort_values(by=["_is_buy", "EB_Acc%", "EV_Ret%"], ascending=[False, False, False])

    cols = [
        "Action", "Player", "Market", "Side", "Book", "Milestone", "Odds",
        "Model_Prob_%", "NoVig_Prob_%", "EV_Ret%", "OOS_N", "EB_Acc%", "WF_Brier", "Grd_BSS", "Stability",
    ]
    avail = [c for c in cols if c in focus.columns]
    print(focus[avail].head(20).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank most successful & predictable NBA prop players offline.")
    parser.add_argument("--date", type=str, default="", help="Optional APEX_SLATE date YYYY-MM-DD to cross-match.")
    parser.add_argument("--market", choices=["ALL", "PTS", "REB", "AST", "FG3M"], default="ALL", help="Optional market filter.")
    parser.add_argument("--min-wf-n", type=int, default=8, help="Min walk-forward OOS samples per player (default: 8).")
    parser.add_argument("--min-graded-n", type=int, default=3, help="Min graded lines per player for 1B (default: 3).")
    parser.add_argument("--top", type=int, default=15, help="Rows per leaderboard (default: 15).")
    args = parser.parse_args()

    buy_df, graded_all = rank_graded_players(args.market, args.min_graded_n, args.top)
    _, wf_pm, wf_pm_all = rank_walkforward_players(args.market, args.min_wf_n, args.top)
    cons_df = rank_consistency_anchors(args.market, args.top)
    cross_match_active_slate(args.date, wf_pm_all, graded_all, cons_df)

    if not wf_pm.empty:
        out_csv = SIM_DIR / "TOP_SUCCESSFUL_PLAYERS.csv"
        merged_out = wf_pm.copy()
        if not cons_df.empty:
            merged_out = merged_out.merge(
                cons_df[["P_KEY", "Market", "MIN_L10", "Stat_CV", "Q1Foul%", "Stability"]],
                on=["P_KEY", "Market"],
                how="left",
            )
        if not buy_df.empty:
            merged_out = merged_out.merge(
                buy_df[["P_KEY", "BUY_N", "PnL_1u", "ROI%"]].rename(columns={"PnL_1u": "Graded_BUY_PnL"}),
                on="P_KEY",
                how="left",
            )
        merged_out.drop(columns=["P_KEY"]).to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"\n[+] Exported master player success table ({len(merged_out)} rows) -> {out_csv}")
    print("=" * 120)


if __name__ == "__main__":
    main()