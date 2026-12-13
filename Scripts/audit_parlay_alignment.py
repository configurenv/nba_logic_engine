#!/usr/bin/env python3
"""
NBA LOGIC ENGINE -- HISTORICAL PARLAY ALIGNMENT & SAME-GAME CORRELATION AUDITOR
Zero external API calls. Audits:
  1. Realized historical 2-leg & 3-leg cross-game parlay ROI across all GRADED_SLATE_*.csv
     comparing All BUY vs Non-AST vs Prob>=50% vs Same-Book tickets
  2. Empirical same-game teammate & opponent stat residual correlations from Forensic_Game_Logs.csv
     to identify safe SGP combinations vs cannibalizing pairs
  3. Current slate (latest APEX_SLATE_*.csv) book-fragmentation loss report
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = BASE_DIR / "Logs"
SIM_DIR = LOGS_DIR / "Simulations"
GAME_LOGS = LOGS_DIR / "Forensic_Game_Logs.csv"


def am_to_dec(o: float) -> float:
    return (o / 100.0 + 1.0) if o > 0 else (100.0 / abs(o) + 1.0)


def backtest_graded_parlays() -> None:
    print("=" * 94)
    print("1. REALIZED HISTORICAL PARLAY BACKTEST (Cross-Game BUY Combinations across Graded Slates)")
    print("=" * 94)
    graded_files = sorted(SIM_DIR.glob("GRADED_SLATE_*.csv"))
    if not graded_files:
        print("   [!] No GRADED_SLATE_*.csv files found.")
        return

    configs = [
        ("All BUY (Any Book)", lambda d: d),
        ("Excl AST_UNDER", lambda d: d[~((d["Market"] == "AST") & (d["Side"] == "UNDER"))]),
        ("Excl All AST", lambda d: d[d["Market"] != "AST"]),
        ("PTS + REB Only", lambda d: d[d["Market"].isin(["PTS", "REB"])]),
        ("Prob >= 50% (Excl AST_UNDER)", lambda d: d[(d["Model_Prob_%"] >= 50.0) & (~((d["Market"] == "AST") & (d["Side"] == "UNDER")))]),
        ("Same-Book Only (Excl AST_UNDER)", lambda d: d[~((d["Market"] == "AST") & (d["Side"] == "UNDER"))]),
    ]

    for n_legs in (2, 3):
        print(f"\n   --- Realized {n_legs}-Leg Cross-Game Parlays (1u Flat per Ticket, Pushes Voided/Repriced) ---")
        print(f"   {'Filter Profile':<34} {'Tickets':>8} {'Hits':>6} {'Hit%':>7} {'PnL_1u':>9} {'ROI%':>8}")
        for label, fn in configs:
            same_book_only = "Same-Book" in label
            tickets, hits, pnl_sum = 0, 0, 0.0
            for gf in graded_files:
                df = pd.read_csv(gf, encoding="utf-8-sig")
                buys = df[df["Action"].astype(str).str.startswith("BUY")].copy()
                buys = fn(buys)
                if buys.empty:
                    continue
                if same_book_only:
                    groups = [g for _, g in buys.groupby(buys["Book"].astype(str).str.lower())]
                else:
                    groups = [buys]
                for grp in groups:
                    # 1 best BUY per game per slate
                    sort_cols = [c for c in ["EV_Return", "EV_Edge", "Model_Prob_%"] if c in grp.columns]
                    if sort_cols:
                        grp = grp.sort_values(by=sort_cols, ascending=[False] * len(sort_cols))
                    pool = grp.drop_duplicates(subset=["Matchup"], keep="first")
                    if len(pool) < n_legs:
                        continue
                    for idxs in combinations(range(len(pool)), n_legs):
                        sub = pool.iloc[list(idxs)]
                        if (sub["Won"] == 0.0).any():
                            tickets += 1
                            pnl_sum -= 1.0
                        else:
                            # All decided legs won; push legs reduce decimal multiplier to 1.0
                            eff_dec = 1.0
                            decided_wins = 0
                            for _, r in sub.iterrows():
                                if r["Won"] == 1.0:
                                    eff_dec *= am_to_dec(float(r["Odds"]))
                                    decided_wins += 1
                            if decided_wins == 0:
                                continue
                            tickets += 1
                            hits += 1
                            pnl_sum += (eff_dec - 1.0)
            hit_pct = (100.0 * hits / tickets) if tickets else 0.0
            roi_pct = (100.0 * pnl_sum / tickets) if tickets else 0.0
            print(f"   {label:<34} {tickets:>8} {hits:>6} {hit_pct:>6.1f}% {pnl_sum:>+9.2f} {roi_pct:>+7.1f}%")


def audit_same_game_correlations() -> None:
    print("\n" + "=" * 94)
    print("2. EMPIRICAL SAME-GAME RESIDUAL CORRELATION MATRIX (Forensic_Game_Logs.csv | MIN >= 20)")
    print("=" * 94)
    if not GAME_LOGS.exists():
        print("   [!] Missing Forensic_Game_Logs.csv")
        return
    logs = pd.read_csv(GAME_LOGS, encoding="utf-8-sig", low_memory=False)
    logs.columns = [str(c).strip().upper() for c in logs.columns]
    logs["GAME_DATE_DT"] = pd.to_datetime(logs["GAME_DATE"], errors="coerce")
    logs = logs.sort_values(["PLAYER_ID", "GAME_DATE_DT", "GAME_ID"]).reset_index(drop=True)

    for col in ["MIN", "PTS", "REB", "AST", "FG3M"]:
        logs[col] = pd.to_numeric(logs[col], errors="coerce").fillna(0.0)

    grp = logs.groupby("PLAYER_ID", sort=False)
    for col in ["PTS", "REB", "AST", "FG3M"]:
        l10 = grp[col].shift(1).groupby(logs["PLAYER_ID"], sort=False).transform(lambda s: s.rolling(10, min_periods=3).mean())
        logs[f"RES_{col}"] = logs[col] - l10

    rot = logs[(logs["MIN"] >= 20.0) & logs["RES_PTS"].notna()][
        ["GAME_ID", "TEAM_ABBREVIATION", "PLAYER_ID", "RES_PTS", "RES_REB", "RES_AST", "RES_FG3M"]
    ].copy()

    # Pair teammates within same (GAME_ID, TEAM_ABBREVIATION)
    tm_pairs = rot.merge(rot, on=["GAME_ID", "TEAM_ABBREVIATION"], suffixes=("_A", "_B"))
    tm_pairs = tm_pairs[tm_pairs["PLAYER_ID_A"] < tm_pairs["PLAYER_ID_B"]]

    # Pair opponents within same GAME_ID (different teams)
    opp_pairs = rot.merge(rot, on=["GAME_ID"], suffixes=("_A", "_B"))
    opp_pairs = opp_pairs[opp_pairs["TEAM_ABBREVIATION_A"] < opp_pairs["TEAM_ABBREVIATION_B"]]

    print(f"   Rotation Teammate Pairs: {len(tm_pairs):,} | Rotation Opponent Pairs: {len(opp_pairs):,}")
    stat_pairs = [
        ("PTS", "PTS"), ("PTS", "AST"), ("PTS", "FG3M"), ("AST", "FG3M"),
        ("REB", "REB"), ("AST", "AST"), ("PTS", "REB"), ("FG3M", "FG3M"),
    ]
    print(f"\n   {'Stat Pair (A vs B)':<22} {'Teammate rho':>14} {'Opponent rho':>14} {'SGP Guidance'}")
    for s1, s2 in stat_pairs:
        r_tm = float(tm_pairs[f"RES_{s1}_A"].corr(tm_pairs[f"RES_{s2}_B"])) if not tm_pairs.empty else 0.0
        r_op = float(opp_pairs[f"RES_{s1}_A"].corr(opp_pairs[f"RES_{s2}_B"])) if not opp_pairs.empty else 0.0
        if r_tm >= 0.05:
            guide = "Positive teammate synergy (same direction)"
        elif r_tm <= -0.05:
            guide = "Teammate cannibalization (avoid double OVER)"
        elif r_op >= 0.05:
            guide = "Pace/game-script opponent synergy"
        else:
            guide = "Near-independent"
        print(f"   {f'{s1} vs {s2}':<22} {r_tm:>+14.4f} {r_op:>+14.4f} {guide}")


def audit_latest_slate_book_fragmentation() -> None:
    print("\n" + "=" * 94)
    print("3. LATEST SLATE BOOK-FRAGMENTATION AUDIT")
    print("=" * 94)
    slates = sorted(SIM_DIR.glob("APEX_SLATE_*.csv"))
    if not slates:
        return
    latest = slates[-1]
    df = pd.read_csv(latest, encoding="utf-8-sig")
    buys = df[df["Action"].astype(str).str.startswith("BUY")].copy()
    print(f"   Inspecting: {latest.name} | Total BUY picks: {len(buys)}")
    if not buys.empty:
        bk = buys.groupby("Book").agg(
            buy_legs=("Player", "count"),
            unique_games=("Matchup", "nunique"),
            mean_ev_ret=("EV_Return", "mean"),
        )
        print(bk.round(4).to_string())
        if len(bk) > 1:
            print("   -> Note: BUY picks are split across multiple books because hybrid_prop_master.csv stores")
            print("      only BetMGM + 1 Book2. Expanding hybrid_prop_master.csv to persist all 5 playable US")
            print("      books (DK/FD/MGM/BR/ESPN) unlocks full same-book parlay combinations at 0 extra API cost.")


if __name__ == "__main__":
    backtest_graded_parlays()
    audit_same_game_correlations()
    audit_latest_slate_book_fragmentation()
    print("=" * 94)
