#!/usr/bin/env python3
"""
SENTINEL-ALPHA -- HIGH-PROBABILITY / RESILIENT MULTI-LEG COMBINATION RANKER
Read-only over existing Logs/Simulations/RESILIENT_COMBOS_<DATE>.csv or APEX_SLATE_<DATE>.csv.
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SIM_DIR = BASE_DIR / "Logs" / "Simulations"


def american_to_decimal(odds_val: float) -> float:
    o = float(odds_val)
    return (o / 100.0 + 1.0) if o > 0.0 else (100.0 / abs(o) + 1.0)


def decimal_to_american(dec_val: float) -> int:
    if dec_val >= 2.0:
        return int(round((dec_val - 1.0) * 100.0))
    return int(round(-100.0 / (dec_val - 1.0)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank 2- to 4-leg resilient BUY combinations.")
    parser.add_argument("--date", default="2026-12-13", help="Slate date YYYY-MM-DD.")
    parser.add_argument("--haircut", type=float, default=0.02, help="Per-leg probability haircut (default: 0.02).")
    parser.add_argument("--min-legs", type=int, default=2, help="Minimum legs per combo (default: 2).")
    parser.add_argument("--max-legs", type=int, default=3, help="Maximum legs per combo (default: 3).")
    parser.add_argument("--same-book", action="store_true", help="Restrict combos to the same sportsbook.")
    args = parser.parse_args()

    res_path = SIM_DIR / f"RESILIENT_COMBOS_{args.date}.csv"
    slate_path = SIM_DIR / f"APEX_SLATE_{args.date}.csv"

    if not slate_path.exists():
        print(f"[!] Missing {slate_path}")
        return

    slate = pd.read_csv(slate_path, encoding="utf-8-sig")
    buys = slate[slate["Action"].astype(str).str.startswith("BUY")].copy()
    buys = buys[~((buys["Market"].astype(str).str.upper() == "AST") & (buys["Side"].astype(str).str.upper() == "UNDER"))].copy()

    if buys.empty:
        print("[!] No eligible BUY rows found.")
        return

    # Attach worst-case stressed prob from RESILIENT_LEGS_<DATE>.csv (fallback: RESILIENT_COMBOS)
    legs_path = SIM_DIR / f"RESILIENT_LEGS_{args.date}.csv"
    min_p_map: dict[tuple[str, str, str], float] = {}
    src_res = legs_path if legs_path.exists() else res_path
    if src_res.exists():
        rdf = pd.read_csv(src_res, encoding="utf-8-sig")
        if {"Player", "Market", "Side", "Min_P%"}.issubset(rdf.columns):
            for _, rr in rdf.iterrows():
                key = (
                    str(rr.get("Player", "")).strip().upper(),
                    str(rr.get("Market", "")).strip().upper(),
                    str(rr.get("Side", "")).strip().upper(),
                )
                if pd.notna(rr["Min_P%"]):
                    val = float(rr["Min_P%"]) / 100.0
                    min_p_map[key] = min(min_p_map[key], val) if key in min_p_map else val

    pool_rows = []
    for _, r in buys.iterrows():
        key = (
            str(r["Player"]).strip().upper(),
            str(r["Market"]).strip().upper(),
            str(r["Side"]).strip().upper(),
        )
        p_base = float(r["Model_Prob_%"]) / 100.0
        p_min = min_p_map.get(key, p_base)
        pool_rows.append({
            "Matchup": str(r["Matchup"]).strip().upper(),
            "Player": str(r["Player"]).strip().upper(),
            "Market": str(r["Market"]).strip().upper(),
            "Side": str(r["Side"]).strip().upper(),
            "Book": str(r["Book"]).strip().lower(),
            "Line": float(r["Milestone"]),
            "Odds": float(r["Odds"]),
            "Dec": american_to_decimal(float(r["Odds"])),
            "p_base": p_base,
            "p_min": p_min,
        })

    pool_df = pd.DataFrame(pool_rows).sort_values(by=["p_base", "Dec"], ascending=[False, False])
    # Keep highest base-prob leg per matchup for clean cross-game combos
    pool_df = pool_df.drop_duplicates(subset=["Matchup"], keep="first").reset_index(drop=True)

    combos = []
    lo_l = max(2, int(args.min_legs))
    hi_l = max(lo_l, min(len(pool_df), int(args.max_legs)))

    for r_len in range(lo_l, hi_l + 1):
        for idxs in combinations(range(len(pool_df)), r_len):
            sub = pool_df.iloc[list(idxs)]
            if args.same_book and sub["Book"].nunique() > 1:
                continue
            dec = float(np.prod(sub["Dec"].to_numpy(dtype=float)))
            p_b = float(np.prod(sub["p_base"].to_numpy(dtype=float)))
            p_m = float(np.prod(sub["p_min"].to_numpy(dtype=float)))
            p_hc = float(np.prod(np.clip(sub["p_base"].to_numpy(dtype=float) - args.haircut, 0.05, 0.95)))
            label = " + ".join(
                f"{row['Player']} {row['Market']} {row['Side'][0]}{row['Line']}" for _, row in sub.iterrows()
            )
            combos.append({
                "Legs": r_len,
                "Books": "/".join(sorted(sub["Book"].unique())),
                "Combo": label,
                "Odds": f"{decimal_to_american(dec):+d}",
                "Base_Hit%": round(p_b * 100.0, 2),
                "Min_Hit%": round(p_m * 100.0, 2),
                "Base_EV%": round((p_b * dec - 1.0) * 100.0, 2),
                "HC_EV%": round((p_hc * dec - 1.0) * 100.0, 2),
            })

    if not combos:
        print("[!] No combinations matched constraints.")
        return

    out = pd.DataFrame(combos).sort_values(by=["HC_EV%", "Base_Hit%"], ascending=[False, False])
    print("=" * 116)
    print(f"SUGGESTED RESILIENT BUY COMBINATIONS ({args.date} | Haircut: -{args.haircut * 100:.1f}%)")
    print("=" * 116)
    print(out.to_string(index=False))
    print("=" * 116)


if __name__ == "__main__":
    main()