#!/usr/bin/env python3
"""
SENTINEL-ALPHA -- HIGH-HIT-RATE BUY COMBINATION BUILDER
Ranks 2- and 3-leg BUY combinations from APEX_SLATE_<DATE>.csv and
RESILIENT_COMBOS_<DATE>.csv by calibrated hit probability and haircut EV.
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SIM_DIR = BASE_DIR / "Logs" / "Simulations"


def am_to_dec(odds_val: float) -> float:
    o = float(odds_val)
    return (o / 100.0 + 1.0) if o > 0.0 else (100.0 / abs(o) + 1.0)


def dec_to_am(dec_val: float) -> int:
    if dec_val >= 2.0:
        return int(round((dec_val - 1.0) * 100.0))
    return int(round(-100.0 / (dec_val - 1.0)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank high-hit-rate BUY combinations.")
    parser.add_argument("--date", default="2026-12-13", help="Slate date YYYY-MM-DD.")
    parser.add_argument("--haircut", type=float, default=0.02, help="Per-leg probability haircut.")
    parser.add_argument("--max-legs", type=int, default=3, help="Maximum leg count (2 or 3).")
    parser.add_argument("--exclude-ast", action="store_true", help="Exclude AST legs.")
    parser.add_argument("--one-per-game", action="store_true", help="Allow at most 1 leg per matchup.")
    args = parser.parse_args()

    slate_path = SIM_DIR / f"APEX_SLATE_{args.date}.csv"
    if not slate_path.exists():
        print(f"[!] Missing {slate_path}")
        return

    sdf = pd.read_csv(slate_path, encoding="utf-8-sig")
    buys = sdf[sdf["Action"].astype(str).str.startswith("BUY")].copy()
    buys = buys[~((buys["Market"].astype(str).str.upper() == "AST") & (buys["Side"].astype(str).str.upper() == "UNDER"))].copy()
    if args.exclude_ast:
        buys = buys[buys["Market"].astype(str).str.upper() != "AST"].copy()

    legs_path = SIM_DIR / f"RESILIENT_LEGS_{args.date}.csv"
    res_path = SIM_DIR / f"RESILIENT_COMBOS_{args.date}.csv"
    min_p_map: dict[tuple[str, str, str], float] = {}
    src_res = legs_path if legs_path.exists() else res_path
    if src_res.exists():
        rdf = pd.read_csv(src_res, encoding="utf-8-sig")
        if {"Player", "Market", "Side", "Min_P%"}.issubset(rdf.columns):
            for _, rr in rdf.iterrows():
                k = (
                    str(rr.get("Player", "")).strip().upper(),
                    str(rr.get("Market", "")).strip().upper(),
                    str(rr.get("Side", "")).strip().upper(),
                )
                if pd.notna(rr["Min_P%"]):
                    val = float(rr["Min_P%"]) / 100.0
                    min_p_map[k] = min(min_p_map[k], val) if k in min_p_map else val

    legs = []
    for _, r in buys.iterrows():
        k = (
            str(r["Player"]).strip().upper(),
            str(r["Market"]).strip().upper(),
            str(r["Side"]).strip().upper(),
        )
        p_b = float(r["Model_Prob_%"]) / 100.0
        legs.append({
            "Matchup": str(r["Matchup"]).strip().upper(),
            "Player": k[0],
            "Market": k[1],
            "Side": k[2],
            "Line": float(r["Milestone"]),
            "Odds": float(r["Odds"]),
            "Dec": am_to_dec(float(r["Odds"])),
            "p_base": p_b,
            "p_min": min_p_map.get(k, p_b),
        })

    legs = sorted(legs, key=lambda x: x["p_base"], reverse=True)
    max_l = max(2, min(3, int(args.max_legs)))
    rows = []
    for r_len in range(2, min(max_l, len(legs)) + 1):
        for idxs in combinations(range(len(legs)), r_len):
            sub = [legs[i] for i in idxs]
            if args.one_per_game and len({x["Matchup"] for x in sub}) < len(sub):
                continue
            dec = float(np.prod([x["Dec"] for x in sub]))
            pb = float(np.prod([x["p_base"] for x in sub]))
            pm = float(np.prod([x["p_min"] for x in sub]))
            phc = float(np.prod([np.clip(x["p_base"] - args.haircut, 0.05, 0.95) for x in sub]))
            rows.append({
                "Legs": r_len,
                "Combo": " + ".join(f"{x['Player']} {x['Market']} {x['Side'][0]}{x['Line']}" for x in sub),
                "Odds": f"{dec_to_am(dec):+d}",
                "BaseHit%": round(pb * 100.0, 2),
                "WorstHit%": round(pm * 100.0, 2),
                "BaseEV%": round((pb * dec - 1.0) * 100.0, 2),
                "HC_EV%": round((phc * dec - 1.0) * 100.0, 2),
            })

    if not rows:
        print("[!] No combinations formed.")
        return

    out = pd.DataFrame(rows).sort_values(by=["BaseHit%", "HC_EV%"], ascending=[False, False])
    print("=" * 116)
    print(f"HIGH-HIT-RATE BUY COMBINATIONS ({args.date} | Haircut: -{args.haircut * 100:.1f}%)")
    print("=" * 116)
    print(out.head(10).to_string(index=False))
    print("=" * 116)


if __name__ == "__main__":
    main()
