#!/usr/bin/env python3
"""
Tests custom or slate parlay legs across 2-, 3-, and 4-leg combinations using
300,000 Monte Carlo trials with exact (Player, Market, Side) matching,
probability-haircut stress testing (-3% and -5%), and split-stake analysis.
"""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

BASE_DIR = Path(__file__).resolve().parent.parent
SIM_DIR = BASE_DIR / "Logs" / "Simulations"

def am_to_dec(o: float) -> float:
    return (o / 100.0 + 1.0) if o > 0 else (100.0 / abs(o) + 1.0)

def dec_to_am(d: float) -> int:
    return round((d - 1.0) * 100) if d >= 2.0 else round(-100.0 / (d - 1.0))

def main() -> None:
    parser = argparse.ArgumentParser(description="Stress-test parlay combinations & profit profiles.")
    parser.add_argument("--date", default="2026-12-12", help="Slate date (YYYY-MM-DD)")
    parser.add_argument("--stake", type=float, default=15.0, help="Total test stake in USD (default: 15.0)")
    parser.add_argument("--sims", type=int, default=300_000, help="Monte Carlo trials (default: 300000)")
    parser.add_argument("--rho", type=float, default=0.05, help="Mild shared-slate correlation factor (default: 0.05)")
    args = parser.parse_args()

    custom_legs = [
        {"Player": "JA MORANT", "Market": "AST", "Side": "UNDER", "Line": 6.5, "Odds": -148, "p": 0.6358},
        {"Player": "CAM SPENCER", "Market": "AST", "Side": "UNDER", "Line": 7.5, "Odds": 101, "p": 0.5478},
        {"Player": "KLAY THOMPSON", "Market": "FG3M", "Side": "UNDER", "Line": 3.5, "Odds": -137, "p": 0.5810},
        {"Player": "BONES HYLAND", "Market": "AST", "Side": "UNDER", "Line": 4.5, "Odds": -114, "p": 0.5582},
    ]

    slate_path = SIM_DIR / f"APEX_SLATE_{args.date}.csv"
    if slate_path.exists():
        sdf = pd.read_csv(slate_path, encoding="utf-8-sig")
        if {"Player", "Market", "Side", "Model_Prob_%"}.issubset(sdf.columns):
            p_map = {
                (str(r["Player"]).strip().upper(), str(r["Market"]).strip().upper(), str(r["Side"]).strip().upper()): float(r["Model_Prob_%"]) / 100.0
                for _, r in sdf.iterrows()
            }
            for lg in custom_legs:
                key = (lg["Player"], lg["Market"], lg["Side"])
                if key in p_map:
                    lg["p"] = p_map[key]

    rng = np.random.default_rng(20261212)
    n_legs_all = len(custom_legs)
    corr = np.full((n_legs_all, n_legs_all), args.rho)
    np.fill_diagonal(corr, 1.0)
    chol = np.linalg.cholesky(corr)
    u_mat = norm.cdf(rng.standard_normal((args.sims, n_legs_all)) @ chol.T)

    results = []
    for r in range(2, n_legs_all + 1):
        for idxs in combinations(range(n_legs_all), r):
            idx_list = list(idxs)
            sub = [custom_legs[i] for i in idx_list]
            dec = float(np.prod([am_to_dec(x["Odds"]) for x in sub]))
            p_ind = float(np.prod([x["p"] for x in sub]))
            p_hc3 = float(np.prod([max(0.05, x["p"] - 0.03) for x in sub]))
            p_hc5 = float(np.prod([max(0.05, x["p"] - 0.05) for x in sub]))

            hit_mask = np.ones(args.sims, dtype=bool)
            for i in idx_list:
                hit_mask &= (u_mat[:, i] < custom_legs[i]["p"])

            p_cor = float(np.mean(hit_mask))
            ev_pct = (p_ind * dec - 1.0) * 100.0
            ev_hc3_pct = (p_hc3 * dec - 1.0) * 100.0
            ev_hc5_pct = (p_hc5 * dec - 1.0) * 100.0
            pnl = np.where(hit_mask, args.stake * (dec - 1.0), -args.stake)
            results.append({
                "Legs": r,
                "Parlay": " + ".join(f"{x['Player']} {x['Market']} U{x['Line']} ({x['Odds']:+d})" for x in sub),
                "Odds": f"{dec_to_am(dec):+d}",
                "Ind_Hit_%": round(p_ind * 100, 2),
                "Sim_Hit_%": round(p_cor * 100, 2),
                "EV_%": round(ev_pct, 2),
                "HC3_EV_%": round(ev_hc3_pct, 2),
                "HC5_EV_%": round(ev_hc5_pct, 2),
                "Mean_PnL_$": round(float(np.mean(pnl)), 2),
                "Payout_$": round(args.stake * dec, 2),
            })

    out = pd.DataFrame(results).sort_values(["HC3_EV_%", "EV_%"], ascending=[False, False])
    out_file = SIM_DIR / f"PARLAY_STRESS_TEST_{args.date}.csv"
    out.to_csv(out_file, index=False, encoding="utf-8-sig")
    print("=" * 118)
    print(f"CORRECTED PARLAY STRESS TEST ({args.date} | Stake: ${args.stake:.2f} | Sims: {args.sims:,} | rho={args.rho})")
    print("=" * 118)
    print(out.to_string(index=False))
    print(f"[+] Saved -> {out_file}")

if __name__ == "__main__":
    main()

def run_split_bankroll_check(stake: float = 15.0, sims: int = 300_000, rho: float = 0.05) -> None:
    rng = np.random.default_rng(99)
    p = np.array([0.6358, 0.5478, 0.5810, 0.5458]) # Morant, Spencer, Klay, Hyland
    dec = np.array([am_to_dec(-148), am_to_dec(101), am_to_dec(-137), am_to_dec(-114)])
    corr = np.full((4, 4), rho)
    np.fill_diagonal(corr, 1.0)
    u = norm.cdf(rng.standard_normal((sims, 4)) @ np.linalg.cholesky(corr).T)
    w = u < p

    # Plan 1: $10 on 2-leg (Morant + Spencer) + $5 on 3-leg (Morant + Spencer + Hyland)
    s1 = stake * (2.0 / 3.0)
    s2 = stake * (1.0 / 3.0)
    pnl_split = (
        np.where(w[:, 0] & w[:, 1], s1 * (dec[0] * dec[1] - 1.0), -s1)
        + np.where(w[:, 0] & w[:, 1] & w[:, 3], s2 * (dec[0] * dec[1] * dec[3] - 1.0), -s2)
    )
    # Plan 2: $15 on single 4-leg parlay
    pnl_all4 = np.where(np.all(w, axis=1), stake * (np.prod(dec) - 1.0), -stake)

    for label, arr in [("Split: 2/3 Top 2-Leg + 1/3 Top 3-Leg", pnl_split), ("All-In: Single 4-Leg Parlay", pnl_all4)]:
        print(
            f"{label:<38} | Mean: ${np.mean(arr):+.2f} | Any Profit: {(arr > 0).mean():5.1%} | "
            f"Full Bust: {(arr <= -stake + 0.01).mean():5.1%} | 95th: ${np.percentile(arr, 95):+.2f}"
        )

if __name__ == "__main__":
    print("-" * 96)
    run_split_bankroll_check(15.0, 300_000, 0.05)
