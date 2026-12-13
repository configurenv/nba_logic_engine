#!/usr/bin/env python3
"""
NBA LOGIC ENGINE -- BUDGET-FREE PERFORMANCE-DRIVEN PARLAY ALIGNER (V3.0)
Reads Logs/Simulations/BOOK_OFFERS_<DATE>.csv (or APEX_SLATE_<DATE>.csv),
aligns performance-backed BUY legs strictly within the same playable sportsbook
(1 leg per game), excludes weak Market:Side pairs (default: AST:UNDER), and
ranks 2-, 3-, and 4-leg combinations purely by calibrated hit probability,
performance margin (Mean_Perf_Z), and haircut-adjusted expected return.
"""
import argparse
from itertools import combinations
import re
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SIM_DIR = BASE_DIR / "Logs" / "Simulations"


def am_to_dec(o: float) -> float:
    return (o / 100.0 + 1.0) if o > 0 else (100.0 / abs(o) + 1.0)


def dec_to_am(d: float) -> int:
    return round((d - 1.0) * 100) if d >= 2.0 else round(-100.0 / (d - 1.0))


def _skey(val) -> str:
    return re.sub(r"[^A-Z0-9]+", "", str(val).upper())


def load_active_injury_blocks() -> set[str]:
    inj_csv = BASE_DIR / "Logs" / "Injury_report.csv"
    blocked = set()
    if not inj_csv.exists():
        return blocked
    idf = pd.read_csv(inj_csv, encoding="utf-8-sig")
    idf.columns = [str(c).strip().upper() for c in idf.columns]
    status_col = next((c for c in ["INJURY_STATUS", "STATUS"] if c in idf.columns), None)
    if "PLAYER_NAME" not in idf.columns:
        return blocked
    for _, row in idf.iterrows():
        st = str(row.get(status_col, "OUT")).upper() if status_col else "OUT"
        if any(k in st for k in ("OUT", "DOUBTFUL", "QUESTIONABLE", "GTD", "DAY-TO-DAY", "SCRATCH")):
            blocked.add(_skey(row["PLAYER_NAME"]))
    return blocked


def main() -> None:
    parser = argparse.ArgumentParser(description="Budget-free same-book performance-driven parlay aligner.")
    parser.add_argument("--date", required=True, help="Slate date (YYYY-MM-DD)")
    parser.add_argument("--boost", type=float, default=0.0, help="Optional profit boost fraction (e.g., 0.25)")
    parser.add_argument("--haircut", type=float, default=0.02, help="Per-leg calibration haircut (default: 0.02)")
    parser.add_argument("--book", type=str, default="", help="Optional single sportsbook filter (e.g., draftkings)")
    parser.add_argument("--exclude-markets", type=str, default="", help="Comma-separated whole markets to exclude")
    parser.add_argument("--exclude-sides", type=str, default="AST:UNDER", help="Comma-separated Market:Side pairs to exclude (default: AST:UNDER)")
    args = parser.parse_args()

    offers_path = SIM_DIR / f"BOOK_OFFERS_{args.date}.csv"
    slate_path = SIM_DIR / f"APEX_SLATE_{args.date}.csv"
    parlay_path = SIM_DIR / f"PARLAY_EV_SELECTIONS_{args.date}.csv"
    src_path = offers_path if offers_path.exists() else (slate_path if slate_path.exists() else parlay_path)
    if not src_path.exists():
        print(f"[!] Missing slate file: {slate_path}")
        return

    df = pd.read_csv(src_path, encoding="utf-8-sig")
    if "Action" in df.columns:
        df = df[df["Action"].astype(str).str.startswith("BUY")].copy()

    excl = {m.strip().upper() for m in args.exclude_markets.split(",") if m.strip()}
    if excl and "Market" in df.columns:
        df = df[~df["Market"].astype(str).str.upper().isin(excl)].copy()

    excl_sides = {tuple(p.strip().upper().split(":", 1)) for p in args.exclude_sides.split(",") if ":" in p}
    if excl_sides and {"Market", "Side"}.issubset(df.columns):
        pair_key = list(zip(df["Market"].astype(str).str.upper(), df["Side"].astype(str).str.upper()))
        df = df[[k not in excl_sides for k in pair_key]].copy()
    excl_tag = ",".join(sorted(excl | {f"{m}:{s}" for m, s in excl_sides})) or "NONE"

    blocked = load_active_injury_blocks()
    if blocked and not df.empty:
        df = df[~df["Player"].apply(_skey).isin(blocked)].copy()

    if args.book and "Book" in df.columns:
        df = df[df["Book"].astype(str).str.lower() == args.book.strip().lower()].copy()

    if df.empty:
        print("[!] No eligible performance-backed BUY selections available after filters.")
        return

    df["Book"] = df["Book"].astype(str).str.lower().str.strip()
    df["p"] = df["Model_Prob_%"] / 100.0
    df["p_hc"] = np.clip(df["p"] - args.haircut, 0.05, 0.95)
    df["dec"] = df["Odds"].apply(am_to_dec)
    if "Perf_Z_Score" not in df.columns:
        df["Perf_Z_Score"] = 0.0
    if "Raw_Model_Prob_%" not in df.columns:
        df["Raw_Model_Prob_%"] = df["Model_Prob_%"]

    rows = []
    for book_name, bgrp in df.groupby("Book", sort=True):
        # Strictly 1 highest-performance/EV leg per matchup within the same sportsbook
        sub_book = (
            bgrp.sort_values(by=["EV_Return", "Perf_Z_Score", "Model_Prob_%"], ascending=[False, False, False])
            .drop_duplicates(subset=["Matchup"], keep="first")
            .reset_index(drop=True)
        )
        if len(sub_book) < 2:
            continue
        for n_legs in range(2, min(5, len(sub_book) + 1)):
            for idxs in combinations(range(len(sub_book)), n_legs):
                sub = sub_book.iloc[list(idxs)]
                p_joint = float(np.prod(sub["p"]))
                p_hc_joint = float(np.prod(sub["p_hc"]))
                raw_dec = float(np.prod(sub["dec"]))
                eff_dec = 1.0 + (raw_dec - 1.0) * (1.0 + args.boost)
                ev_ret = p_joint * eff_dec - 1.0
                hc_ev_ret = p_hc_joint * eff_dec - 1.0
                mean_z = float(sub["Perf_Z_Score"].mean())
                mean_raw_p = float(sub["Raw_Model_Prob_%"].mean())
                label = " + ".join(
                    f"{r['Player']} {r['Market']} {r['Side'][0]}{r['Milestone']}" for _, r in sub.iterrows()
                )
                rows.append({
                    "Book": book_name,
                    "Legs": n_legs,
                    "Parlay_Slip": label,
                    "Eff_Odds": f"{dec_to_am(eff_dec):+d}",
                    "Mean_Raw_P_%": round(mean_raw_p, 1),
                    "Mean_Perf_Z": round(mean_z, 2),
                    "Hit_Prob_%": round(p_joint * 100, 2),
                    "HC_Hit_%": round(p_hc_joint * 100, 2),
                    "EV_Ret_%": round(ev_ret * 100, 2),
                    "HC_EV_Ret_%": round(hc_ev_ret * 100, 2),
                })

    if not rows:
        print("[!] Fewer than 2 cross-game performance-backed BUY legs share a single sportsbook.")
        return

    out_df = pd.DataFrame(rows)
    out_df = out_df[out_df["HC_EV_Ret_%"] > 0.0].sort_values(
        by=["HC_EV_Ret_%", "Mean_Perf_Z", "HC_Hit_%"], ascending=[False, False, False]
    )
    if out_df.empty:
        print("[!] No same-book parlay combinations cleared >0.0% haircut-adjusted EV. Play straights only.")
        return
    out_csv = SIM_DIR / f"OPTIMAL_PARLAYS_{args.date}.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("=" * 108)
    print(
        f"PERFORMANCE-ALIGNED SAME-BOOK PARLAY REPORT ({args.date} | Haircut: -{args.haircut:.1%} | Excluded: {excl_tag})"
    )
    print("=" * 108)
    print(out_df.head(12).to_string(index=False))
    print("-" * 108)
    print(f"[+] Saved {len(out_df)} ranked same-book combinations -> {out_csv}")


if __name__ == "__main__":
    main()
