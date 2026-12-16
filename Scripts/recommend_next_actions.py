#!/usr/bin/env python3
"""
SENTINEL-ALPHA -- DATA-DRIVEN RECOMMENDATION RANKER
Reads existing Logs/Simulations/*.csv artifacts (zero external API calls) and ranks
calibration/pipeline actions alongside top haircut-resilient combinations.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SIM_DIR = BASE_DIR / "Logs" / "Simulations"


def summarize_trigger_drags(min_n: int = 8) -> pd.DataFrame:
    files = sorted(SIM_DIR.glob("GRADED_SLATE_*.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in files], ignore_index=True)
    valid = df.dropna(subset=["Model_Prob_%", "Won", "Brier"]).copy()
    valid["_p"] = np.clip(pd.to_numeric(valid["Model_Prob_%"], errors="coerce") / 100.0, 1e-6, 1.0 - 1e-6)
    valid["_y"] = pd.to_numeric(valid["Won"], errors="coerce")
    valid["_brier"] = pd.to_numeric(valid["Brier"], errors="coerce")
    valid = valid.dropna(subset=["_p", "_y", "_brier"])

    rows = []
    for _, r in valid.iterrows():
        raw_t = str(r.get("Triggers", "BASE")) if pd.notna(r.get("Triggers")) else "BASE"
        tokens = [t.strip() for t in raw_t.replace("|", ",").split(",") if t.strip()] or ["BASE"]
        for tok in tokens:
            rows.append((tok, float(r["_p"]), float(r["_y"]), float(r["_brier"])))

    tdf = pd.DataFrame(rows, columns=["Trigger", "p", "y", "brier"])
    summary = []
    for trig, grp in tdf.groupby("Trigger"):
        n = len(grp)
        if n < min_n:
            continue
        summary.append({
            "Trigger": trig,
            "N": n,
            "Hit%": round(float(grp["y"].mean()) * 100.0, 1),
            "Brier": round(float(grp["brier"].mean()), 4),
            "Bias(p-y)": round(float((grp["p"] - grp["y"]).mean()), 4),
        })
    if not summary:
        return pd.DataFrame()
    return pd.DataFrame(summary).sort_values(by=["Brier", "Bias(p-y)"], ascending=[False, False])


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate data-backed recommendations from local simulation CSVs.")
    parser.add_argument("--date", default="2026-12-13", help="Target slate date YYYY-MM-DD.")
    parser.add_argument("--min-hc-ev", type=float, default=1.0, help="Minimum -2%% haircut EV%% for combo shortlist.")
    args = parser.parse_args()

    print("=" * 104)
    print(f"SENTINEL-ALPHA RECOMMENDATIONS ({args.date})")
    print("=" * 104)

    trig_df = summarize_trigger_drags(min_n=8)
    if not trig_df.empty:
        print("\n[1] Highest-Brier / Highest-Bias Triggers Across Graded Slates (N >= 8):")
        print(trig_df.head(8).to_string(index=False))

    res_path = SIM_DIR / f"RESILIENT_COMBOS_{args.date}.csv"
    if res_path.exists():
        rdf = pd.read_csv(res_path, encoding="utf-8-sig")
        if "HC_EV%" in rdf.columns:
            good = rdf[pd.to_numeric(rdf["HC_EV%"], errors="coerce") >= args.min_hc_ev].copy()
            print(f"\n[2] Top Resilient Combos with HC_EV% >= +{args.min_hc_ev:.1f}% ({res_path.name}):")
            cols = [c for c in ["Tier", "Legs", "Books", "Combo_Slip", "Odds", "Base_Hit%", "Worst_Hit%", "HC_EV%"] if c in good.columns]
            print(good[cols].head(6).to_string(index=False))

    print("\n[3] Priority Engineering Sequence:")
    print("  A. Lock 2-leg or 3-leg BUY combos (excluding AST:UNDER) with a small discretionary stake; keep core unit size on straight BUYs.")
    print("  B. Re-run ./nbanv/bin/python process/train_prop_models.py so saved quantile brains match the latest trainer.")
    print("  C. Archive pre-tipoff odds snapshots via ./nbanv/bin/python ingestion/archive_market_snapshot.py --mode props to expand valid CLV.")
    print("  D. Review F09_VAC and TOT multipliers in Scripts/run_daily_apex_ev.py against out-of-sample Brier before increasing boost weights.")
    print("=" * 104)


if __name__ == "__main__":
    main()