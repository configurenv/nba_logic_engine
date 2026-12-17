#!/usr/bin/env python3
"""
NBA LOGIC ENGINE -- PLAYER EXPECTED-OUTPUT ACCURACY AUDIT & GAME-DAY OVERVIEW (V1.0)
Zero external API calls. Read-only over local workspace CSVs.

Outputs:
  1. Simulated EV Validity Check: Realized Hit% & Flat-1u ROI by Simulated EV_Return bucket
  2. Player-Level Historical Accuracy Audit (GRADED_SLATE_*.csv + WALKFORWARD_OU_REPORT.csv):
     Right vs Wrong counts, Hit%, MAE, Bias (Actual - Expected), and Realized PnL
  3. Separate Player Expected-Output Overview for --date YYYY-MM-DD:
     Player-by-player projected MIN_HAT, Expected PTS/REB/AST/FG3M, L5/L10 backing stats,
     best simulated EV prop, and historical engine accuracy trust tier
Exports:
  - Logs/Simulations/PLAYER_ACCURACY_AUDIT.csv
  - Logs/Simulations/PLAYER_GAME_OVERVIEW_<DATE>.csv
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = BASE_DIR / "Logs"
SIM_DIR = LOGS_DIR / "Simulations"
INTEL_PATH = LOGS_DIR / "QUANTUM_STABILIZED_INTEL.csv"
WF_PATH = SIM_DIR / "WALKFORWARD_OU_REPORT.csv"


def skey(val: object) -> str:
    if pd.isna(val):
        return ""
    ascii_s = unicodedata.normalize("NFKD", str(val)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Z0-9]+", "", ascii_s.upper().strip())


def load_graded_history() -> pd.DataFrame:
    frames = []
    for p in sorted(SIM_DIR.glob("GRADED_SLATE_*.csv")):
        try:
            df = pd.read_csv(p, encoding="utf-8-sig")
            if not df.empty and {"Player", "Market", "Expected_Target", "Actual", "Won"}.issubset(df.columns):
                df["Slate_File"] = p.name
                frames.append(df)
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["P_KEY"] = out["Player"].apply(skey)
    for col in ("Expected_Target", "Actual", "Won", "PnL_1u", "EV_Return", "Model_Prob_%", "Brier"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out["Err_AE"] = out["Actual"] - out["Expected_Target"]
    out["Abs_Err"] = out["Err_AE"].abs()
    return out


def load_walkforward_player_stats() -> pd.DataFrame:
    if not WF_PATH.exists():
        return pd.DataFrame()
    wf = pd.read_csv(WF_PATH, encoding="utf-8-sig")
    if wf.empty or not {"Player", "Won", "Actual", "Exp_Target"}.issubset(wf.columns):
        return pd.DataFrame()
    wf["P_KEY"] = wf["Player"].apply(skey)
    wf["Abs_Err"] = (pd.to_numeric(wf["Actual"], errors="coerce") - pd.to_numeric(wf["Exp_Target"], errors="coerce")).abs()
    agg = (
        wf.groupby("P_KEY", as_index=False)
        .agg(
            WF_N=("Won", "count"),
            WF_Right=("Won", "sum"),
            WF_Acc_Pct=("Won", lambda s: round(float(s.mean()) * 100.0, 1)),
            WF_MAE=("Abs_Err", lambda s: round(float(s.mean()), 2)),
        )
    )
    return agg


def print_ev_validity_audit(graded: pd.DataFrame) -> None:
    print("=" * 104)
    print("1. SIMULATED EV VALIDITY CHECK -- IS POSITIVE EXPECTED VALUE ACTUALLY WORTH IT? (ALL GRADED SLATES)")
    print("=" * 104)
    if graded.empty or "EV_Return" not in graded.columns:
        print("[!] No graded EV_Return history found.")
        return
    dec = graded[graded["Won"].notna() & graded["EV_Return"].notna()].copy()
    dec["EV_Bucket"] = pd.cut(
        dec["EV_Return"] * 100.0,
        bins=[-999.0, 0.0, 2.0, 4.0, 999.0],
        labels=["<0% (Neg EV)", "0-2% (Low EV)", "2-4% (BUY Zone)", "4%+ (High EV)"],
    )
    tbl = dec.groupby("EV_Bucket", observed=True).agg(
        Lines=("Won", "count"),
        Right=("Won", "sum"),
        Wrong=("Won", lambda s: int((s == 0.0).sum())),
        Hit_Pct=("Won", lambda s: round(float(s.mean()) * 100.0, 1)),
        Avg_Sim_EV_Pct=("EV_Return", lambda s: round(float(s.mean()) * 100.0, 2)),
        Realized_PnL_1u=("PnL_1u", lambda s: round(float(s.sum()), 2)),
        Realized_ROI_Pct=("PnL_1u", lambda s: round(float(s.mean()) * 100.0, 1)),
    )
    print(tbl.to_string())


def build_player_accuracy_audit(graded: pd.DataFrame, wf_agg: pd.DataFrame, top_n: int) -> pd.DataFrame:
    print("\n" + "=" * 104)
    print("2. HISTORICAL PLAYER SIMULATION ACCURACY AUDIT (RIGHT vs WRONG CALLS, MAE & BIAS)")
    print("=" * 104)
    if graded.empty:
        print("[!] No GRADED_SLATE_*.csv files found.")
        return pd.DataFrame()
    dec = graded[graded["Won"].notna()].copy()
    p_agg = (
        dec.groupby("P_KEY", as_index=False)
        .agg(
            Player=("Player", "last"),
            Graded_N=("Won", "count"),
            Right=("Won", lambda s: int(s.sum())),
            Wrong=("Won", lambda s: int((s == 0.0).sum())),
            Hit_Pct=("Won", lambda s: round(float(s.mean()) * 100.0, 1)),
            MAE=("Abs_Err", lambda s: round(float(s.mean()), 2)),
            Bias_AE=("Err_AE", lambda s: round(float(s.mean()), 2)),
            PnL_1u=("PnL_1u", lambda s: round(float(s.sum()), 2)),
        )
    )
    if not wf_agg.empty:
        p_agg = p_agg.merge(wf_agg, on="P_KEY", how="outer")
        p_agg["Player"] = p_agg["Player"].fillna(p_agg["P_KEY"])
    for c in ("Graded_N", "Right", "Wrong", "WF_N", "WF_Right"):
        if c in p_agg.columns:
            p_agg[c] = p_agg[c].fillna(0).astype(int)

    def _trust_tier(r: pd.Series) -> str:
        wf_n = int(r.get("WF_N", 0))
        wf_acc = float(r.get("WF_Acc_Pct", 0.0)) if pd.notna(r.get("WF_Acc_Pct")) else 0.0
        g_n = int(r.get("Graded_N", 0))
        g_acc = float(r.get("Hit_Pct", 0.0)) if pd.notna(r.get("Hit_Pct")) else 0.0
        if wf_n >= 15 and wf_acc >= 62.0 and (g_n < 4 or g_acc >= 50.0):
            return "HIGH"
        if wf_n >= 10 and wf_acc >= 55.0:
            return "MED"
        if wf_n >= 10 and wf_acc < 50.0:
            return "LOW"
        return "NEW"

    p_agg["Trust"] = p_agg.apply(_trust_tier, axis=1)
    out_csv = SIM_DIR / "PLAYER_ACCURACY_AUDIT.csv"
    p_agg.sort_values(["Graded_N", "Hit_Pct"], ascending=[False, False]).to_csv(out_csv, index=False, encoding="utf-8-sig")

    valid = p_agg[p_agg["Graded_N"] >= 6].copy()
    cols = [c for c in ["Player", "Graded_N", "Right", "Wrong", "Hit_Pct", "MAE", "Bias_AE", "PnL_1u", "WF_N", "WF_Acc_Pct", "Trust"] if c in valid.columns]
    print(f"--- Top {top_n} Most Accurate Players (Graded_N >= 6) ---")
    print(valid.sort_values(["Hit_Pct", "Graded_N"], ascending=[False, False])[cols].head(top_n).to_string(index=False))
    print(f"\n--- Bottom {top_n} Least Accurate Players (Graded_N >= 6 -- Review/Fade) ---")
    print(valid.sort_values(["Hit_Pct", "MAE"], ascending=[True, False])[cols].head(top_n).to_string(index=False))
    print(f"\n[+] Saved full player accuracy audit ({len(p_agg)} players) -> {out_csv}")
    return p_agg


def build_gameday_player_overview(slate_date: str, p_audit: pd.DataFrame, top_n: int) -> None:
    slate_path = SIM_DIR / f"APEX_SLATE_{slate_date}.csv"
    print("\n" + "=" * 124)
    print(f"3. GAME-DAY PLAYER EXPECTED-OUTPUT & VALUE OVERVIEW ({slate_date})")
    print("=" * 124)
    if not slate_path.exists():
        print(f"[!] Missing {slate_path}")
        return

    df = pd.read_csv(slate_path, encoding="utf-8-sig")
    df["P_KEY"] = df["Player"].apply(skey)
    intel = pd.read_csv(INTEL_PATH, encoding="utf-8-sig") if INTEL_PATH.exists() else pd.DataFrame()
    intel_map = {}
    if not intel.empty:
        intel.columns = [str(c).strip().upper() for c in intel.columns]
        for _, r in intel.iterrows():
            intel_map[skey(r.get("PLAYER_NAME", ""))] = r

    audit_map = {r["P_KEY"]: r for _, r in p_audit.iterrows()} if not p_audit.empty else {}

    rows = []
    for pk, grp in df.groupby("P_KEY", sort=False):
        best = grp.sort_values(["EV_Return", "Model_Prob_%"], ascending=[False, False]).iloc[0]
        exp_by_mkt = {r["Market"]: float(r["Expected_Target"]) for _, r in grp.iterrows()}
        prof = intel_map.get(pk, {})
        aud = audit_map.get(pk, {})
        bm = str(best["Market"])
        l5_val = prof.get(f"{bm}_L5", np.nan) if len(prof) else np.nan
        l10_val = prof.get(f"{bm}_L10", np.nan) if len(prof) else np.nan
        rows.append({
            "Player": best["Player"],
            "Team": best["Team"],
            "Opp": best["Opp"],
            "MIN_HAT": round(float(best["MIN_HAT"]), 1),
            "Exp_PTS": round(exp_by_mkt["PTS"], 1) if "PTS" in exp_by_mkt else np.nan,
            "Exp_REB": round(exp_by_mkt["REB"], 1) if "REB" in exp_by_mkt else np.nan,
            "Exp_AST": round(exp_by_mkt["AST"], 1) if "AST" in exp_by_mkt else np.nan,
            "Exp_3PM": round(exp_by_mkt["FG3M"], 1) if "FG3M" in exp_by_mkt else np.nan,
            "Best_Prop": f"{bm} {best['Side']} {best['Milestone']}",
            "L5_L10": f"{l5_val:.1f}/{l10_val:.1f}" if pd.notna(l5_val) and pd.notna(l10_val) else "--",
            "Mod_P%": round(float(best["Model_Prob_%"]), 1),
            "EV_Ret%": round(float(best["EV_Return"]) * 100.0, 2),
            "Action": best["Action"],
            "Hist_Rec": f"{int(aud.get('Right', 0))}-{int(aud.get('Wrong', 0))}" if len(aud) and int(aud.get("Graded_N", 0)) > 0 else "0-0",
            "WF_Acc%": aud.get("WF_Acc_Pct", np.nan) if len(aud) else np.nan,
            "Trust": aud.get("Trust", "NEW") if len(aud) else "NEW",
        })

    ov = pd.DataFrame(rows).sort_values(["EV_Ret%", "Mod_P%"], ascending=[False, False])
    out_csv = SIM_DIR / f"PLAYER_GAME_OVERVIEW_{slate_date}.csv"
    ov.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print(f"--- Top {top_n} Players by Best Simulated Expected Value ({len(ov)} total players on slate) ---")
    print(ov.head(top_n).to_string(index=False))

    top_scorers = ov.dropna(subset=["Exp_PTS"]).sort_values("Exp_PTS", ascending=False).head(top_n)
    print(f"\n--- Top {top_n} Players Expected to Perform Highest (Ranked by Projected PTS) ---")
    print(top_scorers.to_string(index=False))
    print(f"\n[+] Saved full game-day player overview -> {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Player Expected-Output Accuracy Audit & Game-Day Overview")
    parser.add_argument("--date", required=True, help="Target slate date (YYYY-MM-DD).")
    parser.add_argument("--top", type=int, default=15, help="Rows to display per table (default: 15).")
    args = parser.parse_args()

    graded = load_graded_history()
    wf_agg = load_walkforward_player_stats()
    print_ev_validity_audit(graded)
    p_audit = build_player_accuracy_audit(graded, wf_agg, top_n=args.top)
    build_gameday_player_overview(args.date, p_audit, top_n=args.top)


if __name__ == "__main__":
    main()
