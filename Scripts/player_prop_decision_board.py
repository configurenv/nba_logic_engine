#!/usr/bin/env python3
"""
NBA LOGIC ENGINE -- PERFORMANCE CONVICTION & OVER/UNDER PLAYER DECISION BOARD
Zero external API calls. Joins APEX_SLATE_<DATE>.csv with QUANTUM_STABILIZED_INTEL.csv
and Team_Opponent_Allowances.csv to surface the strongest OVER and UNDER player
decisions with full supporting performance metrics (MIN_HAT, L5/L10 form, attempt
volume, team share, opponent allowance, Q1 foul-trouble risk, and Conviction Score).
"""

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
OPP_PATH = LOGS_DIR / "Team_Opponent_Allowances.csv"


def _skey(val) -> str:
    if pd.isna(val):
        return ""
    s = unicodedata.normalize("NFKD", str(val)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Z0-9]+", "", s.upper())


def _clip01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate OVER/UNDER performance conviction decision board.")
    parser.add_argument("--date", required=True, help="Slate date (YYYY-MM-DD)")
    parser.add_argument("--top", type=int, default=12, help="Max watchlist candidates per side (default: 12)")
    args = parser.parse_args()

    slate_path = SIM_DIR / f"APEX_SLATE_{args.date}.csv"
    if not slate_path.exists():
        print(f"[!] Missing {slate_path}")
        return

    slate = pd.read_csv(slate_path, encoding="utf-8-sig")
    intel = pd.read_csv(INTEL_PATH, encoding="utf-8-sig") if INTEL_PATH.exists() else pd.DataFrame()
    opp = pd.read_csv(OPP_PATH, encoding="utf-8-sig") if OPP_PATH.exists() else pd.DataFrame()

    intel_map = {}
    if not intel.empty:
        intel.columns = [str(c).strip().upper() for c in intel.columns]
        for _, r in intel.iterrows():
            intel_map[_skey(r.get("PLAYER_NAME", ""))] = r

    opp_map = {}
    if not opp.empty:
        opp.columns = [str(c).strip().upper() for c in opp.columns]
        for _, r in opp.iterrows():
            opp_map[str(r.get("TEAM_ABBREVIATION", "")).strip().upper()] = r

    rows = []
    for _, r in slate.iterrows():
        mkt = str(r.get("Market", "")).upper()
        side = str(r.get("Side", "")).upper()
        pk = _skey(r.get("Player", ""))
        prof = intel_map.get(pk, {})
        opp_r = opp_map.get(str(r.get("Opp", "")).upper(), {})

        raw_p = float(r.get("Raw_Model_Prob_%", r.get("Model_Prob_%", 50.0)))
        perf_z = float(r.get("Perf_Z_Score", 0.0))
        ev_edge = float(r.get("EV_Edge", 0.0))
        min_std = float(prof.get("MIN_STD_10", 4.5)) if isinstance(prof, pd.Series) else 4.5
        ef_rate = float(prof.get("EARLY_FOUL_RATE_PIT", 0.060)) if isinstance(prof, pd.Series) else 0.060

        conv = 100.0 * (
            0.45 * _clip01((raw_p - 50.0) / 25.0)
            + 0.25 * _clip01(perf_z / 0.80)
            + 0.20 * _clip01(ev_edge / 0.08)
            + 0.10 * _clip01((8.0 - min_std) / 5.0)
        )

        l5_val = float(prof.get(f"{mkt}_L5", np.nan)) if isinstance(prof, pd.Series) else np.nan
        l10_val = float(prof.get(f"{mkt}_L10", np.nan)) if isinstance(prof, pd.Series) else np.nan
        opp_col = f"OPP_{mkt}_ALLOWED_PG"
        opp_allow = float(opp_r.get(opp_col, np.nan)) if isinstance(opp_r, pd.Series) else np.nan

        if mkt == "PTS":
            driver = f"FGA10={float(prof.get('FGA_L10', 0)):.1f} | PM={float(prof.get('PTS_PM_PIT', 0)):.2f}" if isinstance(prof, pd.Series) else ""
        elif mkt == "REB":
            driver = f"REBSh={float(prof.get('REB_SHARE_PIT', 0)):.1%} | PM={float(prof.get('REB_PM_PIT', 0)):.2f}" if isinstance(prof, pd.Series) else ""
        elif mkt == "AST":
            driver = f"ASTSh={float(prof.get('AST_SHARE_PIT', 0)):.1%} | PM={float(prof.get('AST_PM_PIT', 0)):.2f}" if isinstance(prof, pd.Series) else ""
        else:
            driver = f"3PA10={float(prof.get('FG3A_L10', 0)):.1f} | 3P%={float(prof.get('FG3_PCT_PIT', 0)):.1%}" if isinstance(prof, pd.Series) else ""

        rows.append({
            "Action": r.get("Action", "PASS"),
            "Conviction": round(conv, 1),
            "Player": r.get("Player", ""),
            "Team": r.get("Team", ""),
            "Opp": r.get("Opp", ""),
            "Market": mkt,
            "Side": side,
            "Book": r.get("Book", ""),
            "Line": r.get("Milestone", np.nan),
            "Odds": r.get("Odds", 0),
            "Proj": r.get("Expected_Target", np.nan),
            "L5": round(l5_val, 1) if pd.notna(l5_val) else np.nan,
            "L10": round(l10_val, 1) if pd.notna(l10_val) else np.nan,
            "MIN_HAT": r.get("MIN_HAT", r.get("MIN_L10", np.nan)),
            "Raw_P%": round(raw_p, 1),
            "Perf_Z": round(perf_z, 2),
            "NoVig%": r.get("NoVig_Prob_%", np.nan),
            "EV_Ret%": round(float(r.get("EV_Return", 0.0)) * 100.0, 2),
            "Opp_Allow": round(opp_allow, 1) if pd.notna(opp_allow) else np.nan,
            "Model_P%": round(float(r.get("Model_Prob_%", 50.0)), 1),
            "Triggers": str(r.get("Triggers", "BASE")),
            "Q1Foul%": round(ef_rate * 100.0, 1),
            "Key_Driver": driver,
        })

    df_out = pd.DataFrame(rows).sort_values(by=["Action", "Conviction", "EV_Ret%"], ascending=[True, False, False])
    out_csv = SIM_DIR / f"DECISION_BOARD_{args.date}.csv"
    df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")

    disp = [
        "Conviction", "Player", "Market", "Side", "Book", "Line", "Odds",
        "Proj", "L5", "L10", "MIN_HAT", "Raw_P%", "Perf_Z", "NoVig%", "EV_Ret%", "Key_Driver"
    ]

    buys = df_out[df_out["Action"].astype(str).str.startswith("BUY")].sort_values(by=["Conviction", "EV_Ret%"], ascending=[False, False])
    print("=" * 136)
    print(f"PLAYER PROP DECISION BOARD ({args.date}) -- ACTIONABLE BUY SIGNALS ({len(buys)} picks)")
    print("=" * 136)
    if not buys.empty:
        print(buys[disp].to_string(index=False))
    else:
        print("  [No BUY picks cleared all calibration + performance gates.]")

    watch = df_out[
        (~df_out["Action"].astype(str).str.startswith("BUY"))
        & (pd.to_numeric(df_out["MIN_HAT"], errors="coerce").fillna(0.0) >= 16.0)
        & (df_out["Model_P%"].between(42.0, 68.0))
        & (~df_out["Triggers"].astype(str).str.contains("MKT_SHOCK_TRAP|GTD", regex=True))
        & (df_out["Raw_P%"] >= 58.0)
        & (df_out["Perf_Z"] >= 0.30)
        & (df_out["EV_Ret%"] > -1.5)
    ].sort_values(by=["Conviction", "Raw_P%"], ascending=[False, False])

    if not watch.empty:
        print("\n" + "-" * 136)
        print(f"HIGH-CONVICTION PERFORMANCE WATCHLIST (Raw_P >= 58%, Perf_Z >= 0.30 -- Monitor for Better Line/Odds)")
        print("-" * 136)
        print(watch[disp].head(args.top).to_string(index=False))
    print(f"\n[+] Saved full decision board -> {out_csv}")


if __name__ == "__main__":
    main()
