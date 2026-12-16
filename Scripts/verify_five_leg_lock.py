#!/usr/bin/env python3
"""
SENTINEL-ALPHA -- PRE-LOCK VERIFIER FOR 5-LEG SUPER PARLAY
Zero external API calls. Cross-checks slip legs against APEX_SLATE_<DATE>.csv
and Logs/Injury_report.csv before locking in a parlay ticket.
"""
from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SIM_DIR = BASE_DIR / "Logs" / "Simulations"
INJURY_CSV = BASE_DIR / "Logs" / "Injury_report.csv"

STAT_TO_MKT = {
    "TOTAL POINTS": "PTS",
    "POINTS": "PTS",
    "PTS": "PTS",
    "TOTAL REBOUNDS": "REB",
    "REBOUNDS": "REB",
    "REB": "REB",
    "TOTAL ASSISTS": "AST",
    "ASSISTS": "AST",
    "AST": "AST",
    "3PT MADE": "FG3M",
    "THREES": "FG3M",
    "FG3M": "FG3M",
}


def skey(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    norm_txt = unicodedata.normalize("NFKD", str(val)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Z0-9]+", "", norm_txt.upper())


def parse_american_odds(val: object) -> float | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    m = re.search(r"[+-]?\d+(?:\.\d+)?", str(val).replace(",", ""))
    return float(m.group(0)) if m else None


def american_to_decimal(odds_val: float) -> float:
    return (odds_val / 100.0 + 1.0) if odds_val > 0.0 else (100.0 / abs(odds_val) + 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify 5-leg parlay slip before lock-in.")
    parser.add_argument("--slip", default="five_leg_super_parlay.csv", help="Path to parlay CSV.")
    parser.add_argument("--date", default="2026-12-13", help="Slate date YYYY-MM-DD.")
    parser.add_argument("--stake", type=float, default=10.0, help="Proposed stake in dollars.")
    args = parser.parse_args()

    slip_path = Path(args.slip) if Path(args.slip).is_absolute() else (BASE_DIR / args.slip)
    if not slip_path.exists():
        print(f"[!] Slip file not found: {slip_path}")
        return

    slip = pd.read_csv(slip_path, encoding="utf-8-sig")
    if slip.empty:
        print(f"[!] Slip file is empty: {slip_path}")
        return

    blocked_players: dict[str, str] = {}
    if INJURY_CSV.exists():
        inj = pd.read_csv(INJURY_CSV, encoding="utf-8-sig")
        inj.columns = [str(c).strip().upper() for c in inj.columns]
        st_col = next((c for c in ["INJURY_STATUS", "STATUS"] if c in inj.columns), None)
        if "PLAYER_NAME" in inj.columns and st_col:
            for _, ir in inj.iterrows():
                pk = skey(ir["PLAYER_NAME"])
                st = str(ir[st_col]).strip().upper()
                if pk and any(tok in st for tok in ("OUT", "DOUBTFUL", "QUESTIONABLE", "GTD", "SCRATCH")):
                    blocked_players[pk] = st

    slate_path = SIM_DIR / f"APEX_SLATE_{args.date}.csv"
    slate_map: dict[tuple[str, str, str], pd.Series] = {}
    if slate_path.exists():
        sdf = pd.read_csv(slate_path, encoding="utf-8-sig")
        for _, sr in sdf.iterrows():
            k = (
                skey(sr.get("Player", "")),
                str(sr.get("Market", "")).strip().upper(),
                str(sr.get("Side", "")).strip().upper(),
            )
            slate_map[k] = sr

    print("=" * 100)
    print(f"PRE-LOCK VERIFICATION | Slip: {slip_path.name} | Date: {args.date} | Stake: ${args.stake:.2f}")
    print("=" * 100)

    leg_probs: list[float] = []
    leg_decs: list[float] = []
    for idx, r in slip.iterrows():
        p_raw = str(r.get("player", "")).strip()
        pk = skey(p_raw)
        mkt = STAT_TO_MKT.get(str(r.get("stat_type", "")).strip().upper(), str(r.get("stat_type", "")).strip().upper())
        side = str(r.get("direction", "")).strip().upper()
        line_val = float(r.get("line", np.nan))
        matchup = str(r.get("matchup", "")).strip()
        inj_flag = blocked_players.get(pk, "CLEAR")

        sr = slate_map.get((pk, mkt, side))
        mod_p = float(sr["Model_Prob_%"]) / 100.0 if sr is not None and pd.notna(sr.get("Model_Prob_%")) else np.nan
        nv_p = float(sr["NoVig_Prob_%"]) / 100.0 if sr is not None and pd.notna(sr.get("NoVig_Prob_%")) else np.nan
        act_str = str(sr["Action"]) if sr is not None and pd.notna(sr.get("Action")) else "UNMATCHED"
        s_line = float(sr["Milestone"]) if sr is not None and pd.notna(sr.get("Milestone")) else np.nan

        am_leg = parse_american_odds(r.get("leg_odds"))
        if am_leg is not None and "SGP" not in str(r.get("leg_odds", "")).upper():
            leg_decs.append(american_to_decimal(am_leg))
        if not np.isnan(mod_p):
            leg_probs.append(mod_p)

        print(
            f"Leg {idx + 1}: {p_raw:<18} | {mkt:<4} {side:<5} {line_val:4.1f} (Slate:{s_line:4.1f}) | "
            f"{matchup:<24} | Inj:{inj_flag:<12} | Action:{act_str:<10} | ModP:{mod_p * 100:5.1f}% | NoVig:{nv_p * 100:5.1f}%"
        )

    parlay_am = parse_american_odds(slip["parlay_odds"].iloc[0]) if "parlay_odds" in slip.columns and not slip.empty else None
    if parlay_am is not None:
        p_dec = american_to_decimal(parlay_am)
        print("-" * 100)
        print(f"Listed Parlay Odds: {parlay_am:+.0f} ({p_dec:.2f}x total return -> ${args.stake * p_dec:.2f} on ${args.stake:.2f})")
        if len(leg_probs) == len(slip):
            p_joint = float(np.prod(leg_probs))
            ev_ret = p_joint * p_dec - 1.0
            p_hc2 = float(np.prod(np.clip(np.array(leg_probs) - 0.02, 0.05, 0.95)))
            ev_hc2 = p_hc2 * p_dec - 1.0
            print(f"Matched Model Joint Hit%: {p_joint * 100:.2f}% | Raw EV: {ev_ret * 100:+.1f}% | -2% Haircut EV: {ev_hc2 * 100:+.1f}%")
    if leg_decs and len(leg_decs) < len(slip):
        print(f"Note: SGP legs lack standalone decimal prices in CSV; product of {len(leg_decs)} non-SGP leg decimals = {np.prod(leg_decs):.2f}x.")
    print("=" * 100)


if __name__ == "__main__":
    main()