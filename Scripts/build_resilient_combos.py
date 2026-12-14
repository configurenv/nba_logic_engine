#!/usr/bin/env python3
"""
NBA LOGIC ENGINE -- SLATE-WIDE 6-SCENARIO STRESS TESTER & RESILIENT COMBO BUILDER (V1.1)
Zero external API calls. Evaluates every BUY and valid Watchlist player on APEX_SLATE_<DATE>.csv
across 6 counterfactual scenarios anchored to the exact 10-book sharp consensus prior:
  1. Baseline (V3.6 Two-Stage MIN_HAT -- exact parity with APEX_SLATE Model_Prob_%)
  2. Pos_Mate_OUT (+12% per-minute rate & team share, +1.5 min)
  3. Overtime_Close (+10% MIN, capped at 44)
  4. Q4_Blowout (-18% MIN)
  5. Q1_Foul_Trouble (-15% MIN)
  6. Fast_Pace (+5.0 OPP_PACE)
"""

import argparse
from itertools import combinations
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from Scripts.run_daily_apex_ev import (
    MARKET_LOGIT_CALIBRATION,
    MARKET_MODEL_WEIGHTS,
    UnifiedApexEngine,
    american_to_decimal,
    apply_logit_calibration,
    interp_quantile_over_prob,
    log_odds_pool,
    sanitize_name,
)

SIM_DIR = BASE_DIR / "Logs" / "Simulations"


def dec_to_am(d: float) -> int:
    return round((d - 1.0) * 100) if d >= 2.0 else round(-100.0 / (d - 1.0))


def recover_prior_side(row: pd.Series, mkt: str) -> float:
    """Uses exported Prior_Prob_% or analytically recovers exact 10-book sharp prior from log_odds_pool."""
    if "Prior_Prob_%" in row.index and pd.notna(row["Prior_Prob_%"]):
        return max(1e-4, min(1.0 - 1e-4, float(row["Prior_Prob_%"]) / 100.0))
    w = MARKET_MODEL_WEIGHTS.get(mkt, 0.18)
    if "Raw_Model_Prob_%" in row.index and pd.notna(row["Raw_Model_Prob_%"]) and 0.0 < w < 0.99:
        pm = max(1e-4, min(1.0 - 1e-4, float(row["Model_Prob_%"]) / 100.0))
        pr = max(1e-4, min(1.0 - 1e-4, float(row["Raw_Model_Prob_%"]) / 100.0))
        l_prior = (math.log(pm / (1.0 - pm)) - w * math.log(pr / (1.0 - pr))) / (1.0 - w)
        return 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, l_prior))))
    return max(1e-4, min(1.0 - 1e-4, float(row["NoVig_Prob_%"]) / 100.0))


def stress_test_player(engine: UnifiedApexEngine, row: pd.Series, slate_date: str) -> dict | None:
    player = str(row["Player"])
    mkt = str(row["Market"]).upper()
    side = str(row["Side"]).upper()
    p_key = sanitize_name(player)
    profile = engine.intel_db.get(p_key)
    if not profile or mkt not in engine.xgb_models:
        return None

    raw_team = str(profile.get("TEAM_ABBR", row["Team"])).strip().upper()
    last_dt = str(profile.get("LAST_GAME_DATE", ""))
    _, is_home, opp_abbr, rest_days, is_b2b, _ = engine._resolve_matchup_context(
        raw_team, str(row["Matchup"]), last_dt, slate_date
    )

    line = float(row["Milestone"])
    prior_side = recover_prior_side(row, mkt)
    prior_over = prior_side if side == "OVER" else (1.0 - prior_side)
    base_vac = max(0.0, engine.team_vacated_min.get(raw_team, 0.0) - engine.player_vac_min_contrib.get(p_key, 0.0))
    base_min = float(row.get("MIN_HAT", profile.get("MIN_L10", 24.0)))
    m_cols = engine.market_feature_cols.get(mkt, engine.feature_cols)
    disp = engine.dispersion_scales.get(mkt, 1.0)
    _mw_raw = pd.to_numeric(row.get("Model_Weight"), errors="coerce")
    w_m = float(_mw_raw) if pd.notna(_mw_raw) else MARKET_MODEL_WEIGHTS.get(mkt, 0.16)

    def _run_one(min_mult: float = 1.0, min_add: float = 0.0, rate_mult: float = 1.0, pace_delta: float = 0.0) -> float:
        prof_mod = dict(profile)
        if abs(rate_mult - 1.0) > 1e-6:
            pm_col = f"{mkt}_PM_PIT"
            prof_mod[pm_col] = float(prof_mod.get(pm_col, 0.20)) * rate_mult
            for sh_col in ("REB_SHARE_PIT", "DREB_SHARE_PIT", "AST_SHARE_PIT", "USG_PCT_STABLE"):
                if sh_col in prof_mod and pd.notna(prof_mod[sh_col]):
                    prof_mod[sh_col] = min(0.45, float(prof_mod[sh_col]) * rate_mult)

        mh = float(np.clip(base_min * min_mult + min_add, 4.0, 44.0))
        orig_pace = engine.team_stats.get(opp_abbr, {}).get("OPP_PACE", 99.0)
        if opp_abbr in engine.team_stats:
            engine.team_stats[opp_abbr]["OPP_PACE"] = orig_pace + pace_delta
        f_row = engine._build_feature_row(
            prof_mod, is_home, opp_abbr, rest_days, is_b2b,
            cols=m_cols, min_hat=mh, team_vac_min=min(96.0, base_vac),
        )
        if opp_abbr in engine.team_stats:
            engine.team_stats[opp_abbr]["OPP_PACE"] = orig_pace

        raw_q = sorted(max(0.0, float(v)) for v in engine.xgb_models[mkt].predict(xgb.DMatrix(np.array([f_row]), feature_names=m_cols))[0])
        q_med = raw_q[2]
        q_vec = sorted(max(0.0, q_med + disp * (v - q_med)) for v in raw_q)
        raw_over = interp_quantile_over_prob(line, engine.quantiles, q_vec, scale_mult=1.0)
        cal_a, cal_b = engine.logit_calibration.get(mkt, MARKET_LOGIT_CALIBRATION.get(mkt, (0.0, 1.0)))
        cal_over = log_odds_pool(apply_logit_calibration(raw_over, cal_a, cal_b), prior_over, weight_model=w_m)
        return cal_over if side == "OVER" else (1.0 - cal_over)

    sc_probs = {
        "Base": _run_one(),
        "PosMate_OUT": _run_one(min_add=1.5, rate_mult=1.12),
        "OT_Close": _run_one(min_mult=1.10),
        "Blowout": _run_one(min_mult=0.82),
        "Q1_Foul": _run_one(min_mult=0.85),
        "Fast_Pace": _run_one(pace_delta=5.0),
    }

    vals = list(sc_probs.values())
    min_p = float(min(vals))
    max_p = float(max(vals))
    spread = (max_p - min_p) * 100.0
    worst_sc = min(sc_probs, key=sc_probs.get)
    grade = "A+" if (min_p >= 0.56 and spread <= 3.5) else ("A" if (min_p >= 0.52 and spread <= 5.0) else ("B" if min_p >= 0.50 else "FRAGILE"))

    return {
        "Action": str(row["Action"]),
        "Grade": grade,
        "Matchup": str(row["Matchup"]),
        "Player": player,
        "Market": mkt,
        "Side": side,
        "Book": str(row["Book"]).lower(),
        "Line": line,
        "Odds": int(float(row["Odds"])),
        "Base_P%": round(sc_probs["Base"] * 100.0, 2),
        "Min_P%": round(min_p * 100.0, 2),
        "Spread": round(spread, 2),
        "Worst_Regime": worst_sc,
        "EV_Ret%": round(float(row["EV_Return"]) * 100.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Slate-wide 6-scenario stress tester & resilient combo builder.")
    parser.add_argument("--date", required=True, help="Slate date YYYY-MM-DD")
    parser.add_argument("--haircut", type=float, default=0.02, help="Per-leg calibration haircut (default: 0.02)")
    parser.add_argument("--include-watchlist", action="store_true", help="Include market-aligned Watchlist players alongside BUY picks")
    parser.add_argument("--same-book", action="store_true", help="Restrict combinations to legs on the exact same sportsbook (uses BOOK_OFFERS)")
    parser.add_argument("--book", type=str, default="", help="Optional single sportsbook filter (e.g., williamhill_us, betmgm, fanduel)")
    parser.add_argument("--max-legs", type=int, default=4, help="Maximum parlay leg count to evaluate (default: 4)")
    args = parser.parse_args()

    slate_path = SIM_DIR / f"APEX_SLATE_{args.date}.csv"
    offers_path = SIM_DIR / f"BOOK_OFFERS_{args.date}.csv"
    if not slate_path.exists():
        print(f"[!] Missing {slate_path}")
        return

    slate = pd.read_csv(slate_path, encoding="utf-8-sig")
    use_same_book = bool(args.same_book or args.book)

    if use_same_book and offers_path.exists():
        cands = pd.read_csv(offers_path, encoding="utf-8-sig")
        if "Model_Weight" not in cands.columns and "Model_Weight" in slate.columns:
            mw_map = slate[["Player", "Market", "Model_Weight"]].drop_duplicates(subset=["Player", "Market"])
            cands = cands.merge(mw_map, on=["Player", "Market"], how="left")
        if args.include_watchlist:
            is_buy_s = slate["Action"].astype(str).str.startswith("BUY")
            prior_col = slate["Prior_Prob_%"] if "Prior_Prob_%" in slate.columns else slate["NoVig_Prob_%"]
            under_ok = (slate["Side"].str.upper() != "UNDER") | (np.minimum(prior_col.fillna(0.0), slate["NoVig_Prob_%"]) >= 50.0)
            is_watch = (
                (~is_buy_s)
                & under_ok
                & (pd.to_numeric(slate.get("MIN_HAT", slate.get("MIN_L10", 0)), errors="coerce").fillna(0) >= 20.0)
                & (slate["Model_Prob_%"].between(48.0, 62.0))
                & (~slate["Triggers"].astype(str).str.contains("MKT_SHOCK_TRAP|GTD", regex=True))
                & (slate.get("Raw_Model_Prob_%", slate["Model_Prob_%"]) >= 60.0)
                & (slate["EV_Return"] >= -0.005)
            )
            watch_df = slate[is_watch].copy()
            if not watch_df.empty:
                cands = pd.concat([cands, watch_df], ignore_index=True)
    else:
        is_buy = slate["Action"].astype(str).str.startswith("BUY")
        if args.include_watchlist:
            prior_col = slate["Prior_Prob_%"] if "Prior_Prob_%" in slate.columns else slate["NoVig_Prob_%"]
            under_ok = (slate["Side"].str.upper() != "UNDER") | (np.minimum(prior_col.fillna(0.0), slate["NoVig_Prob_%"]) >= 50.0)
            is_watch = (
                (~is_buy)
                & under_ok
                & (pd.to_numeric(slate.get("MIN_HAT", slate.get("MIN_L10", 0)), errors="coerce").fillna(0) >= 20.0)
                & (slate["Model_Prob_%"].between(48.0, 62.0))
                & (~slate["Triggers"].astype(str).str.contains("MKT_SHOCK_TRAP|GTD", regex=True))
                & (slate.get("Raw_Model_Prob_%", slate["Model_Prob_%"]) >= 60.0)
                & (slate["EV_Return"] >= -0.005)
            )
            cands = slate[is_buy | is_watch].copy()
        else:
            cands = slate[is_buy].copy()

    if args.book:
        cands = cands[cands["Book"].astype(str).str.lower() == args.book.strip().lower()].copy()

    cands = cands[~((cands["Market"].str.upper() == "AST") & (cands["Side"].str.upper() == "UNDER"))].copy()
    if cands.empty:
        print("[!] No eligible candidates found.")
        return

    engine = UnifiedApexEngine()
    engine.load_dependencies(args.date)

    stressed = []
    for _, r in cands.iterrows():
        res = stress_test_player(engine, r, args.date)
        if res:
            stressed.append(res)

    sdf = pd.DataFrame(stressed)
    sdf["_is_buy"] = sdf["Action"].astype(str).str.startswith("BUY").astype(int)
    sdf = sdf.sort_values(by=["_is_buy", "Min_P%", "EV_Ret%"], ascending=[False, False, False])

    print("=" * 116)
    print(f"1. SLATE-WIDE 6-SCENARIO RESILIENCE AUDIT ({args.date} | {len(sdf)} offers | Sharp Consensus Prior)")
    print("=" * 116)
    pcols = ["Action", "Grade", "Player", "Market", "Side", "Book", "Line", "Odds", "Base_P%", "Min_P%", "Spread", "Worst_Regime", "EV_Ret%"]
    print(sdf[pcols].to_string(index=False))
    legs_csv = SIM_DIR / f"RESILIENT_LEGS_{args.date}.csv"
    sdf[pcols].to_csv(legs_csv, index=False, encoding="utf-8-sig")
    print(f"[+] Saved per-leg resilience table -> {legs_csv}")

    grade_ok = sdf[sdf["Grade"].isin(["A+", "A", "B"])].copy()
    book_pools = (
        [
            g.sort_values(by=["_is_buy", "EV_Ret%", "Min_P%"], ascending=[False, False, False])
            .drop_duplicates(subset=["Matchup"], keep="first")
            .reset_index(drop=True)
            for _, g in grade_ok.groupby("Book", sort=True)
        ]
        if use_same_book
        else [
            grade_ok.sort_values(by=["_is_buy", "EV_Ret%", "Min_P%"], ascending=[False, False, False])
            .drop_duplicates(subset=["Matchup"], keep="first")
            .reset_index(drop=True)
        ]
    )

    combo_rows = []
    max_l = max(2, min(4, int(args.max_legs)))
    for pool in book_pools:
        for n_legs in range(2, min(max_l, len(pool)) + 1):
            for idxs in combinations(range(len(pool)), n_legs):
                sub = pool.iloc[list(idxs)]
                p_base = float(np.prod(sub["Base_P%"].values / 100.0))
                p_worst = float(np.prod(sub["Min_P%"].values / 100.0))
                p_hc = float(np.prod(np.clip((sub["Base_P%"].values / 100.0) - args.haircut, 0.05, 0.95)))
                dec = float(np.prod([american_to_decimal(o) for o in sub["Odds"].values]))
                all_buy = int((sub["_is_buy"] == 1).all())
                combo_rows.append({
                    "Tier": "BUY_ONLY" if all_buy else "WATCH_MIX",
                    "Legs": n_legs,
                    "Books": "/".join(sorted(sub["Book"].unique())),
                    "Combo_Slip": " + ".join(f"{r['Player']} {r['Market']} {r['Side'][0]}{r['Line']}" for _, r in sub.iterrows()),
                    "Odds": f"{dec_to_am(dec):+d}",
                    "Base_Hit%": round(p_base * 100.0, 2),
                    "Worst_Hit%": round(p_worst * 100.0, 2),
                    "Base_EV%": round((p_base * dec - 1.0) * 100.0, 2),
                    "Worst_EV%": round((p_worst * dec - 1.0) * 100.0, 2),
                    "HC_EV%": round((p_hc * dec - 1.0) * 100.0, 2),
                    "Max_Spread": round(float(sub["Spread"].max()), 2),
                })

    print("\n" + "=" * 124)
    print(f"2. HIGHEST-RESILIENCE CROSS-GAME COMBINATIONS (BUY_ONLY First | Ranked by Worst-Case EV & Haircut -{args.haircut:.1%} EV)")
    print("=" * 124)
    if combo_rows:
        cdf = pd.DataFrame(combo_rows)
        cdf["_tier_rank"] = (cdf["Tier"] == "BUY_ONLY").astype(int)
        cdf = cdf.sort_values(by=["_tier_rank", "Worst_EV%", "HC_EV%"], ascending=[False, False, False]).drop(columns=["_tier_rank"])
        print(cdf.head(12).to_string(index=False))
        out_csv = SIM_DIR / f"RESILIENT_COMBOS_{args.date}.csv"
        cdf.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"[+] Saved resilient combinations -> {out_csv}")
    else:
        print("  [No cross-game combinations met Grade A+/A/B criteria.]")
    print("=" * 124)


if __name__ == "__main__":
    main()
