#!/usr/bin/env python3
"""
NBA LOGIC ENGINE -- PLAY-BY-PLAY REGIME & COUNTERFACTUAL SCENARIO SIMULATOR (V1.0)
Zero external API calls. Combines:
  1. Historical Play-by-Play regime hit rates (Clean vs Q1 Foul Trouble vs Q4 Blowout
     vs Teammate-Absent games) from Forensic_Game_Logs.csv + PBP_GAME_FEATURES.csv.
  2. V3.6 Two-Stage (MIN_HAT + 5-Quantile XGBoost) counterfactual stress tests:
     Baseline, Teammate OUT (+Vacated Min), Blowout (-18% MIN), Early Foul Trouble (-15% MIN),
     Fast Pace (+4.5 OPP_PACE), and 25,000-trial PBP Regime-Mixture Monte Carlo.
"""

import argparse
import json
import re
import sys
import unicodedata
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
    apply_logit_calibration,
    interp_quantile_over_prob,
    log_odds_pool,
    sanitize_name,
)

LOGS_DIR = BASE_DIR / "Logs"
SIM_DIR = LOGS_DIR / "Simulations"
GAME_LOGS_PATH = LOGS_DIR / "Forensic_Game_Logs.csv"
PBP_GAME_PATH = LOGS_DIR / "PBP_GAME_FEATURES.csv"


def _norm(val) -> str:
    if pd.isna(val):
        return ""
    s = unicodedata.normalize("NFKD", str(val)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Z0-9]+", "", s.upper())


def analyze_historical_pbp_regimes(
    player_key: str,
    market: str,
    line: float,
    teammate_off_key: str = "",
) -> dict:
    """Computes empirical OVER/UNDER hit rates from past game logs joined with PBP_GAME_FEATURES.csv."""
    out = {"pi_foul": 0.06, "pi_blow": 0.15, "foul_min_mult": 0.85, "blow_min_mult": 0.82}
    if not GAME_LOGS_PATH.exists():
        print("[!] Missing Forensic_Game_Logs.csv; skipping historical PBP breakdown.")
        return out

    logs = pd.read_csv(GAME_LOGS_PATH, encoding="utf-8-sig", low_memory=False)
    logs.columns = [str(c).strip().upper() for c in logs.columns]
    name_col = "PLAYER_NAME_CLEAN" if "PLAYER_NAME_CLEAN" in logs.columns else "PLAYER_NAME"
    logs["P_SKEY"] = logs[name_col].apply(_norm)
    logs["GAME_DATE_ISO"] = pd.to_datetime(logs["GAME_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    logs["GAME_ID"] = logs["GAME_ID"].astype(str).str.strip().str.zfill(10)

    p_logs = logs[logs["P_SKEY"] == player_key].copy()
    if p_logs.empty:
        print(f"[!] No historical game logs found for {player_key}.")
        return out

    if PBP_GAME_PATH.exists():
        pbp = pd.read_csv(PBP_GAME_PATH, encoding="utf-8-sig", low_memory=False)
        pbp.columns = [str(c).strip().upper() for c in pbp.columns]
        pbp["P_SKEY"] = pbp["PLAYER_NAME"].apply(_norm)
        pbp["GAME_DATE_ISO"] = pd.to_datetime(pbp["GAME_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
        keep = [c for c in ["GAME_DATE_ISO", "P_SKEY", "PBP_OBS", "EARLY_FOUL_TROUBLE", "GARBAGE_FGA", "Q4_SHOTS", "TOT_SHOTS"] if c in pbp.columns]
        p_logs = p_logs.merge(pbp[keep].drop_duplicates(["GAME_DATE_ISO", "P_SKEY"]), on=["GAME_DATE_ISO", "P_SKEY"], how="left")

    for col in ["MIN", market, "PBP_OBS", "EARLY_FOUL_TROUBLE", "GARBAGE_FGA"]:
        if col not in p_logs.columns:
            p_logs[col] = 0.0
        else:
            p_logs[col] = pd.to_numeric(p_logs[col], errors="coerce").fillna(0.0)

    p_logs["HIT_OVER"] = (p_logs[market] > line).astype(float)
    pbp_obs = p_logs[p_logs["PBP_OBS"] == 1.0]

    # Empirical Bayes regime probabilities
    n_pbp = float(len(pbp_obs))
    n_foul = float((pbp_obs["EARLY_FOUL_TROUBLE"] >= 1.0).sum()) if n_pbp > 0 else 0.0
    n_blow = float((pbp_obs["GARBAGE_FGA"] > 0.0).sum()) if n_pbp > 0 else 0.0
    out["pi_foul"] = (n_foul + 10.0 * 0.06) / (n_pbp + 10.0)
    out["pi_blow"] = (n_blow + 10.0 * 0.15) / (n_pbp + 10.0)

    clean_pbp = pbp_obs[(pbp_obs["EARLY_FOUL_TROUBLE"] == 0.0) & (pbp_obs["GARBAGE_FGA"] == 0.0)]
    foul_pbp = pbp_obs[pbp_obs["EARLY_FOUL_TROUBLE"] >= 1.0]
    blow_pbp = pbp_obs[pbp_obs["GARBAGE_FGA"] > 0.0]

    if len(clean_pbp) >= 3 and len(foul_pbp) >= 1 and clean_pbp["MIN"].mean() > 5.0:
        out["foul_min_mult"] = float(np.clip(foul_pbp["MIN"].mean() / clean_pbp["MIN"].mean(), 0.70, 0.96))
    if len(clean_pbp) >= 3 and len(blow_pbp) >= 1 and clean_pbp["MIN"].mean() > 5.0:
        out["blow_min_mult"] = float(np.clip(blow_pbp["MIN"].mean() / clean_pbp["MIN"].mean(), 0.72, 0.96))

    print("\n" + "=" * 92)
    print(f"1. HISTORICAL PLAY-BY-PLAY REGIME HIT RATES ({market} vs Line {line})")
    print("=" * 92)
    rows = []
    regimes = [
        ("All Season Games", p_logs),
        ("PBP Clean Games (No Q1 Foul / No Blowout)", clean_pbp),
        ("PBP Q1 Foul Trouble (>=2 Q1 Fouls)", foul_pbp),
        ("PBP Q4 Blowout / Garbage Time", blow_pbp),
    ]

    if teammate_off_key:
        tm_games = set(logs[logs["P_SKEY"] == teammate_off_key]["GAME_ID"].unique())
        with_tm = p_logs[p_logs["GAME_ID"].isin(tm_games)]
        without_tm = p_logs[~p_logs["GAME_ID"].isin(tm_games)]
        regimes.append((f"With Teammate ON Roster ({teammate_off_key})", with_tm))
        regimes.append((f"With Teammate OUT ({teammate_off_key})", without_tm))

    for label, sub in regimes:
        if sub.empty:
            rows.append({"Regime": label, "GP": 0, "Avg_MIN": "-", f"Avg_{market}": "-", "Over_%": "-", "Under_%": "-"})
        else:
            ov = float(sub["HIT_OVER"].mean() * 100.0)
            rows.append({
                "Regime": label,
                "GP": len(sub),
                "Avg_MIN": f"{sub['MIN'].mean():.1f}",
                f"Avg_{market}": f"{sub[market].mean():.2f}",
                "Over_%": f"{ov:.1f}%",
                "Under_%": f"{100.0 - ov:.1f}%",
            })
    print(pd.DataFrame(rows).to_string(index=False))
    return out


def run_counterfactual_scenarios(
    slate_date: str,
    player_query: str,
    market: str,
    line_override: float | None,
    teammate_off: str,
    extra_vac_min: float,
    sims: int,
) -> None:
    slate_path = SIM_DIR / f"APEX_SLATE_{slate_date}.csv"
    if not slate_path.exists():
        slates = sorted(SIM_DIR.glob("APEX_SLATE_*.csv"))
        if not slates:
            print("[!] No APEX_SLATE_*.csv found in Logs/Simulations/.")
            return
        slate_path = slates[-1]
        slate_date = slate_path.stem.replace("APEX_SLATE_", "")

    slate = pd.read_csv(slate_path, encoding="utf-8-sig")
    q_key = _norm(player_query)
    mkt = market.upper().strip()

    matches = slate[(slate["Player"].apply(_norm).str.contains(q_key, na=False)) & (slate["Market"].str.upper() == mkt)]
    if matches.empty:
        print(f"[!] Player '{player_query}' ({mkt}) not found on {slate_path.name}.")
        return
    row = matches.iloc[0]
    player_name = str(row["Player"])
    p_key = sanitize_name(player_name)
    line = float(line_override) if line_override is not None else float(row["Milestone"])
    side_curr = str(row["Side"]).upper()
    import math as _math
    def _recover_prior_side(r_obj, m_key: str) -> float:
        if "Prior_Prob_%" in r_obj and pd.notna(r_obj["Prior_Prob_%"]):
            return max(1e-4, min(1.0 - 1e-4, float(r_obj["Prior_Prob_%"]) / 100.0))
        w = MARKET_MODEL_WEIGHTS.get(m_key, 0.18)
        if "Raw_Model_Prob_%" in r_obj and pd.notna(r_obj["Raw_Model_Prob_%"]) and 0.0 < w < 0.99:
            pm = max(1e-4, min(1.0 - 1e-4, float(r_obj["Model_Prob_%"]) / 100.0))
            pr = max(1e-4, min(1.0 - 1e-4, float(r_obj["Raw_Model_Prob_%"]) / 100.0))
            l_prior = (_math.log(pm / (1.0 - pm)) - w * _math.log(pr / (1.0 - pr))) / (1.0 - w)
            return 1.0 / (1.0 + _math.exp(-max(-10.0, min(10.0, l_prior))))
        return max(1e-4, min(1.0 - 1e-4, float(r_obj["NoVig_Prob_%"]) / 100.0))

    novig_side = _recover_prior_side(row, mkt)
    novig_over = novig_side if side_curr == "OVER" else (1.0 - novig_side)

    print("=" * 92)
    print(f"PBP & V3.6 COUNTERFACTUAL SCENARIO SIMULATOR | {player_name} ({row['Team']} vs {row['Opp']}) | {mkt} {line}")
    print("=" * 92)

    tm_off_key = _norm(teammate_off) if teammate_off else ""
    hist_ctx = analyze_historical_pbp_regimes(p_key, mkt, line, teammate_off_key=tm_off_key)

    # Mount V3.6 Two-Stage Engine
    engine = UnifiedApexEngine()
    engine.load_dependencies(slate_date)
    profile = engine.intel_db.get(p_key)
    if not profile:
        print(f"[!] Profile missing in QUANTUM_STABILIZED_INTEL.csv for {player_name}")
        return

    raw_team = str(profile.get("TEAM_ABBR", row["Team"])).strip().upper()
    last_dt = str(profile.get("LAST_GAME_DATE", ""))
    _, is_home, opp_abbr, rest_days, is_b2b, _ = engine._resolve_matchup_context(
        raw_team, str(row["Matchup"]), last_dt, slate_date
    )

    base_vac = max(0.0, engine.team_vacated_min.get(raw_team, 0.0) - engine.player_vac_min_contrib.get(p_key, 0.0))
    tm_min_add = extra_vac_min
    if tm_off_key and tm_off_key in engine.intel_db:
        tm_prof = engine.intel_db[tm_off_key]
        tm_min_add = float(tm_prof.get("MIN_L5", tm_prof.get("MIN_STABLE", 25.0)))
    elif tm_min_add <= 0.0:
        tm_min_add = 25.0

    def _eval_scenario(vac_min: float, min_mult: float = 1.0, pace_delta: float = 0.0) -> tuple[float, float, float, float, list[float]]:
        prof_mod = dict(profile)
        m_hat = float(row.get("MIN_HAT", prof_mod.get("MIN_L10", 24.0)))
        if engine.min_model is not None and engine.min_feature_cols:
            # Temporarily shift OPP_PACE in team_stats if pace_delta != 0
            orig_pace = engine.team_stats.get(opp_abbr, {}).get("OPP_PACE", 99.0)
            if opp_abbr in engine.team_stats:
                engine.team_stats[opp_abbr]["OPP_PACE"] = orig_pace + pace_delta
            m_row = engine._build_feature_row(
                prof_mod, is_home, opp_abbr, rest_days, is_b2b,
                cols=engine.min_feature_cols, min_hat=m_hat, team_vac_min=min(96.0, vac_min),
            )
            m_hat = float(np.clip(engine.min_model.predict(xgb.DMatrix(np.array([m_row]), feature_names=engine.min_feature_cols))[0], 4.0, 44.0))
            if opp_abbr in engine.team_stats:
                engine.team_stats[opp_abbr]["OPP_PACE"] = orig_pace

        m_hat = float(np.clip(m_hat * min_mult, 4.0, 44.0))
        m_cols = engine.market_feature_cols.get(mkt, engine.feature_cols)
        orig_pace = engine.team_stats.get(opp_abbr, {}).get("OPP_PACE", 99.0)
        if opp_abbr in engine.team_stats:
            engine.team_stats[opp_abbr]["OPP_PACE"] = orig_pace + pace_delta
        f_row = engine._build_feature_row(
            prof_mod, is_home, opp_abbr, rest_days, is_b2b,
            cols=m_cols, min_hat=m_hat, team_vac_min=min(96.0, vac_min),
        )
        if opp_abbr in engine.team_stats:
            engine.team_stats[opp_abbr]["OPP_PACE"] = orig_pace

        raw_q = sorted(max(0.0, float(v)) for v in engine.xgb_models[mkt].predict(xgb.DMatrix(np.array([f_row]), feature_names=m_cols))[0])
        disp = engine.dispersion_scales.get(mkt, 1.0)
        q_med = raw_q[2]
        q_vec = sorted(max(0.0, q_med + disp * (v - q_med)) for v in raw_q)
        proj = max(0.1, float(np.dot(q_vec, [0.13, 0.215, 0.25, 0.235, 0.17])))
        raw_over = interp_quantile_over_prob(line, engine.quantiles, q_vec, scale_mult=1.0)
        cal_a, cal_b = engine.logit_calibration.get(mkt, MARKET_LOGIT_CALIBRATION.get(mkt, (0.0, 1.0)))
        _mw_sc = pd.to_numeric(row.get("Model_Weight"), errors="coerce")
        w_sc = float(_mw_sc) if pd.notna(_mw_sc) else MARKET_MODEL_WEIGHTS.get(mkt, 0.16)
        cal_over = log_odds_pool(apply_logit_calibration(raw_over, cal_a, cal_b), novig_over, weight_model=w_sc)
        return m_hat, proj, raw_over, cal_over, q_vec

    scenarios = [
        ("1. Baseline (Current V3.6)", base_vac, 1.00, 0.0),
        (f"2. Teammate OUT (+{tm_min_add:.0f} Vac Min)", base_vac + tm_min_add, 1.00, 0.0),
        (f"3. Q4 Blowout ({hist_ctx['blow_min_mult']:.2f}x MIN)", base_vac, hist_ctx["blow_min_mult"], 0.0),
        (f"4. Q1 Foul Trouble ({hist_ctx['foul_min_mult']:.2f}x MIN)", base_vac, hist_ctx["foul_min_mult"], 0.0),
        ("5. Fast Pace / Shootout (+4.5 Pace)", base_vac, 1.00, +4.5),
    ]

    sc_rows = []
    q_by_regime = {}
    for label, v_min, m_mult, p_del in scenarios:
        mh, prj, r_ov, c_ov, qv = _eval_scenario(v_min, m_mult, p_del)
        if label.startswith("1."):
            q_by_regime["normal"] = qv
        elif label.startswith("3."):
            q_by_regime["blowout"] = qv
        elif label.startswith("4."):
            q_by_regime["foul"] = qv
        lean = "OVER" if c_ov >= 0.50 else "UNDER"
        sc_rows.append({
            "Scenario": label,
            "MIN_HAT": round(mh, 1),
            "Proj": round(prj, 2),
            "Raw_Over%": round(r_ov * 100.0, 1),
            "Raw_Under%": round((1.0 - r_ov) * 100.0, 1),
            "Cal_Over%": round(c_ov * 100.0, 1),
            "Cal_Under%": round((1.0 - c_ov) * 100.0, 1),
            "Lean": lean,
        })

    # 25,000-trial PBP Regime-Mixture Monte Carlo
    rng = np.random.default_rng(42)
    pi_f = min(0.30, hist_ctx["pi_foul"])
    pi_b = min(0.35, hist_ctx["pi_blow"])
    pi_n = max(0.35, 1.0 - pi_f - pi_b)
    reg_draws = rng.choice(["normal", "foul", "blowout"], size=sims, p=[pi_n, pi_f, pi_b])
    u_draws = rng.uniform(0.02, 0.98, size=sims)
    qs = np.array(engine.quantiles, dtype=float)
    sim_vals = np.empty(sims, dtype=float)
    for r_name in ("normal", "foul", "blowout"):
        mask = reg_draws == r_name
        if mask.any():
            sim_vals[mask] = np.interp(u_draws[mask], qs, np.array(q_by_regime[r_name], dtype=float))

    mc_raw_over = float(np.mean(sim_vals > line))
    cal_a_mc, cal_b_mc = engine.logit_calibration.get(mkt, MARKET_LOGIT_CALIBRATION.get(mkt, (0.0, 1.0)))
    _mw_mc = pd.to_numeric(row.get("Model_Weight"), errors="coerce")
    w_mc = float(_mw_mc) if pd.notna(_mw_mc) else MARKET_MODEL_WEIGHTS.get(mkt, 0.16)
    mc_cal_over = log_odds_pool(apply_logit_calibration(mc_raw_over, cal_a_mc, cal_b_mc), novig_over, weight_model=w_mc)
    sc_rows.append({
        "Scenario": f"6. PBP Regime MC ({sims:,} sims)",
        "MIN_HAT": round(sc_rows[0]["MIN_HAT"], 1),
        "Proj": round(float(np.mean(sim_vals)), 2),
        "Raw_Over%": round(mc_raw_over * 100.0, 1),
        "Raw_Under%": round((1.0 - mc_raw_over) * 100.0, 1),
        "Cal_Over%": round(mc_cal_over * 100.0, 1),
        "Cal_Under%": round((1.0 - mc_cal_over) * 100.0, 1),
        "Lean": "OVER" if mc_cal_over >= 0.50 else "UNDER",
    })

    print("\n" + "=" * 92)
    print(f"2. V3.6 COUNTERFACTUAL SCENARIO MATRIX (No-Vig Market Over: {novig_over*100:.1f}% | Under: {(1-novig_over)*100:.1f}%)")
    print("=" * 92)
    print(pd.DataFrame(sc_rows).to_string(index=False))

    cal_overs = [r["Cal_Over%"] for r in sc_rows[:5]]
    spread = max(cal_overs) - min(cal_overs)
    verdict = "RESILIENT (Low Script Fragility)" if spread <= 8.0 else "SCRIPT-SENSITIVE (Monitor Pre-Tip News)"
    print("-" * 92)
    print(f"Regime Weights (from PBP): Normal={pi_n:.1%} | Q1 Foul={pi_f:.1%} | Q4 Blowout={pi_b:.1%}")
    print(f"Scenario Spread: {spread:.1f} prob pts -> Verdict: {verdict}")
    print("=" * 92)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PBP regime & counterfactual OVER/UNDER scenarios for any player.")
    parser.add_argument("--date", default="2026-12-13", help="Slate date YYYY-MM-DD (default: 2026-12-13)")
    parser.add_argument("--player", required=True, help="Player name (e.g., 'MATAS BUZELIS')")
    parser.add_argument("--market", required=True, choices=["PTS", "REB", "AST", "FG3M"], help="Prop market")
    parser.add_argument("--line", type=float, default=None, help="Optional custom line override")
    parser.add_argument("--teammate-off", type=str, default="", help="Optional teammate name to test ON/OFF history & vacated minutes")
    parser.add_argument("--add-vacated-min", type=float, default=0.0, help="Optional manual vacated team minutes to add in Scenario 2")
    parser.add_argument("--sims", type=int, default=25_000, help="Monte Carlo trials (default: 25000)")
    args = parser.parse_args()

    run_counterfactual_scenarios(
        slate_date=args.date,
        player_query=args.player,
        market=args.market,
        line_override=args.line,
        teammate_off=args.teammate_off,
        extra_vac_min=args.add_vacated_min,
        sims=args.sims,
    )
