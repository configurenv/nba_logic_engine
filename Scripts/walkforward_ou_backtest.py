#!/usr/bin/env python3
"""
NBA LOGIC ENGINE -- STRICT WALK-FORWARD OVER/UNDER ACCURACY & REAL-LINE REPLAY ENGINE (V3.6)
Zero external API calls. Evaluates Two-Stage (MIN_HAT + Per-Minute Rate) V3.6 out-of-sample:
  Test A: Expanding-window walk-forward O/U accuracy & performance-slice audit across Forensic_Game_Logs.csv
  Test B: Strictly prior-trained V3.6 replay against archived real two-way lines in market_odds_history.csv
"""

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from process.train_prop_models import (
    MARKET_FEATURE_COLUMNS,
    QUANTILES,
    attach_stage1_min_features,
    build_training_matrix,
    calibrate_conformal_dispersion,
    compute_rotation_sample_weights,
    fit_platt_calibration,
    get_market_xgb_params,
    normalize_name,
)
from Scripts.run_daily_apex_ev import (
    MANIFEST_INTERCEPT_CAP,
    MANIFEST_INTERCEPT_SHRINK,
    MARKET_MODEL_WEIGHTS,
    MARKET_RESIDUAL_TEMP,
    MAX_SHOCK_LOGIT_DIV,
    american_to_decimal,
    apply_logit_calibration,
    compute_novig_probs,
    interp_quantile_over_prob,
    log_odds_pool,
    normalize_market,
    odds_to_implied_prob,
)

LOGS_DIR = BASE_DIR / "Logs"
SIM_DIR = LOGS_DIR / "Simulations"
HIST_FILE = LOGS_DIR / "History" / "market_odds_history.csv"


def _skey(val) -> str:
    return re.sub(r"[^A-Z0-9]+", "", normalize_name(str(val)))


def _fit_v36_fold(prior_df: pd.DataFrame, eval_df: pd.DataFrame):
    """Fits Stage-1 MIN_HAT and all 4 Stage-2 quantile brains strictly on prior_df."""
    unique_dates = np.sort(prior_df["GAME_DATE_DT"].dropna().unique())
    if len(unique_dates) < 12 or len(prior_df) < 400:
        return {}, eval_df

    es_idx = max(1, int(len(unique_dates) * 0.72))
    cal_idx = max(es_idx + 1, int(len(unique_dates) * 0.86))
    if cal_idx >= len(unique_dates):
        return {}, eval_df

    es_cut = unique_dates[es_idx]
    cal_cut = unique_dates[cal_idx]
    tr_raw = prior_df[prior_df["GAME_DATE_DT"] < es_cut]
    es_raw = prior_df[(prior_df["GAME_DATE_DT"] >= es_cut) & (prior_df["GAME_DATE_DT"] < cal_cut)]
    cal_raw = prior_df[prior_df["GAME_DATE_DT"] >= cal_cut]
    if tr_raw.empty or es_raw.empty or cal_raw.empty:
        return {}, eval_df

    _, tr, [es, cal] = attach_stage1_min_features(tr_raw, [es_raw, cal_raw])
    _, prior_full, [eval_enr] = attach_stage1_min_features(prior_df, [eval_df])

    w_tr = compute_rotation_sample_weights(tr)
    w_es = compute_rotation_sample_weights(es)
    w_all = compute_rotation_sample_weights(prior_full)

    models = {}
    for market in ["PTS", "AST", "REB", "FG3M"]:
        m_feats = MARKET_FEATURE_COLUMNS[market]
        params = get_market_xgb_params(market)
        y_tr = pd.to_numeric(tr[market], errors="coerce").fillna(0.0)
        y_es = pd.to_numeric(es[market], errors="coerce").fillna(0.0)
        y_all = pd.to_numeric(prior_full[market], errors="coerce").fillna(0.0)

        dtr = xgb.QuantileDMatrix(tr[m_feats], y_tr, weight=w_tr)
        des = xgb.QuantileDMatrix(es[m_feats], y_es, weight=w_es, ref=dtr)
        es_bst = xgb.train(
            params,
            dtr,
            num_boost_round=320,
            evals=[(dtr, "train"), (des, "es")],
            early_stopping_rounds=25,
            verbose_eval=False,
        )

        cal_preds = np.sort(
            np.maximum(0.0, es_bst.predict(xgb.DMatrix(cal[m_feats], feature_names=m_feats))),
            axis=1,
        )
        disp_scale, _, _ = calibrate_conformal_dispersion(cal, cal_preds, market)

        cal_a, cal_b, *_ = fit_platt_calibration(cal, cal_preds, market, disp_scale)
        best_rounds = max(25, int(getattr(es_bst, "best_iteration", 299)) + 1)
        dall = xgb.QuantileDMatrix(prior_full[m_feats], y_all, weight=w_all)
        final_bst = xgb.train(params, dall, num_boost_round=best_rounds, verbose_eval=False)
        models[market] = (final_bst, disp_scale, m_feats, cal_a, cal_b)

    return models, eval_enr


def _predict_q_matrix(bst, df_eval: pd.DataFrame, m_feats: list[str], disp_scale: float) -> np.ndarray:
    raw = np.sort(
        np.maximum(0.0, bst.predict(xgb.DMatrix(df_eval[m_feats], feature_names=m_feats))),
        axis=1,
    )
    if raw.shape[1] == 5 and abs(disp_scale - 1.0) > 1e-6:
        med = raw[:, 2:3]
        raw = np.sort(np.maximum(0.0, med + disp_scale * (raw - med)), axis=1)
    return raw


def run_walkforward_ou(df: pd.DataFrame, block_days: int = 5, start_frac: float = 0.55) -> pd.DataFrame:
    print("=" * 94)
    print("TEST A: EXPANDING-WINDOW WALK-FORWARD OVER/UNDER ACCURACY AUDIT (V3.7 LEAK-FREE + OOS PLATT)")
    print("=" * 94)

    all_dates = sorted(df["GAME_DATE_ISO"].dropna().unique())
    start_idx = max(15, int(len(all_dates) * start_frac))
    eval_dates = all_dates[start_idx:]
    blocks = [eval_dates[i : i + block_days] for i in range(0, len(eval_dates), block_days)]
    print(f"[*] Total dates: {len(all_dates)} | Walk-forward blocks: {len(blocks)} ({eval_dates[0]} .. {eval_dates[-1]})")

    records = []
    for b_idx, blk in enumerate(blocks, 1):
        first_dt = blk[0]
        prior_df = df[df["GAME_DATE_ISO"] < first_dt]
        test_raw = df[df["GAME_DATE_ISO"].isin(blk)].copy()
        test_raw = test_raw[(test_raw["GP_PRIOR"] >= 5.0) & (np.maximum(test_raw["MIN_L5"], test_raw["MIN_L10"]) >= 16.0)].copy()
        if prior_df.empty or test_raw.empty:
            continue

        models, test_df = _fit_v36_fold(prior_df, test_raw)
        if not models:
            continue

        for market in ["PTS", "AST", "REB", "FG3M"]:
            bst, disp_scale, m_feats, cal_a, cal_b = models[market]
            q_mat = _predict_q_matrix(bst, test_df, m_feats, disp_scale)
            mean_arr = np.maximum(0.1, q_mat @ np.array([0.13, 0.215, 0.25, 0.235, 0.17]))
            l10_arr = test_df[f"{market}_L10"].values
            act_arr = pd.to_numeric(test_df[market], errors="coerce").fillna(0.0).values

            for i in range(len(test_df)):
                l10_val = float(l10_arr[i])
                if market == "FG3M" and l10_val < 0.45:
                    continue
                if market != "FG3M" and l10_val < 1.0:
                    continue
                line = math.floor(l10_val) + 0.5
                q_vec = q_mat[i].tolist()
                p_raw_o = interp_quantile_over_prob(line, QUANTILES, q_vec, scale_mult=1.0)
                p_rc = max(1e-4, min(1.0 - 1e-4, p_raw_o))
                p_over = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, cal_a + cal_b * math.log(p_rc / (1.0 - p_rc))))))
                act_over = 1.0 if act_arr[i] > line else 0.0
                side = "OVER" if p_over >= 0.50 else "UNDER"
                p_pick = p_over if side == "OVER" else (1.0 - p_over)
                won = 1.0 if ((side == "OVER" and act_over == 1.0) or (side == "UNDER" and act_over == 0.0)) else 0.0
                p_clip = max(1e-6, min(1.0 - 1e-6, p_over))
                brier = (p_clip - act_over) ** 2
                logloss = -(act_over * math.log(p_clip) + (1.0 - act_over) * math.log(1.0 - p_clip))
                row_i = test_df.iloc[i]
                records.append({
                    "Fold": b_idx,
                    "Game_Date": row_i["GAME_DATE_ISO"],
                    "Player": row_i["PLAYER_KEY"],
                    "Market": market,
                    "Line_Synth": line,
                    "Actual": float(act_arr[i]),
                    "Exp_Target": round(float(mean_arr[i]), 2),
                    "MIN_HAT": round(float(row_i["MIN_HAT"]), 1),
                    "P_Over": round(p_over, 4),
                    "Side": side,
                    "P_Pick": round(p_pick, 4),
                    "Won": won,
                    "Brier": brier,
                    "LogLoss": logloss,
                })

    res = pd.DataFrame(records)
    if res.empty:
        print("[!] No walk-forward evaluation rows generated.")
        return res

    print(
        f"\n[+] Evaluated {len(res):,} strictly out-of-sample O/U props "
        f"| Overall O/U Acc: {res['Won'].mean():.2%} | Brier: {res['Brier'].mean():.4f} | LogLoss: {res['LogLoss'].mean():.4f}"
    )

    print("\n--- Out-of-Sample Accuracy & Brier by Market (V3.7) ---")
    mkt = res.groupby("Market").agg(
        n=("Won", "count"),
        ou_acc=("Won", "mean"),
        brier=("Brier", "mean"),
        log_loss=("LogLoss", "mean"),
        mae=("Exp_Target", lambda s: float(np.mean(np.abs(res.loc[s.index, "Actual"] - s)))),
    )
    print(mkt.round({"ou_acc": 4, "brier": 4, "log_loss": 4, "mae": 3}).to_string())

    SIM_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = SIM_DIR / "WALKFORWARD_OU_REPORT.csv"
    res.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n[+] Saved V3.7 walk-forward dataset -> {out_csv}")
    return res


def run_real_sportsbook_replay(df: pd.DataFrame) -> None:
    print("\n" + "=" * 94)
    print("TEST B: LEAK-FREE V3.7 REPLAY AGAINST ARCHIVED REAL SPORTSBOOK LINES (market_odds_history.csv)")
    print("=" * 94)
    if not HIST_FILE.exists():
        print("[!] Missing Logs/History/market_odds_history.csv")
        return

    hist = pd.read_csv(HIST_FILE, encoding="utf-8-sig", low_memory=False)
    if hist.empty or not {"Game_Date", "Captured_At_UTC", "Player", "Prop Type"}.issubset(hist.columns):
        return

    hist["Game_Date"] = hist["Game_Date"].astype(str).str.strip()
    if "Commence_Time_UTC" in hist.columns:
        cap = pd.to_datetime(hist["Captured_At_UTC"], utc=True, errors="coerce")
        com = pd.to_datetime(hist["Commence_Time_UTC"], utc=True, errors="coerce")
        hist = hist[com.isna() | (cap < com)].copy()

    hist["Market"] = hist["Prop Type"].astype(str).map(lambda x: normalize_market(x, include_alternates=False))
    hist = hist[hist["Market"].isin(["PTS", "REB", "AST", "FG3M"])].copy()
    hist["P_SKEY"] = hist["Player"].apply(_skey)

    df = df.copy()
    df["P_SKEY"] = df["PLAYER_KEY"].apply(_skey)
    avail_dates = sorted(set(hist["Game_Date"].unique()) & set(df["GAME_DATE_ISO"].unique()))
    if not avail_dates:
        return

    replay_rows = []
    for sdate in avail_dates:
        prior_df = df[df["GAME_DATE_ISO"] < sdate]
        day_raw = df[df["GAME_DATE_ISO"] == sdate].drop_duplicates(subset=["P_SKEY"], keep="last")
        if prior_df.empty or day_raw.empty:
            continue

        models, day_df = _fit_v36_fold(prior_df, day_raw)
        if not models:
            continue

        day_hist = (
            hist[hist["Game_Date"] == sdate]
            .sort_values("Captured_At_UTC")
            .drop_duplicates(subset=["P_SKEY", "Market"], keep="first")
        )
        day_lookup = {r["P_SKEY"]: r for _, r in day_df.iterrows()}

        for _, hrow in day_hist.iterrows():
            mkt = hrow["Market"]
            pk = hrow["P_SKEY"]
            if mkt not in models or pk not in day_lookup:
                continue
            prow = day_lookup[pk]
            bst, d_scale, m_feats, cal_a, cal_b = models[mkt]
            q_mat = _predict_q_matrix(bst, pd.DataFrame([prow]), m_feats, d_scale)
            q_vec = q_mat[0].tolist()
            mean_val = max(0.1, float(np.dot(q_vec, [0.13, 0.215, 0.25, 0.235, 0.17])))
            std_floor = 0.65 if mkt == "FG3M" else 1.50
            q_std = max(0.65, (q_vec[-1] - q_vec[0]) / 2.56)
            std_val = max(std_floor, 0.60 * q_std + 0.40 * float(prow[f"{mkt}_STD10"]))
            _cons_raw = pd.to_numeric(hrow.get("Consensus_Books"), errors="coerce")
            cons_n = int(_cons_raw) if pd.notna(_cons_raw) else 0

            cands = [
                ("betmgm", hrow.get("BetMGM_Milestone"), hrow.get("BetMGM_Odds"), hrow.get("BetMGM_Under_Odds")),
                (str(hrow.get("Book2_Key", "book2") or "book2"), hrow.get("Book2_Milestone"), hrow.get("Book2_Odds"), hrow.get("Book2_Under_Odds")),
            ]
            best = None
            for bname, pt_raw, o_raw, u_raw in cands:
                if pd.isna(pt_raw) or str(pt_raw).strip() == "":
                    continue
                ms = float(pt_raw)
                fo, fu, two_way = compute_novig_probs(o_raw, u_raw)
                vo, vu = odds_to_implied_prob(o_raw), odds_to_implied_prob(u_raw)
                if not two_way or fo is None or fu is None or vo is None or vu is None:
                    continue
                raw_o = interp_quantile_over_prob(ms, QUANTILES, q_vec, scale_mult=1.0)
                eff_a = max(-MANIFEST_INTERCEPT_CAP, min(MANIFEST_INTERCEPT_CAP, cal_a * MANIFEST_INTERCEPT_SHRINK))
                eff_b = max(0.55, min(1.00, cal_b * MARKET_RESIDUAL_TEMP.get(mkt, 0.85)))
                raw_cal_o = apply_logit_calibration(raw_o, eff_a, eff_b)
                c_ms = pd.to_numeric(hrow.get("Consensus_Milestone"), errors="coerce")
                c_p = pd.to_numeric(hrow.get("Consensus_NoVig_Over"), errors="coerce")
                if pd.notna(c_ms) and pd.notna(c_p) and 0.01 <= float(c_p) <= 0.99:
                    ms_diff = float(c_ms) - ms
                    if abs(ms_diff) < 1e-6:
                        prior_o = float(c_p)
                    elif abs(ms_diff) <= 1.0 and cons_n >= 3:
                        z_c = float(norm.ppf(max(1e-4, min(1.0 - 1e-4, float(c_p)))))
                        cons_sh = float(norm.cdf(z_c + (ms_diff / max(0.65, std_val))))
                        prior_o = log_odds_pool(cons_sh, fo, weight_model=0.50)
                    else:
                        prior_o = fo
                else:
                    prior_o = fo
                p_rc_c = max(1e-4, min(1.0 - 1e-4, raw_cal_o))
                p_pr_c = max(1e-4, min(1.0 - 1e-4, prior_o))
                logit_div = abs(math.log(p_rc_c / (1.0 - p_rc_c)) - math.log(p_pr_c / (1.0 - p_pr_c)))
                liq_mult = 0.85 if cons_n == 0 else (1.12 if cons_n < 4 else 1.00)
                w_eff = round(MARKET_MODEL_WEIGHTS.get(mkt, 0.16) * liq_mult, 4)
                cal_o = log_odds_pool(raw_cal_o, prior_o, weight_model=w_eff)
                min_l3 = float(prow.get("MIN_L3", prow["MIN_L5"]))
                min_l5 = float(prow["MIN_L5"])
                min_l10 = float(prow["MIN_L10"])
                usg = float(prow["USG_PCT_STABLE"])
                gp_p = float(prow["GP_PRIOR"])
                b2b_pen = 0.010 if float(prow["IS_B2B"]) >= 0.5 else 0.0
                fg3a_l10_p = float(prow.get("FG3A_L10", 0.0))
                fga_l10_p = float(prow.get("FGA_L10", 0.0))
                role_ok = (max(min_l5, min_l10) >= 16.0) and (
                    (min_l10 >= 18.0) if mkt == "REB"
                    else ((min_l10 >= 18.0 and fg3a_l10_p >= 2.5) if mkt == "FG3M"
                    else (((usg >= 0.15) or (min_l10 >= 24.0 and fga_l10_p >= 6.0)) if mkt == "PTS"
                    else (usg >= 0.15)))
                )
                for side_lbl, p_mod, p_nv, am_raw in [("OVER", cal_o, fo, o_raw), ("UNDER", 1.0 - cal_o, fu, u_raw)]:
                    am = int(float(am_raw))
                    raw_side_p = raw_cal_o if side_lbl == "OVER" else (1.0 - raw_cal_o)
                    prior_side_p = prior_o if side_lbl == "OVER" else (1.0 - prior_o)
                    perf_z = float(norm.ppf(max(0.01, min(0.99, raw_side_p))))
                    ev_edge = p_mod - p_nv
                    ev_ret = p_mod * american_to_decimal(am) - 1.0
                    req_edge = (0.025 if side_lbl == "OVER" else 0.030) + b2b_pen
                    shock_z = (ms - mean_val) / max(1.0, std_val)
                    shock_ratio = ms / max(0.5, mean_val)
                    stat_l5_p = float(prow.get(f"{mkt}_L5", 0.0))
                    stat_l10_p = float(prow.get(f"{mkt}_L10", 0.0))
                    under_trap = side_lbl == "UNDER" and (
                        (shock_ratio >= 1.30 and shock_z >= 1.00)
                        or (ms >= 4.5 and shock_ratio >= 1.35)
                        or (stat_l5_p >= ms and stat_l5_p > (stat_l10_p + 0.5))
                        or (shock_z >= 1.35)
                        or (min_l10 < 20.0 and shock_z > 1.10)
                    )
                    over_trap = side_lbl == "OVER" and (
                        (shock_ratio <= 0.77 and shock_z <= -0.85)
                        or (shock_ratio <= 0.82 and (min_l3 - min_l10) <= -1.5)
                        or (shock_z <= -1.35)
                        or (min_l10 < 20.0 and shock_z < -1.10)
                    )
                    shock_ok = (logit_div <= MAX_SHOCK_LOGIT_DIV) and not under_trap and not over_trap
                    ast_under_ok = not (mkt == "AST" and side_lbl == "UNDER")
                    o_buy = (
                        (raw_side_p >= 0.52) and (perf_z >= 0.10)
                        and (p_mod >= prior_side_p - 1e-9)
                        and ((side_lbl != "UNDER") or (min(prior_side_p, p_nv) >= 0.500))
                        and ((side_lbl != "OVER") or (prior_side_p >= 0.480))
                        and ast_under_ok
                        and role_ok and shock_ok and gp_p >= 5.0
                        and 0.48 <= p_mod <= 0.60 and req_edge <= ev_edge <= 0.10 and ev_ret >= 0.020
                    )
                    offer = {
                        "Side": side_lbl,
                        "Book": bname,
                        "Milestone": ms,
                        "Odds": am,
                        "Raw_Prob": raw_side_p,
                        "Perf_Z": perf_z,
                        "Model_Prob": p_mod,
                        "Prior_Prob": prior_side_p,
                        "NoVig_Prob": p_nv,
                        "Logit_Div": logit_div,
                        "EV_Edge": ev_edge,
                        "EV_Return": ev_ret,
                        "_is_buy": int(o_buy),
                    }
                    if best is None or (offer["_is_buy"], offer["EV_Return"]) > (best["_is_buy"], best["EV_Return"]):
                        best = offer
            if best is None:
                continue
            is_buy = bool(best["_is_buy"])
            actual = float(prow[mkt])
            if abs(actual - best["Milestone"]) < 1e-9:
                continue
            won = 1.0 if ((best["Side"] == "OVER" and actual > best["Milestone"]) or (best["Side"] == "UNDER" and actual < best["Milestone"])) else 0.0
            pm = max(1e-6, min(1.0 - 1e-6, best["Model_Prob"]))
            pr_m = max(1e-6, min(1.0 - 1e-6, best["Prior_Prob"]))
            raw_m = max(1e-6, min(1.0 - 1e-6, best["Raw_Prob"]))
            pk_m = max(1e-6, min(1.0 - 1e-6, best["NoVig_Prob"]))
            pnl = (best["Odds"] / 100.0 if best["Odds"] > 0 else 100.0 / abs(best["Odds"])) if won == 1.0 else -1.0
            replay_rows.append({
                "Game_Date": sdate,
                "Player": hrow["Player"],
                "Market": mkt,
                "Side": best["Side"],
                "MIN_HAT": round(float(prow["MIN_HAT"]), 1),
                "Milestone": best["Milestone"],
                "Exp_Target": round(float(mean_val), 2),
                "Actual": actual,
                "Err_AE": actual - float(mean_val),
                "Raw_Prob": raw_m,
                "Prior_Prob": pr_m,
                "Model_Prob": pm,
                "NoVig_Prob": pk_m,
                "Alpha_Edge": pm - pr_m,
                "Shop_Edge": pr_m - pk_m,
                "Is_BUY": int(is_buy),
                "Won": won,
                "Brier": (pm - won) ** 2,
                "Prior_Brier": (pr_m - won) ** 2,
                "Raw_Brier": (raw_m - won) ** 2,
                "Mkt_Brier": (pk_m - won) ** 2,
                "LogLoss": -(won * math.log(pm) + (1.0 - won) * math.log(1.0 - pm)),
                "Prior_LogLoss": -(won * math.log(pr_m) + (1.0 - won) * math.log(1.0 - pr_m)),
                "Raw_LogLoss": -(won * math.log(raw_m) + (1.0 - won) * math.log(1.0 - raw_m)),
                "Mkt_LogLoss": -(won * math.log(pk_m) + (1.0 - won) * math.log(1.0 - pk_m)),
                "PnL_1u": pnl,
            })

    rdf = pd.DataFrame(replay_rows)
    if rdf.empty:
        return

    mb = float(rdf["Brier"].mean())
    pb = float(rdf["Prior_Brier"].mean())
    rb = float(rdf["Raw_Brier"].mean())
    kb = float(rdf["Mkt_Brier"].mean())
    bss_mkt = 1.0 - (mb / kb) if kb > 0 else float("nan")
    bss_prior = 1.0 - (mb / pb) if pb > 0 else float("nan")
    print(f"[+] Replayed {len(rdf):,} real sportsbook lines across {rdf['Game_Date'].nunique()} dates ({', '.join(avail_dates)})")
    print(
        f"    V3.8 All-Lines Brier: {mb:.4f} (SharpPrior: {pb:.4f}, BSS_Prior: {bss_prior:+.4f} | "
        f"RetailMkt: {kb:.4f}, BSS_Mkt: {bss_mkt:+.4f} | RawOnly: {rb:.4f})"
    )
    print(
        f"    V3.8 All-Lines LogLoss: {rdf['LogLoss'].mean():.4f} "
        f"(SharpPrior: {rdf['Prior_LogLoss'].mean():.4f} | RetailMkt: {rdf['Mkt_LogLoss'].mean():.4f} | RawOnly: {rdf['Raw_LogLoss'].mean():.4f})"
    )

    def _bias_t(s: pd.Series) -> float:
        n = len(s)
        if n < 2:
            return float("nan")
        sd = float(s.std(ddof=1))
        return float(s.mean()) / (sd / math.sqrt(n)) if sd > 1e-9 else float("nan")

    mt = rdf.groupby("Market").agg(
        lines=("Won", "count"),
        mae=("Err_AE", lambda s: float(s.abs().mean())),
        bias_ae=("Err_AE", "mean"),
        t_stat=("Err_AE", _bias_t),
        model_brier=("Brier", "mean"),
        prior_brier=("Prior_Brier", "mean"),
        mkt_brier=("Mkt_Brier", "mean"),
    )
    mt["bss_prior"] = 1.0 - (mt["model_brier"] / mt["prior_brier"])
    mt["bss_mkt"] = 1.0 - (mt["model_brier"] / mt["mkt_brier"])
    print("\n--- Real-Line Replay Skill & Bias by Market (V3.8 Strictly Out-of-Sample) ---")
    print(mt[["lines", "mae", "bias_ae", "t_stat", "model_brier", "prior_brier", "bss_prior", "mkt_brier", "bss_mkt"]].round(4).to_string())

    buys = rdf[rdf["Is_BUY"] == 1]
    if not buys.empty:
        b_mb = float(buys["Brier"].mean())
        b_pb = float(buys["Prior_Brier"].mean())
        b_kb = float(buys["Mkt_Brier"].mean())
        b_bss_p = 1.0 - (b_mb / b_pb) if b_pb > 0 else float("nan")
        b_bss_k = 1.0 - (b_mb / b_kb) if b_kb > 0 else float("nan")
        print(
            f"\n    V3.8 Replay BUY Picks: {int(buys['Won'].sum())}/{len(buys)} ({buys['Won'].mean():.1%}) | "
            f"BUY Brier: {b_mb:.4f} (Prior: {b_pb:.4f}, BSS_Prior: {b_bss_p:+.4f} | Mkt: {b_kb:.4f}, BSS_Mkt: {b_bss_k:+.4f}) | "
            f"AlphaEdge: {buys['Alpha_Edge'].mean()*100:+.2f}% | ShopEdge: {buys['Shop_Edge'].mean()*100:+.2f}% | "
            f"Flat 1u PnL: {buys['PnL_1u'].sum():+.2f}u (ROI: {buys['PnL_1u'].mean():.1%})"
        )
        print("\n    --- V3.8 Replay BUY Ticket Inspection ---")
        disp_cols = ["Game_Date", "Player", "Market", "Side", "MIN_HAT", "Milestone", "Actual", "Model_Prob", "Prior_Prob", "NoVig_Prob", "Won", "PnL_1u"]
        print(buys[disp_cols].round(4).to_string(index=False))
    print("=" * 94)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Walk-forward O/U backtest & real-line V3.6 replay.")
    parser.add_argument("--block-days", type=int, default=5, help="Days per walk-forward block (default: 5).")
    parser.add_argument("--start-frac", type=float, default=0.55, help="Initial training fraction (default: 0.55).")
    args = parser.parse_args()

    matrix = build_training_matrix()
    run_walkforward_ou(matrix, block_days=args.block_days, start_frac=args.start_frac)
    run_real_sportsbook_replay(matrix)
