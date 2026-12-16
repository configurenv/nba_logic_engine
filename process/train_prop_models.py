#!/usr/bin/env python3
"""
NBA LOGIC ENGINE -- TWO-STAGE MINUTES + QUANTILE XGBOOST TRAINER (V3.6)
Stage 1: Leak-free expected minutes brain (Models/omega_actual_min_brain.json) using
         rolling minutes, foul-trouble risk, rest/B2B, opponent pace, and historical
         missing-teammate vacated minutes (TEAM_VACATED_MIN_PIT).
Stage 2: Per-market 5-quantile XGBoost brains conditioned on out-of-fold MIN_HAT and
         Empirical Bayes per-minute rate x MIN_HAT projections ({MKT}_RXM_PROJ).
"""

import json
import math
import re
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = BASE_DIR / "Logs"
MODELS_DIR = BASE_DIR / "Models"

GAME_LOGS_PATH = LOGS_DIR / "Forensic_Game_Logs.csv"
INTEL_PATH = LOGS_DIR / "QUANTUM_STABILIZED_INTEL.csv"
PBP_GAME_PATH = LOGS_DIR / "PBP_GAME_FEATURES.csv"
MANIFEST_PATH = MODELS_DIR / "model_feature_manifest.json"

QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]

MIN_FEATURE_COLUMNS = [
    "IS_HOME",
    "REST_DAYS",
    "IS_B2B",
    "GP_PRIOR",
    "MIN_L3",
    "MIN_L5",
    "MIN_L10",
    "MIN_L3_DELTA",
    "MIN_STD10",
    "MIN_SEASON",
    "USG_PCT_STABLE",
    "PACE_STABLE",
    "PF_L10",
    "EARLY_FOUL_RATE_PIT",
    "Q4_SHOT_SHARE_PIT",
    "OPP_PACE",
    "OPP_DEF_RATING",
    "ABS_NET_RTG_DIFF_PIT",
    "TEAM_VACATED_MIN_PIT",
]

_COMMON_CTX = [
    "IS_HOME",
    "REST_DAYS",
    "IS_B2B",
    "GP_PRIOR",
    "MIN_L3",
    "MIN_L5",
    "MIN_L10",
    "MIN_L3_DELTA",
    "MIN_STD10",
    "MIN_SEASON",
    "MIN_HAT",
    "ABS_NET_RTG_DIFF_PIT",
    "TEAM_VACATED_MIN_PIT",
    "USG_PCT_STABLE",
    "PACE_STABLE",
    "PF_L10",
    "EARLY_FOUL_RATE_PIT",
    "OPP_PACE",
]

MARKET_FEATURE_COLUMNS = {
    "PTS": _COMMON_CTX + [
        "PTS_L5", "PTS_L10", "PTS_STD10", "PTS_SEASON",
        "PTS_PM_PIT", "PTS_RXM_PROJ", "TSA_PM_PIT", "PTS_EFF_PROJ",
        "FGA_L5", "FGA_L10", "FG3A_L5", "FG3A_L10", "FTA_L10",
        "FG3_PCT_PIT", "FG3A_RATE_PIT", "FTA_RATE_PIT", "EFG_DELTA_L5",
        "Q4_SHOT_SHARE_PIT", "WHISTLE_MULTIPLIER", "AST_TO_PIT",
        "OPP_DEF_RATING", "OPP_PTS_ALLOWED_PG",
    ],
    "AST": _COMMON_CTX + [
        "AST_L5", "AST_L10", "AST_STD10", "AST_SEASON",
        "AST_PM_PIT", "AST_RXM_PROJ",
        "AST_SHARE_PIT", "AST_PCT_PIT", "TOV_L10", "PTS_L10", "PTS_SEASON", "FGA_L10",
        "REB_L10", "Q4_SHOT_SHARE_PIT",
        "OPP_DEF_RATING", "OPP_AST_ALLOWED_PG",
    ],
    "REB": _COMMON_CTX + [
        "REB_L5", "REB_L10", "REB_STD10", "REB_SEASON",
        "REB_PM_PIT", "REB_RXM_PROJ",
        "OREB_L10", "DREB_L10", "OREB_SHARE_PIT", "DREB_SHARE_PIT", "REB_SHARE_PIT",
        "DREB_PCT_PIT", "REB_PCT_PIT", "BLK_PM_PIT",
        "PTS_L10", "FGA_L10",
        "OPP_DEF_RATING", "OPP_REB_PCT", "OPP_REB_ALLOWED_PG",
    ],
    "FG3M": _COMMON_CTX + [
        "FG3M_L5", "FG3M_L10", "FG3M_STD10", "FG3M_SEASON",
        "FG3M_PM_PIT", "FG3M_RXM_PROJ", "FG3A_PM_PIT", "FG3M_EFF_PROJ",
        "FG3A_L5", "FG3A_L10", "FG3_PCT_PIT", "FG3A_RATE_PIT",
        "FG3M_SHARE_PIT", "PTS_3PT_SHARE_PIT", "PTS_2PT_SHARE_PIT",
        "FGA_L5", "FGA_L10", "PTS_L10", "AST_L10", "EFG_DELTA_L5",
        "Q4_SHOT_SHARE_PIT", "OPP_DEF_RATING", "OPP_FG3M_ALLOWED_PG",
    ],
}

FEATURE_COLUMNS = sorted(set(MIN_FEATURE_COLUMNS) | {f for fl in MARKET_FEATURE_COLUMNS.values() for f in fl})


def normalize_name(name: str) -> str:
    if pd.isna(name):
        return ""
    decomposed = unicodedata.normalize("NFKD", str(name))
    ascii_str = decomposed.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", ascii_str).strip().upper()


def _compute_team_vacated_minutes_pit(logs: pd.DataFrame) -> pd.Series:
    """Strictly prior-5-team-game missing rotation minutes (>=15 MIN_L5, >=2 prior team games)."""
    if not {"GAME_ID", "GAME_DATE_DT", "TEAM_ABBREVIATION", "PLAYER_KEY", "MIN"}.issubset(logs.columns):
        return pd.Series(0.0, index=logs.index)

    team_game_players: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    team_schedule: dict[str, list[tuple[pd.Timestamp, str]]] = defaultdict(list)

    seen_tg = set()
    for r in logs[["TEAM_ABBREVIATION", "GAME_DATE_DT", "GAME_ID", "PLAYER_KEY", "MIN"]].itertuples(index=False):
        t_abbr, g_dt, g_id, p_key, p_min = r
        if p_min > 0:
            team_game_players[(t_abbr, g_id)][p_key] = float(p_min)
        if (t_abbr, g_id) not in seen_tg:
            seen_tg.add((t_abbr, g_id))
            team_schedule[t_abbr].append((g_dt, g_id))

    vac_lookup: dict[tuple[str, str], float] = {}
    for t_abbr, sched in team_schedule.items():
        sched.sort(key=lambda x: (x[0], x[1]))
        history_games: list[dict[str, float]] = []
        for _, g_id in sched:
            active_now = set(team_game_players[(t_abbr, g_id)].keys())
            recent = history_games[-5:]
            vac_min = 0.0
            if recent:
                p_mins: dict[str, list[float]] = defaultdict(list)
                for pg in recent:
                    for pk, mv in pg.items():
                        p_mins[pk].append(mv)
                for pk, m_list in p_mins.items():
                    if pk not in active_now and len(m_list) >= 2:
                        avg_m = float(np.mean(m_list))
                        if avg_m >= 15.0:
                            vac_min += avg_m
            vac_lookup[(t_abbr, g_id)] = min(96.0, round(vac_min, 2))
            history_games.append(team_game_players[(t_abbr, g_id)])

    return pd.Series(
        [vac_lookup.get((t, g), 0.0) for t, g in zip(logs["TEAM_ABBREVIATION"], logs["GAME_ID"])],
        index=logs.index,
        dtype=float,
    )


def compute_rotation_sample_weights(df: pd.DataFrame) -> np.ndarray:
    """Leak-free importance weights prioritizing prop-eligible rotation rows (max(MIN_L5, MIN_L10) >= 16, GP >= 5)."""
    min_l5 = pd.to_numeric(df["MIN_L5"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    min_l10 = pd.to_numeric(df["MIN_L10"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    gp = pd.to_numeric(df.get("GP_PRIOR", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    min_peak = np.maximum(min_l5, min_l10)
    return np.where(
        (min_peak >= 16.0) & (gp >= 5.0),
        1.0,
        np.where(min_peak >= 12.0, 0.50, 0.20),
    )


def get_market_xgb_params(market: str) -> dict:
    """Per-market quantile XGBoost regularization calibrated to target discreteness."""
    base = {
        "objective": "reg:quantileerror",
        "tree_method": "hist",
        "quantile_alpha": np.array(QUANTILES, dtype=float),
        "max_depth": 4,
        "learning_rate": 0.04,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 15,
        "reg_alpha": 1.0,
        "reg_lambda": 2.0,
        "seed": 42,
    }
    overrides = {
        "FG3M": {"max_depth": 3, "min_child_weight": 25, "colsample_bytree": 0.75, "reg_alpha": 1.5, "reg_lambda": 4.0},
        "AST": {"max_depth": 4, "min_child_weight": 20, "colsample_bytree": 0.75, "reg_alpha": 1.5, "reg_lambda": 3.0},
        "REB": {"max_depth": 4, "min_child_weight": 18, "reg_lambda": 2.5},
    }
    base.update(overrides.get(market, {}))
    return base


def calibrate_conformal_dispersion(
    cal_df: pd.DataFrame,
    cal_preds: np.ndarray,
    market: str,
) -> tuple[float, float, float]:
    """Calibrates 80% conformal dispersion scale strictly on prop-eligible rotation players."""
    y_all = pd.to_numeric(cal_df[market], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    min_l5 = pd.to_numeric(cal_df["MIN_L5"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    min_l10 = pd.to_numeric(cal_df["MIN_L10"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    gp = pd.to_numeric(cal_df.get("GP_PRIOR", 10.0), errors="coerce").fillna(10.0).to_numpy(dtype=float)
    l10 = pd.to_numeric(cal_df[f"{market}_L10"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    min_l10_floor = 0.45 if market == "FG3M" else (1.5 if market == "AST" else 1.0)
    rot_mask = (gp >= 5.0) & (np.maximum(min_l5, min_l10) >= 16.0) & (l10 >= min_l10_floor)
    if int(rot_mask.sum()) >= 80:
        y_eval = y_all[rot_mask]
        p_eval = cal_preds[rot_mask]
    else:
        y_eval = y_all
        p_eval = cal_preds

    q_mid = len(QUANTILES) // 2
    cov_80 = float(np.mean((y_eval >= p_eval[:, 0]) & (y_eval <= p_eval[:, -1])))
    target_cov = min(0.95, 0.80 * (1.0 + 1.0 / (len(y_eval) + 1.0)))
    disp_scale = 1.0
    cal_cov = cov_80
    if cov_80 < target_cov:
        q_med = p_eval[:, q_mid]
        for s in np.linspace(1.00, 1.40, 81):
            q_lo = np.maximum(0.0, q_med + s * (p_eval[:, 0] - q_med))
            q_hi = np.maximum(0.0, q_med + s * (p_eval[:, -1] - q_med))
            c_s = float(np.mean((y_eval >= q_lo) & (y_eval <= q_hi)))
            disp_scale = float(s)
            cal_cov = c_s
            if c_s >= target_cov:
                break
    return round(disp_scale, 3), cov_80, cal_cov


def attach_stage1_min_features(
    train_df: pd.DataFrame,
    eval_dfs: list[pd.DataFrame],
) -> tuple[xgb.Booster, pd.DataFrame, list[pd.DataFrame]]:
    """Fits Stage-1 expected minutes model with 4-fold OOF predictions on train_df (zero leakage)."""
    tr = train_df.copy().reset_index(drop=True)
    evals = [e.copy() for e in eval_dfs]

    min_params = {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "max_depth": 4,
        "learning_rate": 0.04,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 15,
        "reg_alpha": 1.0,
        "reg_lambda": 2.5,
        "seed": 42,
    }

    y_min = pd.to_numeric(tr["MIN"], errors="coerce").fillna(0.0).values
    w_tr = compute_rotation_sample_weights(tr)
    oof_min = np.full(len(tr), np.nan, dtype=float)
    unique_dates = np.sort(tr["GAME_DATE_DT"].dropna().unique())
    if len(unique_dates) >= 10:
        # Strictly causal expanding date folds: block k predicts only from dates < block_k_start
        date_folds = np.array_split(unique_dates, 5)
        for fold_idx in range(1, len(date_folds)):
            f_dates = date_folds[fold_idx]
            if len(f_dates) == 0:
                continue
            f_start = f_dates[0]
            fit_mask = (tr["GAME_DATE_DT"] < f_start).values
            val_mask = tr["GAME_DATE_DT"].isin(f_dates).values
            if fit_mask.sum() < 150 or val_mask.sum() == 0:
                continue
            d_fit = xgb.DMatrix(
                tr.loc[fit_mask, MIN_FEATURE_COLUMNS],
                label=y_min[fit_mask],
                weight=w_tr[fit_mask],
                feature_names=MIN_FEATURE_COLUMNS,
            )
            d_val = xgb.DMatrix(tr.loc[val_mask, MIN_FEATURE_COLUMNS], feature_names=MIN_FEATURE_COLUMNS)
            bst_f = xgb.train(min_params, d_fit, num_boost_round=105, verbose_eval=False)
            oof_min[val_mask] = np.clip(bst_f.predict(d_val), 4.0, 44.0)

    fallback_tr = np.clip(0.55 * tr["MIN_L5"].values + 0.45 * tr["MIN_L10"].values, 4.0, 44.0)
    tr["MIN_HAT"] = np.where(np.isfinite(oof_min), oof_min, fallback_tr)

    d_full_min = xgb.DMatrix(tr[MIN_FEATURE_COLUMNS], label=y_min, weight=w_tr, feature_names=MIN_FEATURE_COLUMNS)
    min_bst = xgb.train(min_params, d_full_min, num_boost_round=105, verbose_eval=False)

    for e_df in evals:
        if not e_df.empty:
            d_e = xgb.DMatrix(e_df[MIN_FEATURE_COLUMNS], feature_names=MIN_FEATURE_COLUMNS)
            e_df["MIN_HAT"] = np.clip(min_bst.predict(d_e), 4.0, 44.0)
        else:
            e_df["MIN_HAT"] = 0.0

    for frame in [tr] + evals:
        for mkt in ("PTS", "REB", "AST", "FG3M"):
            frame[f"{mkt}_RXM_PROJ"] = frame[f"{mkt}_PM_PIT"] * frame["MIN_HAT"]
        frame["PTS_EFF_PROJ"] = frame["TSA_PM_PIT"] * frame["MIN_HAT"] * 2.0 * frame["TS_PCT_PIT"]
        frame["FG3M_EFF_PROJ"] = frame["FG3A_PM_PIT"] * frame["MIN_HAT"] * frame["FG3_PCT_PIT"]

    return min_bst, tr, evals


def build_training_matrix() -> pd.DataFrame:
    if not GAME_LOGS_PATH.exists():
        raise FileNotFoundError(f"Missing game logs: {GAME_LOGS_PATH}")

    logs = pd.read_csv(GAME_LOGS_PATH, encoding="utf-8-sig", low_memory=False)
    logs.columns = [str(c).strip().upper() for c in logs.columns]

    name_col = "PLAYER_NAME_CLEAN" if "PLAYER_NAME_CLEAN" in logs.columns else "PLAYER_NAME"
    logs["PLAYER_KEY"] = logs[name_col].apply(normalize_name)
    logs["GAME_DATE_DT"] = pd.to_datetime(logs["GAME_DATE"], errors="coerce")
    logs["GAME_DATE_ISO"] = logs["GAME_DATE_DT"].dt.strftime("%Y-%m-%d")
    logs = (
        logs.dropna(subset=["PLAYER_KEY", "GAME_DATE_DT"])
        .sort_values(["PLAYER_KEY", "GAME_DATE_DT", "GAME_ID"])
        .reset_index(drop=True)
    )

    num_cols = ["MIN", "PTS", "REB", "AST", "FG3M", "FGM", "FGA", "FG3A", "FTA", "OREB", "DREB", "TOV", "PF", "BLK", "IS_HOME"]
    for col in num_cols:
        if col in logs.columns:
            logs[col] = pd.to_numeric(logs[col], errors="coerce").fillna(0.0)
        else:
            logs[col] = 0.0

    logs["GAME_ID"] = logs["GAME_ID"].astype(str).str.strip().str.zfill(10)
    if "TEAM_ABBREVIATION" in logs.columns:
        logs["TEAM_ABBREVIATION"] = logs["TEAM_ABBREVIATION"].astype(str).str.strip().str.upper()
    if "OPP_ABBR" in logs.columns:
        logs["OPP_ABBR"] = logs["OPP_ABBR"].astype(str).str.strip().str.upper()

    # Leak-free missing rotation teammate minutes (strictly prior 5 team games)
    logs["TEAM_VACATED_MIN_PIT"] = _compute_team_vacated_minutes_pit(logs)

    if PBP_GAME_PATH.exists():
        pbp_g = pd.read_csv(PBP_GAME_PATH, encoding="utf-8-sig", low_memory=False)
        pbp_g.columns = [str(c).strip().upper() for c in pbp_g.columns]
        if {"GAME_DATE", "PLAYER_NAME"}.issubset(pbp_g.columns):
            pbp_g["PLAYER_KEY"] = pbp_g["PLAYER_NAME"].apply(normalize_name)
            pbp_g["GAME_DATE_ISO"] = pd.to_datetime(pbp_g["GAME_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
            keep = [c for c in ["GAME_DATE_ISO", "PLAYER_KEY", "PBP_OBS", "EARLY_FOUL_TROUBLE", "Q4_SHOTS", "TOT_SHOTS"] if c in pbp_g.columns]
            pbp_dedup = pbp_g[keep].drop_duplicates(subset=["GAME_DATE_ISO", "PLAYER_KEY"], keep="last")
            logs = logs.merge(pbp_dedup, on=["GAME_DATE_ISO", "PLAYER_KEY"], how="left")

    for p_col in ("PBP_OBS", "EARLY_FOUL_TROUBLE", "Q4_SHOTS", "TOT_SHOTS"):
        if p_col not in logs.columns:
            logs[p_col] = 0.0
        else:
            logs[p_col] = pd.to_numeric(logs[p_col], errors="coerce").fillna(0.0)

    if {"GAME_ID", "TEAM_ABBREVIATION", "OPP_ABBR"}.issubset(logs.columns):
        tg = (
            logs.groupby(["GAME_ID", "GAME_DATE_DT", "TEAM_ABBREVIATION", "OPP_ABBR"], as_index=False)
            .agg(
                TM_MIN=("MIN", "sum"),
                TM_PTS=("PTS", "sum"),
                TM_FGM=("FGM", "sum"),
                TM_FGA=("FGA", "sum"),
                TM_FTA=("FTA", "sum"),
                TM_OREB=("OREB", "sum"),
                TM_DREB=("DREB", "sum"),
                TM_REB=("REB", "sum"),
                TM_AST=("AST", "sum"),
                TM_FG3M=("FG3M", "sum"),
                TM_TOV=("TOV", "sum"),
            )
        )
        tg["TM_USG_DENOM"] = tg["TM_FGA"] + 0.44 * tg["TM_FTA"] + tg["TM_TOV"]
        tg["TM_POSS"] = np.maximum(1.0, tg["TM_FGA"] + 0.44 * tg["TM_FTA"] - tg["TM_OREB"] + tg["TM_TOV"])
        tg_opp = tg[
            ["GAME_ID", "TEAM_ABBREVIATION", "TM_PTS", "TM_POSS", "TM_OREB", "TM_REB", "TM_AST", "TM_FG3M"]
        ].rename(
            columns={
                "TEAM_ABBREVIATION": "OPP_ABBR",
                "TM_PTS": "OPP_PTS_G",
                "TM_POSS": "OPP_POSS_G",
                "TM_OREB": "OPP_OREB_G",
                "TM_REB": "OPP_REB_G",
                "TM_AST": "OPP_AST_G",
                "TM_FG3M": "OPP_FG3M_G",
            }
        )
        tg = tg.merge(tg_opp, on=["GAME_ID", "OPP_ABBR"], how="left")
        tg["GAME_POSS"] = np.where(pd.notna(tg["OPP_POSS_G"]), 0.5 * (tg["TM_POSS"] + tg["OPP_POSS_G"]), tg["TM_POSS"])
        tg["GAME_MIN"] = np.clip(tg["TM_MIN"] / 5.0, 48.0, 73.0)
        tg["GAME_PACE"] = tg["GAME_POSS"] * (48.0 / tg["GAME_MIN"])
        tg["GAME_OFF_RTG"] = 100.0 * (tg["TM_PTS"] / np.maximum(1.0, tg["GAME_POSS"]))
        tg["GAME_DEF_RTG"] = 100.0 * (tg["OPP_PTS_G"].fillna(tg["TM_PTS"]) / np.maximum(1.0, tg["GAME_POSS"]))
        tg["GAME_NET_RTG"] = tg["GAME_OFF_RTG"] - tg["GAME_DEF_RTG"]
        tg["GAME_REB_PCT"] = tg["TM_REB"] / np.maximum(1.0, tg["TM_REB"] + tg["OPP_REB_G"].fillna(tg["TM_REB"]))

        tg = tg.sort_values(["TEAM_ABBREVIATION", "GAME_DATE_DT", "GAME_ID"]).reset_index(drop=True)
        t_gp_prior = tg.groupby("TEAM_ABBREVIATION", sort=False).cumcount().astype(float)
        eb_k = 5.0
        for g_col, prior_mu, out_col in [
            ("GAME_DEF_RTG", 112.0, "PIT_DEF_RATING"),
            ("GAME_NET_RTG", 0.0, "PIT_NET_RTG"),
            ("GAME_PACE", 99.0, "PIT_PACE"),
            ("GAME_REB_PCT", 0.50, "PIT_REB_PCT"),
            ("OPP_PTS_G", 113.5, "PIT_PTS_ALLOWED_PG"),
            ("OPP_REB_G", 44.0, "PIT_REB_ALLOWED_PG"),
            ("OPP_AST_G", 26.0, "PIT_AST_ALLOWED_PG"),
            ("OPP_FG3M_G", 13.0, "PIT_FG3M_ALLOWED_PG"),
        ]:
            prior_sum = (
                tg.groupby("TEAM_ABBREVIATION", sort=False)[g_col]
                .transform(lambda s: s.shift(1).expanding().sum())
                .fillna(0.0)
            )
            tg[out_col] = (prior_sum + eb_k * prior_mu) / (t_gp_prior + eb_k)

        logs = logs.merge(
            tg[[
                "GAME_ID", "TEAM_ABBREVIATION", "TM_MIN", "TM_USG_DENOM", "TM_FGM",
                "TM_OREB", "TM_DREB", "TM_REB", "TM_FG3M", "OPP_OREB_G", "OPP_REB_G", "PIT_PACE", "PIT_NET_RTG",
            ]].rename(columns={"PIT_NET_RTG": "TEAM_NET_RTG_PIT"}).drop_duplicates(
                ["GAME_ID", "TEAM_ABBREVIATION"]
            ),
            on=["GAME_ID", "TEAM_ABBREVIATION"],
            how="left",
        )
        opp_pit = tg[
            [
                "GAME_ID",
                "TEAM_ABBREVIATION",
                "PIT_DEF_RATING",
                "PIT_NET_RTG",
                "PIT_PACE",
                "PIT_REB_PCT",
                "PIT_PTS_ALLOWED_PG",
                "PIT_REB_ALLOWED_PG",
                "PIT_AST_ALLOWED_PG",
                "PIT_FG3M_ALLOWED_PG",
            ]
        ].rename(
            columns={
                "TEAM_ABBREVIATION": "OPP_ABBR",
                "PIT_DEF_RATING": "OPP_DEF_RATING",
                "PIT_NET_RTG": "OPP_NET_RTG_PIT",
                "PIT_PACE": "OPP_PACE",
                "PIT_REB_PCT": "OPP_REB_PCT",
                "PIT_PTS_ALLOWED_PG": "OPP_PTS_ALLOWED_PG",
                "PIT_REB_ALLOWED_PG": "OPP_REB_ALLOWED_PG",
                "PIT_AST_ALLOWED_PG": "OPP_AST_ALLOWED_PG",
                "PIT_FG3M_ALLOWED_PG": "OPP_FG3M_ALLOWED_PG",
            }
        )
        logs = logs.merge(opp_pit.drop_duplicates(["GAME_ID", "OPP_ABBR"]), on=["GAME_ID", "OPP_ABBR"], how="left")
        logs["ABS_NET_RTG_DIFF_PIT"] = (
            pd.to_numeric(logs["TEAM_NET_RTG_PIT"], errors="coerce").fillna(0.0)
            - pd.to_numeric(logs["OPP_NET_RTG_PIT"], errors="coerce").fillna(0.0)
        ).abs()
        logs = logs.sort_values(["PLAYER_KEY", "GAME_DATE_DT", "GAME_ID"]).reset_index(drop=True)

    grp = logs.groupby("PLAYER_KEY", sort=False)
    logs["GP_PRIOR"] = grp.cumcount().astype(float)
    logs["REST_DAYS"] = grp["GAME_DATE_DT"].diff().dt.days.fillna(3.0).clip(1.0, 7.0)
    logs["IS_B2B"] = (logs["REST_DAYS"] == 1.0).astype(float)

    for stat in ["MIN", "PTS", "REB", "AST", "FG3M"]:
        shifted = grp[stat].shift(1)
        s_grp = shifted.groupby(logs["PLAYER_KEY"], sort=False)
        if stat == "MIN":
            logs["MIN_L3"] = s_grp.transform(lambda s: s.rolling(3, min_periods=1).mean())
        logs[f"{stat}_L5"] = s_grp.transform(lambda s: s.rolling(5, min_periods=1).mean())
        logs[f"{stat}_L10"] = s_grp.transform(lambda s: s.rolling(10, min_periods=1).mean())
        if stat == "MIN":
            logs["MIN_L3_DELTA"] = logs["MIN_L3"] - logs["MIN_L10"]
        logs[f"{stat}_STD10"] = s_grp.transform(lambda s: s.rolling(10, min_periods=2).std(ddof=1))
        logs[f"{stat}_SEASON"] = s_grp.transform(lambda s: s.expanding(min_periods=1).mean())

    for stat in ["FGA", "FG3A"]:
        shifted = grp[stat].shift(1)
        s_grp = shifted.groupby(logs["PLAYER_KEY"], sort=False)
        logs[f"{stat}_L5"] = s_grp.transform(lambda s: s.rolling(5, min_periods=1).mean())
        logs[f"{stat}_L10"] = s_grp.transform(lambda s: s.rolling(10, min_periods=1).mean())

    for stat in ["FTA", "OREB", "DREB", "TOV", "PF"]:
        shifted = grp[stat].shift(1)
        s_grp = shifted.groupby(logs["PLAYER_KEY"], sort=False)
        logs[f"{stat}_L10"] = s_grp.transform(lambda s: s.rolling(10, min_periods=1).mean())

    logs["_POSS_USED"] = logs["FGA"] + 0.44 * logs["FTA"] + logs["TOV"]
    logs["_TM_MIN_5"] = pd.to_numeric(logs.get("TM_MIN", 240.0), errors="coerce").fillna(240.0) / 5.0
    logs["_TM_USG_DENOM"] = pd.to_numeric(logs.get("TM_USG_DENOM", 111.5), errors="coerce").fillna(111.5)
    logs["_TM_FGM"] = pd.to_numeric(logs.get("TM_FGM", 41.0), errors="coerce").fillna(41.0)
    logs["_TM_OREB"] = pd.to_numeric(logs.get("TM_OREB", 11.0), errors="coerce").fillna(11.0)
    logs["_TM_DREB"] = pd.to_numeric(logs.get("TM_DREB", 33.0), errors="coerce").fillna(33.0)
    logs["_TM_REB"] = pd.to_numeric(logs.get("TM_REB", 44.0), errors="coerce").fillna(44.0)
    logs["_TM_FG3M"] = pd.to_numeric(logs.get("TM_FG3M", 13.0), errors="coerce").fillna(13.0)
    _tm_min5_safe = np.maximum(48.0, logs["_TM_MIN_5"])
    _min_frac = np.clip(logs["MIN"] / _tm_min5_safe, 0.0, 1.0)
    logs["_OC_REB_OPP"] = _min_frac * (logs["_TM_REB"] + pd.to_numeric(logs.get("OPP_REB_G", 44.0), errors="coerce").fillna(44.0))
    logs["_OC_DREB_OPP"] = _min_frac * (logs["_TM_DREB"] + pd.to_numeric(logs.get("OPP_OREB_G", 11.0), errors="coerce").fillna(11.0))
    logs["_OC_AST_OPP"] = np.maximum(0.0, _min_frac * logs["_TM_FGM"] - logs["FGM"])
    logs["_TSA"] = logs["FGA"] + 0.44 * logs["FTA"]
    logs = logs.copy()
    grp = logs.groupby("PLAYER_KEY", sort=False)

    def _prior_exp_sum(col_name: str) -> pd.Series:
        return grp[col_name].shift(1).groupby(logs["PLAYER_KEY"], sort=False).transform(lambda s: s.expanding(min_periods=1).sum()).fillna(0.0)

    poss_sea = _prior_exp_sum("_POSS_USED")
    min_sea = _prior_exp_sum("MIN")
    tm_min5_sea = _prior_exp_sum("_TM_MIN_5")
    tm_usg_sea = _prior_exp_sum("_TM_USG_DENOM")
    pit_usg = np.where((min_sea > 5.0) & (tm_usg_sea > 10.0), (poss_sea * tm_min5_sea) / (min_sea * tm_usg_sea), np.nan)
    logs["PIT_USG_PROXY"] = np.clip(pit_usg, 0.05, 0.45)

    fta_sea = _prior_exp_sum("FTA")
    fta_per36 = np.where(min_sea > 10.0, 36.0 * (fta_sea / min_sea), np.nan)
    logs["PIT_WHISTLE_PROXY"] = np.round(np.clip(0.88 + 0.024 * fta_per36, 0.85, 1.15), 3)

    pts_prior = _prior_exp_sum("PTS")
    reb_prior = _prior_exp_sum("REB")
    ast_prior = _prior_exp_sum("AST")
    fg3m_prior = _prior_exp_sum("FG3M")
    fg3a_prior = _prior_exp_sum("FG3A")
    fga_prior = _prior_exp_sum("FGA")
    oreb_prior = _prior_exp_sum("OREB")
    dreb_prior = _prior_exp_sum("DREB")
    tm_oreb_prior = _prior_exp_sum("_TM_OREB")
    tm_dreb_prior = _prior_exp_sum("_TM_DREB")
    tm_reb_prior = _prior_exp_sum("_TM_REB")
    tm_fgm_prior = _prior_exp_sum("_TM_FGM")
    pbp_obs_prior = _prior_exp_sum("PBP_OBS")
    ef_prior = _prior_exp_sum("EARLY_FOUL_TROUBLE")
    q4_shots_prior = _prior_exp_sum("Q4_SHOTS")
    tot_shots_prior = _prior_exp_sum("TOT_SHOTS")

    # Empirical Bayes per-minute rates (k=120 prior minutes)
    logs["PTS_PM_PIT"] = (pts_prior + 120.0 * 0.460) / (min_sea + 120.0)
    logs["REB_PM_PIT"] = (reb_prior + 120.0 * 0.180) / (min_sea + 120.0)
    logs["AST_PM_PIT"] = (ast_prior + 120.0 * 0.110) / (min_sea + 120.0)
    logs["FG3M_PM_PIT"] = (fg3m_prior + 120.0 * 0.055) / (min_sea + 120.0)

    tsa_prior = _prior_exp_sum("_TSA")
    tm_fg3m_prior = _prior_exp_sum("_TM_FG3M")
    oc_reb_prior = _prior_exp_sum("_OC_REB_OPP")
    oc_dreb_prior = _prior_exp_sum("_OC_DREB_OPP")
    oc_ast_prior = _prior_exp_sum("_OC_AST_OPP")

    logs["FG3_PCT_PIT"] = (fg3m_prior + 80.0 * 0.36) / (fg3a_prior + 80.0)
    logs["FG3A_RATE_PIT"] = (fg3a_prior + 10.0 * 0.38) / (fga_prior + 10.0)
    logs["FTA_RATE_PIT"] = (fta_sea + 10.0 * 0.24) / (fga_prior + 10.0)
    logs["DREB_SHARE_PIT"] = (dreb_prior + 20.0) / (tm_dreb_prior + 165.0)
    logs["REB_SHARE_PIT"] = (reb_prior + 26.0) / (tm_reb_prior + 220.0)
    logs["AST_SHARE_PIT"] = (ast_prior + 15.0) / (tm_fgm_prior + 205.0)
    logs["TSA_PM_PIT"] = (tsa_prior + 120.0 * 0.400) / (min_sea + 120.0)
    logs["TS_PCT_PIT"] = (pts_prior + 100.0 * 2.0 * 0.575) / (2.0 * (tsa_prior + 100.0))
    logs["FG3A_PM_PIT"] = (fg3a_prior + 120.0 * 0.155) / (min_sea + 120.0)
    logs["DREB_PCT_PIT"] = (dreb_prior + 70.0 * 0.150) / (oc_dreb_prior + 70.0)
    logs["REB_PCT_PIT"] = (reb_prior + 100.0 * 0.100) / (oc_reb_prior + 100.0)
    logs["AST_PCT_PIT"] = (ast_prior + 60.0 * 0.145) / (oc_ast_prior + 60.0)
    blk_prior = _prior_exp_sum("BLK")
    tov_prior = _prior_exp_sum("TOV")
    fgm_prior_pit = _prior_exp_sum("FGM")
    logs["OREB_SHARE_PIT"] = (oreb_prior + 6.0) / (tm_oreb_prior + 55.0)
    logs["FG3M_SHARE_PIT"] = (fg3m_prior + 6.0) / (tm_fg3m_prior + 65.0)
    logs["PTS_3PT_SHARE_PIT"] = (3.0 * fg3m_prior + 15.0 * 0.300) / (pts_prior + 15.0)
    logs["PTS_2PT_SHARE_PIT"] = (2.0 * np.maximum(0.0, fgm_prior_pit - fg3m_prior) + 15.0 * 0.500) / (pts_prior + 15.0)
    logs["BLK_PM_PIT"] = (blk_prior + 120.0 * 0.020) / (min_sea + 120.0)
    logs["AST_TO_PIT"] = (ast_prior + 15.0 * 1.80) / (tov_prior + 15.0)
    logs["EARLY_FOUL_RATE_PIT"] = (ef_prior + 10.0 * 0.060) / (pbp_obs_prior + 10.0)
    logs["Q4_SHOT_SHARE_PIT"] = (q4_shots_prior + 20.0 * 0.240) / (tot_shots_prior + 20.0)

    fgm_l5 = grp["FGM"].shift(1).groupby(logs["PLAYER_KEY"], sort=False).transform(lambda s: s.rolling(5, min_periods=1).sum())
    fg3m_l5 = grp["FG3M"].shift(1).groupby(logs["PLAYER_KEY"], sort=False).transform(lambda s: s.rolling(5, min_periods=1).sum())
    fga_l5 = grp["FGA"].shift(1).groupby(logs["PLAYER_KEY"], sort=False).transform(lambda s: s.rolling(5, min_periods=1).sum())
    efg_l5 = np.where(fga_l5 > 0, (fgm_l5 + 0.5 * fg3m_l5) / fga_l5, 0.52)

    fgm_sea = _prior_exp_sum("FGM")
    efg_sea = np.where(fga_prior > 0, (fgm_sea + 0.5 * fg3m_prior) / fga_prior, 0.52)
    logs["EFG_DELTA_L5"] = efg_l5 - efg_sea

    logs["MIN_STD10"] = logs["MIN_STD10"].fillna(4.5)
    for stat, fallback in [("PTS", 3.5), ("REB", 2.25), ("AST", 1.75), ("FG3M", 0.95)]:
        logs[f"{stat}_STD10"] = logs[f"{stat}_STD10"].fillna(np.maximum(fallback, logs[f"{stat}_SEASON"] * 0.28))

    # Defragment DataFrame before final PIT column inserts (zero reads from QUANTUM_STABILIZED_INTEL.csv)
    logs = logs.copy()
    if "PIT_USG_PROXY" in logs.columns:
        logs["USG_PCT_STABLE"] = np.where(pd.notna(logs["PIT_USG_PROXY"]), logs["PIT_USG_PROXY"], 0.20)
    if "PIT_PACE" in logs.columns:
        logs["PACE_STABLE"] = np.where(pd.notna(logs["PIT_PACE"]), logs["PIT_PACE"], 99.0)
    if "PIT_WHISTLE_PROXY" in logs.columns:
        logs["WHISTLE_MULTIPLIER"] = np.where(pd.notna(logs["PIT_WHISTLE_PROXY"]), logs["PIT_WHISTLE_PROXY"], 0.98)

    defaults = {
        "USG_PCT_STABLE": 0.20,
        "PACE_STABLE": 99.0,
        "KINETIC_RATIO": 0.85,
        "FDI": 0.68,
        "WHISTLE_MULTIPLIER": 0.98,
        "EARLY_FOUL_RATE_PIT": 0.060,
        "Q4_SHOT_SHARE_PIT": 0.240,
        "OPP_DEF_RATING": 112.0,
        "OPP_PACE": 99.0,
        "OPP_REB_PCT": 0.50,
        "OPP_PTS_ALLOWED_PG": 113.5,
        "OPP_REB_ALLOWED_PG": 44.0,
        "OPP_AST_ALLOWED_PG": 26.0,
        "OPP_FG3M_ALLOWED_PG": 13.0,
        "ABS_NET_RTG_DIFF_PIT": 0.0,
        "TSA_PM_PIT": 0.400,
        "TS_PCT_PIT": 0.575,
        "FG3A_PM_PIT": 0.155,
        "DREB_PCT_PIT": 0.150,
        "REB_PCT_PIT": 0.100,
        "AST_PCT_PIT": 0.145,
        "MIN_L3_DELTA": 0.0,
        "OREB_SHARE_PIT": 0.1091,
        "FG3M_SHARE_PIT": 0.0923,
        "PTS_3PT_SHARE_PIT": 0.300,
        "PTS_2PT_SHARE_PIT": 0.500,
        "BLK_PM_PIT": 0.0200,
        "AST_TO_PIT": 1.8000,
        "TEAM_VACATED_MIN_PIT": 0.0,
    }
    for col, val in defaults.items():
        if col not in logs.columns:
            logs[col] = val
        else:
            logs[col] = pd.to_numeric(logs[col], errors="coerce").fillna(val)

    trainable = logs[logs["GP_PRIOR"] >= 3.0].copy()
    base_feats = [
        c for c in FEATURE_COLUMNS
        if c not in {"MIN_HAT", "PTS_RXM_PROJ", "REB_RXM_PROJ", "AST_RXM_PROJ", "FG3M_RXM_PROJ", "PTS_EFF_PROJ", "FG3M_EFF_PROJ"}
    ]
    for col in base_feats:
        trainable[col] = pd.to_numeric(trainable[col], errors="coerce").fillna(0.0)

    return trainable


def _eval_q_over_prob(milestone: float, quantiles: list[float], q_vals: np.ndarray) -> float:
    shifted = np.sort(np.maximum(0.0, np.asarray(q_vals, dtype=float)))
    qs = np.asarray(quantiles, dtype=float)
    knot_map: dict[float, float] = {}
    for x_val, q_prob in zip(shifted, qs):
        xk = round(float(x_val), 6)
        knot_map[xk] = max(knot_map.get(xk, 0.0), float(q_prob))
    ux = np.array(sorted(knot_map.keys()), dtype=float)
    uq = np.array([knot_map[k] for k in ux], dtype=float)
    if len(ux) < 2:
        base_x = float(ux[0]) if len(ux) == 1 else 0.0
        tail_q = float(uq[0]) if len(uq) == 1 else 0.50
        if milestone <= base_x:
            cdf_val = tail_q * math.exp(-max(0.0, base_x - milestone) / 0.75)
        else:
            cdf_val = 1.0 - max(0.055, (1.0 - min(0.90, tail_q)) * math.exp(-(milestone - base_x) / 0.75))
        return float(max(0.055, min(0.945, 1.0 - max(0.0, min(1.0, cdf_val)))))
    iqr_span = max(0.75, (ux[-1] - ux[0]) / 2.56)
    if milestone <= ux[0]:
        left_span = max(0.75, ux[1] - ux[0], 0.5 * iqr_span)
        cdf_val = uq[0] * math.exp(-max(0.0, ux[0] - milestone) / left_span)
    elif milestone >= ux[-1]:
        right_span = max(0.75, ux[-1] - ux[-2], 0.5 * iqr_span)
        cdf_val = 1.0 - (1.0 - uq[-1]) * math.exp(-max(0.0, milestone - ux[-1]) / right_span)
    elif len(ux) >= 3:
        cdf_val = float(PchipInterpolator(ux, uq, extrapolate=False)(milestone))
    else:
        cdf_val = float(np.interp(milestone, ux, uq))
    return float(max(0.055, min(0.945, 1.0 - max(0.0, min(1.0, cdf_val)))))


def fit_platt_calibration(
    cal_df: pd.DataFrame,
    cal_preds: np.ndarray,
    market: str,
    disp_scale: float,
) -> tuple[float, float, float, float, float, float]:
    """Fits L2-regularized logit intercept & slope strictly on held-out cal_df across 3 shifted lines."""
    q_mat = np.sort(np.maximum(0.0, np.asarray(cal_preds, dtype=float)), axis=1)
    if q_mat.shape[1] == 5 and abs(disp_scale - 1.0) > 1e-6:
        med = q_mat[:, 2:3]
        q_mat = np.sort(np.maximum(0.0, med + disp_scale * (q_mat - med)), axis=1)

    l10_arr = pd.to_numeric(cal_df[f"{market}_L10"], errors="coerce").fillna(0.0).values
    min_l5 = pd.to_numeric(cal_df["MIN_L5"], errors="coerce").fillna(0.0).values
    min_l10 = pd.to_numeric(cal_df["MIN_L10"], errors="coerce").fillna(0.0).values
    gp_arr = pd.to_numeric(cal_df.get("GP_PRIOR", 10.0), errors="coerce").fillna(10.0).values
    y_arr = pd.to_numeric(cal_df[market], errors="coerce").fillna(0.0).values

    p_list, y_list, w_delta_list = [], [], []
    min_l10_floor = 0.45 if market == "FG3M" else (1.5 if market == "AST" else 1.0)
    step = 1.0 if market in ("FG3M", "AST", "REB") else 2.0
    for i in range(len(cal_df)):
        if gp_arr[i] < 5.0 or max(min_l5[i], min_l10[i]) < 16.0 or l10_arr[i] < min_l10_floor:
            continue
        base_line = math.floor(float(l10_arr[i])) + 0.5
        for delta in (-step, 0.0, step):
            line = base_line + delta
            if line < 0.5:
                continue
            p_raw = _eval_q_over_prob(line, QUANTILES, q_mat[i])
            p_list.append(p_raw)
            y_list.append(1.0 if y_arr[i] > line else 0.0)
            w_delta_list.append(1.0 if delta == 0.0 else 0.35)

    if len(p_list) < 120:
        return 0.0, 1.0, float("nan"), float("nan"), float("nan"), float("nan")

    p_arr = np.clip(np.asarray(p_list, dtype=float), 1e-4, 1.0 - 1e-4)
    y_bin = np.asarray(y_list, dtype=float)
    logits = np.log(p_arr / (1.0 - p_arr))
    w_raw = np.asarray(w_delta_list, dtype=float) * np.exp(-0.5 * ((logits / 0.90) ** 2))
    w_norm = w_raw / max(1e-9, float(np.sum(w_raw)))

    brier_before = float(np.mean((p_arr - y_bin) ** 2))
    ll_before = float(-np.mean(y_bin * np.log(p_arr) + (1.0 - y_bin) * np.log(1.0 - p_arr)))

    def _obj(theta: np.ndarray) -> float:
        a, b = float(theta[0]), float(theta[1])
        z = np.clip(a + b * logits, -12.0, 12.0)
        p_c = 1.0 / (1.0 + np.exp(-z))
        p_c = np.clip(p_c, 1e-6, 1.0 - 1e-6)
        bce = -float(np.sum(w_norm * (y_bin * np.log(p_c) + (1.0 - y_bin) * np.log(1.0 - p_c))))
        return bce + 0.250 * (a ** 2) + 0.030 * ((b - 0.90) ** 2)

    res = minimize(_obj, x0=np.array([0.0, 0.90]), method="L-BFGS-B", bounds=[(-0.08, 0.08), (0.65, 1.00)])
    a_hat, b_hat = (float(res.x[0]), float(res.x[1])) if res.success else (0.0, 1.0)
    p_after = np.clip(1.0 / (1.0 + np.exp(-np.clip(a_hat + b_hat * logits, -12.0, 12.0))), 1e-6, 1.0 - 1e-6)
    brier_after = float(np.mean((p_after - y_bin) ** 2))
    ll_after = float(-np.mean(y_bin * np.log(p_after) + (1.0 - y_bin) * np.log(1.0 - p_after)))
    return round(a_hat, 4), round(b_hat, 4), brier_before, brier_after, ll_before, ll_after


def _chronological_three_way_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    unique_dates = np.sort(df["GAME_DATE_DT"].dropna().unique())
    if len(unique_dates) >= 10:
        es_idx = max(1, int(len(unique_dates) * 0.72))
        cal_idx = max(es_idx + 1, int(len(unique_dates) * 0.86))
        if cal_idx < len(unique_dates):
            es_cut = unique_dates[es_idx]
            cal_cut = unique_dates[cal_idx]
            tr = df[df["GAME_DATE_DT"] < es_cut]
            es = df[(df["GAME_DATE_DT"] >= es_cut) & (df["GAME_DATE_DT"] < cal_cut)]
            cal = df[df["GAME_DATE_DT"] >= cal_cut]
            if not tr.empty and not es.empty and not cal.empty:
                return tr, es, cal

    ordered = df.sort_values(["GAME_DATE_DT", "GAME_ID"]).reset_index(drop=True)
    n = len(ordered)
    i1 = max(1, int(n * 0.72))
    i2 = max(i1 + 1, int(n * 0.86))
    return ordered.iloc[:i1], ordered.iloc[i1:i2], ordered.iloc[i2:]


def train_quantile_models() -> None:
    print("=" * 88)
    print("NBA LOGIC ENGINE -- TWO-STAGE MINUTES + QUANTILE XGBOOST TRAINER (V3.8 LEAK-FREE)")
    print("=" * 88)

    if not XGB_AVAILABLE:
        raise RuntimeError("xgboost is not installed in the active Python environment.")

    df = build_training_matrix()
    train_raw, es_raw, cal_raw = _chronological_three_way_split(df)
    print(
        f"[+] Trainable player-game rows: {len(df):,} "
        f"(Train: {len(train_raw):,}, ES-Val: {len(es_raw):,}, Conformal-Cal: {len(cal_raw):,})"
    )

    # Stage 1: Fit OOF Minutes model on train_raw; predict strictly out-of-sample on es_raw and cal_raw
    _, train_split, [es_split, cal_split] = attach_stage1_min_features(train_raw, [es_raw, cal_raw])
    cal_min_err = np.abs(pd.to_numeric(cal_split["MIN"], errors="coerce").fillna(0.0).values - cal_split["MIN_HAT"].values)
    min_cal_mae = float(np.mean(cal_min_err))
    rot_cal_mask = (cal_split["GP_PRIOR"].values >= 5.0) & (np.maximum(cal_split["MIN_L5"].values, cal_split["MIN_L10"].values) >= 16.0)
    min_cal_mae_rot = float(np.mean(cal_min_err[rot_cal_mask])) if rot_cal_mask.any() else min_cal_mae
    print(f"[+] Stage-1 MIN Brain (16f): Out-of-Sample Cal MAE = {min_cal_mae:.2f} min (Rotation >=16m: {min_cal_mae_rot:.2f} min)")

    # Refit final Stage-1 MIN brain on full dataset with OOF MIN_HAT for full Stage-2 training
    final_min_bst, df_full_s2, _ = attach_stage1_min_features(df, [])
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    min_out = MODELS_DIR / "omega_actual_min_brain.json"
    final_min_bst.save_model(str(min_out))

    w_tr = compute_rotation_sample_weights(train_split)
    w_es = compute_rotation_sample_weights(es_split)
    w_full = compute_rotation_sample_weights(df_full_s2)
    metrics_summary = {
        "MIN": {
            "n_features": len(MIN_FEATURE_COLUMNS),
            "val_mae": round(min_cal_mae, 3),
            "val_mae_rot": round(min_cal_mae_rot, 3),
        }
    }

    for market in ["PTS", "AST", "REB", "FG3M"]:
        m_feats = MARKET_FEATURE_COLUMNS[market]
        y_tr = pd.to_numeric(train_split[market], errors="coerce").fillna(0.0)
        y_es = pd.to_numeric(es_split[market], errors="coerce").fillna(0.0)
        y_cal = pd.to_numeric(cal_split[market], errors="coerce").fillna(0.0)
        y_full = pd.to_numeric(df_full_s2[market], errors="coerce").fillna(0.0)

        dtrain = xgb.QuantileDMatrix(train_split[m_feats], y_tr, weight=w_tr)
        des = xgb.QuantileDMatrix(es_split[m_feats], y_es, weight=w_es, ref=dtrain)

        params = get_market_xgb_params(market)

        es_bst = xgb.train(
            params,
            dtrain,
            num_boost_round=350,
            evals=[(dtrain, "train"), (des, "es")],
            early_stopping_rounds=25,
            verbose_eval=False,
        )

        raw_cal_preds = es_bst.predict(xgb.DMatrix(cal_split[m_feats], feature_names=m_feats))
        cal_preds = np.sort(np.maximum(0.0, raw_cal_preds), axis=1)
        q_mid = len(QUANTILES) // 2
        mae_q50 = float(np.mean(np.abs(y_cal.values - cal_preds[:, q_mid])))
        disp_scale, cov_80, cal_cov = calibrate_conformal_dispersion(cal_split, cal_preds, market)

        cal_a, cal_b, b_pre, b_post, ll_pre, ll_post = fit_platt_calibration(cal_split, cal_preds, market, disp_scale)

        best_iter = getattr(es_bst, "best_iteration", 349)
        best_rounds = max(25, int(best_iter) + 1)

        dfull = xgb.QuantileDMatrix(df_full_s2[m_feats], y_full, weight=w_full)
        final_bst = xgb.train(params, dfull, num_boost_round=best_rounds, verbose_eval=False)

        out_path = MODELS_DIR / f"omega_actual_{market.lower()}_brain.json"
        final_bst.save_model(str(out_path))

        gains = final_bst.get_score(importance_type="gain")
        top5 = sorted(gains.items(), key=lambda kv: kv[1], reverse=True)[:5]
        top5_str = ", ".join(f"{k}({v:.1f})" for k, v in top5)

        metrics_summary[market] = {
            "n_features": len(m_feats),
            "best_rounds": best_rounds,
            "val_mae_q50": round(mae_q50, 3),
            "val_interval_coverage": round(cov_80, 3),
            "dispersion_scale": round(disp_scale, 3),
            "val_calibrated_coverage": round(cal_cov, 3),
            "logit_intercept": cal_a,
            "logit_slope": cal_b,
            "cal_brier_before": round(b_pre, 4) if math.isfinite(b_pre) else None,
            "cal_brier_after": round(b_post, 4) if math.isfinite(b_post) else None,
            "cal_logloss_before": round(ll_pre, 4) if math.isfinite(ll_pre) else None,
            "cal_logloss_after": round(ll_post, 4) if math.isfinite(ll_post) else None,
        }
        print(
            f"[+] {market} ({len(m_feats)}f): Rounds={best_rounds} | Cal MAE={mae_q50:.3f} | "
            f"Cov={cov_80:.1%}->{cal_cov:.1%} (scale={disp_scale:.3f}) | "
            f"Platt=({cal_a:+.3f},{cal_b:.3f}) Brier {b_pre:.4f}->{b_post:.4f} | Top5: {top5_str}"
        )

    manifest = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_type": "xgb_quantile_v3_9",
        "quantiles": QUANTILES,
        "features": FEATURE_COLUMNS,
        "min_features": MIN_FEATURE_COLUMNS,
        "market_features": MARKET_FEATURE_COLUMNS,
        "validation_metrics": metrics_summary,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[+] Wrote V3.8 leak-free contract ({len(FEATURE_COLUMNS)} superset + MIN brain + Platt) -> {MANIFEST_PATH}")
    print("=" * 88)


if __name__ == "__main__":
    train_quantile_models()
