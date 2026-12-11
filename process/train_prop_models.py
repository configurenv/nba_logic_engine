#!/usr/bin/env python3
"""
NBA LOGIC ENGINE — GAME-LEVEL QUANTILE XGBOOST TRAINER (V3.1)
Inputs:
  - Logs/Forensic_Game_Logs.csv
  - Logs/QUANTUM_STABILIZED_INTEL.csv
  - Logs/League_Advanced_Stats.csv
Outputs:
  - Models/omega_actual_{pts,ast,reb,fg3m}_brain.json
  - Models/model_feature_manifest.json
"""

import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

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
TEAM_STATS_PATH = LOGS_DIR / "League_Advanced_Stats.csv"
MANIFEST_PATH = MODELS_DIR / "model_feature_manifest.json"

QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]

FEATURE_COLUMNS = [
    "IS_HOME",
    "REST_DAYS",
    "IS_B2B",
    "GP_PRIOR",
    "MIN_L5",
    "MIN_L10",
    "MIN_SEASON",
    "PTS_L5",
    "PTS_L10",
    "PTS_STD10",
    "PTS_SEASON",
    "REB_L5",
    "REB_L10",
    "REB_STD10",
    "REB_SEASON",
    "AST_L5",
    "AST_L10",
    "AST_STD10",
    "AST_SEASON",
    "FG3M_L5",
    "FG3M_L10",
    "FG3M_STD10",
    "FG3M_SEASON",
    "EFG_DELTA_L5",
    "USG_PCT_STABLE",
    "PACE_STABLE",
    "KINETIC_RATIO",
    "FDI",
    "WHISTLE_MULTIPLIER",
    "OPP_DEF_RATING",
    "OPP_PACE",
    "OPP_REB_PCT",
]


def normalize_name(name: str) -> str:
    if pd.isna(name):
        return ""
    decomposed = unicodedata.normalize("NFKD", str(name))
    ascii_str = decomposed.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", ascii_str).strip().upper()


def build_training_matrix() -> pd.DataFrame:
    if not GAME_LOGS_PATH.exists():
        raise FileNotFoundError(f"Missing game logs: {GAME_LOGS_PATH}")

    logs = pd.read_csv(GAME_LOGS_PATH, encoding="utf-8-sig", low_memory=False)
    logs.columns = [str(c).strip().upper() for c in logs.columns]

    name_col = "PLAYER_NAME_CLEAN" if "PLAYER_NAME_CLEAN" in logs.columns else "PLAYER_NAME"
    logs["PLAYER_KEY"] = logs[name_col].apply(normalize_name)
    logs["GAME_DATE_DT"] = pd.to_datetime(logs["GAME_DATE"], errors="coerce")
    logs = (
        logs.dropna(subset=["PLAYER_KEY", "GAME_DATE_DT"])
        .sort_values(["PLAYER_KEY", "GAME_DATE_DT", "GAME_ID"])
        .reset_index(drop=True)
    )

    for col in ["MIN", "PTS", "REB", "AST", "FG3M", "FGM", "FGA", "FTA", "OREB", "TOV", "IS_HOME"]:
        if col in logs.columns:
            logs[col] = pd.to_numeric(logs[col], errors="coerce").fillna(0.0)
        else:
            logs[col] = 0.0

    logs["GAME_ID"] = logs["GAME_ID"].astype(str).str.strip().str.zfill(10)
    if "TEAM_ABBREVIATION" in logs.columns:
        logs["TEAM_ABBREVIATION"] = logs["TEAM_ABBREVIATION"].astype(str).str.strip().str.upper()
    if "OPP_ABBR" in logs.columns:
        logs["OPP_ABBR"] = logs["OPP_ABBR"].astype(str).str.strip().str.upper()

    # Point-in-time team box totals & leak-free opponent ratings (Empirical Bayes k=5 prior)
    if {"GAME_ID", "TEAM_ABBREVIATION", "OPP_ABBR"}.issubset(logs.columns):
        tg = (
            logs.groupby(["GAME_ID", "GAME_DATE_DT", "TEAM_ABBREVIATION", "OPP_ABBR"], as_index=False)
            .agg(
                TM_MIN=("MIN", "sum"),
                TM_PTS=("PTS", "sum"),
                TM_FGA=("FGA", "sum"),
                TM_FTA=("FTA", "sum"),
                TM_OREB=("OREB", "sum"),
                TM_REB=("REB", "sum"),
                TM_TOV=("TOV", "sum"),
            )
        )
        tg["TM_USG_DENOM"] = tg["TM_FGA"] + 0.44 * tg["TM_FTA"] + tg["TM_TOV"]
        tg["TM_POSS"] = np.maximum(1.0, tg["TM_FGA"] + 0.44 * tg["TM_FTA"] - tg["TM_OREB"] + tg["TM_TOV"])
        tg_opp = tg[["GAME_ID", "TEAM_ABBREVIATION", "TM_PTS", "TM_POSS", "TM_REB"]].rename(
            columns={
                "TEAM_ABBREVIATION": "OPP_ABBR",
                "TM_PTS": "OPP_PTS_G",
                "TM_POSS": "OPP_POSS_G",
                "TM_REB": "OPP_REB_G",
            }
        )
        tg = tg.merge(tg_opp, on=["GAME_ID", "OPP_ABBR"], how="left")
        tg["GAME_POSS"] = np.where(
            pd.notna(tg["OPP_POSS_G"]),
            0.5 * (tg["TM_POSS"] + tg["OPP_POSS_G"]),
            tg["TM_POSS"],
        )
        tg["GAME_MIN"] = np.clip(tg["TM_MIN"] / 5.0, 48.0, 73.0)
        tg["GAME_PACE"] = tg["GAME_POSS"] * (48.0 / tg["GAME_MIN"])
        tg["GAME_DEF_RTG"] = 100.0 * (tg["OPP_PTS_G"].fillna(tg["TM_PTS"]) / np.maximum(1.0, tg["GAME_POSS"]))
        tg["GAME_REB_PCT"] = tg["TM_REB"] / np.maximum(1.0, tg["TM_REB"] + tg["OPP_REB_G"].fillna(tg["TM_REB"]))

        tg = tg.sort_values(["TEAM_ABBREVIATION", "GAME_DATE_DT", "GAME_ID"]).reset_index(drop=True)
        t_gp_prior = tg.groupby("TEAM_ABBREVIATION", sort=False).cumcount().astype(float)
        eb_k = 5.0
        for g_col, prior_mu, out_col in [
            ("GAME_DEF_RTG", 112.0, "PIT_DEF_RATING"),
            ("GAME_PACE", 99.0, "PIT_PACE"),
            ("GAME_REB_PCT", 0.50, "PIT_REB_PCT"),
        ]:
            prior_sum = (
                tg.groupby("TEAM_ABBREVIATION", sort=False)[g_col]
                .transform(lambda s: s.shift(1).expanding().sum())
                .fillna(0.0)
            )
            tg[out_col] = (prior_sum + eb_k * prior_mu) / (t_gp_prior + eb_k)

        logs = logs.merge(
            tg[["GAME_ID", "TEAM_ABBREVIATION", "TM_MIN", "TM_USG_DENOM"]].drop_duplicates(
                ["GAME_ID", "TEAM_ABBREVIATION"]
            ),
            on=["GAME_ID", "TEAM_ABBREVIATION"],
            how="left",
        )
        opp_pit = tg[["GAME_ID", "TEAM_ABBREVIATION", "PIT_DEF_RATING", "PIT_PACE", "PIT_REB_PCT"]].rename(
            columns={
                "TEAM_ABBREVIATION": "OPP_ABBR",
                "PIT_DEF_RATING": "OPP_DEF_RATING",
                "PIT_PACE": "OPP_PACE",
                "PIT_REB_PCT": "OPP_REB_PCT",
            }
        )
        logs = logs.merge(
            opp_pit.drop_duplicates(["GAME_ID", "OPP_ABBR"]),
            on=["GAME_ID", "OPP_ABBR"],
            how="left",
        )
        logs = logs.sort_values(["PLAYER_KEY", "GAME_DATE_DT", "GAME_ID"]).reset_index(drop=True)

    # Strictly prior-game shifted features (zero target leakage)
    grp = logs.groupby("PLAYER_KEY", sort=False)
    logs["GP_PRIOR"] = grp.cumcount().astype(float)
    logs["REST_DAYS"] = grp["GAME_DATE_DT"].diff().dt.days.fillna(3.0).clip(1.0, 7.0)
    logs["IS_B2B"] = (logs["REST_DAYS"] == 1.0).astype(float)

    for stat in ["MIN", "PTS", "REB", "AST", "FG3M"]:
        shifted = grp[stat].shift(1)
        s_grp = shifted.groupby(logs["PLAYER_KEY"], sort=False)
        logs[f"{stat}_L5"] = s_grp.transform(lambda s: s.rolling(5, min_periods=1).mean())
        logs[f"{stat}_L10"] = s_grp.transform(lambda s: s.rolling(10, min_periods=1).mean())
        logs[f"{stat}_STD10"] = s_grp.transform(lambda s: s.rolling(10, min_periods=2).std(ddof=1))
        logs[f"{stat}_SEASON"] = s_grp.transform(lambda s: s.expanding(min_periods=1).mean())

    # Exact leak-free NBA USG% formula using team-game denominator (zero train/serve skew vs USG_PCT_ADVANCED)
    logs["_POSS_USED"] = logs["FGA"] + 0.44 * logs["FTA"] + logs["TOV"]
    logs["_TM_MIN_5"] = pd.to_numeric(logs.get("TM_MIN", 240.0), errors="coerce").fillna(240.0) / 5.0
    logs["_TM_USG_DENOM"] = pd.to_numeric(logs.get("TM_USG_DENOM", 111.5), errors="coerce").fillna(111.5)
    grp = logs.groupby("PLAYER_KEY", sort=False)
    poss_sea = grp["_POSS_USED"].shift(1).groupby(logs["PLAYER_KEY"], sort=False).transform(lambda s: s.expanding(min_periods=1).sum())
    min_sea = grp["MIN"].shift(1).groupby(logs["PLAYER_KEY"], sort=False).transform(lambda s: s.expanding(min_periods=1).sum())
    tm_min5_sea = grp["_TM_MIN_5"].shift(1).groupby(logs["PLAYER_KEY"], sort=False).transform(lambda s: s.expanding(min_periods=1).sum())
    tm_usg_sea = grp["_TM_USG_DENOM"].shift(1).groupby(logs["PLAYER_KEY"], sort=False).transform(lambda s: s.expanding(min_periods=1).sum())
    pit_usg = np.where((min_sea > 5.0) & (tm_usg_sea > 10.0), (poss_sea * tm_min5_sea) / (min_sea * tm_usg_sea), np.nan)
    logs["PIT_USG_PROXY"] = np.clip(pit_usg, 0.05, 0.45)

    # Prior L5 vs season eFG% delta
    fgm_l5 = grp["FGM"].shift(1).groupby(logs["PLAYER_KEY"], sort=False).transform(lambda s: s.rolling(5, min_periods=1).sum())
    fg3m_l5 = grp["FG3M"].shift(1).groupby(logs["PLAYER_KEY"], sort=False).transform(lambda s: s.rolling(5, min_periods=1).sum())
    fga_l5 = grp["FGA"].shift(1).groupby(logs["PLAYER_KEY"], sort=False).transform(lambda s: s.rolling(5, min_periods=1).sum())
    efg_l5 = np.where(fga_l5 > 0, (fgm_l5 + 0.5 * fg3m_l5) / fga_l5, 0.52)

    fgm_sea = grp["FGM"].shift(1).groupby(logs["PLAYER_KEY"], sort=False).transform(lambda s: s.expanding(min_periods=1).sum())
    fg3m_sea = grp["FG3M"].shift(1).groupby(logs["PLAYER_KEY"], sort=False).transform(lambda s: s.expanding(min_periods=1).sum())
    fga_sea = grp["FGA"].shift(1).groupby(logs["PLAYER_KEY"], sort=False).transform(lambda s: s.expanding(min_periods=1).sum())
    efg_sea = np.where(fga_sea > 0, (fgm_sea + 0.5 * fg3m_sea) / fga_sea, 0.52)
    logs["EFG_DELTA_L5"] = efg_l5 - efg_sea

    for stat, fallback in [("PTS", 3.5), ("REB", 2.25), ("AST", 1.75), ("FG3M", 0.95)]:
        logs[f"{stat}_STD10"] = logs[f"{stat}_STD10"].fillna(np.maximum(fallback, logs[f"{stat}_SEASON"] * 0.28))

    # Merge player tracking profile features from QUANTUM_STABILIZED_INTEL.csv
    if INTEL_PATH.exists():
        intel = pd.read_csv(INTEL_PATH, encoding="utf-8-sig")
        intel.columns = [str(c).strip().upper() for c in intel.columns]
        intel["PLAYER_KEY"] = intel["PLAYER_NAME"].apply(normalize_name)
        profile_cols = ["PLAYER_KEY", "USG_PCT_STABLE", "PACE_STABLE", "KINETIC_RATIO", "FDI", "WHISTLE_MULTIPLIER"]
        avail = [c for c in profile_cols if c in intel.columns]
        logs = logs.merge(intel[avail].drop_duplicates("PLAYER_KEY"), on="PLAYER_KEY", how="left")

    # Prefer point-in-time exact USG% over static end-of-period USG_PCT_STABLE
    if "PIT_USG_PROXY" in logs.columns:
        logs["USG_PCT_STABLE"] = np.where(
            pd.notna(logs["PIT_USG_PROXY"]),
            logs["PIT_USG_PROXY"],
            logs.get("USG_PCT_STABLE", 0.20),
        )

    defaults = {
        "USG_PCT_STABLE": 0.20,
        "PACE_STABLE": 99.0,
        "KINETIC_RATIO": 0.85,
        "FDI": 0.68,
        "WHISTLE_MULTIPLIER": 0.98,
        "OPP_DEF_RATING": 112.0,
        "OPP_PACE": 99.0,
        "OPP_REB_PCT": 0.50,
    }
    for col, val in defaults.items():
        if col not in logs.columns:
            logs[col] = val
        else:
            logs[col] = pd.to_numeric(logs[col], errors="coerce").fillna(val)

    trainable = logs[logs["GP_PRIOR"] >= 3.0].copy()
    for col in FEATURE_COLUMNS:
        trainable[col] = pd.to_numeric(trainable[col], errors="coerce").fillna(0.0)

    return trainable


def train_quantile_models() -> None:
    print("=" * 78)
    print("NBA LOGIC ENGINE — GAME-LEVEL QUANTILE XGBOOST TRAINER (V3.1)")
    print("=" * 78)

    if not XGB_AVAILABLE:
        raise RuntimeError("xgboost is not installed in the active Python environment.")

    df = build_training_matrix()
    cutoff = df["GAME_DATE_DT"].max() - pd.Timedelta(days=10)
    train_split = df[df["GAME_DATE_DT"] <= cutoff]
    val_split = df[df["GAME_DATE_DT"] > cutoff]
    print(f"[+] Trainable player-game rows: {len(df):,} (Train: {len(train_split):,}, Val: {len(val_split):,})")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    alpha_arr = np.array(QUANTILES, dtype=float)
    metrics_summary = {}

    for market in ["PTS", "AST", "REB", "FG3M"]:
        y_tr = pd.to_numeric(train_split[market], errors="coerce").fillna(0.0)
        y_va = pd.to_numeric(val_split[market], errors="coerce").fillna(0.0)
        y_full = pd.to_numeric(df[market], errors="coerce").fillna(0.0)

        dtrain = xgb.QuantileDMatrix(train_split[FEATURE_COLUMNS], y_tr)
        dval = xgb.QuantileDMatrix(val_split[FEATURE_COLUMNS], y_va, ref=dtrain)

        params = {
            "objective": "reg:quantileerror",
            "tree_method": "hist",
            "quantile_alpha": alpha_arr,
            "max_depth": 4,
            "learning_rate": 0.04,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 15,
            "reg_alpha": 1.0,
            "reg_lambda": 2.0,
            "seed": 42,
        }

        val_bst = xgb.train(
            params,
            dtrain,
            num_boost_round=350,
            evals=[(dtrain, "train"), (dval, "val")],
            early_stopping_rounds=25,
            verbose_eval=False,
        )

        val_preds = val_bst.predict(xgb.DMatrix(val_split[FEATURE_COLUMNS], feature_names=FEATURE_COLUMNS))
        q_mid = len(QUANTILES) // 2
        mae_q50 = float(np.mean(np.abs(y_va.values - val_preds[:, q_mid])))
        cov_80 = float(np.mean((y_va.values >= val_preds[:, 0]) & (y_va.values <= val_preds[:, -1])))

        # Split-conformal multiplicative dispersion calibration on held-out val_split
        target_cov = 0.80 * (1.0 + 1.0 / (len(y_va) + 1.0))
        disp_scale = 1.0
        cal_cov = cov_80
        if market in ("PTS", "AST", "REB") and cov_80 < target_cov:
            q_med_arr = val_preds[:, q_mid]
            for s in np.linspace(1.00, 1.35, 71):
                q_lo = np.maximum(0.0, q_med_arr + s * (val_preds[:, 0] - q_med_arr))
                q_hi = np.maximum(0.0, q_med_arr + s * (val_preds[:, -1] - q_med_arr))
                c_s = float(np.mean((y_va.values >= q_lo) & (y_va.values <= q_hi)))
                disp_scale = float(s)
                cal_cov = c_s
                if c_s >= target_cov:
                    break

        best_rounds = max(25, int(val_bst.best_iteration) + 1)

        dfull = xgb.QuantileDMatrix(df[FEATURE_COLUMNS], y_full)
        final_bst = xgb.train(params, dfull, num_boost_round=best_rounds, verbose_eval=False)

        out_path = MODELS_DIR / f"omega_actual_{market.lower()}_brain.json"
        final_bst.save_model(str(out_path))

        metrics_summary[market] = {
            "best_rounds": best_rounds,
            "val_mae_q50": round(mae_q50, 3),
            "val_interval_coverage": round(cov_80, 3),
            "dispersion_scale": round(disp_scale, 3),
            "val_calibrated_coverage": round(cal_cov, 3),
        }
        print(
            f"[+] {market}: Saved {out_path.name} | Rounds={best_rounds} | "
            f"Val Median MAE={mae_q50:.2f} | Raw Cov={cov_80:.1%} -> Cal Cov={cal_cov:.1%} (scale={disp_scale:.3f})"
        )

    manifest = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_type": "xgb_quantile_v3_1",
        "quantiles": QUANTILES,
        "features": FEATURE_COLUMNS,
        "validation_metrics": metrics_summary,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[+] Wrote feature contract -> {MANIFEST_PATH}")
    print("=" * 78)


if __name__ == "__main__":
    train_quantile_models()
