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

    for col in ["MIN", "PTS", "REB", "AST", "FG3M", "FGM", "FGA", "FTA", "TOV", "IS_HOME"]:
        if col in logs.columns:
            logs[col] = pd.to_numeric(logs[col], errors="coerce").fillna(0.0)
        else:
            logs[col] = 0.0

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

    # Point-in-time leak-free usage rate proxy (possessions used per minute vs team pace)
    logs["_POSS_USED"] = logs["FGA"] + 0.44 * logs["FTA"] + logs["TOV"]
    poss_sea = grp["_POSS_USED"].shift(1).groupby(logs["PLAYER_KEY"], sort=False).transform(lambda s: s.expanding(min_periods=1).sum())
    min_sea = grp["MIN"].shift(1).groupby(logs["PLAYER_KEY"], sort=False).transform(lambda s: s.expanding(min_periods=1).sum())
    pit_usg = np.where(min_sea > 5.0, (poss_sea / min_sea) * (48.0 / 100.0), np.nan)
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

    # Prefer point-in-time usage proxy over static end-of-period USG_PCT_STABLE to eliminate role-change leakage
    if "PIT_USG_PROXY" in logs.columns:
        logs["USG_PCT_STABLE"] = np.where(
            pd.notna(logs["PIT_USG_PROXY"]),
            logs["PIT_USG_PROXY"],
            logs.get("USG_PCT_STABLE", 0.20),
        )

    # Merge opponent ratings from League_Advanced_Stats.csv
    if TEAM_STATS_PATH.exists() and "OPP_ABBR" in logs.columns:
        teams = pd.read_csv(TEAM_STATS_PATH, encoding="utf-8-sig")
        teams.columns = [str(c).strip().upper() for c in teams.columns]
        if "TEAM_ABBREVIATION" in teams.columns:
            opp_df = teams[["TEAM_ABBREVIATION", "DEF_RATING", "PACE", "REB_PCT"]].rename(
                columns={
                    "TEAM_ABBREVIATION": "OPP_ABBR",
                    "DEF_RATING": "OPP_DEF_RATING",
                    "PACE": "OPP_PACE",
                    "REB_PCT": "OPP_REB_PCT",
                }
            )
            logs["OPP_ABBR"] = logs["OPP_ABBR"].astype(str).str.strip().str.upper()
            logs = logs.merge(opp_df.drop_duplicates("OPP_ABBR"), on="OPP_ABBR", how="left")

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
        best_rounds = max(25, int(val_bst.best_iteration) + 1)

        dfull = xgb.QuantileDMatrix(df[FEATURE_COLUMNS], y_full)
        final_bst = xgb.train(params, dfull, num_boost_round=best_rounds, verbose_eval=False)

        out_path = MODELS_DIR / f"omega_actual_{market.lower()}_brain.json"
        final_bst.save_model(str(out_path))

        metrics_summary[market] = {
            "best_rounds": best_rounds,
            "val_mae_q50": round(mae_q50, 3),
            "val_interval_coverage": round(cov_80, 3),
        }
        print(
            f"[+] {market}: Saved {out_path.name} | Rounds={best_rounds} | "
            f"Val Median MAE={mae_q50:.2f} | [q10, q90] Coverage={cov_80:.1%}"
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
