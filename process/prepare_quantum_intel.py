#!/usr/bin/env python3
"""
NBA LOGIC ENGINE -- DYNAMIC INTEL, ROLLING FEATURE, PER-MINUTE RATE & OPPONENT ALLOWANCE REFINERY (V2.4)
Inputs:
  - Logs/REGULAR_SEASON_MASTER_TELEMETRY.csv
  - Logs/Forensic_Game_Logs.csv
  - Logs/PBP_SITUATIONAL_FEATURES.csv (optional)
Outputs:
  - Logs/QUANTUM_STABILIZED_INTEL.csv
  - Logs/Team_Opponent_Allowances.csv
"""

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = BASE_DIR / "Logs"
REGULAR_PATH = LOGS_DIR / "REGULAR_SEASON_MASTER_TELEMETRY.csv"
GAME_LOGS_PATH = LOGS_DIR / "Forensic_Game_Logs.csv"
OUTPUT_PATH = LOGS_DIR / "QUANTUM_STABILIZED_INTEL.csv"
OPP_ALLOW_OUT = LOGS_DIR / "Team_Opponent_Allowances.csv"


def normalize_name(name: str) -> str:
    if pd.isna(name):
        return ""
    decomposed = unicodedata.normalize("NFKD", str(name))
    ascii_str = decomposed.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", ascii_str).strip().upper()


def export_team_opponent_allowances(df_logs: pd.DataFrame) -> dict[str, float]:
    """Computes serving-time Empirical Bayes (k=5) opponent allowances & team PIT pace matching train_prop_models.py."""
    req = {"GAME_ID", "GAME_DATE_DT", "TEAM_ABBREVIATION", "OPP_ABBR", "MIN", "PTS", "REB", "AST", "FG3M"}
    if df_logs.empty or not req.issubset(df_logs.columns):
        return {}

    logs = df_logs.copy()
    logs["GAME_ID"] = logs["GAME_ID"].astype(str).str.strip().str.zfill(10)
    logs["TEAM_ABBREVIATION"] = logs["TEAM_ABBREVIATION"].astype(str).str.strip().str.upper()
    logs["OPP_ABBR"] = logs["OPP_ABBR"].astype(str).str.strip().str.upper()

    tg = (
        logs.groupby(["GAME_ID", "GAME_DATE_DT", "TEAM_ABBREVIATION", "OPP_ABBR"], as_index=False)
        .agg(
            TM_MIN=("MIN", "sum"),
            TM_PTS=("PTS", "sum"),
            TM_FGA=("FGA", "sum"),
            TM_FTA=("FTA", "sum"),
            TM_OREB=("OREB", "sum"),
            TM_TOV=("TOV", "sum"),
            TM_REB=("REB", "sum"),
            TM_AST=("AST", "sum"),
            TM_FG3M=("FG3M", "sum"),
        )
    )
    tg["TM_POSS"] = np.maximum(1.0, tg["TM_FGA"] + 0.44 * tg["TM_FTA"] - tg["TM_OREB"] + tg["TM_TOV"])
    tg_opp = tg[["GAME_ID", "TEAM_ABBREVIATION", "TM_PTS", "TM_POSS", "TM_REB", "TM_AST", "TM_FG3M"]].rename(
        columns={
            "TEAM_ABBREVIATION": "OPP_ABBR",
            "TM_PTS": "OPP_PTS_G",
            "TM_POSS": "OPP_POSS_G",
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

    eb_k = 5.0
    rows = []
    team_pace_map: dict[str, float] = {}
    for abbr, grp in tg.groupby("TEAM_ABBREVIATION", sort=True):
        gp = float(len(grp))
        if gp <= 0:
            continue
        pace_pit = round((float(grp["GAME_PACE"].fillna(99.0).sum()) + eb_k * 99.0) / (gp + eb_k), 3)
        team_pace_map[abbr] = pace_pit
        rows.append({
            "TEAM_ABBREVIATION": abbr,
            "GP_DEF": int(gp),
            "OPP_PTS_ALLOWED_PG": round((float(grp["OPP_PTS_G"].fillna(113.5).sum()) + eb_k * 113.5) / (gp + eb_k), 3),
            "OPP_REB_ALLOWED_PG": round((float(grp["OPP_REB_G"].fillna(44.0).sum()) + eb_k * 44.0) / (gp + eb_k), 3),
            "OPP_AST_ALLOWED_PG": round((float(grp["OPP_AST_G"].fillna(26.0).sum()) + eb_k * 26.0) / (gp + eb_k), 3),
            "OPP_FG3M_ALLOWED_PG": round((float(grp["OPP_FG3M_G"].fillna(13.0).sum()) + eb_k * 13.0) / (gp + eb_k), 3),
            "TEAM_NET_RTG_PIT": round(float(grp["GAME_NET_RTG"].fillna(0.0).sum()) / (gp + eb_k), 3),
            "TEAM_PACE_PIT": pace_pit,
        })
    if rows:
        out_df = pd.DataFrame(rows).sort_values("TEAM_ABBREVIATION")
        out_df.to_csv(OPP_ALLOW_OUT, index=False, encoding="utf-8-sig")
        print(f"[+] Exported {len(out_df)} team opponent allowance profiles -> {OPP_ALLOW_OUT}")
    return team_pace_map


def compute_rolling_game_features(logs_path: Path) -> pd.DataFrame:
    """Computes L5/L10 rolling form, opportunity volume, per-minute EB rates, std devs, and opponent allowances."""
    if not logs_path.exists():
        print(f"[!] Warning: {logs_path.name} not found. Rolling features will fall back to season baselines.")
        return pd.DataFrame()

    df = pd.read_csv(logs_path, encoding="utf-8-sig", low_memory=False)
    df.columns = [str(c).strip().upper() for c in df.columns]

    name_col = "PLAYER_NAME_CLEAN" if "PLAYER_NAME_CLEAN" in df.columns else "PLAYER_NAME"
    df["PLAYER_KEY"] = df[name_col].apply(normalize_name)
    df["GAME_DATE_DT"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    df = df.dropna(subset=["PLAYER_KEY", "GAME_DATE_DT"]).sort_values(["PLAYER_KEY", "GAME_DATE_DT"])

    num_cols = ["MIN", "PTS", "REB", "AST", "FG3M", "FGM", "FGA", "FG3A", "FTA", "OREB", "DREB", "TOV", "PF", "BLK"]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            df[col] = 0.0

    if "GAME_ID" in df.columns:
        df["GAME_ID"] = df["GAME_ID"].astype(str).str.strip().str.zfill(10)
    if "TEAM_ABBREVIATION" in df.columns:
        df["TEAM_ABBREVIATION"] = df["TEAM_ABBREVIATION"].astype(str).str.strip().str.upper()

    team_pace_map = export_team_opponent_allowances(df)

    if "OPP_ABBR" in df.columns:
        df["OPP_ABBR"] = df["OPP_ABBR"].astype(str).str.strip().str.upper()
    if {"GAME_ID", "TEAM_ABBREVIATION"}.issubset(df.columns):
        tm_tot = (
            df.groupby(["GAME_ID", "TEAM_ABBREVIATION"], as_index=False)
            .agg(
                TM_MIN=("MIN", "sum"),
                TM_FGM=("FGM", "sum"),
                TM_FGA=("FGA", "sum"),
                TM_FTA=("FTA", "sum"),
                TM_TOV=("TOV", "sum"),
                TM_OREB=("OREB", "sum"),
                TM_DREB=("DREB", "sum"),
                TM_REB=("REB", "sum"),
                TM_FG3M=("FG3M", "sum"),
            )
        )
        tm_tot["TM_USG_DENOM"] = tm_tot["TM_FGA"] + 0.44 * tm_tot["TM_FTA"] + tm_tot["TM_TOV"]
        df = df.merge(tm_tot, on=["GAME_ID", "TEAM_ABBREVIATION"], how="left")
        if "OPP_ABBR" in df.columns:
            opp_tot = tm_tot[["GAME_ID", "TEAM_ABBREVIATION", "TM_OREB", "TM_REB"]].rename(
                columns={"TEAM_ABBREVIATION": "OPP_ABBR", "TM_OREB": "OPP_OREB_G", "TM_REB": "OPP_REB_G"}
            )
            df = df.merge(opp_tot, on=["GAME_ID", "OPP_ABBR"], how="left")
        else:
            df["OPP_OREB_G"], df["OPP_REB_G"] = 11.0, 44.0
    else:
        df["TM_MIN"], df["TM_FGM"], df["TM_DREB"], df["TM_REB"], df["TM_FG3M"] = 240.0, 41.0, 33.0, 44.0, 13.0
        df["TM_USG_DENOM"], df["OPP_OREB_G"], df["OPP_REB_G"] = 111.5, 11.0, 44.0

    df["_TM_MIN_5"] = pd.to_numeric(df["TM_MIN"], errors="coerce").fillna(240.0) / 5.0
    _tm_min5_safe = np.maximum(48.0, df["_TM_MIN_5"])
    _min_frac = np.clip(df["MIN"] / _tm_min5_safe, 0.0, 1.0)
    df["_OC_REB_OPP"] = _min_frac * (df["TM_REB"].fillna(44.0) + df["OPP_REB_G"].fillna(44.0))
    df["_OC_DREB_OPP"] = _min_frac * (df["TM_DREB"].fillna(33.0) + df["OPP_OREB_G"].fillna(11.0))
    df["_OC_AST_OPP"] = np.maximum(0.0, _min_frac * df["TM_FGM"].fillna(41.0) - df["FGM"])
    df["_TSA"] = df["FGA"] + 0.44 * df["FTA"]
    df["_POSS_USED"] = df["FGA"] + 0.44 * df["FTA"] + df["TOV"]

    records = []
    for player_key, grp in df.groupby("PLAYER_KEY", sort=False):
        n_games = len(grp)
        l3 = grp.tail(3)
        l5 = grp.tail(5)
        l10 = grp.tail(10)
        tot_min = float(grp["MIN"].sum())
        tm_min5_sum = float(grp["_TM_MIN_5"].sum())
        tm_usg_sum = float(grp["TM_USG_DENOM"].fillna(111.5).sum())
        usg_logs = (
            round(float(np.clip((grp["_POSS_USED"].sum() * tm_min5_sum) / (tot_min * tm_usg_sum), 0.05, 0.45)), 4)
            if (tot_min > 5.0 and tm_usg_sum > 10.0)
            else np.nan
        )

        fga_l5_sum = l5["FGA"].sum()
        efg_l5 = float((l5["FGM"].sum() + 0.5 * l5["FG3M"].sum()) / fga_l5_sum) if fga_l5_sum > 0 else np.nan
        fga_sea_sum = grp["FGA"].sum()
        efg_sea_logs = float((grp["FGM"].sum() + 0.5 * grp["FG3M"].sum()) / fga_sea_sum) if fga_sea_sum > 0 else np.nan
        fta_per36_logs = float(36.0 * (grp["FTA"].sum() / tot_min)) if tot_min > 10.0 else np.nan
        whistle_logs = round(float(np.clip(0.88 + 0.024 * fta_per36_logs, 0.85, 1.15)), 3) if not np.isnan(fta_per36_logs) else np.nan

        last_team = (
            str(grp["TEAM_ABBREVIATION"].dropna().iloc[-1]).strip().upper()
            if "TEAM_ABBREVIATION" in grp.columns and not grp["TEAM_ABBREVIATION"].dropna().empty
            else ""
        )
        records.append(
            {
                "PLAYER_NAME": player_key,
                "LAST_TEAM_ABBR": last_team,
                "GP_LOGS": n_games,
                "LAST_GAME_DATE": grp["GAME_DATE_DT"].iloc[-1].strftime("%Y-%m-%d"),
                "MIN_L3": round(float(l3["MIN"].mean()), 2),
                "MIN_L5": round(float(l5["MIN"].mean()), 2),
                "MIN_L10": round(float(l10["MIN"].mean()), 2),
                "MIN_L3_DELTA": round(float(l3["MIN"].mean() - l10["MIN"].mean()), 2),
                "MIN_SEASON_LOGS": round(float(grp["MIN"].mean()), 4),
                "PTS_SEASON_LOGS": round(float(grp["PTS"].mean()), 4),
                "REB_SEASON_LOGS": round(float(grp["REB"].mean()), 4),
                "AST_SEASON_LOGS": round(float(grp["AST"].mean()), 4),
                "FG3M_SEASON_LOGS": round(float(grp["FG3M"].mean()), 4),
                "USG_LOGS": usg_logs,
                "MIN_STD_10": round(float(l10["MIN"].std(ddof=1)), 2) if len(l10) > 1 else np.nan,
                "PTS_L5": round(float(l5["PTS"].mean()), 2),
                "PTS_L10": round(float(l10["PTS"].mean()), 2),
                "PTS_STD_10": round(float(l10["PTS"].std(ddof=1)), 2) if len(l10) > 1 else np.nan,
                "REB_L5": round(float(l5["REB"].mean()), 2),
                "REB_L10": round(float(l10["REB"].mean()), 2),
                "REB_STD_10": round(float(l10["REB"].std(ddof=1)), 2) if len(l10) > 1 else np.nan,
                "AST_L5": round(float(l5["AST"].mean()), 2),
                "AST_L10": round(float(l10["AST"].mean()), 2),
                "AST_STD_10": round(float(l10["AST"].std(ddof=1)), 2) if len(l10) > 1 else np.nan,
                "FG3M_L5": round(float(l5["FG3M"].mean()), 2),
                "FG3M_L10": round(float(l10["FG3M"].mean()), 2),
                "FG3M_STD_10": round(float(l10["FG3M"].std(ddof=1)), 2) if len(l10) > 1 else np.nan,
                "FGA_L5": round(float(l5["FGA"].mean()), 2),
                "FGA_L10": round(float(l10["FGA"].mean()), 2),
                "FG3A_L5": round(float(l5["FG3A"].mean()), 2),
                "FG3A_L10": round(float(l10["FG3A"].mean()), 2),
                "FTA_L10": round(float(l10["FTA"].mean()), 2),
                "OREB_L10": round(float(l10["OREB"].mean()), 2),
                "DREB_L10": round(float(l10["DREB"].mean()), 2),
                "TOV_L10": round(float(l10["TOV"].mean()), 2),
                "PF_L10": round(float(l10["PF"].mean()), 2),
                "PTS_PM_PIT": round(float((grp["PTS"].sum() + 120.0 * 0.460) / (tot_min + 120.0)), 4),
                "REB_PM_PIT": round(float((grp["REB"].sum() + 120.0 * 0.180) / (tot_min + 120.0)), 4),
                "AST_PM_PIT": round(float((grp["AST"].sum() + 120.0 * 0.110) / (tot_min + 120.0)), 4),
                "FG3M_PM_PIT": round(float((grp["FG3M"].sum() + 120.0 * 0.055) / (tot_min + 120.0)), 4),
                "FG3_PCT_PIT": round(float((grp["FG3M"].sum() + 80.0 * 0.36) / (grp["FG3A"].sum() + 80.0)), 4),
                "FG3A_RATE_PIT": round(float((grp["FG3A"].sum() + 10.0 * 0.38) / (grp["FGA"].sum() + 10.0)), 4),
                "FTA_RATE_PIT": round(float((grp["FTA"].sum() + 10.0 * 0.24) / (grp["FGA"].sum() + 10.0)), 4),
                "DREB_SHARE_PIT": round(float((grp["DREB"].sum() + 20.0) / (grp["TM_DREB"].fillna(33.0).sum() + 165.0)), 4),
                "REB_SHARE_PIT": round(float((grp["REB"].sum() + 26.0) / (grp["TM_REB"].fillna(44.0).sum() + 220.0)), 4),
                "AST_SHARE_PIT": round(float((grp["AST"].sum() + 15.0) / (grp["TM_FGM"].fillna(41.0).sum() + 205.0)), 4),
                "TSA_PM_PIT": round(float((grp["_TSA"].sum() + 120.0 * 0.400) / (tot_min + 120.0)), 4),
                "TS_PCT_PIT": round(float((grp["PTS"].sum() + 100.0 * 2.0 * 0.575) / (2.0 * (grp["_TSA"].sum() + 100.0))), 4),
                "FG3A_PM_PIT": round(float((grp["FG3A"].sum() + 120.0 * 0.155) / (tot_min + 120.0)), 4),
                "DREB_PCT_PIT": round(float((grp["DREB"].sum() + 70.0 * 0.150) / (grp["_OC_DREB_OPP"].sum() + 70.0)), 4),
                "REB_PCT_PIT": round(float((grp["REB"].sum() + 100.0 * 0.100) / (grp["_OC_REB_OPP"].sum() + 100.0)), 4),
                "AST_PCT_PIT": round(float((grp["AST"].sum() + 60.0 * 0.145) / (grp["_OC_AST_OPP"].sum() + 60.0)), 4),
                "OREB_SHARE_PIT": round(float((grp["OREB"].sum() + 6.0) / (grp["TM_OREB"].fillna(11.0).sum() + 55.0)), 4),
                "FG3M_SHARE_PIT": round(float((grp["FG3M"].sum() + 6.0) / (grp["TM_FG3M"].fillna(13.0).sum() + 65.0)), 4),
                "PTS_3PT_SHARE_PIT": round(float((3.0 * grp["FG3M"].sum() + 15.0 * 0.300) / (grp["PTS"].sum() + 15.0)), 4),
                "PTS_2PT_SHARE_PIT": round(float((2.0 * max(0.0, float(grp["FGM"].sum() - grp["FG3M"].sum())) + 15.0 * 0.500) / (grp["PTS"].sum() + 15.0)), 4),
                "BLK_PM_PIT": round(float((grp["BLK"].sum() + 120.0 * 0.020) / (tot_min + 120.0)), 4),
                "AST_TO_PIT": round(float((grp["AST"].sum() + 15.0 * 1.80) / (grp["TOV"].sum() + 15.0)), 4),
                "EFG_PCT_L5": round(efg_l5, 4) if not np.isnan(efg_l5) else np.nan,
                "EFG_PCT_LOGS": round(efg_sea_logs, 4) if not np.isnan(efg_sea_logs) else np.nan,
                "WHISTLE_LOGS": whistle_logs,
                "PACE_LOGS": team_pace_map.get(last_team, np.nan),
            }
        )

    rolling_df = pd.DataFrame(records)
    print(f"[+] Computed L5/L10 rolling, rate & opportunity features for {len(rolling_df)} players from {logs_path.name}")
    return rolling_df


def compile_quantum_intel() -> None:
    print("=" * 84)
    print("NBA LOGIC ENGINE -- DYNAMIC INTEL & ROLLING FEATURE REFINERY (V2.4)")
    print("=" * 84)

    if not REGULAR_PATH.exists():
        raise FileNotFoundError(f"Missing master telemetry file: {REGULAR_PATH}")

    df = pd.read_csv(REGULAR_PATH, encoding="utf-8-sig", low_memory=False)
    df.columns = [str(c).strip().upper() for c in df.columns]
    print(f"[+] Ingested {len(df)} player profiles from {REGULAR_PATH.name}")

    intel_df = pd.DataFrame()
    name_col = "PLAYER_NAME_CLEAN" if "PLAYER_NAME_CLEAN" in df.columns else "PLAYER_NAME"
    intel_df["PLAYER_NAME"] = df[name_col].apply(normalize_name)
    intel_df["TEAM_ABBR"] = df["TEAM_ABBREVIATION"].astype(str).str.strip().str.upper()

    usg = pd.to_numeric(df.get("USG_PCT_ADVANCED", 0.20), errors="coerce").fillna(0.20)
    intel_df["USG_PCT_STABLE"] = np.clip(usg, 0.05, 0.45)
    intel_df["PACE_STABLE"] = pd.to_numeric(df.get("PACE_ADVANCED", 99.0), errors="coerce").fillna(99.0)
    intel_df["PRE_DIST_RATIO"] = pd.to_numeric(df.get("AST_PCT_ADVANCED", 0.15), errors="coerce").fillna(0.15)
    intel_df["OFF_RTG_STABLE"] = pd.to_numeric(df.get("OFF_RATING_ADVANCED", 110.0), errors="coerce").fillna(110.0)
    intel_df["EFG_PCT_STABLE"] = pd.to_numeric(df.get("EFG_PCT_ADVANCED", 0.52), errors="coerce").fillna(0.52)

    intel_df["MIN_STABLE"] = pd.to_numeric(df.get("MIN_BASE", 20.0), errors="coerce").fillna(20.0)
    intel_df["PTS_STABLE"] = pd.to_numeric(df.get("PTS_BASE", 10.0), errors="coerce").fillna(10.0)
    intel_df["AST_STABLE"] = pd.to_numeric(df.get("AST_BASE", 2.0), errors="coerce").fillna(2.0)
    intel_df["REB_STABLE"] = pd.to_numeric(df.get("REB_BASE", 3.0), errors="coerce").fillna(3.0)
    intel_df["FG3M_STABLE"] = pd.to_numeric(df.get("FG3M_BASE", 1.0), errors="coerce").fillna(1.0)

    intel_df["POTENTIAL_AST_SEASON"] = pd.to_numeric(df.get("POTENTIAL_AST_PASSING", np.nan), errors="coerce").round(2)
    intel_df["REB_CHANCES_SEASON"] = pd.to_numeric(df.get("REB_CHANCES_REBOUNDING", np.nan), errors="coerce").round(2)
    intel_df["DRIVES_SEASON"] = pd.to_numeric(df.get("DRIVES_DRIVES", np.nan), errors="coerce").round(2)

    dist_off = pd.to_numeric(df.get("DIST_MILES_OFF_SPEEDDISTANCE", 1.0), errors="coerce").fillna(1.0)
    dist_def = pd.to_numeric(df.get("DIST_MILES_DEF_SPEEDDISTANCE", 0.85), errors="coerce").fillna(0.85)
    speed_def = pd.to_numeric(df.get("AVG_SPEED_DEF_SPEEDDISTANCE", 3.8), errors="coerce").fillna(3.8)

    kinetic_ratio = np.clip(np.where(dist_off > 0.05, dist_def / dist_off, 0.85), 0.50, 1.40)
    fdi = kinetic_ratio * (1.0 - intel_df["USG_PCT_STABLE"])

    intel_df["KINETIC_RATIO"] = np.round(kinetic_ratio, 3)
    intel_df["AVG_SPEED_DEF"] = np.round(speed_def, 2)
    intel_df["FDI"] = np.round(fdi, 3)
    intel_df["QSQ_DELTA"] = np.round(
        pd.to_numeric(df.get("EFG_PCT_ADVANCED", 0.52), errors="coerce").fillna(0.52) - 0.52, 4
    )
    intel_df["WORK_CAPACITY_SIGMA"] = np.round(speed_def * kinetic_ratio * 2.0, 2)

    if "PCT_PFD_USAGE" in df.columns:
        raw_whistle = 0.85 + (pd.to_numeric(df["PCT_PFD_USAGE"], errors="coerce").fillna(0.18) * 0.6)
        intel_df["WHISTLE_MULTIPLIER"] = np.round(np.clip(raw_whistle, 0.85, 1.15), 3)
    else:
        intel_df["WHISTLE_MULTIPLIER"] = 0.96

    intel_df = intel_df.drop_duplicates(subset=["PLAYER_NAME"])

    pbp_path = LOGS_DIR / "PBP_SITUATIONAL_FEATURES.csv"
    if pbp_path.exists():
        pbp_df = pd.read_csv(pbp_path, encoding="utf-8-sig")
        pbp_df.columns = [str(c).strip().upper() for c in pbp_df.columns]
        pbp_df["PLAYER_NAME"] = pbp_df["PLAYER_NAME"].apply(normalize_name)
        pbp_cols = [
            c
            for c in [
                "PLAYER_NAME",
                "CLEAN_FGA_PG",
                "CLEAN_3PA_PG",
                "GARBAGE_SHOT_SHARE",
                "CLUTCH_EVENTS_PG",
                "FOULS_COMMITTED_PG",
                "FOULS_DRAWN_PG",
                "EARLY_FOUL_RATE_PIT",
                "Q4_SHOT_SHARE_PIT",
                "STINT_ENTRIES_PG",
            ]
            if c in pbp_df.columns
        ]
        intel_df = intel_df.merge(pbp_df[pbp_cols].drop_duplicates("PLAYER_NAME"), on="PLAYER_NAME", how="left")
        print(f"[+] Merged situational PBP features from {pbp_path.name}")

    rolling_df = compute_rolling_game_features(GAME_LOGS_PATH)
    if not rolling_df.empty:
        intel_df = intel_df.merge(rolling_df, on="PLAYER_NAME", how="outer")
    else:
        intel_df["GP_LOGS"] = 0
        intel_df["LAST_GAME_DATE"] = ""

    if "LAST_TEAM_ABBR" in intel_df.columns:
        valid_last = intel_df["LAST_TEAM_ABBR"].fillna("").astype(str).str.strip()
        intel_df["TEAM_ABBR"] = np.where(valid_last != "", valid_last, intel_df["TEAM_ABBR"].fillna("UNK"))
        intel_df.drop(columns=["LAST_TEAM_ABBR"], inplace=True)

    # Exact train-vs-serve season-mean parity from Forensic_Game_Logs.csv + zero dropped active players
    for st_col, log_col, dflt in [
        ("MIN_STABLE", "MIN_SEASON_LOGS", 20.0),
        ("PTS_STABLE", "PTS_SEASON_LOGS", 10.0),
        ("REB_STABLE", "REB_SEASON_LOGS", 3.0),
        ("AST_STABLE", "AST_SEASON_LOGS", 2.0),
        ("FG3M_STABLE", "FG3M_SEASON_LOGS", 1.0),
    ]:
        if log_col in intel_df.columns:
            log_vals = pd.to_numeric(intel_df[log_col], errors="coerce")
            base_vals = pd.to_numeric(intel_df[st_col], errors="coerce").fillna(dflt)
            intel_df[st_col] = np.where(log_vals.notna(), log_vals, base_vals).round(4)
            intel_df.drop(columns=[log_col], inplace=True)
        else:
            intel_df[st_col] = pd.to_numeric(intel_df[st_col], errors="coerce").fillna(dflt)

    if "USG_LOGS" in intel_df.columns:
        intel_df["USG_PCT_STABLE"] = (
            pd.to_numeric(intel_df["USG_LOGS"], errors="coerce")
            .fillna(pd.to_numeric(intel_df["USG_PCT_STABLE"], errors="coerce"))
            .fillna(0.20)
            .round(4)
        )
        intel_df.drop(columns=["USG_LOGS"], inplace=True)
    if "PACE_LOGS" in intel_df.columns:
        intel_df["PACE_STABLE"] = (
            pd.to_numeric(intel_df["PACE_LOGS"], errors="coerce")
            .fillna(pd.to_numeric(intel_df["PACE_STABLE"], errors="coerce"))
            .fillna(99.0)
            .round(3)
        )
        intel_df.drop(columns=["PACE_LOGS"], inplace=True)
    for col_d, val_d in [
        ("PACE_STABLE", 99.0),
        ("PRE_DIST_RATIO", 0.15),
        ("OFF_RTG_STABLE", 110.0),
        ("EFG_PCT_STABLE", 0.52),
        ("KINETIC_RATIO", 0.85),
        ("AVG_SPEED_DEF", 3.8),
        ("FDI", 0.68),
        ("QSQ_DELTA", 0.0),
        ("WORK_CAPACITY_SIGMA", 6.46),
        ("WHISTLE_MULTIPLIER", 0.96),
        ("GP_LOGS", 0),
    ]:
        intel_df[col_d] = pd.to_numeric(intel_df[col_d], errors="coerce").fillna(val_d)
    intel_df["LAST_GAME_DATE"] = intel_df["LAST_GAME_DATE"].fillna("")

    for stat, default_std in [("PTS", 3.5), ("REB", 2.25), ("AST", 1.75), ("FG3M", 0.95)]:
        intel_df[f"{stat}_L5"] = intel_df.get(f"{stat}_L5", intel_df[f"{stat}_STABLE"]).fillna(intel_df[f"{stat}_STABLE"])
        intel_df[f"{stat}_L10"] = intel_df.get(f"{stat}_L10", intel_df[f"{stat}_STABLE"]).fillna(intel_df[f"{stat}_STABLE"])
        std_fallback = np.maximum(default_std, intel_df[f"{stat}_STABLE"] * 0.28)
        intel_df[f"{stat}_STD_10"] = np.round(
            intel_df.get(f"{stat}_STD_10", pd.Series(std_fallback)).fillna(std_fallback), 2
        )

    intel_df["MIN_L5"] = intel_df.get("MIN_L5", intel_df["MIN_STABLE"]).fillna(intel_df["MIN_STABLE"])
    intel_df["MIN_L3"] = intel_df.get("MIN_L3", intel_df["MIN_L5"]).fillna(intel_df["MIN_L5"])
    intel_df["MIN_L10"] = intel_df.get("MIN_L10", intel_df["MIN_STABLE"]).fillna(intel_df["MIN_STABLE"])
    intel_df["MIN_L3_DELTA"] = np.round(intel_df["MIN_L3"] - intel_df["MIN_L10"], 2)
    intel_df["MIN_STD_10"] = np.round(intel_df.get("MIN_STD_10", pd.Series(4.5, index=intel_df.index)).fillna(4.5), 2)

    opp_vol_defaults = {
        "FGA_L5": intel_df["PTS_STABLE"] * 0.80,
        "FGA_L10": intel_df["PTS_STABLE"] * 0.80,
        "FG3A_L5": intel_df["FG3M_STABLE"] * 2.75,
        "FG3A_L10": intel_df["FG3M_STABLE"] * 2.75,
        "FTA_L10": intel_df["PTS_STABLE"] * 0.22,
        "OREB_L10": intel_df["REB_STABLE"] * 0.25,
        "DREB_L10": intel_df["REB_STABLE"] * 0.75,
        "TOV_L10": 1.2,
        "PF_L10": 2.0,
    }
    for col, fallback_val in opp_vol_defaults.items():
        if col not in intel_df.columns:
            intel_df[col] = fallback_val
        else:
            intel_df[col] = pd.to_numeric(intel_df[col], errors="coerce").fillna(fallback_val)
        intel_df[col] = np.round(intel_df[col], 2)

    pit_rate_defaults = {
        "PTS_PM_PIT": 0.460,
        "REB_PM_PIT": 0.180,
        "AST_PM_PIT": 0.110,
        "FG3M_PM_PIT": 0.055,
        "FG3_PCT_PIT": 0.360,
        "FG3A_RATE_PIT": 0.380,
        "FTA_RATE_PIT": 0.240,
        "DREB_SHARE_PIT": 0.121,
        "REB_SHARE_PIT": 0.118,
        "AST_SHARE_PIT": 0.073,
        "EARLY_FOUL_RATE_PIT": 0.060,
        "Q4_SHOT_SHARE_PIT": 0.240,
        "TSA_PM_PIT": 0.400,
        "TS_PCT_PIT": 0.575,
        "FG3A_PM_PIT": 0.155,
        "DREB_PCT_PIT": 0.150,
        "REB_PCT_PIT": 0.100,
        "AST_PCT_PIT": 0.145,
        "OREB_SHARE_PIT": 0.1091,
        "FG3M_SHARE_PIT": 0.0923,
        "PTS_3PT_SHARE_PIT": 0.300,
        "PTS_2PT_SHARE_PIT": 0.500,
        "BLK_PM_PIT": 0.0200,
        "AST_TO_PIT": 1.8000,
    }
    for col, fallback_val in pit_rate_defaults.items():
        if col not in intel_df.columns:
            intel_df[col] = fallback_val
        else:
            intel_df[col] = pd.to_numeric(intel_df[col], errors="coerce").fillna(fallback_val)
        intel_df[col] = np.round(intel_df[col], 4)

    for pbp_col in ("CLEAN_FGA_PG", "CLEAN_3PA_PG", "GARBAGE_SHOT_SHARE", "CLUTCH_EVENTS_PG", "FOULS_COMMITTED_PG", "FOULS_DRAWN_PG", "STINT_ENTRIES_PG"):
        if pbp_col in intel_df.columns:
            intel_df[pbp_col] = pd.to_numeric(intel_df[pbp_col], errors="coerce").fillna(0.0)

    if "WHISTLE_LOGS" in intel_df.columns:
        intel_df["WHISTLE_MULTIPLIER"] = pd.to_numeric(intel_df["WHISTLE_LOGS"], errors="coerce").fillna(intel_df["WHISTLE_MULTIPLIER"]).round(3)
        intel_df.drop(columns=["WHISTLE_LOGS"], inplace=True)
    efg_base = pd.to_numeric(intel_df.get("EFG_PCT_LOGS", intel_df["EFG_PCT_STABLE"]), errors="coerce").fillna(intel_df["EFG_PCT_STABLE"])
    if "EFG_PCT_LOGS" in intel_df.columns:
        intel_df.drop(columns=["EFG_PCT_LOGS"], inplace=True)
    intel_df["EFG_PCT_L5"] = intel_df.get("EFG_PCT_L5", efg_base).fillna(efg_base)
    intel_df["EFG_DELTA_L5"] = np.round(intel_df["EFG_PCT_L5"] - efg_base, 4)

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    intel_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"[+] Wrote {len(intel_df)} enriched player profiles -> {OUTPUT_PATH}")
    print("=" * 84)


if __name__ == "__main__":
    compile_quantum_intel()
