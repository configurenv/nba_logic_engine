#!/usr/bin/env python3
"""
NBA LOGIC ENGINE — DYNAMIC INTEL & ROLLING FEATURE REFINERY (V2.0)
Inputs:
  - Logs/REGULAR_SEASON_MASTER_TELEMETRY.csv
  - Logs/Forensic_Game_Logs.csv
Output:
  - Logs/QUANTUM_STABILIZED_INTEL.csv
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


def normalize_name(name: str) -> str:
    if pd.isna(name):
        return ""
    decomposed = unicodedata.normalize("NFKD", str(name))
    ascii_str = decomposed.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", ascii_str).strip().upper()


def compute_rolling_game_features(logs_path: Path) -> pd.DataFrame:
    """Computes L5/L10 rolling form, empirical std devs, L5 eFG%, and last game date from game logs."""
    if not logs_path.exists():
        print(f"[!] Warning: {logs_path.name} not found. Rolling features will fall back to season baselines.")
        return pd.DataFrame()

    df = pd.read_csv(logs_path, encoding="utf-8-sig", low_memory=False)
    df.columns = [str(c).strip().upper() for c in df.columns]

    name_col = "PLAYER_NAME_CLEAN" if "PLAYER_NAME_CLEAN" in df.columns else "PLAYER_NAME"
    df["PLAYER_KEY"] = df[name_col].apply(normalize_name)
    df["GAME_DATE_DT"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    df = df.dropna(subset=["PLAYER_KEY", "GAME_DATE_DT"]).sort_values(["PLAYER_KEY", "GAME_DATE_DT"])

    for col in ["MIN", "PTS", "REB", "AST", "FG3M", "FGM", "FGA"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    records = []
    for player_key, grp in df.groupby("PLAYER_KEY", sort=False):
        n_games = len(grp)
        l5 = grp.tail(5)
        l10 = grp.tail(10)

        fga_l5 = l5["FGA"].sum()
        efg_l5 = float((l5["FGM"].sum() + 0.5 * l5["FG3M"].sum()) / fga_l5) if fga_l5 > 0 else np.nan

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
                "MIN_L5": round(float(l5["MIN"].mean()), 2),
                "MIN_L10": round(float(l10["MIN"].mean()), 2),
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
                "EFG_PCT_L5": round(efg_l5, 4) if not np.isnan(efg_l5) else np.nan,
            }
        )

    rolling_df = pd.DataFrame(records)
    print(f"[+] Computed L5/L10 rolling game features for {len(rolling_df)} players from {logs_path.name}")
    return rolling_df


def compile_quantum_intel() -> None:
    print("=" * 78)
    print("NBA LOGIC ENGINE — DYNAMIC INTEL & ROLLING FEATURE REFINERY (V2.0)")
    print("=" * 78)

    if not REGULAR_PATH.exists():
        raise FileNotFoundError(f"Missing master telemetry file: {REGULAR_PATH}")

    df = pd.read_csv(REGULAR_PATH, encoding="utf-8-sig", low_memory=False)
    df.columns = [str(c).strip().upper() for c in df.columns]
    print(f"[+] Ingested {len(df)} player profiles from {REGULAR_PATH.name}")

    intel_df = pd.DataFrame()
    name_col = "PLAYER_NAME_CLEAN" if "PLAYER_NAME_CLEAN" in df.columns else "PLAYER_NAME"
    intel_df["PLAYER_NAME"] = df[name_col].apply(normalize_name)
    intel_df["TEAM_ABBR"] = df["TEAM_ABBREVIATION"].astype(str).str.strip().str.upper()

    # Core Usage, Pace & Efficiency Baselines
    usg = pd.to_numeric(df.get("USG_PCT_ADVANCED", 0.20), errors="coerce").fillna(0.20)
    intel_df["USG_PCT_STABLE"] = np.clip(usg, 0.05, 0.45)
    intel_df["PACE_STABLE"] = pd.to_numeric(df.get("PACE_ADVANCED", 99.0), errors="coerce").fillna(99.0)
    intel_df["PRE_DIST_RATIO"] = pd.to_numeric(df.get("AST_PCT_ADVANCED", 0.15), errors="coerce").fillna(0.15)
    intel_df["OFF_RTG_STABLE"] = pd.to_numeric(df.get("OFF_RATING_ADVANCED", 110.0), errors="coerce").fillna(110.0)
    intel_df["EFG_PCT_STABLE"] = pd.to_numeric(df.get("EFG_PCT_ADVANCED", 0.52), errors="coerce").fillna(0.52)

    # Season Per-Game Box Score Baselines
    intel_df["MIN_STABLE"] = pd.to_numeric(df.get("MIN_BASE", 20.0), errors="coerce").fillna(20.0)
    intel_df["PTS_STABLE"] = pd.to_numeric(df.get("PTS_BASE", 10.0), errors="coerce").fillna(10.0)
    intel_df["AST_STABLE"] = pd.to_numeric(df.get("AST_BASE", 2.0), errors="coerce").fillna(2.0)
    intel_df["REB_STABLE"] = pd.to_numeric(df.get("REB_BASE", 3.0), errors="coerce").fillna(3.0)
    intel_df["FG3M_STABLE"] = pd.to_numeric(df.get("FG3M_BASE", 1.0), errors="coerce").fillna(1.0)

    # Real Kinetic Role Displacement & Friction Displacement Index (Filter 33 / McBride Tax)
    dist_off = pd.to_numeric(df.get("DIST_MILES_OFF_SPEEDDISTANCE", 1.0), errors="coerce").fillna(1.0)
    dist_def = pd.to_numeric(df.get("DIST_MILES_DEF_SPEEDDISTANCE", 0.85), errors="coerce").fillna(0.85)
    speed_def = pd.to_numeric(df.get("AVG_SPEED_DEF_SPEEDDISTANCE", 3.8), errors="coerce").fillna(3.8)

    kinetic_ratio = np.where(dist_off > 0.05, dist_def / dist_off, 0.85)
    kinetic_ratio = np.clip(kinetic_ratio, 0.50, 1.40)
    fdi = kinetic_ratio * (1.0 - intel_df["USG_PCT_STABLE"])

    intel_df["KINETIC_RATIO"] = np.round(kinetic_ratio, 3)
    intel_df["AVG_SPEED_DEF"] = np.round(speed_def, 2)
    intel_df["FDI"] = np.round(fdi, 3)
    # Preserve legacy column names with real kinetic variance instead of dead constants
    intel_df["QSQ_DELTA"] = np.round(
        pd.to_numeric(df.get("EFG_PCT_ADVANCED", 0.52), errors="coerce").fillna(0.52) - 0.52, 4
    )
    intel_df["WORK_CAPACITY_SIGMA"] = np.round(speed_def * kinetic_ratio * 2.0, 2)

    # Dynamic Whistle Resistance
    if "PCT_PFD_USAGE" in df.columns:
        raw_whistle = 0.85 + (pd.to_numeric(df["PCT_PFD_USAGE"], errors="coerce").fillna(0.18) * 0.6)
        intel_df["WHISTLE_MULTIPLIER"] = np.round(np.clip(raw_whistle, 0.85, 1.15), 3)
    else:
        intel_df["WHISTLE_MULTIPLIER"] = 0.96

    intel_df = intel_df.drop_duplicates(subset=["PLAYER_NAME"])

    # Merge Situational Play-by-Play Features (if harvested)
    pbp_path = LOGS_DIR / "PBP_SITUATIONAL_FEATURES.csv"
    if pbp_path.exists():
        pbp_df = pd.read_csv(pbp_path, encoding="utf-8-sig")
        pbp_df.columns = [str(c).strip().upper() for c in pbp_df.columns]
        pbp_df["PLAYER_NAME"] = pbp_df["PLAYER_NAME"].apply(normalize_name)
        pbp_cols = [c for c in ["PLAYER_NAME", "GARBAGE_SHOT_SHARE", "CLUTCH_EVENTS_PG", "FOULS_COMMITTED_PG", "FOULS_DRAWN_PG"] if c in pbp_df.columns]
        intel_df = intel_df.merge(pbp_df[pbp_cols].drop_duplicates("PLAYER_NAME"), on="PLAYER_NAME", how="left")
        print(f"[+] Merged situational PBP features from {pbp_path.name}")

    # Merge L5/L10 Rolling Game Log Features
    rolling_df = compute_rolling_game_features(GAME_LOGS_PATH)
    if not rolling_df.empty:
        intel_df = intel_df.merge(rolling_df, on="PLAYER_NAME", how="left")
    else:
        intel_df["GP_LOGS"] = 0
        intel_df["LAST_GAME_DATE"] = ""

    if "LAST_TEAM_ABBR" in intel_df.columns:
        valid_last = intel_df["LAST_TEAM_ABBR"].fillna("").astype(str).str.strip()
        intel_df["TEAM_ABBR"] = np.where(valid_last != "", valid_last, intel_df["TEAM_ABBR"])
        intel_df.drop(columns=["LAST_TEAM_ABBR"], inplace=True)

    # Fill rolling fallbacks cleanly for low-sample players
    for stat, default_std in [("PTS", 3.5), ("REB", 2.25), ("AST", 1.75), ("FG3M", 0.95)]:
        intel_df[f"{stat}_L5"] = intel_df.get(f"{stat}_L5", intel_df[f"{stat}_STABLE"]).fillna(intel_df[f"{stat}_STABLE"])
        intel_df[f"{stat}_L10"] = intel_df.get(f"{stat}_L10", intel_df[f"{stat}_STABLE"]).fillna(intel_df[f"{stat}_STABLE"])
        std_fallback = np.maximum(default_std, intel_df[f"{stat}_STABLE"] * 0.28)
        intel_df[f"{stat}_STD_10"] = np.round(
            intel_df.get(f"{stat}_STD_10", pd.Series(std_fallback)).fillna(std_fallback), 2
        )

    intel_df["MIN_L5"] = intel_df.get("MIN_L5", intel_df["MIN_STABLE"]).fillna(intel_df["MIN_STABLE"])
    intel_df["MIN_L10"] = intel_df.get("MIN_L10", intel_df["MIN_STABLE"]).fillna(intel_df["MIN_STABLE"])
    for pbp_col in ("GARBAGE_SHOT_SHARE", "CLUTCH_EVENTS_PG", "FOULS_COMMITTED_PG", "FOULS_DRAWN_PG"):
        if pbp_col in intel_df.columns:
            intel_df[pbp_col] = pd.to_numeric(intel_df[pbp_col], errors="coerce").fillna(0.0)
    intel_df["EFG_PCT_L5"] = intel_df.get("EFG_PCT_L5", intel_df["EFG_PCT_STABLE"]).fillna(intel_df["EFG_PCT_STABLE"])
    intel_df["EFG_DELTA_L5"] = np.round(intel_df["EFG_PCT_L5"] - intel_df["EFG_PCT_STABLE"], 4)

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    intel_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"[+] Wrote {len(intel_df)} enriched player profiles -> {OUTPUT_PATH}")
    print("=" * 78)


if __name__ == "__main__":
    compile_quantum_intel()