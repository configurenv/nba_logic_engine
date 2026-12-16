#!/usr/bin/env python3
"""
SENTINEL-ALPHA -- DEEP FORENSIC ROOT-CAUSE AUDITOR FOR ALL MISSED BUY OVER & BUY UNDER PICKS
Read-only by default (zero external API calls, zero mutations to historical ledgers).

Capabilities:
  1. Exact 3-Factor Shapley Attribution for EVERY missed BUY OVER and BUY UNDER:
     - PTS / FG3M: Y = Minutes (M) * Attempts/Min (V) * Conversion Efficiency (E)
                   Separates Minutes Error vs Attempt-Volume Error vs Shooting-Luck Error.
     - REB / AST:  Y = Minutes (M) * Team-Opp Rate/Min (T) * Player Capture Share (S)
                   Separates Minutes Error vs Team-Pace/Score Environment vs Role-Share Error.
  2. Granular 6-Bucket Root Cause Taxonomy:
     - MIN_ERR:FOUL_OR_BLOWOUT  (early foul trouble / garbage time / >=5 PF)
     - MIN_ERR:ROTATION_ONLY    (|dM| >= 4.0 and Minutes drives >=50% of error)
     - COMP:MIN+VOL_OR_SHARE    (|dM| >= 4.0 AND Volume/Share moved same direction)
     - VOL_ERR:ROLE_OR_ATTEMPTS (attempt rate or team-share surge/drop drove the miss)
     - EFF_ERR:SHOOTING_LUCK    (normal minutes & normal attempts; pure shooting % variance)
     - ENV_ERR:TEAM_PACE_SCORE  (team scoring/rebounding environment spike drove the miss)
  3. Separate Full Ledgers for ALL Missed BUY OVER vs ALL Missed BUY UNDER picks,
     including shifted L3 vs L10 momentum (testing if L10 lagged a recent role surge).
  4. Expected_Target Quadrature Bias Audit across all graded lines by Market.
"""
from __future__ import annotations

import argparse
import math
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = BASE_DIR / "Logs"
SIM_DIR = LOGS_DIR / "Simulations"
GAME_LOGS_PATH = LOGS_DIR / "Forensic_Game_Logs.csv"
PBP_GAME_PATH = LOGS_DIR / "PBP_GAME_FEATURES.csv"


def sanitize_name(val: object) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = unicodedata.normalize("NFKD", str(val)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Z0-9]+", "", s.upper().strip())


def shapley_3factor(
    a0: float, b0: float, c0: float, a1: float, b1: float, c1: float
) -> tuple[float, float, float]:
    """Exact symmetric 3-factor Shapley decomposition of (a1*b1*c1 - a0*b0*c0)."""
    da = (a1 - a0) * (2.0 * b0 * c0 + b0 * c1 + b1 * c0 + 2.0 * b1 * c1) / 6.0
    db = (b1 - b0) * (2.0 * a0 * c0 + a0 * c1 + a1 * c0 + 2.0 * a1 * c1) / 6.0
    dc = (c1 - c0) * (2.0 * a0 * b0 + a0 * b1 + a1 * b0 + 2.0 * a1 * b1) / 6.0
    return float(da), float(db), float(dc)


def build_enriched_game_logs() -> pd.DataFrame:
    if not GAME_LOGS_PATH.exists():
        raise FileNotFoundError(f"Missing {GAME_LOGS_PATH}")

    df = pd.read_csv(GAME_LOGS_PATH, encoding="utf-8-sig", low_memory=False)
    df.columns = [str(c).strip().upper() for c in df.columns]
    name_col = "PLAYER_NAME" if "PLAYER_NAME" in df.columns else "PLAYER_NAME_CLEAN"
    df["P_KEY"] = df[name_col].apply(sanitize_name)
    df["GAME_DATE_ISO"] = pd.to_datetime(df["GAME_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")

    num_cols = ["MIN", "PTS", "REB", "AST", "FG3M", "FGM", "FGA", "FG3A", "FTM", "FTA", "PF", "TOV", "PLUS_MINUS"]
    for c in num_cols:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    # Team-level game opportunity totals from the exact same game logs
    team_tot = (
        df.groupby(["GAME_ID", "TEAM_ABBREVIATION"], as_index=False)
        .agg(
            TEAM_PTS=("PTS", "sum"),
            TEAM_FGM=("FGM", "sum"),
            TEAM_FGA=("FGA", "sum"),
            TEAM_REB=("REB", "sum"),
            TEAM_MIN=("MIN", "sum"),
        )
    )
    df = df.merge(team_tot, on=["GAME_ID", "TEAM_ABBREVIATION"], how="left")

    sort_cols = [c for c in ["PLAYER_ID", "P_KEY", "GAME_DATE_ISO", "GAME_ID"] if c in df.columns]
    df = df.sort_values(sort_cols).reset_index(drop=True)
    grp_col = "PLAYER_ID" if "PLAYER_ID" in df.columns else "P_KEY"

    # Strictly leak-free shift(1) rolling priors (L3 and L10)
    g = df.groupby(grp_col, sort=False)
    for col in ["MIN", "PTS", "REB", "AST", "FG3M", "FGA", "FG3A", "FTA", "TEAM_FGM", "TEAM_REB"]:
        shifted = g[col].shift(1)
        df[f"PRIOR_{col}_L10"] = shifted.groupby(df[grp_col], sort=False).transform(
            lambda s: s.rolling(10, min_periods=1).mean()
        )
        df[f"PRIOR_{col}_L3"] = shifted.groupby(df[grp_col], sort=False).transform(
            lambda s: s.rolling(3, min_periods=1).mean()
        )

    # Per-game realized rates and team-opportunity rates (safe denominators)
    m_safe = np.maximum(1.0, df["MIN"].to_numpy(dtype=float))
    df["ACT_FGA_PM"] = df["FGA"] / m_safe
    df["ACT_FG3A_PM"] = df["FG3A"] / m_safe
    df["ACT_PTS_PER_FGA"] = np.where(df["FGA"] > 0.0, df["PTS"] / df["FGA"], 0.0)
    df["ACT_FG3_PCT"] = np.where(df["FG3A"] > 0.0, df["FG3M"] / df["FG3A"], 0.0)
    df["ACT_TREB_PM"] = df["TEAM_REB"] / 48.0
    df["ACT_TFGM_PM"] = df["TEAM_FGM"] / 48.0
    df["ACT_REB_SHARE"] = np.where(
        (df["MIN"] > 0.0) & (df["ACT_TREB_PM"] > 0.0),
        df["REB"] / (df["MIN"] * df["ACT_TREB_PM"]),
        0.0,
    )
    df["ACT_AST_SHARE"] = np.where(
        (df["MIN"] > 0.0) & (df["ACT_TFGM_PM"] > 0.0),
        df["AST"] / (df["MIN"] * df["ACT_TFGM_PM"]),
        0.0,
    )

    # Shifted prior L10 efficiency and volume baselines (ratio of sums for stability)
    pm10 = np.maximum(1.0, df["PRIOR_MIN_L10"].fillna(20.0).to_numpy(dtype=float))
    df["PRIOR_FGA_PM_L10"] = df["PRIOR_FGA_L10"].fillna(8.0) / pm10
    df["PRIOR_FG3A_PM_L10"] = df["PRIOR_FG3A_L10"].fillna(3.0) / pm10
    df["PRIOR_PTS_PER_FGA_L10"] = np.where(
        df["PRIOR_FGA_L10"].fillna(0.0) > 0.25,
        df["PRIOR_PTS_L10"].fillna(0.0) / np.maximum(0.25, df["PRIOR_FGA_L10"].fillna(0.25)),
        1.20,
    )
    df["PRIOR_FG3_PCT_L10"] = np.where(
        df["PRIOR_FG3A_L10"].fillna(0.0) > 0.25,
        df["PRIOR_FG3M_L10"].fillna(0.0) / np.maximum(0.25, df["PRIOR_FG3A_L10"].fillna(0.25)),
        0.36,
    )
    df["PRIOR_TREB_PM_L10"] = df["PRIOR_TEAM_REB_L10"].fillna(44.0) / 48.0
    df["PRIOR_TFGM_PM_L10"] = df["PRIOR_TEAM_FGM_L10"].fillna(41.0) / 48.0
    df["PRIOR_REB_SHARE_L10"] = np.where(
        df["PRIOR_TREB_PM_L10"] > 0.05,
        df["PRIOR_REB_L10"].fillna(4.0) / (pm10 * df["PRIOR_TREB_PM_L10"]),
        0.15,
    )
    df["PRIOR_AST_SHARE_L10"] = np.where(
        df["PRIOR_TFGM_PM_L10"] > 0.05,
        df["PRIOR_AST_L10"].fillna(3.0) / (pm10 * df["PRIOR_TFGM_PM_L10"]),
        0.12,
    )

    if PBP_GAME_PATH.exists():
        pbp = pd.read_csv(PBP_GAME_PATH, encoding="utf-8-sig", low_memory=False)
        pbp.columns = [str(c).strip().upper() for c in pbp.columns]
        pbp["P_KEY"] = pbp["PLAYER_NAME"].apply(sanitize_name)
        pbp["GAME_DATE_ISO"] = pd.to_datetime(pbp["GAME_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
        keep = [c for c in ["GAME_DATE_ISO", "P_KEY", "Q1_FOULS", "EARLY_FOUL_TROUBLE", "GARBAGE_FGA"] if c in pbp.columns]
        df = df.merge(
            pbp[keep].drop_duplicates(subset=["GAME_DATE_ISO", "P_KEY"], keep="last"),
            on=["GAME_DATE_ISO", "P_KEY"],
            how="left",
        )
    else:
        df["Q1_FOULS"] = np.nan
        df["EARLY_FOUL_TROUBLE"] = np.nan
        df["GARBAGE_FGA"] = np.nan

    return df


def load_graded_slates() -> pd.DataFrame:
    files = sorted(SIM_DIR.glob("GRADED_SLATE_*.csv"))
    if not files:
        raise FileNotFoundError(f"No GRADED_SLATE_*.csv found in {SIM_DIR}")
    frames = []
    for fp in files:
        d = pd.read_csv(fp, encoding="utf-8-sig")
        if d.empty:
            continue
        if "Game_Date" not in d.columns:
            d["Game_Date"] = fp.stem.replace("GRADED_SLATE_", "")
        frames.append(d)
    full = pd.concat(frames, ignore_index=True)
    full["Game_Date"] = full["Game_Date"].astype(str).str.strip().str.slice(0, 10)
    full["P_KEY"] = full["Player"].apply(sanitize_name)
    full["Market"] = full["Market"].astype(str).str.strip().str.upper()
    full["Side"] = full["Side"].astype(str).str.strip().str.upper()
    full["Action"] = full["Action"].astype(str).str.strip().str.upper()
    for c in ["Won", "Actual", "Expected_Target", "Milestone", "Model_Prob_%", "NoVig_Prob_%", "Brier", "PnL_1u"]:
        if c in full.columns:
            full[c] = pd.to_numeric(full[c], errors="coerce")
    return full


def audit_expected_target_bias(graded: pd.DataFrame) -> None:
    print("=" * 126)
    print("1. EXPECTED_TARGET QUADRATURE BIAS AUDIT (ALL GRADED LINES -- TESTING RIGHT-TAIL UNDER-ESTIMATION)")
    print("=" * 126)
    dec = graded.dropna(subset=["Actual", "Expected_Target", "Milestone"]).copy()
    dec["Err_Act_Minus_Exp"] = dec["Actual"] - dec["Expected_Target"]
    dec["Abs_Err"] = dec["Err_Act_Minus_Exp"].abs()
    dec["Line_Minus_Exp"] = dec["Milestone"] - dec["Expected_Target"]

    rows = []
    for mkt in ["PTS", "REB", "AST", "FG3M"]:
        sub = dec[dec["Market"] == mkt]
        if sub.empty:
            continue
        mean_err = float(sub["Err_Act_Minus_Exp"].mean())
        se_err = float(sub["Err_Act_Minus_Exp"].std(ddof=1) / math.sqrt(len(sub))) if len(sub) > 1 else np.nan
        t_stat = mean_err / se_err if (se_err and se_err > 1e-9) else np.nan
        rows.append({
            "Market": mkt,
            "N": len(sub),
            "Mean_Actual": round(float(sub["Actual"].mean()), 3),
            "Mean_Exp_Tgt": round(float(sub["Expected_Target"].mean()), 3),
            "Mean_Line": round(float(sub["Milestone"].mean()), 3),
            "Bias(Act-Exp)": round(mean_err, 3),
            "t_stat": round(t_stat, 2),
            "Line_vs_Exp": round(float(sub["Line_Minus_Exp"].mean()), 3),
            "MAE": round(float(sub["Abs_Err"].mean()), 3),
        })
    print(pd.DataFrame(rows).to_string(index=False))
    print("  -> Positive Bias(Act-Exp) with |t_stat| >= 2.0 confirms systematic right-tail truncation in Expected_Target.")


def decompose_missed_buys(graded: pd.DataFrame, logs: pd.DataFrame, export_csv: bool) -> None:
    buys_miss = graded[(graded["Action"].str.startswith("BUY")) & (graded["Won"] == 0.0)].copy()
    if buys_miss.empty:
        print("\n[+] Zero missed BUY picks found.")
        return

    log_cols = [
        "GAME_DATE_ISO", "P_KEY", "MIN", "FGA", "FGM", "FG3A", "FG3M", "FTA", "FTM", "PF", "PLUS_MINUS",
        "TEAM_PTS", "TEAM_FGM", "TEAM_REB",
        "PRIOR_MIN_L10", "PRIOR_MIN_L3", "PRIOR_PTS_L10", "PRIOR_PTS_L3",
        "PRIOR_REB_L10", "PRIOR_REB_L3", "PRIOR_AST_L10", "PRIOR_AST_L3", "PRIOR_FG3M_L10", "PRIOR_FG3M_L3",
        "ACT_FGA_PM", "ACT_FG3A_PM", "ACT_PTS_PER_FGA", "ACT_FG3_PCT",
        "ACT_TREB_PM", "ACT_TFGM_PM", "ACT_REB_SHARE", "ACT_AST_SHARE",
        "PRIOR_FGA_PM_L10", "PRIOR_FG3A_PM_L10", "PRIOR_PTS_PER_FGA_L10", "PRIOR_FG3_PCT_L10",
        "PRIOR_TREB_PM_L10", "PRIOR_TFGM_PM_L10", "PRIOR_REB_SHARE_L10", "PRIOR_AST_SHARE_L10",
        "Q1_FOULS", "EARLY_FOUL_TROUBLE", "GARBAGE_FGA",
    ]
    avail_lcols = [c for c in log_cols if c in logs.columns]
    l_dedup = logs[avail_lcols].drop_duplicates(subset=["GAME_DATE_ISO", "P_KEY"], keep="last").rename(
        columns={"GAME_DATE_ISO": "Game_Date", "MIN": "LOG_MIN", "FG3M": "LOG_FG3M"}
    )
    m = buys_miss.merge(l_dedup, on=["Game_Date", "P_KEY"], how="left")

    records = []
    for _, r in m.iterrows():
        mkt = str(r["Market"])
        side = str(r["Side"])
        act = float(r["Actual"])
        exp_t = float(r["Expected_Target"])
        line = float(r["Milestone"])
        act_m = float(r["LOG_MIN"]) if pd.notna(r.get("LOG_MIN")) else float(r.get("MIN", 0.0))
        mh = pd.to_numeric(r.get("MIN_HAT"), errors="coerce")
        ml10 = pd.to_numeric(r.get("MIN_L10"), errors="coerce")
        pl10 = pd.to_numeric(r.get("PRIOR_MIN_L10"), errors="coerce")
        pl3 = pd.to_numeric(r.get("PRIOR_MIN_L3"), errors="coerce")
        exp_m = float(mh) if pd.notna(mh) else (float(ml10) if pd.notna(ml10) else (float(pl10) if pd.notna(pl10) else act_m))
        dm = act_m - exp_m
        min_trend = (float(pl3) - float(pl10)) if (pd.notna(pl3) and pd.notna(pl10)) else 0.0

        # Scale prior product to match Expected_Target so Shapley components sum strictly to (Actual - Expected_Target)
        if mkt == "PTS":
            v0 = max(0.05, float(r.get("PRIOR_FGA_PM_L10", 0.30)))
            e0 = max(0.25, float(r.get("PRIOR_PTS_PER_FGA_L10", 1.25)))
            scale = exp_t / max(0.05, exp_m * v0 * e0)
            v0_adj = v0 * math.sqrt(scale)
            e0_adj = e0 * math.sqrt(scale)
            v1 = float(r.get("ACT_FGA_PM", 0.0))
            e1 = float(r.get("ACT_PTS_PER_FGA", 0.0))
            d_min, d_vol, d_eff = shapley_3factor(exp_m, v0_adj, e0_adj, act_m, v1, e1)
            f2_lbl, f3_lbl = "FGA/m", "PTS/FGA"
            detail = f"FGA={int(r.get('FGA', 0))},FGM={int(r.get('FGM', 0))},FTA={int(r.get('FTA', 0))}"
        elif mkt == "FG3M":
            v0 = max(0.02, float(r.get("PRIOR_FG3A_PM_L10", 0.12)))
            e0 = max(0.10, float(r.get("PRIOR_FG3_PCT_L10", 0.36)))
            scale = exp_t / max(0.05, exp_m * v0 * e0)
            v0_adj = v0 * math.sqrt(scale)
            e0_adj = e0 * math.sqrt(scale)
            v1 = float(r.get("ACT_FG3A_PM", 0.0))
            e1 = float(r.get("ACT_FG3_PCT", 0.0))
            d_min, d_vol, d_eff = shapley_3factor(exp_m, v0_adj, e0_adj, act_m, v1, e1)
            f2_lbl, f3_lbl = "3PA/m", "3P%"
            detail = f"3PM/3PA={int(r.get('LOG_FG3M', act))}/{int(r.get('FG3A', 0))}"
        elif mkt == "REB":
            t0 = max(0.50, float(r.get("PRIOR_TREB_PM_L10", 0.92)))
            s0 = max(0.02, float(r.get("PRIOR_REB_SHARE_L10", 0.15)))
            s0_adj = exp_t / max(0.05, exp_m * t0)
            t1 = float(r.get("ACT_TREB_PM", t0))
            s1 = float(r.get("ACT_REB_SHARE", 0.0))
            d_min, d_vol, d_eff = shapley_3factor(exp_m, t0, s0_adj, act_m, t1, s1)
            f2_lbl, f3_lbl = "TmREB", "RebSh"
            detail = f"TmREB={int(r.get('TEAM_REB', 0))},Sh={s1*100:.1f}% vs {s0_adj*100:.1f}%"
        else:  # AST
            t0 = max(0.50, float(r.get("PRIOR_TFGM_PM_L10", 0.85)))
            s0_adj = exp_t / max(0.05, exp_m * t0)
            t1 = float(r.get("ACT_TFGM_PM", t0))
            s1 = float(r.get("ACT_AST_SHARE", 0.0))
            d_min, d_vol, d_eff = shapley_3factor(exp_m, t0, s0_adj, act_m, t1, s1)
            f2_lbl, f3_lbl = "TmFGM", "AstSh"
            detail = f"TmFGM={int(r.get('TEAM_FGM', 0))},Sh={s1*100:.1f}% vs {s0_adj*100:.1f}%"

        tot_abs = max(1e-6, abs(d_min) + abs(d_vol) + abs(d_eff))
        s_min = abs(d_min) / tot_abs
        s_f2 = abs(d_vol) / tot_abs
        s_f3 = abs(d_eff) / tot_abs

        miss_sign = 1.0 if side == "UNDER" else -1.0  # UNDER misses when Act > Exp (+); OVER misses when Act < Exp (-)
        ef = float(r["EARLY_FOUL_TROUBLE"]) if pd.notna(r.get("EARLY_FOUL_TROUBLE")) else 0.0
        gf = float(r["GARBAGE_FGA"]) if pd.notna(r.get("GARBAGE_FGA")) else 0.0
        pf = float(r["PF"]) if pd.notna(r.get("PF")) else 0.0
        line_ratio = line / max(0.25, exp_t)

        # Granular 6-bucket root cause classifier
        min_pushed_miss = (dm * miss_sign) >= 4.0
        if min_pushed_miss and (ef >= 1.0 or pf >= 5.0 or gf > 0.0):
            cause = "MIN_ERR:FOUL_OR_BLOWOUT"
        elif min_pushed_miss and s_min >= 0.45:
            cause = "MIN_ERR:ROTATION_ONLY"
        elif min_pushed_miss:
            cause = "COMP:MIN+VOL_OR_SHARE"
        elif mkt in ("PTS", "FG3M"):
            if s_f2 >= s_f3:
                cause = "VOL_ERR:ATTEMPTS"
            else:
                cause = "EFF_ERR:SHOOTING_LUCK"
        else:
            if s_f2 >= s_f3:
                cause = "ENV_ERR:TEAM_PACE"
            else:
                cause = "ROLE_ERR:TEAM_SHARE"

        vegas_trap = "YES" if (side == "UNDER" and line_ratio >= 1.20) or (side == "OVER" and line_ratio <= 0.82) else "NO"
        records.append({
            "Date": r["Game_Date"],
            "Side": side,
            "Player": r["Player"],
            "Mkt": mkt,
            "Line": line,
            "Exp": round(exp_t, 2),
            "Act": act,
            "Line/Exp": round(line_ratio, 2),
            "ExpM": round(exp_m, 1),
            "ActM": round(act_m, 1),
            "dM": round(dm, 1),
            "L3-L10_M": round(min_trend, 1),
            "dMin": round(d_min, 2),
            "dVol/Env": round(d_vol, 2),
            "dEff/Sh": round(d_eff, 2),
            "Prob%": round(float(r["Model_Prob_%"]), 1),
            "Brier": round(float(r["Brier"]), 4),
            "VegasTrap": vegas_trap,
            "Root_Cause": cause,
            "Box_Detail": detail,
        })

    out_df = pd.DataFrame(records).sort_values(["Side", "Brier"], ascending=[True, False])

    print("\n" + "=" * 126)
    print(f"2. GRANULAR 6-BUCKET ROOT-CAUSE SUMMARY ACROSS ALL MISSED BUY PICKS (N={len(out_df)} | Excludes Retired LEAN)")
    print("=" * 126)
    grp_rc = out_df.groupby(["Side", "Root_Cause"]).agg(
        misses=("Brier", "count"),
        mean_abs_dM=("dM", lambda s: float(s.abs().mean())),
        mean_line_exp=("Line/Exp", "mean"),
        vegas_traps=("VegasTrap", lambda s: int((s == "YES").sum())),
        mean_brier=("Brier", "mean"),
    ).sort_values(["Side", "misses"], ascending=[True, False])
    print(grp_rc.round(3).to_string())

    for side_lbl in ["OVER", "UNDER"]:
        sub = out_df[out_df["Side"] == side_lbl]
        print("\n" + "=" * 126)
        print(f"3. COMPLETE FORENSIC LEDGER -- ALL MISSED BUY {side_lbl} PICKS (N={len(sub)})")
        print("=" * 126)
        if sub.empty:
            print(f"  [+] Zero missed BUY {side_lbl} picks.")
            continue
        cols = [
            "Date", "Player", "Mkt", "Line", "Exp", "Act", "Line/Exp",
            "ExpM", "ActM", "dM", "L3-L10_M", "dMin", "dVol/Env", "dEff/Sh",
            "Prob%", "VegasTrap", "Root_Cause", "Box_Detail",
        ]
        print(sub[cols].to_string(index=False))

    if export_csv:
        out_path = SIM_DIR / "MISSED_BUYS_FORENSIC_AUDIT.csv"
        out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"\n[+] Exported missed BUY forensic ledger -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Deep 3-factor Shapley forensic audit of all missed BUY OVER/UNDER picks.")
    parser.add_argument("--export", action="store_true", help="Optionally export Logs/Simulations/MISSED_BUYS_FORENSIC_AUDIT.csv")
    args = parser.parse_args()

    logs = build_enriched_game_logs()
    graded = load_graded_slates()
    audit_expected_target_bias(graded)
    decompose_missed_buys(graded, logs, export_csv=args.export)
    print("=" * 126)


if __name__ == "__main__":
    main()
