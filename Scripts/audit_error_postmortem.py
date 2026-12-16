#!/usr/bin/env python3
"""
SENTINEL-ALPHA -- CLOSED-LOOP ERROR ATTRIBUTION, UNMATCHED PLAYER & LOSO CALIBRATION AUDITOR
Read-only over local workspace artifacts (zero external API calls, zero ledger writes).

Audits:
  1. Exact Algebraic Error Taxonomy on Missed BUY/LEAN & Worst-Brier Lines:
       Y - Y_hat = (R_hat * dM) + (M_hat * dR) + (dM * dR)
     Joined with leak-free prior MIN_L10 (from Forensic_Game_Logs.csv) and PBP_GAME_FEATURES.csv
     (Q1 early foul trouble & Q4 garbage-time blowouts).
  2. Tier Performance & Reliability Bins (BUY vs LEAN vs PASS; 48-52%, 52-56%, 56-60%, 60%+).
  3. Unmatched Slate Row Forensics (TRUE_DNP_0MIN vs POSSIBLE_NAME_MISMATCH vs NO_LOG_ROW).
  4. Leave-One-Slate-Out (LOSO) Market Weight / Logit Shrinkage Audit per Market.
  5. Pre-Tip CLV Timestamp Gap Diagnostics across all slates.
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
HIST_LEDGER_PATH = LOGS_DIR / "History" / "market_odds_history.csv"


def sanitize_name(val: object) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = unicodedata.normalize("NFKD", str(val)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Z0-9]+", "", s.upper().strip())


def extract_last_token(val: object) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = unicodedata.normalize("NFKD", str(val)).encode("ascii", "ignore").decode("ascii")
    toks = [t for t in re.split(r"[^A-Z]+", s.upper()) if t not in {"", "JR", "SR", "II", "III", "IV", "V"}]
    return toks[-1] if toks else ""


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -12.0, 12.0)
    return 1.0 / (1.0 + np.exp(-zc))


def load_game_logs_with_prior_min() -> pd.DataFrame:
    if not GAME_LOGS_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(GAME_LOGS_PATH, encoding="utf-8-sig", low_memory=False)
    df.columns = [str(c).strip().upper() for c in df.columns]
    name_col = "PLAYER_NAME" if "PLAYER_NAME" in df.columns else "PLAYER_NAME_CLEAN"
    df["P_KEY"] = df[name_col].apply(sanitize_name)
    df["LAST_TOK"] = df[name_col].apply(extract_last_token)
    df["GAME_DATE_ISO"] = pd.to_datetime(df["GAME_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["MIN"] = pd.to_numeric(df["MIN"], errors="coerce").fillna(0.0)
    for col in ["PF", "FGA", "FG3A", "FTA", "PLUS_MINUS"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    sort_keys = [c for c in ["PLAYER_ID", "P_KEY", "GAME_DATE_ISO", "GAME_ID"] if c in df.columns]
    df = df.sort_values(sort_keys).reset_index(drop=True)
    grp_col = "PLAYER_ID" if "PLAYER_ID" in df.columns else "P_KEY"
    # Strictly shifted prior-game L10 minutes (zero leakage)
    df["PRIOR_MIN_L10"] = (
        df.groupby(grp_col, sort=False)["MIN"]
        .shift(1)
        .groupby(df[grp_col], sort=False)
        .transform(lambda s: s.rolling(10, min_periods=1).mean())
    )
    return df


def load_pbp_game_features() -> pd.DataFrame:
    if not PBP_GAME_PATH.exists():
        return pd.DataFrame()
    pbp = pd.read_csv(PBP_GAME_PATH, encoding="utf-8-sig", low_memory=False)
    pbp.columns = [str(c).strip().upper() for c in pbp.columns]
    pbp["P_KEY"] = pbp["PLAYER_NAME"].apply(sanitize_name)
    pbp["GAME_DATE_ISO"] = pd.to_datetime(pbp["GAME_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    keep = [c for c in ["GAME_DATE_ISO", "P_KEY", "Q1_FOULS", "EARLY_FOUL_TROUBLE", "GARBAGE_FGA"] if c in pbp.columns]
    return pbp[keep].drop_duplicates(subset=["GAME_DATE_ISO", "P_KEY"], keep="last")


def load_all_graded() -> pd.DataFrame:
    files = sorted(SIM_DIR.glob("GRADED_SLATE_*.csv"))
    if not files:
        return pd.DataFrame()
    frames = []
    for fp in files:
        d = pd.read_csv(fp, encoding="utf-8-sig")
        if d.empty:
            continue
        d["_slate_file"] = fp.name
        if "Game_Date" not in d.columns:
            d["Game_Date"] = fp.stem.replace("GRADED_SLATE_", "")
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    full = pd.concat(frames, ignore_index=True)
    full["Game_Date"] = full["Game_Date"].astype(str).str.strip().str.slice(0, 10)
    full["P_KEY"] = full["Player"].apply(sanitize_name)
    full["Market"] = full["Market"].astype(str).str.strip().str.upper()
    full["Side"] = full["Side"].astype(str).str.strip().str.upper()
    full["Action"] = full["Action"].astype(str).str.strip().str.upper()
    full["Won"] = pd.to_numeric(full["Won"], errors="coerce")
    full["Actual"] = pd.to_numeric(full["Actual"], errors="coerce")
    full["Expected_Target"] = pd.to_numeric(full["Expected_Target"], errors="coerce")
    full["Milestone"] = pd.to_numeric(full["Milestone"], errors="coerce")
    full["Model_Prob_%"] = pd.to_numeric(full["Model_Prob_%"], errors="coerce")
    full["NoVig_Prob_%"] = pd.to_numeric(full["NoVig_Prob_%"], errors="coerce")
    full["Brier"] = pd.to_numeric(full["Brier"], errors="coerce")
    full["PnL_1u"] = pd.to_numeric(full["PnL_1u"], errors="coerce").fillna(0.0)
    if "Market_Brier" not in full.columns:
        full["Market_Brier"] = np.nan
    nv_clip = np.clip(full["NoVig_Prob_%"] / 100.0, 1e-6, 1.0 - 1e-6)
    full["Market_Brier"] = pd.to_numeric(full["Market_Brier"], errors="coerce").fillna((nv_clip - full["Won"]) ** 2)
    return full


def audit_error_taxonomy(graded: pd.DataFrame, logs: pd.DataFrame, pbp: pd.DataFrame, top_n: int) -> None:
    print("=" * 118)
    print("1. EXACT ALGEBRAIC ERROR TAXONOMY (MINUTES vs RATE ATTRIBUTION ON MISSED BUY & LEAN PICKS)")
    print("=" * 118)
    decided = graded[graded["Won"].notna()].copy()
    if decided.empty:
        print("  [!] No decided graded rows available.")
        return

    if not logs.empty:
        log_cols = [c for c in ["GAME_DATE_ISO", "P_KEY", "MIN", "PRIOR_MIN_L10", "PF", "PLUS_MINUS"] if c in logs.columns]
        l_sub = logs[log_cols].drop_duplicates(subset=["GAME_DATE_ISO", "P_KEY"], keep="last").rename(
            columns={"GAME_DATE_ISO": "Game_Date", "MIN": "LOG_MIN"}
        )
        decided = decided.merge(l_sub, on=["Game_Date", "P_KEY"], how="left")
    else:
        decided["LOG_MIN"] = np.nan
        decided["PRIOR_MIN_L10"] = np.nan
        decided["PF"] = np.nan
        decided["PLUS_MINUS"] = np.nan

    if not pbp.empty:
        p_sub = pbp.rename(columns={"GAME_DATE_ISO": "Game_Date"})
        decided = decided.merge(p_sub, on=["Game_Date", "P_KEY"], how="left")
    else:
        decided["EARLY_FOUL_TROUBLE"] = np.nan
        decided["GARBAGE_FGA"] = np.nan
        decided["Q1_FOULS"] = np.nan

    decided["ACT_MIN"] = pd.to_numeric(decided.get("MIN", decided["LOG_MIN"]), errors="coerce").fillna(decided["LOG_MIN"])
    min_hat = pd.to_numeric(decided["MIN_HAT"], errors="coerce") if "MIN_HAT" in decided.columns else pd.Series(np.nan, index=decided.index)
    min_l10 = pd.to_numeric(decided["MIN_L10"], errors="coerce") if "MIN_L10" in decided.columns else pd.Series(np.nan, index=decided.index)
    decided["EXP_MIN"] = min_hat.fillna(min_l10).fillna(decided["PRIOR_MIN_L10"])

    valid_m = decided[(decided["ACT_MIN"] > 0.0) & (decided["EXP_MIN"] > 0.0)].copy()
    valid_m["dM"] = valid_m["ACT_MIN"] - valid_m["EXP_MIN"]
    valid_m["R_hat"] = valid_m["Expected_Target"] / valid_m["EXP_MIN"]
    valid_m["R_act"] = valid_m["Actual"] / valid_m["ACT_MIN"]
    valid_m["dR"] = valid_m["R_act"] - valid_m["R_hat"]
    valid_m["E_min"] = valid_m["R_hat"] * valid_m["dM"]
    valid_m["E_rate"] = valid_m["EXP_MIN"] * valid_m["dR"]
    valid_m["E_int"] = valid_m["dM"] * valid_m["dR"]
    denom = valid_m["E_min"].abs() + valid_m["E_rate"].abs() + valid_m["E_int"].abs()
    valid_m["Min_Share"] = np.where(denom > 1e-9, valid_m["E_min"].abs() / denom, 0.0)

    def classify_cause(r: pd.Series) -> str:
        dm = float(r["dM"])
        ef = float(r["EARLY_FOUL_TROUBLE"]) if pd.notna(r.get("EARLY_FOUL_TROUBLE")) else 0.0
        gf = float(r["GARBAGE_FGA"]) if pd.notna(r.get("GARBAGE_FGA")) else 0.0
        pf = float(r["PF"]) if pd.notna(r.get("PF")) else 0.0
        if abs(dm) >= 5.0 and abs(float(r["E_min"])) >= abs(float(r["E_rate"])):
            if ef >= 1.0 or pf >= 5.0:
                return "MIN_ERR:FOUL"
            if gf > 0.0:
                return "MIN_ERR:BLOWOUT"
            return "MIN_ERR:ROTATION"
        if abs(float(r["E_rate"])) >= abs(float(r["E_min"])):
            return "RATE_ERR:EFF_USG"
        return "MIXED_ERR"

    valid_m["Root_Cause"] = valid_m.apply(classify_cause, axis=1)

    act_misses = valid_m[
        (valid_m["Won"] == 0.0)
        & (valid_m["Action"].str.startswith("BUY") | valid_m["Action"].str.startswith("LEAN"))
    ].copy()

    if act_misses.empty:
        print("  [+] Zero missed BUY/LEAN picks found.")
        return

    print("\n  --- Root-Cause Breakdown Across All Missed BUY & LEAN Picks ---")
    rc_tbl = act_misses.groupby("Root_Cause").agg(
        misses=("Won", "count"),
        mean_abs_dM=("dM", lambda s: float(s.abs().mean())),
        mean_min_share=("Min_Share", "mean"),
        mean_brier=("Brier", "mean"),
        pnl_lost=("PnL_1u", "sum"),
    ).sort_values("misses", ascending=False)
    print(rc_tbl.round({"mean_abs_dM": 2, "mean_min_share": 3, "mean_brier": 4, "pnl_lost": 2}).to_string())

    print(f"\n  --- Top {top_n} Worst Missed BUY & LEAN Picks (Ranked by Brier Error) ---")
    disp = act_misses.sort_values("Brier", ascending=False).head(top_n).copy()
    disp["ExpM"] = disp["EXP_MIN"].round(1)
    disp["ActM"] = disp["ACT_MIN"].round(1)
    disp["dM"] = disp["dM"].round(1)
    disp["E_min"] = disp["E_min"].round(2)
    disp["E_rate"] = disp["E_rate"].round(2)
    disp["Brier"] = disp["Brier"].round(4)
    cols = [
        "Game_Date", "Action", "Player", "Market", "Side", "Milestone",
        "Expected_Target", "Actual", "ExpM", "ActM", "dM", "E_min", "E_rate", "Model_Prob_%", "Brier", "Root_Cause",
    ]
    print(disp[cols].to_string(index=False))

    # All-lines minutes error summary by market
    print("\n  --- All-Lines Minutes Residual Impact by Market (N=" + f"{len(valid_m):,}) ---")
    mkt_m = valid_m.groupby("Market").agg(
        lines=("Won", "count"),
        min_mae=("dM", lambda s: float(s.abs().mean())),
        big_min_miss_pct=("dM", lambda s: float((s.abs() >= 5.0).mean() * 100.0)),
        mean_min_share=("Min_Share", "mean"),
        brier_clean_min=("Brier", lambda s: float(s[valid_m.loc[s.index, "dM"].abs() < 5.0].mean())),
        brier_big_min_miss=("Brier", lambda s: float(s[valid_m.loc[s.index, "dM"].abs() >= 5.0].mean())),
    )
    print(mkt_m.round(4).to_string())


def audit_tiers_and_reliability(graded: pd.DataFrame) -> None:
    print("\n" + "=" * 118)
    print("2. ACTION TIER SKILL (BUY vs LEAN vs PASS) & HIGH-PROBABILITY TAIL RELIABILITY")
    print("=" * 118)
    decided = graded[graded["Won"].notna()].copy()
    if decided.empty:
        return

    decided["Tier"] = np.where(
        decided["Action"].str.startswith("BUY"),
        "BUY",
        np.where(decided["Action"].str.startswith("LEAN"), "LEAN", "PASS"),
    )
    tier_tbl = decided.groupby("Tier").agg(
        lines=("Won", "count"),
        hit_rate=("Won", "mean"),
        pred_prob=("Model_Prob_%", lambda s: float(s.mean() / 100.0)),
        brier=("Brier", "mean"),
        mkt_brier=("Market_Brier", "mean"),
        pnl_1u=("PnL_1u", "sum"),
    )
    tier_tbl["bss"] = 1.0 - (tier_tbl["brier"] / tier_tbl["mkt_brier"])
    tier_tbl["roi_%"] = (tier_tbl["pnl_1u"] / tier_tbl["lines"]) * 100.0
    print(tier_tbl.round(4).to_string())

    buys = decided[decided["Tier"] == "BUY"].copy()
    if not buys.empty:
        buys["Bin"] = pd.cut(
            buys["Model_Prob_%"],
            bins=[0.0, 50.0, 54.0, 58.0, 60.0, 100.0],
            labels=["<50%", "50-54%", "54-58%", "58-60%", "60%+"],
        )
        bt = buys.groupby("Bin", observed=True).agg(
            n=("Won", "count"),
            pred_pct=("Model_Prob_%", "mean"),
            hit_pct=("Won", lambda s: float(s.mean() * 100.0)),
            brier=("Brier", "mean"),
            mkt_brier=("Market_Brier", "mean"),
            pnl_1u=("PnL_1u", "sum"),
        )
        bt["cal_err"] = bt["hit_pct"] - bt["pred_pct"]
        bt["bss"] = 1.0 - (bt["brier"] / bt["mkt_brier"])
        print("\n  --- Cumulative BUY Calibration Reliability Bins ---")
        print(bt.round(3).to_string())


def audit_unmatched_players(logs: pd.DataFrame) -> None:
    print("\n" + "=" * 118)
    print("3. UNMATCHED SLATE ROW FORENSICS (TRUE DNP vs POSSIBLE NAME MISMATCH vs MISSING LOGS)")
    print("=" * 118)
    graded_files = sorted(SIM_DIR.glob("GRADED_SLATE_*.csv"))
    if not graded_files:
        print("  [!] No GRADED_SLATE_*.csv files found.")
        return

    summary_rows = []
    mismatch_samples = []
    for gf in graded_files:
        sdate = gf.stem.replace("GRADED_SLATE_", "")
        sf = SIM_DIR / f"APEX_SLATE_{sdate}.csv"
        if not sf.exists():
            continue
        sdf = pd.read_csv(sf, encoding="utf-8-sig")
        gdf = pd.read_csv(gf, encoding="utf-8-sig")
        sdf["P_KEY"] = sdf["Player"].apply(sanitize_name)
        gdf["P_KEY"] = gdf["Player"].apply(sanitize_name)

        unmatched_keys = sorted(set(sdf["P_KEY"].unique()) - set(gdf["P_KEY"].unique()))
        unmatched_rows = int(sdf["P_KEY"].isin(unmatched_keys).sum())

        day_logs = logs[logs["GAME_DATE_ISO"] == sdate] if not logs.empty else pd.DataFrame()
        dnp_keys = set(day_logs[day_logs["MIN"] <= 0.0]["P_KEY"].unique()) if not day_logs.empty else set()
        played_last_map: dict[str, list[str]] = {}
        if not day_logs.empty:
            for _, lr in day_logs[day_logs["MIN"] > 0.0].drop_duplicates("P_KEY").iterrows():
                played_last_map.setdefault(str(lr["LAST_TOK"]), []).append(str(lr.get("PLAYER_NAME", lr["P_KEY"])))

        n_dnp = 0
        n_mismatch = 0
        n_no_log = 0
        for pk in unmatched_keys:
            p_name = str(sdf.loc[sdf["P_KEY"] == pk, "Player"].iloc[0])
            if pk in dnp_keys:
                n_dnp += 1
            else:
                lt = extract_last_token(p_name)
                cands = played_last_map.get(lt, [])
                if cands:
                    n_mismatch += 1
                    if len(mismatch_samples) < 12:
                        mismatch_samples.append((sdate, p_name, ", ".join(cands[:3])))
                else:
                    n_no_log += 1

        summary_rows.append({
            "Slate_Date": sdate,
            "Slate_Rows": len(sdf),
            "Graded_Rows": len(gdf),
            "Unmatched_Rows": unmatched_rows,
            "Unmatched_Players": len(unmatched_keys),
            "True_DNP_0MIN": n_dnp,
            "Possible_Name_Mismatch": n_mismatch,
            "No_Log_Inactive_Or_Late": n_no_log,
        })

    if summary_rows:
        print(pd.DataFrame(summary_rows).to_string(index=False))
    if mismatch_samples:
        print("\n  --- Candidate Name-Normalization Mismatches (Inspect for sanitize_name aliases) ---")
        for dt, p_slate, p_logs in mismatch_samples:
            print(f"    {dt} | Slate='{p_slate}'  <-->  Same-Day Played Last-Name Matches: [{p_logs}]")


def audit_loso_weight_shrinkage(graded: pd.DataFrame) -> None:
    print("\n" + "=" * 118)
    print("4. LEAVE-ONE-SLATE-OUT (LOSO) MARKET WEIGHT SHRINKAGE AUDIT (alpha * (logit_model - logit_mkt))")
    print("=" * 118)
    decided = graded[graded["Won"].notna() & graded["Model_Prob_%"].notna() & graded["NoVig_Prob_%"].notna()].copy()
    slates = sorted(decided["Game_Date"].unique())
    if len(slates) < 2:
        print("  [!] Need at least 2 graded slates for LOSO evaluation.")
        return

    alphas = [0.00, 0.25, 0.50, 0.75, 1.00, 1.25]
    rows = []
    for mkt in ["PTS", "REB", "AST", "FG3M"]:
        sub = decided[decided["Market"] == mkt].copy()
        if len(sub) < 20:
            continue
        p_m = sub["Model_Prob_%"].to_numpy(dtype=float) / 100.0
        p_k = sub["NoVig_Prob_%"].to_numpy(dtype=float) / 100.0
        y = sub["Won"].to_numpy(dtype=float)
        dates = sub["Game_Date"].to_numpy()
        lm = _logit(p_m)
        lk = _logit(p_k)
        delta = lm - lk

        brier_by_a = {}
        ll_by_a = {}
        for a in alphas:
            pa = np.clip(_sigmoid(lk + a * delta), 1e-6, 1.0 - 1e-6)
            brier_by_a[a] = float(np.mean((pa - y) ** 2))
            ll_by_a[a] = float(-np.mean(y * np.log(pa) + (1.0 - y) * np.log(1.0 - pa)))

        # LOSO out-of-sample Brier using best alpha from other slates
        loso_preds = np.zeros_like(y)
        chosen_alphas = []
        for s in slates:
            tr_mask = dates != s
            te_mask = dates == s
            if not np.any(tr_mask) or not np.any(te_mask):
                continue
            best_a = min(
                alphas,
                key=lambda a: float(np.mean((_sigmoid(lk[tr_mask] + a * delta[tr_mask]) - y[tr_mask]) ** 2)),
            )
            chosen_alphas.append(best_a)
            loso_preds[te_mask] = _sigmoid(lk[te_mask] + best_a * delta[te_mask])

        loso_brier = float(np.mean((loso_preds - y) ** 2))
        best_in = min(alphas, key=lambda a: brier_by_a[a])
        rows.append({
            "Market": mkt,
            "N": len(sub),
            "Mkt(a=0.0)": round(brier_by_a[0.0], 4),
            "a=0.50": round(brier_by_a[0.50], 4),
            "Curr(a=1.0)": round(brier_by_a[1.0], 4),
            "a=1.25": round(brier_by_a[1.25], 4),
            "Best_a": best_in,
            "LOSO_Mean_a": round(float(np.mean(chosen_alphas)), 2) if chosen_alphas else np.nan,
            "LOSO_Brier": round(loso_brier, 4),
        })

    if rows:
        print(pd.DataFrame(rows).to_string(index=False))
        print("  -> Interpretation: LOSO_Mean_a < 1.0 signals over-weighted model; > 1.0 signals room to increase weight.")


def audit_clv_timing_gaps() -> None:
    print("\n" + "=" * 118)
    print("5. PRE-TIP CLV SNAPSHOT TIMING GAP DIAGNOSTIC")
    print("=" * 118)
    if not HIST_LEDGER_PATH.exists():
        print("  [!] Missing Logs/History/market_odds_history.csv")
        return
    hist = pd.read_csv(HIST_LEDGER_PATH, encoding="utf-8-sig", low_memory=False)
    if hist.empty or not {"Game_Date", "Captured_At_UTC"}.issubset(hist.columns):
        return
    hist["Game_Date"] = hist["Game_Date"].astype(str).str.strip().str.slice(0, 10)
    hist["_cap"] = pd.to_datetime(hist["Captured_At_UTC"], utc=True, errors="coerce")
    if "Commence_Time_UTC" in hist.columns:
        hist["_com"] = pd.to_datetime(hist["Commence_Time_UTC"], utc=True, errors="coerce")
        hist = hist[hist["_com"].isna() | (hist["_cap"] < hist["_com"])].copy()

    rows = []
    for sf in sorted(SIM_DIR.glob("APEX_SLATE_*.csv")):
        if "_PREGAME" in sf.name:
            continue
        sdate = sf.stem.replace("APEX_SLATE_", "")
        sdf = pd.read_csv(sf, encoding="utf-8-sig")
        hday = hist[hist["Game_Date"] == sdate]
        cap_col = "First_Captured_UTC" if "First_Captured_UTC" in sdf.columns else ("Props_Captured_UTC" if "Props_Captured_UTC" in sdf.columns else None)
        bet_min = pd.to_datetime(sdf[cap_col], utc=True, errors="coerce").min() if cap_col else pd.NaT
        bet_max = pd.to_datetime(sdf[cap_col], utc=True, errors="coerce").max() if cap_col else pd.NaT
        h_min = hday["_cap"].min() if not hday.empty else pd.NaT
        h_max = hday["_cap"].max() if not hday.empty else pd.NaT
        gap_min = round((h_max - bet_min).total_seconds() / 60.0, 1) if (pd.notna(h_max) and pd.notna(bet_min)) else np.nan
        rows.append({
            "Slate_Date": sdate,
            "Rows": len(sdf),
            "Timestamp_Col": cap_col or "NONE",
            "Slate_Cap_Min_UTC": str(bet_min)[:19] if pd.notna(bet_min) else "N/A",
            "Hist_PreTip_Max_UTC": str(h_max)[:19] if pd.notna(h_max) else "N/A",
            "Max_Gap_Min": gap_min,
            "CLV_Ready": "YES (>=15m)" if (pd.notna(gap_min) and gap_min >= 15.0) else "NO (<15m)",
        })
    if rows:
        print(pd.DataFrame(rows).to_string(index=False))




def audit_sharp_prior_and_bias_buckets(graded: pd.DataFrame, logs: pd.DataFrame) -> None:
    print("\n" + "=" * 118)
    print("6. SHARP-PRIOR PURE ALPHA ISOLATION, LINE/EXPECTED BIAS BUCKETS & CROSS-DATE CONTAMINATION PROOF")
    print("=" * 118)

    # 6A. Isolate Pure XGBoost Alpha vs 10-Book Sharp Consensus (Prior_Prob_%)
    if {"Raw_Model_Prob_%", "Prior_Prob_%", "Won"}.issubset(graded.columns):
        sp = graded.dropna(subset=["Raw_Model_Prob_%", "Prior_Prob_%", "Model_Prob_%", "Won"]).copy()
        if not sp.empty:
            print(f"\n  --- 6A. Pure XGBoost Alpha vs 10-Book Sharp Consensus (N={len(sp)} lines w/ Prior_Prob_%) ---")
            betas = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]
            a_rows = []
            for mkt in ["PTS", "REB", "AST", "FG3M"]:
                sub = sp[sp["Market"] == mkt]
                if len(sub) < 10:
                    continue
                pr = sub["Raw_Model_Prob_%"].to_numpy(dtype=float) / 100.0
                pk = sub["Prior_Prob_%"].to_numpy(dtype=float) / 100.0
                pm = sub["Model_Prob_%"].to_numpy(dtype=float) / 100.0
                y = sub["Won"].to_numpy(dtype=float)
                lr = _logit(pr)
                lk = _logit(pk)
                delta = lr - lk
                b_map = {b: float(np.mean((_sigmoid(lk + b * delta) - y) ** 2)) for b in betas}
                best_b = min(betas, key=lambda b: b_map[b])
                a_rows.append({
                    "Market": mkt,
                    "N": len(sub),
                    "SharpPrior(b=0)": round(b_map[0.0], 4),
                    "Live_Pooled": round(float(np.mean((pm - y) ** 2)), 4),
                    "Raw_Only": round(float(np.mean((pr - y) ** 2)), 4),
                    "b=0.10": round(b_map[0.10], 4),
                    "b=0.15": round(b_map[0.15], 4),
                    "Best_b": best_b,
                    "Best_Brier": round(b_map[best_b], 4),
                })
            if a_rows:
                print(pd.DataFrame(a_rows).to_string(index=False))

    # 6B. Directional Mean Bias by Vegas-to-Model Ratio (Milestone / Expected_Target)
    dec = graded.dropna(subset=["Milestone", "Expected_Target", "Actual", "Won"]).copy()
    dec = dec[dec["Expected_Target"] > 0.25].copy()
    if not dec.empty:
        dec["Line_Exp_Ratio"] = dec["Milestone"] / dec["Expected_Target"]
        dec["Act_Minus_Exp"] = dec["Actual"] - dec["Expected_Target"]
        dec["Act_Over"] = (dec["Actual"] > dec["Milestone"]).astype(float)
        dec["Ratio_Bin"] = pd.cut(
            dec["Line_Exp_Ratio"],
            bins=[0.0, 0.88, 0.96, 1.04, 1.15, 1.22, 99.0],
            labels=["<0.88 (Model>>Line)", "0.88-0.96", "0.96-1.04 (Aligned)", "1.04-1.15", "1.15-1.22 (Warn)", ">=1.22 (Vegas>>Model)"],
        )
        bt = dec.groupby("Ratio_Bin", observed=True).agg(
            n=("Won", "count"),
            mean_act_minus_exp=("Act_Minus_Exp", "mean"),
            actual_over_pct=("Act_Over", lambda s: float(s.mean() * 100.0)),
            brier=("Brier", "mean"),
            mkt_brier=("Market_Brier", "mean"),
        )
        bt["bss"] = 1.0 - (bt["brier"] / bt["mkt_brier"])
        print("\n  --- 6B. Model Residual Bias by Market-to-Model Ratio (Milestone / Expected_Target) ---")
        print(bt.round(4).to_string())

    # 6C. Cross-Date Contamination Proof for 2026-12-12 Unmatched Players
    sf12 = SIM_DIR / "APEX_SLATE_2026-12-12.csv"
    gf12 = SIM_DIR / "GRADED_SLATE_2026-12-12.csv"
    if sf12.exists() and gf12.exists() and not logs.empty:
        s12 = pd.read_csv(sf12, encoding="utf-8-sig")
        g12 = pd.read_csv(gf12, encoding="utf-8-sig")
        s12["P_KEY"] = s12["Player"].apply(sanitize_name)
        g12["P_KEY"] = g12["Player"].apply(sanitize_name)
        unmatched = set(s12["P_KEY"].unique()) - set(g12["P_KEY"].unique())
        played_1213 = set(logs[(logs["GAME_DATE_ISO"] == "2026-12-13") & (logs["MIN"] > 0.0)]["P_KEY"].unique())
        played_1211 = set(logs[(logs["GAME_DATE_ISO"] == "2026-12-11") & (logs["MIN"] > 0.0)]["P_KEY"].unique())
        n_next = len(unmatched & played_1213)
        n_prev = len(unmatched & played_1211)
        n_neither = len(unmatched - played_1213 - played_1211)
        print(
            f"\n  --- 6C. 2026-12-12 Unmatched Players Cross-Date Proof (N={len(unmatched)} players) ---\n"
            f"    Played on 2026-12-13 (Next-Day Contamination): {n_next}\n"
            f"    Played on 2026-12-11 (Prior-Day):              {n_prev}\n"
            f"    Did Not Play 12/11-12/13 (True DNP/Inactive):  {n_neither}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop error attribution & LOSO calibration auditor.")
    parser.add_argument("--top", type=int, default=15, help="Number of worst missed BUY/LEAN picks to display (default: 15).")
    args = parser.parse_args()

    logs = load_game_logs_with_prior_min()
    pbp = load_pbp_game_features()
    graded = load_all_graded()

    audit_error_taxonomy(graded, logs, pbp, top_n=args.top)
    audit_tiers_and_reliability(graded)
    audit_unmatched_players(logs)
    audit_loso_weight_shrinkage(graded)
    audit_clv_timing_gaps()
    audit_sharp_prior_and_bias_buckets(graded, logs)
    print("=" * 118)


if __name__ == "__main__":
    main()
