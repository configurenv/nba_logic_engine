"""
SENTINEL-ALPHA -- READ-ONLY CALIBRATION, DOUBLE-COUNT & CLV DIAGNOSTIC AUDITOR
Zero external API calls. Zero writes to historic simulation or market ledgers.

Outputs:
  1. Murphy (1973) Brier Score decomposition (REL, RES, UNC) & LogLoss across all GRADED_SLATE_*.csv
  2. Per-Market & Per-Side calibration + EV distortion table
  3. Guardrail / Trigger Brier delta vs BASE (double-counting quantification)
  4. Latest APEX_SLATE Over/Under PASS-rate asymmetry diagnostic
  5. market_odds_history.csv CLV snapshot coverage & timestamp forensic audit
  6. Targeted uncompressed line dumps of critical compressed functions for Phase-2 patching
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = BASE_DIR / "Logs"
SIM_DIR = LOGS_DIR / "Simulations"
HIST_FILE = LOGS_DIR / "History" / "market_odds_history.csv"
MANIFEST_FILE = BASE_DIR / "Models" / "model_feature_manifest.json"


def _pick_col(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _to_prob(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    if vals.dropna().empty:
        return vals
    if vals.dropna().abs().max() > 1.05:
        vals = vals / 100.0
    return vals.clip(1e-6, 1.0 - 1e-6)


def _to_binary_outcome(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        s = pd.to_numeric(series, errors="coerce")
        return s.where(s.isin([0, 1]))
    txt = series.astype(str).str.strip().str.upper()
    mapping = {
        "1": 1.0, "1.0": 1.0, "WIN": 1.0, "W": 1.0, "HIT": 1.0, "TRUE": 1.0, "OVER": 1.0,
        "0": 0.0, "0.0": 0.0, "LOSS": 0.0, "L": 0.0, "MISS": 0.0, "FALSE": 0.0, "UNDER": 0.0,
    }
    return txt.map(mapping)


def murphy_brier_decomposition(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    n = len(y)
    if n == 0:
        return {"n": 0, "brier": float("nan"), "logloss": float("nan"), "rel": float("nan"), "res": float("nan"), "unc": float("nan")}
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((p_clip - y) ** 2))
    logloss = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))
    y_bar = float(np.mean(y))
    unc = y_bar * (1.0 - y_bar)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(p_clip, edges) - 1, 0, n_bins - 1)
    rel = 0.0
    res = 0.0
    for b in range(n_bins):
        mask = bin_idx == b
        nk = int(np.sum(mask))
        if nk == 0:
            continue
        pk = float(np.mean(p_clip[mask]))
        yk = float(np.mean(y[mask]))
        rel += (nk / n) * ((pk - yk) ** 2)
        res += (nk / n) * ((yk - y_bar) ** 2)
    return {"n": n, "brier": brier, "logloss": logloss, "rel": rel, "res": res, "unc": unc}


def audit_graded_slates() -> None:
    files = sorted(SIM_DIR.glob("GRADED_SLATE_*.csv"))
    print("=" * 88)
    print(f"[1] GRADED SLATE MURPHY BRIER & GUARDRAIL AUDIT ({len(files)} files)")
    print("=" * 88)
    if not files:
        print("No GRADED_SLATE_*.csv files found in Logs/Simulations/.")
        return

    frames = []
    for f in files:
        df = pd.read_csv(f)
        df["_source_file"] = f.name
        frames.append(df)
    full = pd.concat(frames, ignore_index=True)
    print("Detected GRADED_SLATE columns:", list(full.columns))

    p_col = _pick_col(full, ["Model_Prob_%", "Model_Prob", "P_Model", "Pred_Prob", "Over_Prob", "Model_Over_Prob"])
    m_col = _pick_col(full, ["Market_Prob_%", "Prior_Prob_%", "NoVig_Prob_%", "Market_Over_Prob", "Fair_Prob_%"])
    y_col = _pick_col(full, ["Hit", "Actual_Hit", "Outcome", "Won", "Over_Hit", "Result"])
    mkt_col = _pick_col(full, ["Market", "Prop_Type", "Stat"])
    act_col = _pick_col(full, ["Action", "Signal", "Decision", "Tier"])
    trig_col = _pick_col(full, ["Guardrail", "Trigger", "Triggers", "Flags", "Tags", "Modifier", "Notes"])
    ev_col = _pick_col(full, ["EV_Return", "EV_Edge", "EV_%", "EV_Return_%", "EV_Edge_%", "EV", "Edge_%"])
    clv_col = _pick_col(full, ["CLV_Est_Prob_Pts", "CLV_Prob_Pts", "CLV_Prior_Pts", "CLV", "CLV_Pts", "CLV_Delta", "CLV_Prob_%", "Close_CLV"])

    print(f"Mapped columns -> prob={p_col}, mkt_prob={m_col}, outcome={y_col}, market={mkt_col}, action={act_col}, trigger={trig_col}, ev={ev_col}, clv={clv_col}")

    if not p_col or not y_col:
        print("ERROR: Could not auto-map probability or outcome column. Inspect column list above.")
        return

    full["_p"] = _to_prob(full[p_col])
    full["_y"] = _to_binary_outcome(full[y_col])
    valid = full.dropna(subset=["_p", "_y"]).copy()

    overall = murphy_brier_decomposition(valid["_p"].to_numpy(), valid["_y"].to_numpy())
    print(f"\nOverall (N={overall['n']}): Brier={overall['brier']:.4f} | LogLoss={overall['logloss']:.4f} | REL={overall['rel']:.4f} | RES={overall['res']:.4f} | UNC={overall['unc']:.4f}")

    if m_col:
        valid["_pm"] = _to_prob(valid[m_col])
        mvalid = valid.dropna(subset=["_pm"])
        if not mvalid.empty:
            m_stats = murphy_brier_decomposition(mvalid["_pm"].to_numpy(), mvalid["_y"].to_numpy())
            bss = 1.0 - (overall["brier"] / m_stats["brier"]) if m_stats["brier"] > 0 else float("nan")
            print(f"Market Prior (N={m_stats['n']}): Brier={m_stats['brier']:.4f} | LogLoss={m_stats['logloss']:.4f} | Model BSS vs Market={bss:+.4f}")

    print("\n--- Per-Slate Calibration ---")
    for fname, grp in valid.groupby("_source_file"):
        st = murphy_brier_decomposition(grp["_p"].to_numpy(), grp["_y"].to_numpy())
        clv_nonnull = int(grp[clv_col].notna().sum()) if clv_col else 0
        print(f"  {fname:30s} N={st['n']:4d} | Brier={st['brier']:.4f} | LogLoss={st['logloss']:.4f} | REL={st['rel']:.4f} | RES={st['res']:.4f} | CLV_valid={clv_nonnull}")

    if mkt_col:
        print("\n--- Per-Market Calibration ---")
        for mkt, grp in valid.groupby(mkt_col):
            st = murphy_brier_decomposition(grp["_p"].to_numpy(), grp["_y"].to_numpy())
            bias = float(np.mean(grp["_p"] - grp["_y"]))
            print(f"  {str(mkt):6s} N={st['n']:4d} | Brier={st['brier']:.4f} | LogLoss={st['logloss']:.4f} | REL={st['rel']:.4f} | RES={st['res']:.4f} | Mean(p-y)={bias:+.4f}")

    if trig_col:
        print("\n--- Guardrail / Trigger Attribution (Tokenized) ---")
        rows = []
        for idx, row in valid.iterrows():
            raw = str(row[trig_col]) if pd.notna(row[trig_col]) else "BASE"
            tokens = [t.strip() for t in raw.replace("|", ",").replace(";", ",").split(",") if t.strip()]
            if not tokens:
                tokens = ["BASE"]
            for tok in tokens:
                rows.append((tok, row["_p"], row["_y"], row[act_col] if act_col else "", row[ev_col] if ev_col else np.nan))
        tdf = pd.DataFrame(rows, columns=["Token", "_p", "_y", "Action", "EV"])
        for tok, grp in tdf.groupby("Token"):
            if len(grp) < 3:
                continue
            st = murphy_brier_decomposition(grp["_p"].to_numpy(), grp["_y"].to_numpy())
            buy_cnt = int(grp["Action"].astype(str).str.contains("BUY", case=False, na=False).sum())
            bias = float(np.mean(grp["_p"] - grp["_y"]))
            print(f"  {tok:16s} N={st['n']:4d} | BUY={buy_cnt:3d} | Hit={grp['_y'].mean()*100:5.1f}% | Brier={st['brier']:.4f} | LogLoss={st['logloss']:.4f} | Mean(p-y)={bias:+.4f}")


def audit_latest_apex_slate() -> None:
    files = sorted(SIM_DIR.glob("APEX_SLATE_*.csv"))
    print("\n" + "=" * 88)
    print(f"[2] LATEST APEX SLATE DIAGNOSTIC ({len(files)} files)")
    print("=" * 88)
    if not files:
        print("No APEX_SLATE_*.csv files found.")
        return
    latest = files[-1]
    df = pd.read_csv(latest)
    print(f"File: {latest.name} | Rows={len(df)}")
    print("Columns:", list(df.columns))
    act_col = _pick_col(df, ["Action", "Signal", "Decision"])
    if act_col:
        print("Action counts:", df[act_col].value_counts(dropna=False).to_dict())
    ev_col = _pick_col(df, ["EV_Return", "EV_Edge", "EV_%", "EV_Return_%", "EV_Edge_%", "Best_EV_%", "EV"])
    if ev_col:
        vals = pd.to_numeric(df[ev_col], errors="coerce").dropna()
        if not vals.empty:
            q = vals.quantile([0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]).to_dict()
            print(f"{ev_col} quantiles:", {round(k, 2): round(float(v), 4) for k, v in q.items()})


def audit_clv_history() -> None:
    print("\n" + "=" * 88)
    print("[3] MARKET ODDS HISTORY & CLV FORENSICS")
    print("=" * 88)
    if not HIST_FILE.exists():
        print(f"MISSING: {HIST_FILE}")
        return
    df = pd.read_csv(HIST_FILE, low_memory=False)
    print(f"Rows={len(df)} | Columns={list(df.columns)}")
    date_col = _pick_col(df, ["Slate_Date", "Game_Date", "Date", "slate_date", "game_date"])
    ts_col = _pick_col(df, ["Captured_At_UTC", "Snapshot_UTC", "Captured_UTC", "Timestamp", "Archived_At", "snapshot_ts", "timestamp"])
    mode_col = _pick_col(df, ["Mode", "Snapshot_Mode", "Snapshot_Type", "Tag"])
    if date_col and ts_col:
        grp = df.groupby(date_col)[ts_col].agg(["count", "nunique", "min", "max"]).tail(10)
        print("\nRecent Slate Snapshot Coverage:")
        print(grp.to_string())
    if mode_col:
        print("\nSnapshot Mode Counts:", df[mode_col].value_counts(dropna=False).to_dict())


def dump_target_source_sections(enable_dump: bool) -> None:
    if not enable_dump:
        return
    targets = [
        ("run_pipeline.py", 1, 140),
        ("Scripts/run_daily_apex_ev.py", 150, 900),
        ("Scripts/grade_slate.py", 100, 380),
        ("process/train_prop_models.py", 250, 560),
    ]
    print("\n" + "=" * 88)
    print("[4] UNCOMPRESSED SOURCE EXCERPTS FOR PHASE-2 SURGICAL REFACTOR")
    print("=" * 88)
    for rel, start, end in targets:
        path = BASE_DIR / rel
        if not path.exists():
            print(f"MISSING: {rel}")
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        hi = min(len(lines), end)
        print(f"\n--- {rel} (lines {start}-{hi} of {len(lines)}) ---")
        for i in range(start - 1, hi):
            print(f"{i + 1:4d} | {lines[i]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sentinel-Alpha Read-Only Calibration & CLV Auditor")
    parser.add_argument("--dump-code", action="store_true", help="Print uncompressed critical sections for Phase-2 patching")
    args = parser.parse_args()
    audit_graded_slates()
    audit_latest_apex_slate()
    audit_clv_history()
    dump_target_source_sections(args.dump_code)


if __name__ == "__main__":
    main()
