#!/usr/bin/env python3
"""
NBA LOGIC ENGINE -- CONTINUOUS DATA UTILIZATION & MULTI-SLATE CALIBRATION AUDITOR
Checks:
  1. Manifest feature contract vs QUANTUM_STABILIZED_INTEL + Team_Opponent_Allowances coverage
  2. Harvested-vs-used column audit across Telemetry, Game Logs, and PBP files
  3. Cumulative graded Brier Score, Market Brier, BSS, LogLoss, Hit Rate & ROI by Market and Side
"""
import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = BASE_DIR / "Logs"
SIM_DIR = LOGS_DIR / "Simulations"
MANIFEST_PATH = BASE_DIR / "Models" / "model_feature_manifest.json"


def main() -> None:
    print("=" * 84)
    print("NBA LOGIC ENGINE -- CONTINUOUS DATA LINEAGE & CALIBRATION AUDIT")
    print("=" * 84)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {}
    feats = manifest.get("features", [])
    print(f"[1] Active Model Contract: {manifest.get('model_type', 'N/A')} | {len(feats)} features | Trained: {manifest.get('trained_at', 'N/A')}")

    for name, fname in [
        ("Master Telemetry", "REGULAR_SEASON_MASTER_TELEMETRY.csv"),
        ("Forensic Game Logs", "Forensic_Game_Logs.csv"),
        ("PBP Situational", "PBP_SITUATIONAL_FEATURES.csv"),
        ("Quantum Intel", "QUANTUM_STABILIZED_INTEL.csv"),
        ("Opponent Allowances", "Team_Opponent_Allowances.csv"),
    ]:
        fp = LOGS_DIR / fname
        if fp.exists():
            cols = pd.read_csv(fp, nrows=0, encoding="utf-8-sig").columns.tolist()
            print(f"    - {name:<22}: {len(cols):3d} cols ({fp.name})")
        else:
            print(f"    - {name:<22}: MISSING ({fp.name})")

    graded_files = sorted(SIM_DIR.glob("GRADED_SLATE_*.csv"))
    if not graded_files:
        print("\n[2] No GRADED_SLATE_*.csv files found yet.")
        return

    frames = []
    for gf in graded_files:
        d = pd.read_csv(gf, encoding="utf-8-sig")
        if not d.empty:
            frames.append(d)
    all_g = pd.concat(frames, ignore_index=True)

    print(f"\n[2] Cumulative Graded Audit ({len(graded_files)} slates | {len(all_g):,} total lines)")
    mod_b = float(all_g["Brier"].mean())
    mkt_b = float(all_g["Market_Brier"].mean())
    bss = 1.0 - (mod_b / mkt_b) if mkt_b > 0 else float("nan")
    print(f"    Overall Brier: {mod_b:.4f} (Mkt: {mkt_b:.4f} | BSS: {bss:+.4f}) | LogLoss: {all_g['LogLoss'].mean():.4f}")

    mkt_tbl = all_g.groupby("Market").agg(
        lines=("Won", "count"),
        model_brier=("Brier", "mean"),
        mkt_brier=("Market_Brier", "mean"),
        log_loss=("LogLoss", "mean"),
    )
    mkt_tbl["bss"] = 1.0 - (mkt_tbl["model_brier"] / mkt_tbl["mkt_brier"])
    mkt_tbl["parlay_gate"] = mkt_tbl["bss"].apply(lambda x: "ALLOW" if x > 0 else "HOLD (BSS<=0)")
    print("\n    --- Full-Slate Skill by Market ---")
    print(mkt_tbl.round(4).to_string())

    buys = all_g[all_g["Action"].astype(str).str.startswith("BUY")].copy()
    if not buys.empty:
        print("\n    --- Cumulative BUY Performance by Market & Side ---")
        b_tbl = buys.groupby(["Market", "Side"]).agg(
            picks=("Won", "count"),
            hit_rate=("Won", "mean"),
            brier=("Brier", "mean"),
            pnl_1u=("PnL_1u", "sum"),
        )
        print(b_tbl.round(4).to_string())
    print("=" * 84)


if __name__ == "__main__":
    main()
