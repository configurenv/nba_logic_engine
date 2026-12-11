#!/usr/bin/env python3
"""
NBA LOGIC ENGINE — MARKET ODDS & SIMULATION HISTORY ARCHIVER
Appends every prop fetch into Logs/History/market_odds_history.csv and saves
timestamped snapshots under Logs/History/snapshots/ without overwriting prior runs.
"""

import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
PROPS_FILE = BASE_DIR / "Prop Master" / "hybrid_prop_master.csv"
SIM_DIR = BASE_DIR / "Logs" / "Simulations"
HIST_DIR = BASE_DIR / "Logs" / "History"
SNAP_DIR = HIST_DIR / "snapshots"
LEDGER_FILE = HIST_DIR / "market_odds_history.csv"


def archive_current_state() -> None:
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc)
    ts_tag = now_utc.strftime("%Y%m%d_%H%M%SZ")
    iso_ts = now_utc.isoformat()

    if PROPS_FILE.exists():
        df = pd.read_csv(PROPS_FILE, encoding="utf-8-sig")
        if not df.empty:
            snap_prop = SNAP_DIR / f"hybrid_prop_master_{ts_tag}.csv"
            shutil.copy2(PROPS_FILE, snap_prop)

            df_hist = df.copy()
            df_hist.insert(0, "Captured_At_UTC", iso_ts)

            if LEDGER_FILE.exists():
                ledger = pd.read_csv(LEDGER_FILE, encoding="utf-8-sig", low_memory=False)
                combined = pd.concat([ledger, df_hist], ignore_index=True)
            else:
                combined = df_hist

            dedup_cols = [
                c for c in [
                    "Game_Date", "Matchup", "Player", "Prop Type",
                    "BetMGM_Milestone", "BetMGM_Odds", "BetMGM_Under_Odds",
                    "Book2_Key", "Book2_Milestone", "Book2_Odds", "Book2_Under_Odds",
                ]
                if c in combined.columns
            ]
            if dedup_cols:
                combined = combined.sort_values("Captured_At_UTC").drop_duplicates(subset=dedup_cols, keep="last")

            combined.to_csv(LEDGER_FILE, index=False, encoding="utf-8-sig")
            print(f"[+] Archived {len(df)} prop rows -> {snap_prop.name} | Ledger total: {len(combined):,} unique lines.")

    if SIM_DIR.exists():
        for sim_csv in sorted(SIM_DIR.glob("APEX_SLATE_*.csv")):
            if "_PREGAME" in sim_csv.name or "_ARCH_" in sim_csv.name:
                continue
            target = SNAP_DIR / f"{sim_csv.stem}_{ts_tag}.csv"
            if not target.exists():
                shutil.copy2(sim_csv, target)
                print(f"[+] Snapshotted simulation -> {target.name}")


if __name__ == "__main__":
    archive_current_state()
