#!/usr/bin/env python3
"""
NBA LOGIC ENGINE -- FULL-DIRECTORY HIDDEN DATA & SIGNAL DISCOVERY AUDITOR
Zero external API calls. Audits:
  1. Workspace inventory (all CSV/JSON/GZ/SQLite files + sizes + staleness)
  2. Orphaned SQLite table freshness vs live CSV artifacts
  3. 377-column Master Telemetry residual correlation miner vs GRADED_SLATE_*.csv
  4. Cached Play-by-Play (ALL_PLAYS_RAW_STAGING.json.gz) untapped micro-signals
     (early foul trouble, Q1-Q4 shot share, substitution/stint event richness)
  5. Market Odds History (Logs/History/market_odds_history.csv) CLV & book coverage audit
"""

import gzip
import json
import math
import re
import sqlite3
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = BASE_DIR / "Logs"
SIM_DIR = LOGS_DIR / "Simulations"
HIST_FILE = LOGS_DIR / "History" / "market_odds_history.csv"
TELE_FILE = LOGS_DIR / "REGULAR_SEASON_MASTER_TELEMETRY.csv"
INTEL_FILE = LOGS_DIR / "QUANTUM_STABILIZED_INTEL.csv"
PBP_CACHE = LOGS_DIR / "ALL_PLAYS_RAW_STAGING.json.gz"
SQLITE_FILE = LOGS_DIR / "nba_logic_engine.sqlite"
MANIFEST_FILE = BASE_DIR / "Models" / "model_feature_manifest.json"


def norm_key(val) -> str:
    if pd.isna(val):
        return ""
    s = unicodedata.normalize("NFKD", str(val)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Z0-9]+", "", s.upper())


def audit_directory_inventory() -> None:
    print("=" * 92)
    print("1. WORKSPACE DATA ARTIFACT INVENTORY (Logs/, Prop Master/, Models/, Training_Data/)")
    print("=" * 92)
    exts = {".csv", ".json", ".gz", ".sqlite", ".db", ".parquet"}
    rows = []
    for sub in ["Logs", "Prop Master", "Models", "Training_Data"]:
        d = BASE_DIR / sub
        if not d.exists():
            continue
        for fp in sorted(d.rglob("*")):
            if fp.is_file() and fp.suffix.lower() in exts and "snapshots" not in fp.parts:
                rel = str(fp.relative_to(BASE_DIR))
                kb = fp.stat().st_size / 1024.0
                rows.append((rel, f"{kb:,.1f} KB"))
    for rel, sz in rows:
        print(f"   {rel:<62} {sz:>12}")
    snap_dir = LOGS_DIR / "History" / "snapshots"
    if snap_dir.exists():
        n_snaps = sum(1 for _ in snap_dir.glob("*.csv"))
        print(f"   {'Logs/History/snapshots/*.csv':<62} {n_snaps:>8} files")


def audit_sqlite_orphan() -> None:
    print("\n" + "=" * 92)
    print("2. ORPHANED SQLITE AUDIT (Logs/nba_logic_engine.sqlite)")
    print("=" * 92)
    if not SQLITE_FILE.exists():
        print("   [+] No orphaned SQLite database found.")
        return
    try:
        conn = sqlite3.connect(str(SQLITE_FILE))
        cur = conn.cursor()
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()]
        for tbl in tables:
            cnt = cur.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0]
            cols = [r[1] for r in cur.execute(f'PRAGMA table_info("{tbl}")').fetchall()]
            extra = ""
            if "GAME_DATE" in cols:
                mx = cur.execute(f'SELECT MAX("GAME_DATE") FROM "{tbl}"').fetchone()[0]
                extra = f" | max GAME_DATE={mx}"
            elif "LAST_GAME_DATE" in cols:
                mx = cur.execute(f'SELECT MAX("LAST_GAME_DATE") FROM "{tbl}"').fetchone()[0]
                extra = f" | max LAST_GAME_DATE={mx}"
            print(f"   - {tbl:<32} rows={cnt:>6,} | cols={len(cols):>2}{extra}")
        conn.close()
    except Exception as exc:
        print(f"   [!] SQLite audit error: {exc}")


def audit_telemetry_hidden_signals() -> None:
    print("\n" + "=" * 92)
    print("3. HIDDEN TELEMETRY SIGNAL MINER (377 Cols vs Graded Residuals Actual - Expected)")
    print("=" * 92)
    if not TELE_FILE.exists():
        print(f"   [!] Missing {TELE_FILE.name}")
        return
    graded_files = sorted(SIM_DIR.glob("GRADED_SLATE_*.csv"))
    if not graded_files:
        print("   [!] No GRADED_SLATE_*.csv files found for residual correlation.")
        return

    tele = pd.read_csv(TELE_FILE, encoding="utf-8-sig", low_memory=False)
    tele.columns = [str(c).strip().upper() for c in tele.columns]
    name_col = "PLAYER_NAME_CLEAN" if "PLAYER_NAME_CLEAN" in tele.columns else "PLAYER_NAME"
    tele = pd.concat([tele, pd.Series(tele[name_col].apply(norm_key), name="P_KEY")], axis=1)
    tele = tele.drop_duplicates(subset=["P_KEY"])

    intel_cols = set(pd.read_csv(INTEL_FILE, nrows=0, encoding="utf-8-sig").columns.str.upper()) if INTEL_FILE.exists() else set()
    manifest_feats = set(json.loads(MANIFEST_FILE.read_text(encoding="utf-8")).get("features", [])) if MANIFEST_FILE.exists() else set()

    skip_tokens = ("RANK", "PLAYER_ID", "TEAM_ID", "GP_", "W_", "L_", "W_PCT", "MIN_", "NBA_FANTASY", "CFID", "CFPARAMS")
    candidate_cols = []
    for c in tele.columns:
        if c in {"P_KEY", "PLAYER_NAME", "PLAYER_NAME_CLEAN", "TEAM_ABBREVIATION"}:
            continue
        if any(tok in c for tok in skip_tokens):
            continue
        if c in intel_cols or c in manifest_feats:
            continue
        s = pd.to_numeric(tele[c], errors="coerce")
        if s.notna().mean() >= 0.70 and float(s.std()) > 1e-6:
            candidate_cols.append(c)

    print(f"   Total Telemetry Cols: {len(tele.columns)} | Active Numeric Untapped Candidates: {len(candidate_cols)}")

    g_all = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in graded_files], ignore_index=True)
    g_all["P_KEY"] = g_all["Player"].apply(norm_key)
    g_all["Residual"] = pd.to_numeric(g_all["Actual"], errors="coerce") - pd.to_numeric(g_all["Expected_Target"], errors="coerce")
    merged = g_all.merge(tele[["P_KEY"] + candidate_cols], on="P_KEY", how="inner")

    for market in ["PTS", "REB", "AST", "FG3M"]:
        sub = merged[merged["Market"] == market]
        if len(sub) < 30:
            continue
        hits = []
        y = sub["Residual"].values
        for c in candidate_cols:
            x = pd.to_numeric(sub[c], errors="coerce").values
            mask = np.isfinite(x) & np.isfinite(y)
            n = int(mask.sum())
            if n < 30:
                continue
            xm, ym = x[mask], y[mask]
            if np.std(xm) < 1e-9 or np.std(ym) < 1e-9:
                continue
            r = float(np.corrcoef(xm, ym)[0, 1])
            if not math.isfinite(r) or abs(r) >= 0.999:
                continue
            t_stat = r * math.sqrt((n - 2) / max(1e-9, 1.0 - r * r))
            hits.append((c, r, t_stat, n))
        hits.sort(key=lambda z: abs(z[2]), reverse=True)
        print(f"\n   --- Top 8 Untapped Telemetry Signals Correlated with {market} Residuals (n={len(sub)}) ---")
        print(f"   {'Column':<40} {'Corr(r)':>9} {'t-stat':>9} {'Samples':>8}")
        for col, r, t_val, n in hits[:8]:
            flag = " *" if abs(t_val) >= 2.0 else ""
            print(f"   {col:<40} {r:>+9.4f} {t_val:>+9.2f} {n:>8}{flag}")


def audit_pbp_hidden_signals() -> None:
    print("\n" + "=" * 92)
    print("4. CACHED PLAY-BY-PLAY MICRO-SIGNAL AUDIT (Logs/ALL_PLAYS_RAW_STAGING.json.gz)")
    print("=" * 92)
    if not PBP_CACHE.exists():
        print("   [!] PBP cache missing. Run: python ingestion/extract_play_by_play.py --days-back 7")
        return
    with gzip.open(PBP_CACHE, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    dates = sorted({str(v.get("date", "")) for v in data.values() if v.get("date")})
    total_plays = sum(len(v.get("plays", [])) for v in data.values())

    sub_events = 0
    early_foul_games = 0
    q4_shots = 0
    total_shots = 0
    for eid, gdata in data.items():
        q1_fouls = defaultdict(int)
        for play in gdata.get("plays", []):
            txt = str(play.get("text", "")).lower()
            per = int((play.get("period") or {}).get("number") or 1)
            if "enters the game" in txt or "substitution" in txt:
                sub_events += 1
            if play.get("shootingPlay") and "free throw" not in txt:
                total_shots += 1
                if per >= 4:
                    q4_shots += 1
            if per == 1 and "foul" in txt and "technical" not in txt:
                parts = play.get("participants") or []
                if parts and isinstance(parts[0], dict):
                    ref = (parts[0].get("athlete") or {}).get("$ref", "")
                    if "/athletes/" in ref:
                        aid = ref.split("/athletes/")[-1].split("?")[0]
                        q1_fouls[aid] += 1
        early_foul_games += sum(1 for c in q1_fouls.values() if c >= 2)

    print(f"   Cached Games: {len(data):,} | Date Span: {dates[0] if dates else 'N/A'} .. {dates[-1] if dates else 'N/A'}")
    print(f"   Total Raw Plays: {total_plays:,} | Substitution Events Available: {sub_events:,}")
    print(f"   Player-Games w/ >=2 Q1 Fouls (Foul-Trouble Signal): {early_foul_games:,}")
    if total_shots > 0:
        print(f"   Q4 Non-FT Shot Share Captured: {q4_shots:,} / {total_shots:,} ({q4_shots / total_shots:.1%})")
    print("   -> Untapped PBP Opportunities: (a) Exact rotation stint/minutes-by-quarter parser from substitutions,")
    print("      (b) First-half foul-trouble rate per player, (c) Teammate on-court usage split when stars sit.")


def audit_market_history() -> None:
    print("\n" + "=" * 92)
    print("5. MARKET ODDS HISTORY & CLV READINESS AUDIT (Logs/History/market_odds_history.csv)")
    print("=" * 92)
    if not HIST_FILE.exists():
        print("   [!] Missing Logs/History/market_odds_history.csv")
        return
    h = pd.read_csv(HIST_FILE, encoding="utf-8-sig", low_memory=False)
    print(f"   Total Archived Rows: {len(h):,} | Columns: {len(h.columns)}")
    if {"Game_Date", "Captured_At_UTC"}.issubset(h.columns):
        h["_dt"] = pd.to_datetime(h["Captured_At_UTC"], utc=True, errors="coerce")
        grp = h.groupby("Game_Date").agg(
            rows=("Player", "count"),
            snaps=("Captured_At_UTC", "nunique"),
            first_utc=("_dt", "min"),
            last_utc=("_dt", "max"),
        )
        grp["span_min"] = ((grp["last_utc"] - grp["first_utc"]).dt.total_seconds() / 60.0).round(1)
        grp["clv_valid"] = grp["span_min"].apply(lambda m: "YES (>=15m)" if m >= 15.0 else "NO (1 snap)")
        print(grp[["rows", "snaps", "span_min", "clv_valid"]].tail(10).to_string())
    if "Consensus_Books" in h.columns:
        cb = pd.to_numeric(h["Consensus_Books"], errors="coerce")
        print(f"   Consensus_Books Distribution -> median={cb.median():.1f}, mean={cb.mean():.2f}, >=5 books={(cb >= 5).mean():.1%}")


if __name__ == "__main__":
    audit_directory_inventory()
    audit_sqlite_orphan()
    audit_telemetry_hidden_signals()
    audit_pbp_hidden_signals()
    audit_market_history()
    print("=" * 92)
