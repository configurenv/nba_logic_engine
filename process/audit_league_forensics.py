#!/usr/bin/env python3
"""
NBA LOGIC ENGINE — FULL-LEAGUE GAME LOGS & TEAM ADVANCED STATS HARVESTER (V2.1)
Outputs:
  - Logs/League_Advanced_Stats.csv  (30 teams, Advanced ratings + TEAM_ABBREVIATION)
  - Logs/Forensic_Game_Logs.csv     (All 2026-27 Regular Season player-game rows)
"""

import argparse
import re
import time
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from nba_api.stats.endpoints import leaguedashteamstats, leaguegamelog
from nba_api.stats.library.http import NBAStatsHTTP
from nba_api.stats.static import teams as nba_static_teams

try:
    from curl_cffi import requests as curl_requests
    CURL_CFFI_AVAILABLE = True
except ImportError:
    CURL_CFFI_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = BASE_DIR / "Logs"
GAME_LOGS_FILE = LOGS_DIR / "Forensic_Game_Logs.csv"
STATS_FILE = LOGS_DIR / "League_Advanced_Stats.csv"
ET_TZ = ZoneInfo("America/New_York")


def configure_hardened_session() -> None:
    """Routes nba_api through a warmed-up curl_cffi Chrome TLS session to avoid Akamai timeouts."""
    if not CURL_CFFI_AVAILABLE:
        print("[!] curl_cffi not installed; using default nba_api requests session.")
        return

    try:
        session = curl_requests.Session(impersonate="chrome120")
        session.get("https://www.nba.com/stats/", timeout=20)
        NBAStatsHTTP.set_session(session)
        print("[+] Configured curl_cffi (chrome120) TLS session with nba.com warmup.")
    except Exception as exc:
        print(f"[!] Warmup warning ({exc}); continuing with default session.")


def normalize_name_ascii(name: str) -> str:
    """Strips diacritics and extra whitespace without corrupting valid characters."""
    if pd.isna(name):
        return ""
    decomposed = unicodedata.normalize("NFKD", str(name))
    ascii_str = decomposed.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", ascii_str).strip().upper()


def parse_matchup_context(matchup: str) -> tuple[int, str]:
    """Extracts (IS_HOME, OPP_ABBR) from strings like 'BOS @ ATL' or 'ATL vs. BOS'."""
    if pd.isna(matchup):
        return 0, "UNK"
    text = str(matchup).strip().upper()
    if " VS. " in text:
        return 1, text.split(" VS. ")[-1].strip()
    if " @ " in text:
        return 0, text.split(" @ ")[-1].strip()
    parts = text.split()
    return 0, parts[-1] if parts else "UNK"


def fetch_with_retry(label: str, fetch_fn, max_attempts: int = 3) -> pd.DataFrame:
    """Executes an nba_api endpoint call with backoff on transient timeouts."""
    for attempt in range(1, max_attempts + 1):
        try:
            print(f"[*] Fetching {label} (attempt {attempt}/{max_attempts})...")
            df = fetch_fn()
            if df is not None and not df.empty:
                return df
            print(f"[!] {label} returned empty DataFrame.")
        except Exception as exc:
            wait_sec = 4 * attempt
            print(f"[!] {label} error on attempt {attempt}: {exc}. Retrying in {wait_sec}s...")
            time.sleep(wait_sec)
    raise RuntimeError(f"Failed to harvest {label} after {max_attempts} attempts.")


def harvest_team_advanced_stats(season: str, season_type: str) -> pd.DataFrame:
    df = fetch_with_retry(
        f"LeagueDashTeamStats ({season} {season_type} Advanced)",
        lambda: leaguedashteamstats.LeagueDashTeamStats(
            season=season,
            season_type_all_star=season_type,
            measure_type_detailed_defense="Advanced",
            per_mode_detailed="PerGame",
            league_id_nullable="00",
            timeout=45,
        ).get_data_frames()[0],
    )

    id_to_abbr = {int(t["id"]): str(t["abbreviation"]).upper() for t in nba_static_teams.get_teams()}
    df["TEAM_ABBREVIATION"] = pd.to_numeric(df["TEAM_ID"], errors="coerce").map(id_to_abbr).fillna("UNK")

    cols = df.columns.tolist()
    cols.remove("TEAM_ABBREVIATION")
    insert_idx = cols.index("TEAM_NAME") + 1 if "TEAM_NAME" in cols else 1
    cols.insert(insert_idx, "TEAM_ABBREVIATION")
    return df[cols]


def _extract_player_logs_df(
    season: str,
    season_type: str,
    date_from: str = "",
    date_to: str = "",
) -> pd.DataFrame:
    ep = leaguegamelog.LeagueGameLog(
        season=season,
        season_type_all_star=season_type,
        player_or_team_abbreviation="P",
        league_id="00",
        date_from_nullable=date_from,
        date_to_nullable=date_to,
        timeout=60,
    )
    try:
        return ep.get_data_frames()[0]
    except KeyError:
        raw = ep.get_dict()
        rs = raw.get("resultSets") or raw.get("resultSet")
        target = rs[0] if isinstance(rs, list) else rs
        if isinstance(target, dict) and "headers" in target and "rowSet" in target:
            return pd.DataFrame(target["rowSet"], columns=target["headers"])
        raise KeyError(f"Unexpected payload keys: {list(raw.keys())}")


def _clean_logs_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["GAME_ID"] = df["GAME_ID"].astype(str).str.strip().str.zfill(10)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["PLAYER_NAME_CLEAN"] = df["PLAYER_NAME"].apply(normalize_name_ascii)

    matchup_parsed = df["MATCHUP"].apply(parse_matchup_context)
    df["IS_HOME"] = [m[0] for m in matchup_parsed]
    df["OPP_ABBR"] = [m[1] for m in matchup_parsed]

    df = df.drop_duplicates(subset=["GAME_ID", "PLAYER_ID"]).sort_values(
        by=["GAME_DATE", "GAME_ID", "PLAYER_ID"], ascending=[True, True, True]
    )
    return df


def harvest_player_game_logs(
    season: str,
    season_type: str,
    full_refresh: bool = False,
    overlap_days: int = 1,
) -> tuple[pd.DataFrame, int]:
    existing_df = pd.DataFrame()
    if not full_refresh and GAME_LOGS_FILE.exists():
        existing_df = pd.read_csv(GAME_LOGS_FILE, dtype={"GAME_ID": str})
        if not existing_df.empty and "GAME_DATE" in existing_df.columns:
            existing_df["GAME_ID"] = existing_df["GAME_ID"].astype(str).str.strip().str.zfill(10)
            existing_df["GAME_DATE"] = pd.to_datetime(existing_df["GAME_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
            max_existing_str = existing_df["GAME_DATE"].dropna().max()
            if pd.notna(max_existing_str):
                start_dt = datetime.strptime(str(max_existing_str), "%Y-%m-%d") - timedelta(days=max(0, overlap_days))
                end_dt = datetime.now(ET_TZ)
                date_from = start_dt.strftime("%m/%d/%Y")
                date_to = end_dt.strftime("%m/%d/%Y")
                label = f"LeagueGameLog ({season} {season_type} Incremental {date_from}..{date_to})"
                try:
                    fetched = fetch_with_retry(
                        label,
                        lambda: _extract_player_logs_df(season, season_type, date_from=date_from, date_to=date_to),
                    )
                except RuntimeError as exc:
                    print(f"[!] Incremental pull empty ({exc}); preserving existing {len(existing_df):,} rows.")
                    return existing_df, 0
                new_clean = _clean_logs_df(fetched)
                before_keys = set(zip(existing_df["GAME_ID"], existing_df["PLAYER_ID"].astype(str)))
                merged = pd.concat([existing_df, new_clean], ignore_index=True)
                merged = merged.drop_duplicates(subset=["GAME_ID", "PLAYER_ID"], keep="last").sort_values(
                    by=["GAME_DATE", "GAME_ID", "PLAYER_ID"], ascending=[True, True, True]
                )
                after_keys = set(zip(merged["GAME_ID"], merged["PLAYER_ID"].astype(str)))
                appended_count = len(after_keys - before_keys)
                return merged, appended_count

    fetched_full = fetch_with_retry(
        f"LeagueGameLog ({season} {season_type} Full League Players)",
        lambda: _extract_player_logs_df(season, season_type),
    )
    clean_full = _clean_logs_df(fetched_full)
    return clean_full, len(clean_full)


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest full-league NBA team advanced stats and player game logs.")
    parser.add_argument("--season", type=str, default="2026-27", help="NBA season string (default: 2026-27).")
    parser.add_argument("--season-type", type=str, default="Regular Season", help="Season type (default: Regular Season).")
    parser.add_argument("--full-refresh", action="store_true", help="Force full-season pull instead of incremental append.")
    parser.add_argument("--overlap-days", type=int, default=1, help="Days to overlap before latest stored game date (default: 1).")
    args = parser.parse_args()

    print("=" * 78)
    print(f"NBA LOGIC ENGINE — GAME LOGS & TEAM STATS HARVESTER ({args.season} | {args.season_type})")
    print("=" * 78)

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    configure_hardened_session()

    team_df = harvest_team_advanced_stats(args.season, args.season_type)
    team_df.to_csv(STATS_FILE, index=False, encoding="utf-8-sig")
    print(f"[+] Wrote {len(team_df)} team records -> {STATS_FILE}")

    time.sleep(1.5)

    logs_df, appended_count = harvest_player_game_logs(
        args.season,
        args.season_type,
        full_refresh=args.full_refresh,
        overlap_days=args.overlap_days,
    )
    logs_df.to_csv(GAME_LOGS_FILE, index=False, encoding="utf-8-sig")
    min_dt = logs_df["GAME_DATE"].dropna().min()
    max_dt = logs_df["GAME_DATE"].dropna().max()
    n_players = logs_df["PLAYER_ID"].nunique()
    n_games = logs_df["GAME_ID"].nunique()
    print(
        f"[+] Wrote {len(logs_df):,} player-game rows (+{appended_count} new unique keys; "
        f"{n_players} players, {n_games} games) -> {GAME_LOGS_FILE}"
    )
    print(f"[+] Date Coverage: {min_dt} to {max_dt}")
    print("=" * 78)


if __name__ == "__main__":
    main()
