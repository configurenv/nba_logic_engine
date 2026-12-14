#!/usr/bin/env python3
"""
NBA LOGIC ENGINE -- DYNAMIC PLAY-BY-PLAY HARVESTER & SITUATIONAL EXTRACTOR (V3.2)
Discovers completed 2026-27 NBA games via ESPN Scoreboard API, incrementally caches
raw plays in Logs/ALL_PLAYS_RAW_STAGING.json.gz, and exports:
  - Logs/PBP_SITUATIONAL_FEATURES.csv (player-level serving features incl. EB Q1 foul-trouble & Q4 shot share)
  - Logs/PBP_GAME_FEATURES.csv        (game-date-level PBP table for strictly leak-free PIT model training)
"""

import argparse
import gzip
import json
import re
import time
import unicodedata
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests as std_requests
from curl_cffi import requests as curl_requests

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = BASE_DIR / "Logs"
STAGING_FILE = LOGS_DIR / "ALL_PLAYS_RAW_STAGING.json.gz"
LEGACY_STAGING_FILE = LOGS_DIR / "ALL_PLAYS_RAW_STAGING.json"
FEATURES_OUT = LOGS_DIR / "PBP_SITUATIONAL_FEATURES.csv"
GAME_FEATURES_OUT = LOGS_DIR / "PBP_GAME_FEATURES.csv"

ESPN_SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
ESPN_PLAYS = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{}/competitions/{}/plays?limit=1000"
NY_TZ = ZoneInfo("America/New_York")


def normalize_name(name: str) -> str:
    if not name:
        return ""
    decomposed = unicodedata.normalize("NFKD", str(name))
    ascii_str = decomposed.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", ascii_str).strip().upper()


def get_session():
    return curl_requests.Session(impersonate="chrome120")


def build_date_list(days_back: int = 7, start_date: str = "", end_date: str = "") -> list[datetime]:
    now_ny = datetime.now(NY_TZ).replace(tzinfo=None)
    if start_date:
        dt_start = datetime.strptime(start_date, "%Y-%m-%d")
        dt_end = datetime.strptime(end_date, "%Y-%m-%d") if end_date else now_ny
        span = max(0, (dt_end.date() - dt_start.date()).days)
        return [dt_end - timedelta(days=i) for i in range(span + 1)]
    return [now_ny - timedelta(days=offset) for offset in range(0, days_back + 1)]


def discover_completed_events(session, date_list: list[datetime]) -> dict[str, dict]:
    discovered = {}
    for dt in date_list:
        date_iso = dt.strftime("%Y-%m-%d")
        date_compact = dt.strftime("%Y%m%d")
        resp = None
        last_exc: Exception | None = None
        for attempt in range(1, 4):
            try:
                if attempt <= 2:
                    resp = session.get(ESPN_SCOREBOARD, params={"dates": date_compact}, timeout=20)
                else:
                    resp = std_requests.get(
                        ESPN_SCOREBOARD,
                        params={"dates": date_compact},
                        headers={"User-Agent": "Mozilla/5.0"},
                        timeout=20,
                    )
                if resp.status_code == 200:
                    last_exc = None
                    break
            except Exception as exc:
                last_exc = exc
                time.sleep(1.5 * attempt)
        if resp is None or resp.status_code != 200:
            if last_exc is not None:
                print(f"[!] Scoreboard warning for {date_iso}: {last_exc}")
            continue
        for ev in resp.json().get("events", []):
            status_state = ev.get("status", {}).get("type", {}).get("state", "")
            if status_state != "post":
                continue
            eid = str(ev.get("id", ""))
            name = ev.get("shortName", eid)
            if eid:
                discovered[eid] = {"date": date_iso, "matchup": name}
        time.sleep(0.35)
    return discovered


def extract_athlete_map(session, event_id: str) -> dict[str, str]:
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={event_id}"
    athlete_map = {}
    try:
        resp = session.get(url, timeout=15)
        if resp.status_code != 200:
            return athlete_map
        for team_block in resp.json().get("boxscore", {}).get("players", []):
            for stat_group in team_block.get("statistics", []):
                for ath in stat_group.get("athletes", []):
                    info = ath.get("athlete", {})
                    aid = str(info.get("id", ""))
                    disp = normalize_name(info.get("displayName", ""))
                    if aid and disp:
                        athlete_map[aid] = disp
    except Exception:
        pass
    return athlete_map


def compile_pbp_features(master_data: dict) -> None:
    """Aggregates both player-level serving profiles and game-date-level leak-free training features."""
    stats = defaultdict(lambda: {
        "pbp_games": set(),
        "clean_fga": 0,
        "clean_3pa": 0,
        "garbage_fga": 0,
        "q4_clutch_events": 0,
        "fouls_committed": 0,
        "fouls_drawn": 0,
        "early_foul_games": 0,
        "q4_shots": 0,
        "tot_shots": 0,
        "stint_entries": 0,
    })
    game_rows = []

    for eid, gdata in master_data.items():
        g_date = str(gdata.get("date", "")).strip()
        ath_map = gdata.get("athletes", {})
        canon_by_norm = {normalize_name(v): v for v in ath_map.values() if v}
        pending_foul = None

        per_game = defaultdict(lambda: {
            "clean_fga": 0,
            "clean_3pa": 0,
            "garbage_fga": 0,
            "q4_clutch_events": 0,
            "q1_fouls": 0,
            "q4_shots": 0,
            "tot_shots": 0,
            "stint_entries": 0,
        })

        for play in gdata.get("plays", []):
            period = int((play.get("period") or {}).get("number") or 1)
            home_sc = int(play.get("homeScore") or 0)
            away_sc = int(play.get("awayScore") or 0)
            margin = abs(home_sc - away_sc)
            raw_clk = (play.get("clock") or {}).get("value")
            clock_val = 720.0 if raw_clk is None else float(raw_clk)

            is_garbage = (period >= 4 and margin >= 18 and clock_val <= 240.0)
            is_clutch = (period >= 4 and margin <= 8 and clock_val <= 300.0)

            text_raw = str(play.get("text", ""))
            text_lower = text_raw.lower()
            is_shot = bool(play.get("shootingPlay", False))
            is_three = "three point" in text_lower or "3-pt" in text_lower
            is_ft = "free throw" in text_lower
            is_ft_first = is_ft and ("1 of " in text_lower) and ("technical" not in text_lower)
            is_sub = ("enters the game" in text_lower) or ("substitution" in text_lower)
            is_foul = (
                "foul" in text_lower
                and not any(k in text_lower for k in ("technical", "delay", "overturned", "challenge", "defensive 3"))
            )

            participants = play.get("participants") or []
            p_names = []
            for part in participants:
                if not isinstance(part, dict):
                    continue
                ref = (part.get("athlete") or {}).get("$ref", "")
                if "/athletes/" not in ref:
                    continue
                aid = ref.split("/athletes/")[-1].split("?")[0]
                p_name = ath_map.get(aid, "")
                if p_name:
                    p_names.append(p_name)

            if pending_foul is not None:
                pf_per, pf_clk, _ = pending_foul
                if period != pf_per or abs(clock_val - pf_clk) > 1.0:
                    pending_foul = None

            if pending_foul is not None and is_ft_first and p_names:
                _, _, pf_committer = pending_foul
                ft_shooter = p_names[0]
                if ft_shooter != pf_committer:
                    stats[ft_shooter]["pbp_games"].add(eid)
                    stats[ft_shooter]["fouls_drawn"] += 1
                pending_foul = None

            foul_drawer_recorded = False
            foul_committer = ""
            for idx, p_name in enumerate(p_names):
                rec = stats[p_name]
                grec = per_game[p_name]
                rec["pbp_games"].add(eid)

                if idx == 0 and is_sub:
                    rec["stint_entries"] += 1
                    grec["stint_entries"] += 1
                if idx == 0 and is_shot and not is_ft:
                    rec["tot_shots"] += 1
                    grec["tot_shots"] += 1
                    if period >= 4:
                        rec["q4_shots"] += 1
                        grec["q4_shots"] += 1
                    if is_garbage:
                        rec["garbage_fga"] += 1
                        grec["garbage_fga"] += 1
                    else:
                        rec["clean_fga"] += 1
                        grec["clean_fga"] += 1
                        if is_three:
                            rec["clean_3pa"] += 1
                            grec["clean_3pa"] += 1
                if is_clutch and idx == 0:
                    rec["q4_clutch_events"] += 1
                    grec["q4_clutch_events"] += 1
                if is_foul:
                    if idx == 0:
                        rec["fouls_committed"] += 1
                        foul_committer = p_name
                        if period == 1:
                            grec["q1_fouls"] += 1
                    elif idx == 1:
                        rec["fouls_drawn"] += 1
                        foul_drawer_recorded = True

            if is_foul and not foul_drawer_recorded:
                m_draws = re.search(r"\(([^()]+?)\s+draws\s+(?:the\s+)?foul\)", text_raw, flags=re.IGNORECASE)
                m_drawn = re.search(r"drawn\s+by\s+([^.;(\n]+)", text_raw, flags=re.IGNORECASE)
                drawn_raw = m_draws.group(1) if m_draws else (m_drawn.group(1) if m_drawn else "")
                drawn_norm = normalize_name(drawn_raw)
                drawn_key = canon_by_norm.get(drawn_norm, drawn_norm)
                if drawn_key and drawn_key != foul_committer:
                    stats[drawn_key]["pbp_games"].add(eid)
                    stats[drawn_key]["fouls_drawn"] += 1
                    pending_foul = None
                else:
                    pending_foul = (period, clock_val, foul_committer)

        for p_name, grec in per_game.items():
            ef = 1 if grec["q1_fouls"] >= 2 else 0
            if ef:
                stats[p_name]["early_foul_games"] += 1
            if g_date:
                game_rows.append({
                    "GAME_DATE": g_date,
                    "ESPN_EVENT_ID": str(eid),
                    "PLAYER_NAME": p_name,
                    "PBP_OBS": 1,
                    "CLEAN_FGA": grec["clean_fga"],
                    "CLEAN_3PA": grec["clean_3pa"],
                    "GARBAGE_FGA": grec["garbage_fga"],
                    "Q1_FOULS": grec["q1_fouls"],
                    "EARLY_FOUL_TROUBLE": ef,
                    "Q4_SHOTS": grec["q4_shots"],
                    "TOT_SHOTS": grec["tot_shots"],
                    "STINT_ENTRIES": grec["stint_entries"],
                })

    rows = []
    for p_name, d in stats.items():
        gp = max(1, len(d["pbp_games"]))
        tot_fga = max(1, d["clean_fga"] + d["garbage_fga"])
        rows.append({
            "PLAYER_NAME": p_name,
            "PBP_GP": len(d["pbp_games"]),
            "CLEAN_FGA_PG": round(d["clean_fga"] / gp, 2),
            "CLEAN_3PA_PG": round(d["clean_3pa"] / gp, 2),
            "GARBAGE_SHOT_SHARE": round(d["garbage_fga"] / tot_fga, 3),
            "CLUTCH_EVENTS_PG": round(d["q4_clutch_events"] / gp, 2),
            "FOULS_COMMITTED_PG": round(d["fouls_committed"] / gp, 2),
            "FOULS_DRAWN_PG": round(d["fouls_drawn"] / gp, 2),
            "EARLY_FOUL_RATE_PIT": round((d["early_foul_games"] + 10.0 * 0.060) / (gp + 10.0), 4),
            "Q4_SHOT_SHARE_PIT": round((d["q4_shots"] + 20.0 * 0.240) / (d["tot_shots"] + 20.0), 4),
            "STINT_ENTRIES_PG": round(d["stint_entries"] / gp, 2),
        })

    if rows:
        df = pd.DataFrame(rows).sort_values("PLAYER_NAME")
        df.to_csv(FEATURES_OUT, index=False, encoding="utf-8-sig")
        print(f"[+] Exported {len(df)} player situational PBP profiles -> {FEATURES_OUT}")
    if game_rows:
        gdf = pd.DataFrame(game_rows).sort_values(["GAME_DATE", "PLAYER_NAME"])
        gdf.to_csv(GAME_FEATURES_OUT, index=False, encoding="utf-8-sig")
        print(f"[+] Exported {len(gdf):,} game-level PBP training rows -> {GAME_FEATURES_OUT}")


def run_harvest(
    days_back: int = 7,
    start_date: str = "",
    end_date: str = "",
    force_refresh: bool = False,
    rebuild_only: bool = False,
) -> None:
    print("=" * 72)
    print("NBA LOGIC ENGINE: DYNAMIC PLAY-BY-PLAY HARVESTER (V3.2)")
    print("=" * 72)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    master_data = {}
    if STAGING_FILE.exists():
        try:
            with gzip.open(STAGING_FILE, "rt", encoding="utf-8") as fh:
                master_data = json.load(fh)
        except Exception:
            master_data = {}
    elif LEGACY_STAGING_FILE.exists():
        try:
            master_data = json.loads(LEGACY_STAGING_FILE.read_text(encoding="utf-8"))
            with gzip.open(STAGING_FILE, "wt", encoding="utf-8") as fh:
                json.dump(master_data, fh)
            LEGACY_STAGING_FILE.unlink()
            print(f"[+] Migrated legacy staging JSON -> {STAGING_FILE.name}")
        except Exception:
            master_data = {}

    if rebuild_only:
        print(f"[*] Rebuilding PBP serving + game-level features offline from {len(master_data)} cached games...")
        compile_pbp_features(master_data)
        print("=" * 72)
        return

    date_list = build_date_list(days_back=days_back, start_date=start_date, end_date=end_date)
    session = get_session()
    target_events = discover_completed_events(session, date_list)
    print(f"[*] Discovered {len(target_events)} completed NBA games across {len(date_list)} date(s) ({len(master_data)} already cached).")

    new_count = 0
    skipped_count = 0
    for eid, meta in target_events.items():
        if not force_refresh and eid in master_data and master_data[eid].get("plays"):
            skipped_count += 1
            continue

        print(f"[*] Pulling PBP stream: {meta['date']} {meta['matchup']} (ESPN {eid})...")
        ath_map = extract_athlete_map(session, eid)
        resp = session.get(ESPN_PLAYS.format(eid, eid), timeout=20)
        if resp.status_code == 200:
            plays = resp.json().get("items", [])
            master_data[eid] = {
                "date": meta["date"],
                "matchup": meta["matchup"],
                "athletes": ath_map,
                "plays": plays,
            }
            new_count += 1
            print(f"    [+] Captured {len(plays)} plays ({len(ath_map)} players mapped).")
        else:
            print(f"    [!] HTTP {resp.status_code} on event {eid}")
        time.sleep(0.75)

    if new_count > 0 or not FEATURES_OUT.exists() or not GAME_FEATURES_OUT.exists():
        with gzip.open(STAGING_FILE, "wt", encoding="utf-8") as fh:
            json.dump(master_data, fh)
        print(f"[+] Updated staging cache (+{new_count} new, {skipped_count} skipped, {len(master_data)} total) -> {STAGING_FILE}")
        compile_pbp_features(master_data)
    else:
        print(f"[+] PBP cache already up to date ({skipped_count} games already cached).")
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Harvest 2026-27 NBA play-by-play and extract situational features.")
    parser.add_argument("--days-back", type=int, default=7, help="Number of past days including today to check (default: 7).")
    parser.add_argument("--start-date", type=str, default="", help="Start date YYYY-MM-DD for historical backfill (e.g., 2026-10-20).")
    parser.add_argument("--end-date", type=str, default="", help="End date YYYY-MM-DD (defaults to today when --start-date is used).")
    parser.add_argument("--season-start", action="store_true", help="Shortcut to backfill all missing games from 2026-10-20 to today.")
    parser.add_argument("--force-refresh", action="store_true", help="Re-download plays even if event ID is already in staging JSON.")
    parser.add_argument("--rebuild-only", action="store_true", help="Recompute PBP CSVs offline from cached JSON.")
    args = parser.parse_args()

    s_date = "2026-10-20" if args.season_start else args.start_date
    run_harvest(
        days_back=args.days_back,
        start_date=s_date,
        end_date=args.end_date,
        force_refresh=args.force_refresh,
        rebuild_only=args.rebuild_only,
    )
