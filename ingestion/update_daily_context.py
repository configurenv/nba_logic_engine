#!/usr/bin/env python3
"""
NBA LOGIC ENGINE — AUTOMATED DAILY INJURY & REFEREE INGRESS
Fetches official NBA injury statuses (via ESPN/NBA feeds) and official NBA referee
assignments so Logs/Injury_report.csv and Logs/Referee_Tracker_V2.csv stay current.
"""

import argparse
import io
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from curl_cffi import requests as curl_requests
from nba_api.stats.static import teams as nba_static_teams

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = BASE_DIR / "Logs"
INJURY_OUT = LOGS_DIR / "Injury_report.csv"
REF_OUT = LOGS_DIR / "Referee_Tracker_V2.csv"
NY_TZ = ZoneInfo("America/New_York")


def normalize_name(name: str) -> str:
    if not name:
        return ""
    decomposed = unicodedata.normalize("NFKD", str(name))
    ascii_str = decomposed.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[.\s'\-]+", " ", ascii_str).strip().upper()


def build_team_map() -> dict[str, str]:
    m = {}
    for t in nba_static_teams.get_teams():
        abbr = str(t["abbreviation"]).upper()
        m[str(t["full_name"]).upper()] = abbr
        m[str(t["nickname"]).upper()] = abbr
        m[abbr] = abbr
    m["LA CLIPPERS"] = "LAC"
    m["LOS ANGELES CLIPPERS"] = "LAC"
    m["LOS ANGELES LAKERS"] = "LAL"
    return m


def refresh_injuries(session) -> None:
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
    resp = session.get(url, timeout=20)
    if resp.status_code != 200:
        print(f"[!] Injury feed HTTP {resp.status_code}; keeping existing Injury_report.csv")
        return

    team_map = build_team_map()
    rows = []
    for team_blk in resp.json().get("injuries", []):
        t_name = str(team_blk.get("displayName", "")).upper().strip()
        t_abbr = team_map.get(t_name, t_name[:3])
        for item in team_blk.get("injuries", []):
            ath = item.get("athlete", {})
            p_name = normalize_name(ath.get("displayName", ""))
            status = str(item.get("status", "")).upper().strip()
            if not p_name or not status:
                continue
            comment = f"{item.get('shortComment', '')} {item.get('longComment', '')}".upper()
            if "OUT" in status or "SUSP" in status:
                norm_status, impact = "OUT", 1.0
            elif "DOUBTFUL" in status or ("DAY-TO-DAY" in status and "DOUBTFUL" in comment):
                norm_status, impact = "DOUBTFUL", 0.75
            elif any(k in status for k in ("QUESTIONABLE", "DAY-TO-DAY", "GTD")):
                is_probable = any(
                    k in comment for k in ("PROBABLE", "EXPECTED TO PLAY", "AVAILABLE TO PLAY", "WILL PLAY", "CLEARED TO PLAY")
                ) and not any(k in comment for k in ("NOT EXPECTED TO PLAY", "UNAVAILABLE", "QUESTIONABLE", "DOUBTFUL"))
                if is_probable:
                    continue
                norm_status, impact = "QUESTIONABLE", 0.5
            else:
                continue
            rows.append({
                "PLAYER_NAME": p_name,
                "TEAM_ABBREVIATION": t_abbr,
                "INJURY_STATUS": norm_status,
                "ROTATION_VACUUM_IMPACT": impact,
                "RESTRICTION_LIMIT_MIN": 0.0,
            })

    if rows:
        df = pd.DataFrame(rows).drop_duplicates(subset=["PLAYER_NAME", "TEAM_ABBREVIATION"])
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(INJURY_OUT, index=False, encoding="utf-8-sig")
        print(f"[+] Updated {INJURY_OUT.name}: {len(df)} active injury designations.")


def refresh_referees(session, target_date: str) -> None:
    url = "https://official.nba.com/referee-assignments/"
    resp = session.get(url, timeout=20)
    if resp.status_code != 200:
        print(f"[!] Referee page HTTP {resp.status_code}; keeping existing Referee_Tracker_V2.csv")
        return

    expected_banner = datetime.strptime(target_date, "%Y-%m-%d").strftime("%B %d, %Y").replace(" 0", " ")
    if expected_banner.lower() not in resp.text.lower():
        print(f"[!] Referee page does not show '{expected_banner}' yet; keeping existing Referee_Tracker_V2.csv")
        return

    try:
        tables = pd.read_html(io.StringIO(resp.text), flavor="lxml")
    except Exception as exc:
        print(f"[!] Could not parse referee table ({exc}); keeping existing Referee_Tracker_V2.csv")
        return
    if not tables:
        return
    nba_tbl = tables[0]
    if "Game" not in nba_tbl.columns or "Crew Chief" not in nba_tbl.columns:
        return

    existing = pd.read_csv(REF_OUT, encoding="utf-8-sig") if REF_OUT.exists() else pd.DataFrame(
        columns=["Crew Chief", "Referee", "Game", "Date", "Pace_Factor", "PTS_Modifier", "AST_Modifier"]
    )
    existing = existing[existing["Date"].astype(str).str.strip() != target_date]

    team_map = build_team_map()
    team_map.update({
        "L.A. LAKERS": "LAL",
        "L.A. CLIPPERS": "LAC",
        "LOS ANGELES LAKERS": "LAL",
        "LOS ANGELES CLIPPERS": "LAC",
        "NEW YORK": "NYK",
        "NEW ORLEANS": "NOP",
        "BROOKLYN": "BKN",
        "OKLAHOMA CITY": "OKC",
        "PHOENIX": "PHX",
        "GOLDEN STATE": "GSW",
        "SAN ANTONIO": "SAS",
    })

    new_rows = []
    for _, r in nba_tbl.iterrows():
        raw_game = re.sub(r"\s+", " ", str(r.get("Game", "")).upper()).strip()
        if "@" not in raw_game:
            continue
        away_raw, home_raw = [p.strip() for p in raw_game.split("@", 1)]
        away_abbr = team_map.get(away_raw, away_raw.replace(".", "")[:3])
        home_abbr = team_map.get(home_raw, home_raw.replace(".", "")[:3])
        norm_game = f"{away_abbr}@{home_abbr}"
        cc = re.sub(r"\s*\(#\d+\)", "", str(r.get("Crew Chief", ""))).strip()
        ref = re.sub(r"\s*\(#\d+\)", "", str(r.get("Referee", ""))).strip()
        pts_mod = 1.03 if cc in ("Marc Davis", "Scott Foster", "John Goble", "James Williams") else (
            0.98 if cc in ("Tony Brothers", "Ed Malloy", "Tre Maddox") else 1.00
        )
        ast_mod = 1.02 if cc in ("Marc Davis", "Bill Kennedy") else 1.00
        pace = 100.0 if cc in ("Bill Kennedy", "Marc Davis") else 99.0
        new_rows.append({
            "Crew Chief": cc,
            "Referee": ref,
            "Game": norm_game,
            "Date": target_date,
            "Pace_Factor": pace,
            "PTS_Modifier": pts_mod,
            "AST_Modifier": ast_mod,
        })

    if new_rows:
        combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
        combined.to_csv(REF_OUT, index=False, encoding="utf-8-sig")
        print(f"[+] Updated {REF_OUT.name}: {len(new_rows)} games for {target_date}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh daily NBA injury report and referee assignments.")
    parser.add_argument("--date", type=str, default="", help="Target slate date (YYYY-MM-DD).")
    args = parser.parse_args()
    target_date = args.date or datetime.now(NY_TZ).strftime("%Y-%m-%d")

    session = curl_requests.Session(impersonate="chrome120")
    refresh_injuries(session)
    refresh_referees(session, target_date)


if __name__ == "__main__":
    main()
