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


def _fetch_official_nba_pdf_injuries(session, target_date: str, local_pdf: str = "") -> dict[tuple[str, str], str]:
    """Attempts to parse a local or latest online official NBA injury report PDF for target_date."""
    official_map: dict[tuple[str, str], str] = {}
    try:
        from pypdf import PdfReader
    except ImportError:
        print("[!] pypdf is not installed in nbanv; skipping Official NBA Injury PDF (install: ./nbanv/bin/pip install pypdf).")
        return official_map

    team_map = build_team_map()
    # Probe latest official NBA CMS report timestamps (ET) in reverse chronological order
    slots = [
        "08_45PM", "08_30PM", "08_15PM", "08_00PM",
        "07_45PM", "07_30PM", "07_15PM", "07_00PM",
        "06_45PM", "06_30PM", "06_15PM", "06_00PM",
        "05_45PM", "05_30PM", "05_15PM", "05_00PM",
        "04_45PM", "04_30PM", "04_15PM", "04_00PM",
        "03_45PM", "03_30PM", "03_15PM", "03_00PM",
        "02_45PM", "02_30PM", "02_15PM", "02_00PM",
        "01_45PM", "01_30PM", "01_15PM", "01_00PM",
        "12_45PM", "12_30PM", "12_15PM", "12_00PM",
        "11_45AM", "11_30AM", "11_15AM", "11_00AM",
        "10_45AM", "10_30AM", "10_15AM", "10_00AM",
        "09_30AM",
    ]
    pdf_bytes = None
    if local_pdf:
        lp = Path(local_pdf).expanduser()
        if lp.exists():
            pdf_bytes = lp.read_bytes()
            print(f"[+] Parsed Local Official NBA Injury PDF: {lp.name}")
        else:
            print(f"[!] Local PDF not found: {lp}; probing NBA CMS...")
    if pdf_bytes is None:
        for slot in slots:
            pdf_url = f"https://ak-static.cms.nba.com/referee/injury/Injury-Report_{target_date}_{slot}.pdf"
            try:
                r = session.get(pdf_url, timeout=12)
                if r.status_code == 200 and r.content[:4] == b"%PDF":
                    pdf_bytes = r.content
                    print(f"[+] Parsed Official NBA Injury PDF: Injury-Report_{target_date}_{slot}.pdf")
                    break
            except Exception:
                continue

    if not pdf_bytes:
        return official_map

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        raw_txt = " ".join(page.extract_text() or "" for page in reader.pages)
        ascii_txt = unicodedata.normalize("NFKD", raw_txt).encode("ascii", "ignore").decode("ascii")
        flat_txt = re.sub(r"\s+", " ", ascii_txt)
        # Match full team names only so injury descriptions never spoof team anchors
        full_team_names = {str(t["full_name"]).upper(): str(t["abbreviation"]).upper() for t in nba_static_teams.get_teams()}
        full_team_names["LA CLIPPERS"] = "LAC"
        team_spans: list[tuple[int, str]] = []
        for t_full, abbr in full_team_names.items():
            for tm in re.finditer(r"\b" + re.escape(t_full) + r"\b", flat_txt.upper()):
                team_spans.append((tm.start(), abbr))
        team_spans.sort(key=lambda x: x[0])

        def _team_at(pos: int) -> str:
            cur = ""
            for sp_pos, ab in team_spans:
                if sp_pos <= pos:
                    cur = ab
                else:
                    break
            return cur

        for m in re.finditer(
            r"((?:\b(?:da|de|del|di|dos|la|le|st\.?|van|von)\s+)?[A-Za-z'\-]+(?:\s+(?:Jr\.?|Sr\.?|II|III|IV|V))?,\s*[A-Za-z.'\-]+(?:\s+[A-Za-z.'\-]+)?)\s+(Out|Doubtful|Questionable|Probable|Available)\b",
            flat_txt,
            flags=re.IGNORECASE,
        ):
            cur_team = _team_at(m.start())
            if cur_team:
                last_n, first_n = [p.strip() for p in m.group(1).split(",", 1)]
                p_norm = normalize_name(f"{first_n} {last_n}")
                st = m.group(2).upper().strip()
                if p_norm:
                    official_map[(p_norm, cur_team)] = st
    except Exception as exc:
        print(f"[!] Official PDF parse warning ({exc}); falling back to ESPN.")
    return official_map


def refresh_injuries(session, target_date: str = "", local_pdf: str = "") -> None:
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
    resp = session.get(url, timeout=20)
    if resp.status_code != 200:
        print(f"[!] Injury feed HTTP {resp.status_code}; keeping existing Injury_report.csv")
        return

    op_date = target_date or datetime.now(NY_TZ).strftime("%Y-%m-%d")
    official_map = _fetch_official_nba_pdf_injuries(session, op_date, local_pdf=local_pdf)

    team_map = build_team_map()
    espn_records: dict[tuple[str, str], str] = {}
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
                espn_records[(p_name, t_abbr)] = "OUT"
            elif "DOUBTFUL" in status or ("DAY-TO-DAY" in status and "DOUBTFUL" in comment):
                espn_records[(p_name, t_abbr)] = "DOUBTFUL"
            elif any(k in status for k in ("QUESTIONABLE", "DAY-TO-DAY", "GTD")):
                is_probable = any(
                    k in comment for k in ("PROBABLE", "EXPECTED TO PLAY", "AVAILABLE TO PLAY", "WILL PLAY", "CLEARED TO PLAY")
                ) and not any(k in comment for k in ("NOT EXPECTED TO PLAY", "UNAVAILABLE", "QUESTIONABLE", "DOUBTFUL"))
                if not is_probable:
                    espn_records[(p_name, t_abbr)] = "QUESTIONABLE"

    all_keys = sorted(set(official_map.keys()) | set(espn_records.keys()))
    rows = []
    for p_name, t_abbr in all_keys:
        off_st = official_map.get((p_name, t_abbr), "")
        esp_st = espn_records.get((p_name, t_abbr), "")

        # Rule B Precedence Hierarchy: Official_NBA_PDF > ESPN_API
        if off_st:
            if off_st in ("AVAILABLE", "PROBABLE"):
                continue
            final_status = off_st
            source = "Official_NBA_PDF"
        else:
            final_status = esp_st
            source = "ESPN_API"

        if not final_status:
            continue

        status_conflict = bool(off_st and esp_st and off_st != esp_st)
        espn_leans_out = bool(off_st in ("DOUBTFUL", "QUESTIONABLE") and esp_st == "OUT")
        impact = 1.0 if final_status == "OUT" else (0.65 if final_status == "DOUBTFUL" else 0.0)

        rows.append({
            "PLAYER_NAME": p_name,
            "TEAM_ABBREVIATION": t_abbr,
            "INJURY_STATUS": final_status,
            "SOURCE": source,
            "STATUS_CONFLICT": status_conflict,
            "ESPN_LEANS_OUT": espn_leans_out,
            "ROTATION_VACUUM_IMPACT": impact,
            "RESTRICTION_LIMIT_MIN": 0.0,
        })

    if rows:
        df = pd.DataFrame(rows).drop_duplicates(subset=["PLAYER_NAME", "TEAM_ABBREVIATION"])
        # Preserve any user-appended Manual overrides or numeric RESTRICTION_LIMIT_MIN caps
        if INJURY_OUT.exists():
            try:
                prev_inj = pd.read_csv(INJURY_OUT, encoding="utf-8-sig")
                prev_inj.columns = [str(c).strip().upper() for c in prev_inj.columns]
                if "PLAYER_NAME" in prev_inj.columns:
                    is_manual = prev_inj.get("SOURCE", pd.Series("", index=prev_inj.index)).astype(str).str.upper().str.strip() == "MANUAL"
                    has_cap = pd.to_numeric(prev_inj.get("RESTRICTION_LIMIT_MIN", 0.0), errors="coerce").fillna(0.0) > 0.0
                    keep_manual = prev_inj[is_manual | has_cap].copy()
                    if not keep_manual.empty:
                        for c in df.columns:
                            if c not in keep_manual.columns:
                                keep_manual[c] = ""
                        keep_manual = keep_manual[df.columns]
                        df = pd.concat([df, keep_manual], ignore_index=True).drop_duplicates(
                            subset=["PLAYER_NAME", "TEAM_ABBREVIATION"], keep="last"
                        )
                        print(f"[+] Preserved {len(keep_manual)} manual injury/minutes-cap override(s) in {INJURY_OUT.name}.")
            except Exception as exc:
                print(f"[!] Manual injury merge warning: {exc}")
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(INJURY_OUT, index=False, encoding="utf-8-sig")
        conflicts = int(df["STATUS_CONFLICT"].astype(bool).sum())
        print(f"[+] Updated {INJURY_OUT.name}: {len(df)} designations (Official PDF matches: {len(official_map)}, conflicts: {conflicts}).")


def refresh_referees(session, target_date: str) -> None:
    url = "https://official.nba.com/referee-assignments/"
    resp = session.get(url, timeout=20)
    if resp.status_code != 200:
        print(f"[!] Referee page HTTP {resp.status_code}; keeping existing Referee_Tracker_V2.csv")
        return

    # Fetch actual scheduled games for target_date from ESPN Scoreboard to prevent footer-date false matches
    scheduled_games: set[str] = set()
    try:
        sb_resp = session.get(
            "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
            params={"dates": target_date.replace("-", "")},
            timeout=15,
        )
        if sb_resp.status_code == 200:
            t_map_sb = build_team_map()
            for ev in sb_resp.json().get("events", []):
                comps = ev.get("competitions", [{}])[0].get("competitors", [])
                away_t = next((c for c in comps if c.get("homeAway") == "away"), {})
                home_t = next((c for c in comps if c.get("homeAway") == "home"), {})
                a_name = str(away_t.get("team", {}).get("displayName", "")).upper()
                h_name = str(home_t.get("team", {}).get("displayName", "")).upper()
                a_ab = t_map_sb.get(a_name, str(away_t.get("team", {}).get("abbreviation", "")).upper())
                h_ab = t_map_sb.get(h_name, str(home_t.get("team", {}).get("abbreviation", "")).upper())
                if a_ab and h_ab:
                    scheduled_games.add(f"{a_ab}@{h_ab}")
    except Exception:
        pass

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

    canonical_ref_cols = [
        "Crew Chief",
        "Referee",
        "Game",
        "Date",
        "Pace_Factor",
        "PTS_Modifier",
        "AST_Modifier",
        "REB_Modifier",
        "3PM_Modifier",
    ]
    if REF_OUT.exists():
        existing = pd.read_csv(REF_OUT, encoding="utf-8-sig")
        existing.columns = [str(c).strip() for c in existing.columns]
        if "Crew_Chief" in existing.columns:
            if "Crew Chief" in existing.columns:
                existing["Crew Chief"] = existing["Crew Chief"].fillna(existing["Crew_Chief"])
            else:
                existing["Crew Chief"] = existing["Crew_Chief"]
            existing = existing.drop(columns=["Crew_Chief"])
        for col, default_val in [
            ("Pace_Factor", 99.0),
            ("PTS_Modifier", 1.00),
            ("AST_Modifier", 1.00),
            ("REB_Modifier", 1.00),
            ("3PM_Modifier", 1.00),
        ]:
            if col not in existing.columns:
                existing[col] = default_val
            else:
                existing[col] = pd.to_numeric(existing[col], errors="coerce").fillna(default_val)
        for col in canonical_ref_cols:
            if col not in existing.columns:
                existing[col] = ""
        existing = existing[canonical_ref_cols]
    else:
        existing = pd.DataFrame(columns=canonical_ref_cols)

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
        if scheduled_games and norm_game not in scheduled_games:
            continue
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
            "REB_Modifier": 1.00,
            "3PM_Modifier": 1.00,
        })

    if new_rows:
        combined = pd.concat([existing, pd.DataFrame(new_rows, columns=canonical_ref_cols)], ignore_index=True)
        combined = combined[canonical_ref_cols]
        combined.to_csv(REF_OUT, index=False, encoding="utf-8-sig")
        print(f"[+] Updated {REF_OUT.name}: {len(new_rows)} verified games for {target_date}.")
    else:
        existing[canonical_ref_cols].to_csv(REF_OUT, index=False, encoding="utf-8-sig")
        print(f"[!] Referee table contains prior-day games (0 matchups matched {target_date}); cleared stale rows.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh daily NBA injury report and referee assignments.")
    parser.add_argument("--date", type=str, default="", help="Target slate date (YYYY-MM-DD).")
    parser.add_argument("--pdf", type=str, default="", help="Optional local path to official NBA Injury-Report PDF.")
    args = parser.parse_args()
    target_date = args.date or datetime.now(NY_TZ).strftime("%Y-%m-%d")

    session = curl_requests.Session(impersonate="chrome120")
    refresh_injuries(session, target_date, local_pdf=args.pdf)
    refresh_referees(session, target_date)


if __name__ == "__main__":
    main()
