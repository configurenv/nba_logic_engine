#!/usr/bin/env python3
"""
NBA LOGIC ENGINE — MULTI-BOOKMAKER DAILY PLAYER PROPS INGRESS (V6.1)
Default Books: betmgm,draftkings,fanduel,williamhill_us (1-region quota cost)
Outputs:       Prop Master/hybrid_prop_master.csv (BetMGM + Best Sharp 2-Way Book odds)
"""

import argparse
import os
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PATH = BASE_DIR / "Prop Master" / "hybrid_prop_master.csv"
PLAYABLE_BOARD_PATH = BASE_DIR / "Prop Master" / "playable_book_board.csv"
META_FILE = BASE_DIR / "Logs" / "MASTER_GAME_METADATA.csv"
INTEL_FILE = BASE_DIR / "Logs" / "QUANTUM_STABILIZED_INTEL.csv"

BASE_URL = "https://api.the-odds-api.com/v4"
SPORT_KEY = "basketball_nba"
DEFAULT_MARKETS = ["player_points", "player_rebounds", "player_assists", "player_threes"]
DEFAULT_BOOKS = [
    "betmgm", "draftkings", "fanduel", "betrivers", "espnbet",
    "williamhill_us", "betonlineag", "pinnacle", "novig", "prophetx",
]
PLAYABLE_SECONDARY_BOOKS = {
    "draftkings", "fanduel", "betrivers", "espnbet",
    "williamhill_us", "fanatics", "hardrockbet", "ballybet",
}
SHARP_CONSENSUS_WEIGHTS = {
    "pinnacle": 1.6, "novig": 1.6, "prophetx": 1.6,
    "lowvig": 1.5, "betonlineag": 1.3,
}
NY_TZ = ZoneInfo("America/New_York")


def load_api_key() -> str:
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v

    api_key = os.getenv("ODDS_API_KEY") or os.getenv("SPORTS_API_KEY")
    if not api_key:
        raise RuntimeError("ODDS_API_KEY not found in environment or .env file.")
    return api_key


def normalize_name(name: str) -> str:
    if pd.isna(name):
        return ""
    decomposed = unicodedata.normalize("NFKD", str(name))
    ascii_str = decomposed.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", ascii_str).strip().upper()


def build_session(api_key: str) -> requests.Session:
    session = requests.Session()
    session.headers.update({"x-api-key": api_key, "Accept-Encoding": "gzip"})
    return session


def api_get(session: requests.Session, endpoint: str, params: dict | None = None, max_retries: int = 3) -> requests.Response | None:
    url = f"{BASE_URL}{endpoint}"
    for attempt in range(1, max_retries + 1):
        resp = session.get(url, params=params, timeout=20)
        if resp.status_code == 200:
            return resp
        if resp.status_code == 429:
            wait_sec = 2.5 * attempt
            print(f"[!] Rate limited (429) on {endpoint}. Retrying in {wait_sec:.1f}s...")
            time.sleep(wait_sec)
            continue
        print(f"[!] API Error {resp.status_code} on {endpoint}: {resp.text}")
        return None
    return None


def get_target_date_ny() -> str:
    return datetime.now(NY_TZ).strftime("%Y-%m-%d")


def load_nba_whitelist() -> set[str]:
    if INTEL_FILE.exists():
        try:
            df_intel = pd.read_csv(INTEL_FILE, encoding="utf-8-sig")
            df_intel.columns = [c.strip().upper() for c in df_intel.columns]
            name_col = next((c for c in ["PLAYER_NAME", "PLAYER", "NAME"] if c in df_intel.columns), "PLAYER_NAME")
            whitelist = {re.sub(r"[^A-Z0-9]+", "", normalize_name(n)) for n in df_intel[name_col].dropna()}
            whitelist.discard("")
            print(f"[+] Loaded {len(whitelist)} NBA players into whitelist from {INTEL_FILE.name}.")
            return whitelist
        except Exception as exc:
            print(f"[!] Warning: Failed to load whitelist ({exc}). Proceeding without whitelist.")
    return set()


def load_valid_teams(target_date: str) -> set[str]:
    valid_teams = set()
    if META_FILE.exists():
        try:
            df_meta = pd.read_csv(META_FILE, encoding="utf-8-sig")
            df_meta.columns = [c.strip().lower() for c in df_meta.columns]
            active_slate = df_meta[df_meta["game_date"].astype(str).str.strip() == target_date]
            if not active_slate.empty:
                for m in active_slate["matchup"].dropna().astype(str).str.upper():
                    teams = m.replace("@", " ").replace("VS", " ").split()
                    valid_teams.update(t.strip() for t in teams)
        except Exception as exc:
            print(f"[!] Warning: Metadata cross-reference skipped ({exc}).")
    return valid_teams


def fetch_slate_game_lines(session: requests.Session, bookmakers: list[str]) -> dict[str, dict]:
    """Fetches featured spreads and totals for all active NBA events in 1 bulk call."""
    resp = api_get(
        session,
        f"/sports/{SPORT_KEY}/odds",
        params={
            "bookmakers": ",".join(bookmakers),
            "markets": "spreads,totals",
            "oddsFormat": "american",
        },
    )
    game_lines: dict[str, dict] = {}
    if not resp:
        return game_lines
    for ev in resp.json():
        eid = ev.get("id", "")
        home_team = ev.get("home_team", "")
        spread_vals, total_vals = [], []
        for bm in ev.get("bookmakers", []):
            for mkt in bm.get("markets", []):
                if mkt.get("key") == "spreads":
                    for out in mkt.get("outcomes", []):
                        if out.get("name") == home_team and out.get("point") is not None:
                            spread_vals.append(float(out["point"]))
                elif mkt.get("key") == "totals":
                    for out in mkt.get("outcomes", []):
                        if out.get("name") == "Over" and out.get("point") is not None:
                            total_vals.append(float(out["point"]))
        spread_val = round(float(pd.Series(spread_vals).median()), 2) if spread_vals else None
        total_val = round(float(pd.Series(total_vals).median()), 2) if total_vals else None
        game_lines[eid] = {"Spread_Home": spread_val, "Game_Total": total_val}
    return game_lines


def fetch_active_nba_events(session: requests.Session) -> list[dict]:
    print(f"[*] Pinging The Odds API for active {SPORT_KEY} events...")
    resp = api_get(session, f"/sports/{SPORT_KEY}/events")
    return resp.json() if resp else []


def fetch_event_markets(session: requests.Session, event_id: str, bookmakers: list[str]) -> list[str]:
    resp = api_get(
        session,
        f"/sports/{SPORT_KEY}/events/{event_id}/markets",
        params={"bookmakers": ",".join(bookmakers)},
    )
    if not resp:
        return []
    data = resp.json()
    player_markets = set()
    for bookmaker in data.get("bookmakers", []):
        if bookmaker.get("key") in bookmakers:
            for market in bookmaker.get("markets", []):
                m_key = market.get("key", "")
                if m_key.startswith("player_"):
                    player_markets.add(m_key)
    return sorted(player_markets)


def fetch_event_player_props(
    session: requests.Session, event_id: str, matchup_name: str, markets: list[str], bookmakers: list[str]
) -> tuple[list[dict], dict]:
    if not markets:
        return [], {}
    print(f"[*] Querying {len(markets)} player prop markets for: {matchup_name}")
    all_responses = []
    quota_headers = {}
    chunk_size = 25

    for i in range(0, len(markets), chunk_size):
        market_chunk = markets[i : i + chunk_size]
        resp = api_get(
            session,
            f"/sports/{SPORT_KEY}/events/{event_id}/odds",
            params={
                "bookmakers": ",".join(bookmakers),
                "markets": ",".join(market_chunk),
                "oddsFormat": "american",
                "dateFormat": "iso",
            },
        )
        if not resp:
            continue
        all_responses.append(resp.json())
        quota_headers = {
            "remaining": resp.headers.get("x-requests-remaining", "N/A"),
            "used": resp.headers.get("x-requests-used", "N/A"),
            "last": resp.headers.get("x-requests-last", "N/A"),
        }
        time.sleep(0.35)

    return all_responses, quota_headers


def _imp_prob(american_val) -> float | None:
    if american_val == "" or american_val is None:
        return None
    try:
        o = float(american_val)
        return 100.0 / (o + 100.0) if o > 0 else abs(o) / (abs(o) + 100.0)
    except (ValueError, TypeError):
        return None


def _power_novig_over(over_val, under_val) -> float | None:
    po, pu = _imp_prob(over_val), _imp_prob(under_val)
    if po is None or pu is None or (po + pu) <= 0:
        return None
    if (po + pu) <= 1.0:
        return po / (po + pu)
    lo, hi = 0.1, 5.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if (po ** mid) + (pu ** mid) > 1.0:
            lo = mid
        else:
            hi = mid
    return float(po ** (0.5 * (lo + hi)))


def _score_secondary_offer(cand: dict) -> tuple[int, float, float]:
    """Ranks 2-way offers strictly above 1-way offers, then by lowest vig (overround), then Over price."""
    po = _imp_prob(cand.get("over", ""))
    pu = _imp_prob(cand.get("under", ""))
    two_way_rank = 1 if (po is not None and pu is not None) else 0
    neg_overround = -(po + pu) if two_way_rank == 1 else -9.99
    over_price = float(cand["over"]) if po is not None else -9999.0
    return (two_way_rank, round(neg_overround, 5), over_price)


def generate_dual_book_slate(
    bookmakers: list[str],
    markets: list[str] | None = None,
    discover_all: bool = False,
    target_date: str | None = None,
    allow_live: bool = False,
) -> None:
    api_key = load_api_key()
    session = build_session(api_key)

    print("=" * 76)
    print("NBA LOGIC ENGINE: MULTI-BOOKMAKER PLAYER PROPS INGRESS (V6.1)")
    print(f"Bookmakers Queried ({len(bookmakers)}): {', '.join(bookmakers)}")
    print("=" * 76)

    op_date = target_date or get_target_date_ny()
    print(f"[*] Target Operational Date (America/New_York): {op_date}")

    nba_whitelist = load_nba_whitelist()
    valid_teams = load_valid_teams(op_date)

    events = fetch_active_nba_events(session)
    game_lines_map = fetch_slate_game_lines(session, bookmakers) if events else {}
    if not events:
        print("[!] No active NBA events returned from the API.")
        return

    merged_props: dict[tuple, dict] = {}
    book_line_counts: dict[str, int] = {b: 0 for b in bookmakers}
    games_processed = 0
    last_quota = {}

    for event in events:
        event_id = event.get("id")
        commence_time = event.get("commence_time", "")

        now_utc = datetime.now(timezone.utc)
        try:
            utc_dt = datetime.strptime(commence_time, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            event_date_ny = utc_dt.astimezone(NY_TZ).strftime("%Y-%m-%d")
        except ValueError:
            utc_dt = None
            event_date_ny = ""

        if event_date_ny != op_date:
            continue
        is_live = 1 if (utc_dt is not None and utc_dt <= now_utc) else 0
        if not allow_live and is_live == 1:
            continue

        away_team = event.get("away_team", "").upper().strip()
        home_team = event.get("home_team", "").upper().strip()
        matchup = f"{away_team} @ {home_team}"

        if valid_teams and not any(vt in away_team or vt in home_team for vt in valid_teams):
            continue

        if discover_all:
            markets_to_pull = fetch_event_markets(session, event_id, bookmakers)
            time.sleep(0.35)
        else:
            markets_to_pull = markets or DEFAULT_MARKETS

        if not markets_to_pull:
            print(f"[-] No player prop markets posted yet for {matchup}.")
            continue

        games_processed += 1
        event_odds_chunks, quota = fetch_event_player_props(session, event_id, matchup, markets_to_pull, bookmakers)
        if quota:
            last_quota = quota

        for event_odds in event_odds_chunks:
            for bookmaker in event_odds.get("bookmakers", []):
                book_key = bookmaker.get("key", "")
                if book_key not in bookmakers:
                    continue

                for market in bookmaker.get("markets", []):
                    raw_market_key = market.get("key", "")
                    prop_type = raw_market_key.replace("player_", "").upper()
                    is_alternate = "alternate" in raw_market_key.lower()

                    for outcome in market.get("outcomes", []):
                        outcome_name = str(outcome.get("name", "")).strip()
                        side = outcome_name.upper()

                        if side in ("OVER", "UNDER"):
                            player_name = normalize_name(outcome.get("description", "UNKNOWN"))
                        else:
                            player_name = normalize_name(outcome_name)
                            side = "OVER"

                        if not player_name or (nba_whitelist and re.sub(r"[^A-Z0-9]+", "", player_name) not in nba_whitelist):
                            continue

                        point = outcome.get("point", "")
                        price = outcome.get("price", "")
                        if point == "" or price == "":
                            continue

                        row_key = (
                            (matchup, player_name, prop_type, float(point))
                            if is_alternate
                            else (matchup, player_name, prop_type)
                        )

                        if row_key not in merged_props:
                            merged_props[row_key] = {
                                "Game_Date": op_date,
                                "Matchup": matchup,
                                "Home_Team": home_team,
                                "Away_Team": away_team,
                                "Commence_Time_UTC": commence_time,
                                "Is_Live": is_live,
                                "Spread_Home": game_lines_map.get(event_id, {}).get("Spread_Home", ""),
                                "Game_Total": game_lines_map.get(event_id, {}).get("Game_Total", ""),
                                "Player": player_name,
                                "Prop Type": prop_type,
                                "_offers": {},
                            }

                        offers_by_pt = merged_props[row_key]["_offers"].setdefault(book_key, {})
                        pt_f = float(point)
                        if pt_f not in offers_by_pt:
                            if not offers_by_pt:
                                book_line_counts[book_key] = book_line_counts.get(book_key, 0) + 1
                            offers_by_pt[pt_f] = {"point": pt_f, "over": "", "under": ""}
                        if side == "OVER":
                            offers_by_pt[pt_f]["over"] = price
                        elif side == "UNDER":
                            offers_by_pt[pt_f]["under"] = price

    print(f"[*] Processed {games_processed} NBA games scheduled for {op_date}.")

    if merged_props:
        final_rows = []
        playable_board_rows = []
        playable_secondary = [b for b in bookmakers if b in PLAYABLE_SECONDARY_BOOKS]
        all_playable_books = ["betmgm"] + playable_secondary
        fallback_secondary = [b for b in bookmakers if b != "betmgm" and b not in PLAYABLE_SECONDARY_BOOKS]

        def _pick_main_point(pt_map: dict[float, dict]) -> dict:
            if not pt_map:
                return {}
            def _bal_key(off: dict) -> tuple[int, float, float]:
                po = _imp_prob(off.get("over", ""))
                pu = _imp_prob(off.get("under", ""))
                is_2w = 1 if (po is not None and pu is not None) else 0
                imbalance = -abs(po - pu) if is_2w else -9.0
                over_p = float(off["over"]) if po is not None else -9999.0
                return (is_2w, round(imbalance, 5), over_p)
            return max(pt_map.values(), key=_bal_key)

        for rec in merged_props.values():
            raw_offers = rec.pop("_offers")
            offers = {bk: _pick_main_point(pt_map) for bk, pt_map in raw_offers.items()}
            mgm = offers.get("betmgm", {})

            # Strictly restrict Book2 to playable US retail sportsbooks; sharp/exchange feeds stay consensus-only
            best_b2_key = ""
            best_b2 = {}
            for b_key in playable_secondary:
                if b_key in offers:
                    cand = offers[b_key]
                    if not best_b2_key or _score_secondary_offer(cand) > _score_secondary_offer(best_b2):
                        best_b2_key, best_b2 = b_key, cand

            # Inverse-vig + sharp-weighted multi-book consensus no-vig prior at modal 2-way milestone
            pt_weighted: dict[float, list[tuple[float, float]]] = {}
            for b_key, off in offers.items():
                p_novig = _power_novig_over(off.get("over", ""), off.get("under", ""))
                if p_novig is not None and off.get("point", "") != "":
                    po = _imp_prob(off.get("over", "")) or 0.5
                    pu = _imp_prob(off.get("under", "")) or 0.5
                    overround = max(0.015, (po + pu) - 1.0)
                    w = (1.0 / overround) * SHARP_CONSENSUS_WEIGHTS.get(b_key, 1.0)
                    pt_weighted.setdefault(float(off["point"]), []).append((p_novig, w))
            cons_pt, cons_novig, cons_books = "", "", 0
            if pt_weighted:
                best_pt, pw_list = max(
                    pt_weighted.items(),
                    key=lambda kv: (len(kv[1]), sum(w for _, w in kv[1]), -abs(kv[0])),
                )
                w_sum = sum(w for _, w in pw_list)
                cons_pt = best_pt
                cons_novig = round(sum(p * w for p, w in pw_list) / w_sum, 5)
                cons_books = len(pw_list)

            rec["Book1_Key"] = "betmgm"
            rec["BetMGM_Milestone"] = mgm.get("point", "")
            rec["BetMGM_Odds"] = mgm.get("over", "")
            rec["BetMGM_Under_Odds"] = mgm.get("under", "")
            rec["Book2_Key"] = best_b2_key
            rec["Book2_Milestone"] = best_b2.get("point", "")
            rec["Book2_Odds"] = best_b2.get("over", "")
            rec["Book2_Under_Odds"] = best_b2.get("under", "")
            rec["Consensus_Milestone"] = cons_pt
            rec["Consensus_NoVig_Over"] = cons_novig
            rec["Consensus_Books"] = cons_books
            final_rows.append(rec)

            for pb_key in all_playable_books:
                off = offers.get(pb_key)
                if off and off.get("point", "") != "" and off.get("over", "") != "":
                    playable_board_rows.append({
                        "Game_Date": rec["Game_Date"],
                        "Matchup": rec["Matchup"],
                        "Commence_Time_UTC": rec["Commence_Time_UTC"],
                        "Is_Live": rec["Is_Live"],
                        "Player": rec["Player"],
                        "Prop Type": rec["Prop Type"],
                        "Book": pb_key,
                        "Milestone": off.get("point", ""),
                        "Over_Odds": off.get("over", ""),
                        "Under_Odds": off.get("under", ""),
                        "Consensus_Milestone": cons_pt,
                        "Consensus_NoVig_Over": cons_novig,
                        "Consensus_Books": cons_books,
                    })

        df = pd.DataFrame(final_rows).sort_values(by=["Matchup", "Player", "Prop Type"])
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
        if playable_board_rows:
            pb_df = pd.DataFrame(playable_board_rows).sort_values(by=["Matchup", "Player", "Prop Type", "Book"])
            pb_df.to_csv(PLAYABLE_BOARD_PATH, index=False, encoding="utf-8-sig")
            print(f"[+] Wrote {len(pb_df)} multi-book playable offers ({pb_df['Book'].nunique()} books) -> {PLAYABLE_BOARD_PATH}")

        counts_str = " | ".join(f"{k}: {v} lines" for k, v in book_line_counts.items())
        print(f"\n[+] Success! Wrote {len(df)} merged player prop lines.")
        print(f"    Book Coverage -> {counts_str}")
        if book_line_counts.get("betmgm", 0) == 0:
            print("    [i] Note: BetMGM has not posted player props in the API yet (typically drops morning of game day).")
        print(f"[+] Output file: {OUTPUT_PATH}")
    else:
        print(f"\n[!] No active player props available for {bookmakers} on {op_date} yet.")

    if last_quota:
        print(
            f"[*] API Quota -> Remaining: {last_quota['remaining']} | "
            f"Used: {last_quota['used']} | Last Call Cost: {last_quota['last']}"
        )
    print("=" * 76)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch NBA player props across multiple US bookmakers.")
    parser.add_argument(
        "--books",
        type=str,
        default=",".join(DEFAULT_BOOKS),
        help="Comma-separated bookmaker keys (up to 10 costs 1 region; default: 5 playable US books + 5 sharp/exchange refs).",
    )
    parser.add_argument(
        "--markets",
        type=str,
        default=",".join(DEFAULT_MARKETS),
        help="Comma-separated market keys (default: player_points,player_rebounds,player_assists,player_threes).",
    )
    parser.add_argument(
        "--discover-all",
        action="store_true",
        help="Discover and fetch all posted player_* markets including alternates (uses extra quota).",
    )
    parser.add_argument("--allow-live", action="store_true", help="Include events already commenced (in-play).")
    parser.add_argument(
        "--date",
        type=str,
        default="",
        help="Optional target date in America/New_York (YYYY-MM-DD). Defaults to today.",
    )
    args = parser.parse_args()

    raw_books = [b.strip().lower() for b in args.books.split(",") if b.strip()]
    if len(raw_books) > 10:
        dropped_books = ", ".join(raw_books[10:])
        print(f"[!] Bookmaker list exceeds 10-book 1-region cap; dropping: {dropped_books}")
    book_list = raw_books[:10]
    market_list = [m.strip() for m in args.markets.split(",") if m.strip()] if args.markets else DEFAULT_MARKETS
    generate_dual_book_slate(
        bookmakers=book_list,
        markets=market_list,
        discover_all=args.discover_all,
        target_date=args.date or None,
        allow_live=args.allow_live,
    )
