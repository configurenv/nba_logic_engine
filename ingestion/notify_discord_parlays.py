#!/usr/bin/env python3
"""
NBA LOGIC ENGINE -- USER-FRIENDLY DISCORD BRIEFING NOTIFIER (V4.1)
Posts clean Discord briefing messages to DISCORD_CHANNEL_ID via Discord REST API v10:
  - Standard slates (sim embeds <= 5,500 chars): 2 Discord posts
      [1/2] Market & Odds Board (4-market best value + playable BUY offers)
      [2/2] Stacked dual-embed post: Recommended Plays (Green) + Watchlist (Amber)
  - Heavy slates (sim embeds > 5,500 chars): auto-splits into 3 Discord posts
      [1/3] Market & Odds Board
      [2/3] Today's Recommended Plays (Green)
      [3/3] 4-Market Scan & Watchlist (Amber)
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
SIM_DIR = BASE_DIR / "Logs" / "Simulations"
ENV_PATH = BASE_DIR / ".env"

DISCORD_API_BASE = "https://discord.com/api/v10"
NY_TZ = ZoneInfo("America/New_York")
USER_AGENT = "DiscordBot (https://github.com/nba-logic-engine, 4.1)"
MARKETS_ORDER = ["PTS", "REB", "AST", "FG3M"]
AUTO_SPLIT_THRESHOLD = 5500

MARKET_NAMES = {
    "PTS": "Points",
    "REB": "Rebounds",
    "AST": "Assists",
    "FG3M": "3-Pointers",
}

MARKET_UNITS = {
    "PTS": "pts",
    "REB": "reb",
    "AST": "ast",
    "FG3M": "3PT",
}

BOOK_DISPLAY = {
    "fanduel": "FanDuel",
    "betmgm": "BetMGM",
    "draftkings": "DraftKings",
    "betrivers": "BetRivers",
    "espnbet": "ESPN BET",
    "williamhill_us": "William Hill",
    "caesars": "Caesars",
    "fanatics": "Fanatics",
    "hardrockbet": "Hard Rock",
    "ballybet": "Bally Bet",
    "pinnacle": "Pinnacle",
}

REGIME_LABELS = {
    "Q1_Foul": "early foul trouble",
    "Blowout": "blowout risk",
    "Q4_Blowout": "blowout risk",
    "Fast_Pace": "pace slowdown",
    "Pos_Mate_OUT": "rotation shifts",
    "Overtime_Close": "game script variance",
}


def load_env_file(env_path: Path = ENV_PATH) -> None:
    """Loads KEY=VALUE entries from .env into os.environ without overwriting existing vars."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _skey(val: object) -> str:
    if val is None or pd.isna(val):
        return ""
    ascii_str = unicodedata.normalize("NFKD", str(val)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[.\s'\-]+", "", ascii_str.upper().strip())


def _norm_mkt(raw: object) -> str:
    m = re.sub(r"[\s\-]+", "_", str(raw or "").upper().strip())
    if m.startswith("PLAYER_"):
        m = m[len("PLAYER_"):]
    mapping = {
        "POINTS": "PTS",
        "PTS": "PTS",
        "REBOUNDS": "REB",
        "REB": "REB",
        "ASSISTS": "AST",
        "AST": "AST",
        "THREES": "FG3M",
        "THREES_MADE": "FG3M",
        "THREE_POINTERS_MADE": "FG3M",
        "3PT_FG": "FG3M",
        "3PT": "FG3M",
        "3PM": "FG3M",
        "FG3M": "FG3M",
    }
    return mapping.get(m, m)


def _fmt_book(raw: object) -> str:
    key = str(raw or "").strip().lower()
    if not key or key == "nan":
        return "Sportsbook"
    return BOOK_DISPLAY.get(key, key.replace("_", " ").title())


def _fmt_odds(val: object) -> str:
    try:
        num = int(round(float(val)))
        return f"+{num}" if num > 0 else str(num)
    except (ValueError, TypeError):
        return str(val or "N/A")


def _fmt_num(val: object, digits: int = 1, signed: bool = False) -> str:
    try:
        num = float(val)
        if pd.isna(num):
            return "N/A"
        return f"{num:+.{digits}f}" if signed else f"{num:.{digits}f}"
    except (ValueError, TypeError):
        return "N/A"


def _fmt_pct(val: object, already_percent: bool = False, signed: bool = False, digits: int = 1) -> str:
    try:
        num = float(val)
        if pd.isna(num):
            return "N/A"
        pct = num if already_percent else num * 100.0
        return f"{pct:+.{digits}f}%" if signed else f"{pct:.{digits}f}%"
    except (ValueError, TypeError):
        return "N/A"


def _short_matchup(matchup: object) -> str:
    txt = str(matchup or "").strip()
    if "@" not in txt:
        return txt.title() if txt else "Today's Game"
    parts = [p.strip() for p in txt.split("@", 1)]
    away_nick = parts[0].split()[-1].title() if parts[0] else ""
    home_nick = parts[1].split()[-1].title() if parts[1] else ""
    return f"{away_nick} @ {home_nick}"


def _short_player_last(name: object) -> str:
    parts = str(name or "").strip().split()
    return parts[-1].title() if parts else "the Parlay Core leg"


def _explain_triggers_plain(raw_trig: object) -> str:
    txt = str(raw_trig or "BASE").strip()
    if not txt or txt == "BASE":
        return "No injury or trap flags"
    parts = [p.strip() for p in txt.split("|") if p.strip() and p.strip() != "BASE"]
    friendly: list[str] = []
    for p in parts:
        if p == "MKT_SHOCK_TRAP":
            friendly.append("market shock warning")
        elif p == "B2B":
            friendly.append("back-to-back fatigue")
        elif p.startswith("STAR_VAC"):
            friendly.append("star teammate out (usage boost)")
        elif p.startswith("MIN_CAP"):
            friendly.append(f"minutes cap ({p})")
        elif p.startswith("GTD"):
            friendly.append("questionable/GTD injury status")
        else:
            friendly.append(p)
    return "Flags: " + ", ".join(friendly) if friendly else "No injury or trap flags"


def _parse_volume_phrase(key_driver: object, market: str) -> str:
    """Converts Key_Driver tokens like 'FGA10=15.0 | PM=0.55' into readable volume context."""
    txt = str(key_driver or "").strip()
    if not txt or txt.lower() == "nan":
        return ""
    if market == "PTS":
        m = re.search(r"FGA10=([0-9.]+)", txt)
        if m:
            fga = float(m.group(1))
            tag = "heavy volume" if fga >= 14.0 else "steady volume"
            return f" on {tag} ({fga:.1f} shots/game)"
    elif market == "FG3M":
        m = re.search(r"3PA10=([0-9.]+)", txt)
        if m:
            return f" ({float(m.group(1)):.1f} 3PT attempts/game)"
    elif market == "REB":
        m = re.search(r"REBSh=([0-9.]+%)", txt)
        if m:
            return f" ({m.group(1)} team rebound share)"
    elif market == "AST":
        m = re.search(r"ASTSh=([0-9.]+%)", txt)
        if m:
            return f" ({m.group(1)} team assist share)"
    return ""


def _describe_recent_form(
    l5_val: float | None,
    l10_val: float | None,
    line_val: float | None,
    side: str,
    market: str,
    book_name: str,
    odds_str: str,
) -> str:
    """Translates L5/L10 rolling averages into natural-language momentum."""
    if l5_val is None or pd.isna(l5_val) or l10_val is None or pd.isna(l10_val):
        return ""
    unit = MARKET_UNITS.get(market, "stat")
    delta = l5_val - l10_val
    step_thr = 0.8 if market == "PTS" else 0.4

    if side == "OVER":
        if line_val is not None and pd.notna(line_val) and l5_val >= line_val and l10_val >= line_val:
            if delta >= step_thr:
                return f"Trending up: averaging {l5_val:.1f} {unit}/g last 5 ({l10_val:.1f} last 10), clearing this line in both spans."
            return f"Consistently clearing this number: {l5_val:.1f} {unit}/g last 5 ({l10_val:.1f} last 10)."
        if delta <= -step_thr:
            return f"Cooling off ({l5_val:.1f} {unit}/g last 5 vs. {l10_val:.1f} last 10) -- bounce-back play backed by {book_name}'s {odds_str} price."
        if delta >= step_thr:
            return f"Trending up: {l5_val:.1f} {unit}/g last 5 ({l10_val:.1f} last 10)."
        return f"Recent form: {l5_val:.1f} {unit}/g last 5 ({l10_val:.1f} last 10)."

    if line_val is not None and pd.notna(line_val) and l5_val <= line_val and l10_val <= line_val:
        if delta <= -step_thr:
            return f"Trending down: {l5_val:.1f} {unit}/g last 5 ({l10_val:.1f} last 10), staying under in both spans."
        return f"Consistently below this number: {l5_val:.1f} {unit}/g last 5 ({l10_val:.1f} last 10)."
    if delta >= step_thr:
        return f"Running hot recently ({l5_val:.1f} {unit}/g last 5 vs. {l10_val:.1f} last 10) -- regression play."
    return f"Recent form: {l5_val:.1f} {unit}/g last 5 ({l10_val:.1f} last 10)."


def _diagnose_watchlist_reason(row: pd.Series) -> str:
    """Translates engine gate filters into a clear, plain-English explanation of why we passed."""
    reasons: list[str] = []
    mkt = _norm_mkt(row.get("Market"))
    side = str(row.get("Side", "")).upper().strip()
    trig = str(row.get("Triggers", "BASE"))
    mod_p = pd.to_numeric(row.get("Model_Prob_%"), errors="coerce")
    prior_p = pd.to_numeric(row.get("Prior_Prob_%"), errors="coerce")
    nv_p = pd.to_numeric(row.get("NoVig_Prob_%"), errors="coerce")
    raw_p = pd.to_numeric(row.get("Raw_Model_Prob_%"), errors="coerce")
    ev_edge = pd.to_numeric(row.get("EV_Edge"), errors="coerce")
    ev_ret = pd.to_numeric(row.get("EV_Return"), errors="coerce")
    alpha = pd.to_numeric(row.get("Alpha_Edge"), errors="coerce")

    if mkt == "AST" and side == "UNDER":
        reasons.append("Assist Unders are paused by safety policy")
    if "MKT_SHOCK_TRAP" in trig:
        reasons.append("triggered a Market Shock Trap warning")
    if "GTD" in trig:
        reasons.append("injury/GTD uncertainty")
    if pd.notna(mod_p) and mod_p > 62.0:
        reasons.append(f"too much juice ({_fmt_odds(row.get('Odds'))}, above 62% win-prob cap)")
    elif pd.notna(mod_p) and mod_p < 48.0:
        reasons.append(f"win chance ({mod_p:.1f}%) is below the 48% safety floor")
    if pd.notna(alpha) and alpha < 0.0:
        reasons.append("no model edge over sharp consensus")
    if side == "UNDER" and pd.notna(prior_p) and pd.notna(nv_p) and min(prior_p, nv_p) < 50.0:
        reasons.append(f"sharp books still lean Over ({prior_p:.1f}% Under prior)")
    if pd.notna(raw_p) and raw_p < 52.0:
        reasons.append(f"raw model signal ({raw_p:.1f}%) is too weak")

    req_edge = (0.025 if side == "OVER" else 0.030) + (0.010 if "B2B" in trig else 0.0)
    if pd.notna(ev_ret) and ev_ret < 0.020:
        reasons.append(f"expected profit ({ev_ret * 100:+.1f}%) is below the +2.0% minimum")
    elif pd.notna(ev_edge) and ev_edge < req_edge:
        reasons.append(f"edge ({ev_edge * 100:+.1f}%) is below the {req_edge * 100:.1f}% minimum")

    if not reasons:
        reasons.append("held back by role, teammate-out, or 2-way market safety checks")

    text = " and ".join(reasons[:2])
    return text[0].upper() + text[1:] + "."


def _summarize_market_status(mkt: str, grp: pd.DataFrame) -> str:
    """Produces a plain-English 1-line summary for each of the 4 prop markets."""
    label = MARKET_NAMES.get(mkt, mkt)
    n_tot = len(grp)
    if n_tot == 0:
        return f"**{label} (0 lines):** No lines posted on today's board."

    buys = grp[grp["Action"].astype(str).str.startswith("BUY")]
    n_buy = len(buys)
    n_pos = int((pd.to_numeric(grp.get("EV_Return"), errors="coerce") > 0).sum())

    if n_buy > 0:
        play_word = "Play" if n_buy == 1 else "Plays"
        return f"**{label} ({n_tot} checked):** **{n_buy} {play_word}** qualified ({n_pos} positive-value lines found)."

    top = grp.sort_values(by=["EV_Return", "Raw_Model_Prob_%"], ascending=[False, False]).iloc[0]
    top_mod_p = pd.to_numeric(top.get("Model_Prob_%"), errors="coerce")
    top_prior_p = pd.to_numeric(top.get("Prior_Prob_%"), errors="coerce")
    top_ret = pd.to_numeric(top.get("EV_Return"), errors="coerce")
    if mkt == "AST" and str(top.get("Side", "")).upper() == "UNDER":
        reason = "Assist Unders are currently paused for safety"
    elif pd.notna(top_mod_p) and float(top_mod_p) > 62.0:
        reason = f"best lean carried heavy {_fmt_odds(top.get('Odds'))} juice"
    elif str(top.get("Side", "")).upper() == "UNDER" and pd.notna(top_prior_p) and float(top_prior_p) < 50.0:
        reason = "sharp market disagreed on our top Unders"
    elif pd.notna(top_ret) and float(top_ret) < 0.02:
        reason = "projected profit margins were too thin (< +2.0% ROI)"
    else:
        reason = "no lines cleared every safety gate"
    return f"**{label} ({n_tot} checked):** 0 Plays -- {reason}."


def _read_csv_safe(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        return None


def _chunk_lines_to_fields(base_name: str, lines: list[str], max_chars: int = 980) -> list[dict]:
    """Splits lines across Discord embed fields (each <= 1024 chars) so nothing gets cut off."""
    chunks: list[list[str]] = []
    cur: list[str] = []
    cur_len = 0
    for ln in lines:
        ln_safe = ln if len(ln) <= max_chars else (ln[: max_chars - 16].rstrip() + "\n_...truncated_")
        add_len = len(ln_safe) + (1 if cur else 0)
        if cur and cur_len + add_len > max_chars:
            chunks.append(cur)
            cur = [ln_safe]
            cur_len = len(ln_safe)
        else:
            cur.append(ln_safe)
            cur_len += add_len
    if cur:
        chunks.append(cur)

    fields: list[dict] = []
    for idx, ch in enumerate(chunks, start=1):
        fname = base_name if len(chunks) == 1 else f"{base_name} ({idx}/{len(chunks)})"
        fields.append({"name": fname[:256], "value": "\n".join(ch)[:1024], "inline": False})
    return fields


def _embed_char_count(embed: dict) -> int:
    total = (
        len(str(embed.get("title", "")))
        + len(str(embed.get("description", "")))
        + len(str((embed.get("footer") or {}).get("text", "")))
    )
    for f in embed.get("fields") or []:
        total += len(str(f.get("name", ""))) + len(str(f.get("value", "")))
    return total


def _enforce_message_embed_budget(embeds: list[dict], max_total: int = 5850) -> list[dict]:
    """Ensures combined character count across all embeds in a single Discord message stays <= 6000."""
    out = [dict(e, fields=list(e.get("fields") or [])[:25]) for e in embeds]
    while sum(_embed_char_count(e) for e in out) > max_total:
        trimmed = False
        for emb in reversed(out):
            if len(emb["fields"]) > 1:
                emb["fields"].pop()
                trimmed = True
                break
        if not trimmed:
            break
    return out


def _load_enriched_slate(slate_date: str) -> pd.DataFrame | None:
    """Loads APEX_SLATE_<DATE>.csv and joins DECISION_BOARD and RESILIENT_LEGS context."""
    slate_df = _read_csv_safe(SIM_DIR / f"APEX_SLATE_{slate_date}.csv")
    if slate_df is None or slate_df.empty:
        return slate_df

    df = slate_df.copy()
    df["Market"] = df["Market"].apply(_norm_mkt)
    df["_k"] = df.apply(
        lambda r: (_skey(r.get("Player")), _norm_mkt(r.get("Market")), str(r.get("Side", "")).upper().strip()),
        axis=1,
    )

    dec_df = _read_csv_safe(SIM_DIR / f"DECISION_BOARD_{slate_date}.csv")
    if dec_df is not None and not dec_df.empty:
        dec_df = dec_df.copy()
        dec_df["_k"] = dec_df.apply(
            lambda r: (_skey(r.get("Player")), _norm_mkt(r.get("Market")), str(r.get("Side", "")).upper().strip()),
            axis=1,
        )
        keep_dec = [
            c
            for c in ["_k", "Conviction", "L5", "L10", "Opp_Allow", "Q1Foul%", "Key_Driver"]
            if c in dec_df.columns
        ]
        df = df.merge(dec_df[keep_dec].drop_duplicates("_k"), on="_k", how="left")

    res_df = _read_csv_safe(SIM_DIR / f"RESILIENT_LEGS_{slate_date}.csv")
    if res_df is not None and not res_df.empty:
        res_df = res_df.copy()
        res_df["_k"] = res_df.apply(
            lambda r: (_skey(r.get("Player")), _norm_mkt(r.get("Market")), str(r.get("Side", "")).upper().strip()),
            axis=1,
        )
        keep_res = [c for c in ["_k", "Grade", "Min_P%", "Worst_Regime"] if c in res_df.columns]
        df = df.merge(res_df[keep_res].drop_duplicates("_k"), on="_k", how="left")

    return df


def build_market_embed(slate_date: str, max_offers: int = 10, total_parts: int = 2) -> dict:
    """Message 1: Plain-English 4-market best value board + playable sportsbook BUY offers."""
    ts_iso = datetime.now(NY_TZ).isoformat()
    enriched = _load_enriched_slate(slate_date)
    book_offers_df = _read_csv_safe(SIM_DIR / f"BOOK_OFFERS_{slate_date}.csv")
    part_prefix = f"[1/{total_parts}]"

    if (enriched is None or enriched.empty) and (book_offers_df is None or book_offers_df.empty):
        return {
            "title": f"{part_prefix} NBA Logic Engine | Market & Odds Board ({slate_date})",
            "description": f"**Status:** No market odds or slate files found for {slate_date}.",
            "color": 0xE67E22,
            "timestamp": ts_iso,
            "footer": {"text": f"nba_logic_engine | Market Data ({slate_date} America/New_York)"},
        }

    fields: list[dict] = []

    if enriched is not None and not enriched.empty:
        mkt_lines: list[str] = []
        for mkt in MARKETS_ORDER:
            sub = enriched[enriched["Market"] == mkt].sort_values(
                by=["EV_Return", "EV_Edge", "Model_Prob_%"], ascending=[False, False, False]
            )
            if sub.empty:
                mkt_lines.append(f"- **{MARKET_NAMES[mkt]}:** _No lines on board_")
                continue
            top = sub.iloc[0]
            status = "BUY" if str(top.get("Action", "")).startswith("BUY") else "WATCH"
            book_name = _fmt_book(top.get("Book"))
            ticket = f"`{mkt} {top.get('Side')} {top.get('Milestone')} ({_fmt_odds(top.get('Odds'))} @ {book_name})`"
            mkt_lines.append(
                f"- **[{status}] {top.get('Player')}** -- {ticket}\n"
                f"  Book Fair: **{_fmt_pct(top.get('NoVig_Prob_%'), True)}** vs Sharp Consensus: **{_fmt_pct(top.get('Prior_Prob_%'), True)}** "
                f"(Vig {_fmt_pct(top.get('Overround'), False)}, Est. ROI **{_fmt_pct(top.get('EV_Return'), False, True)}**)"
            )
        fields.extend(_chunk_lines_to_fields("Best Value Line by Market (PTS / REB / AST / FG3M)", mkt_lines))

    if book_offers_df is not None and not book_offers_df.empty:
        bo_sorted = book_offers_df.sort_values(by=["EV_Return", "Book"], ascending=[False, True]).head(max_offers)
        bo_lines: list[str] = []
        for idx, (_, r) in enumerate(bo_sorted.iterrows(), start=1):
            book_name = _fmt_book(r.get("Book"))
            ticket = f"`{r.get('Market')} {r.get('Side')} {r.get('Milestone')} ({_fmt_odds(r.get('Odds'))} @ {book_name})`"
            bo_lines.append(
                f"**{idx}. {r.get('Player')}** -- {ticket}\n"
                f"   Book Fair: **{_fmt_pct(r.get('NoVig_Prob_%'), True)}** | Line-Shop Edge: **{_fmt_pct(r.get('Shop_Edge'), False, True)}** | "
                f"Est. ROI: **{_fmt_pct(r.get('EV_Return'), False, True)}**"
            )
        fields.extend(_chunk_lines_to_fields(f"Playable Sportsbook BUY Offers ({len(book_offers_df)} total)", bo_lines))
    else:
        fields.append({
            "name": "Playable Sportsbook BUY Offers (0 total)",
            "value": "_No lines met all BUY pricing gates across playable sportsbooks._",
            "inline": False,
        })

    fields.append({
        "name": "How to Read Market Numbers",
        "value": (
            "**Book Fair:** Implied win% after removing house fee (Vig). "
            "**Sharp Consensus:** 10-book fair win%. "
            "**Line-Shop Edge:** Extra value from this book's price vs consensus. "
            "**Est. ROI:** Expected long-term profit per $100 bet."
        ),
        "inline": False,
    })

    embed = {
        "title": f"{part_prefix} NBA Logic Engine | Market & Odds Board ({slate_date})",
        "description": "Best sportsbook pricing across all 4 prop markets compared against no-vig sharp consensus.",
        "color": 0x3498DB,
        "fields": fields,
        "timestamp": ts_iso,
        "footer": {"text": f"nba_logic_engine | Market Data ({slate_date} America/New_York)"},
    }
    return _enforce_message_embed_budget([embed])[0]


def build_simulation_messages(
    slate_date: str,
    max_legs: int = 8,
    max_watch: int = 6,
    mention: str = "",
    split_threshold: int = AUTO_SPLIT_THRESHOLD,
) -> tuple[list[list[dict]], bool]:
    """
    Builds simulation embeds and auto-splits them into two separate Discord posts
    ([2/3] Recommended Plays and [3/3] Watchlist) whenever combined characters
    exceed split_threshold (default 5,500).
    """
    ts_iso = datetime.now(NY_TZ).isoformat()
    enriched = _load_enriched_slate(slate_date)
    parlay_df = _read_csv_safe(SIM_DIR / f"PARLAY_EV_SELECTIONS_{slate_date}.csv")

    if enriched is None or enriched.empty:
        return [[{
            "title": f"[2/2] Today's Recommended Plays ({slate_date})",
            "description": f"**Status:** Missing or empty `APEX_SLATE_{slate_date}.csv`.",
            "color": 0xE67E22,
            "timestamp": ts_iso,
            "footer": {"text": f"nba_logic_engine | Two-Stage Quantile Simulation ({slate_date})"},
        }]], False

    parlay_keys: set[tuple[str, str, str]] = set()
    parlay_by_matchup: dict[str, str] = {}
    if parlay_df is not None and not parlay_df.empty:
        for _, pr in parlay_df.iterrows():
            key_t = (_skey(pr.get("Player")), _norm_mkt(pr.get("Market")), str(pr.get("Side", "")).upper().strip())
            parlay_keys.add(key_t)
            m_str = str(pr.get("Matchup", "")).strip().upper()
            if m_str and m_str not in parlay_by_matchup:
                parlay_by_matchup[m_str] = _short_player_last(pr.get("Player"))

    buys = enriched[enriched["Action"].astype(str).str.startswith("BUY")].sort_values(
        by=["EV_Return", "Model_Prob_%"], ascending=[False, False]
    )
    passes = enriched[~enriched["Action"].astype(str).str.startswith("BUY")].copy()
    n_games = int(enriched["Matchup"].nunique()) if "Matchup" in enriched.columns else 0

    # --- EMBED A (Green / Gray): Today's Recommended Plays ---
    buy_desc_lines: list[str] = []
    if mention.strip():
        buy_desc_lines.append(mention.strip())
    buy_desc_lines.append(
        f"Scanned **{len(enriched)}** player props across **{n_games}** games (Points, Rebounds, Assists, 3PT). "
        f"**{len(buys)}** passed every safety check today."
    )

    buy_fields: list[dict] = []
    if buys.empty:
        buy_color = 0x95A5A6
        buy_fields.append({
            "name": "No Qualified BUY Plays Today",
            "value": (
                "Zero props passed all calibration, sharp-market agreement, and +2.0% ROI checks. "
                "See the Watchlist below for why our strongest leans were held back."
            ),
            "inline": False,
        })
    else:
        buy_color = 0x2ECC71
        buy_fields.append({
            "name": "How to Play Today",
            "value": (
                "- **Parlay Core:** #1 pick from a game (use to build multi-game parlays).\n"
                "- **Straight Buy:** Passed every safety check; play as a single (avoid stacking same-game picks unless building an SGP)."
            ),
            "inline": False,
        })

        for idx, (_, r) in enumerate(buys.head(max_legs).iterrows(), start=1):
            mkt = _norm_mkt(r.get("Market"))
            unit = MARKET_UNITS.get(mkt, "stat")
            side = str(r.get("Side", "")).upper().strip()
            book_name = _fmt_book(r.get("Book"))
            odds_str = _fmt_odds(r.get("Odds"))
            short_game = _short_matchup(r.get("Matchup"))
            is_core = r["_k"] in parlay_keys

            if is_core:
                header_tag = f"PARLAY CORE (Top pick in {short_game})"
                action_note = ""
            else:
                core_last = parlay_by_matchup.get(str(r.get("Matchup", "")).strip().upper(), "")
                if core_last:
                    header_tag = f"STRAIGHT BUY (Single bet -- same game as {core_last})"
                    action_note = f" -- Avoid stacking with {core_last} unless building an SGP."
                else:
                    header_tag = f"STRAIGHT BUY (Single bet in {short_game})"
                    action_note = ""

            proj = pd.to_numeric(r.get("Expected_Target"), errors="coerce")
            line = pd.to_numeric(r.get("Milestone"), errors="coerce")
            min_hat = pd.to_numeric(r.get("MIN_HAT"), errors="coerce")
            l5_val = pd.to_numeric(r.get("L5"), errors="coerce")
            l10_val = pd.to_numeric(r.get("L10"), errors="coerce")
            opp = str(r.get("Opp", "")).strip().upper()
            opp_allow = pd.to_numeric(r.get("Opp_Allow"), errors="coerce")

            if pd.notna(proj) and pd.notna(line):
                proj_disp = round(float(proj), 1)
                line_disp = round(float(line), 1)
                diff = (proj_disp - line_disp) if side == "OVER" else (line_disp - proj_disp)
                direction = "above" if side == "OVER" else "below"
                cushion_phrase = f"Projected for **{proj_disp:.1f} {unit}** ({diff:+.1f} {direction} the line)"
            else:
                cushion_phrase = f"Projected for **{_fmt_num(proj)} {unit}**"

            min_phrase = f" in ~{min_hat:.0f} min" if pd.notna(min_hat) else ""
            vol_phrase = _parse_volume_phrase(r.get("Key_Driver"), mkt)
            if opp and pd.notna(opp_allow) and mkt == "PTS":
                opp_phrase = f" vs. {opp} (allowing {opp_allow:.1f} pts/g)"
            elif opp:
                opp_phrase = f" vs. {opp}"
            else:
                opp_phrase = ""

            form_sentence = _describe_recent_form(
                float(l5_val) if pd.notna(l5_val) else None,
                float(l10_val) if pd.notna(l10_val) else None,
                float(line) if pd.notna(line) else None,
                side,
                mkt,
                book_name,
                odds_str,
            )
            why_line = f"{cushion_phrase}{min_phrase}{opp_phrase}{vol_phrase}."
            if form_sentence:
                why_line = f"{why_line} {form_sentence}"

            mod_p = pd.to_numeric(r.get("Model_Prob_%"), errors="coerce")
            nv_p = pd.to_numeric(r.get("NoVig_Prob_%"), errors="coerce")
            edge_v = pd.to_numeric(r.get("EV_Edge"), errors="coerce")
            ret_v = pd.to_numeric(r.get("EV_Return"), errors="coerce")
            profit_100 = f"${ret_v * 100:.2f}" if pd.notna(ret_v) else "N/A"
            win_line = (
                f"Model gives a **{_fmt_pct(mod_p, True)}** win chance vs. {book_name}'s **{_fmt_pct(nv_p, True)}** fair odds "
                f"(**{_fmt_pct(edge_v, False, True)} edge**, **{_fmt_pct(ret_v, False, True)} expected ROI**, ~{profit_100} long-term profit per $100 bet)."
            )

            grade = str(r.get("Grade", "")).strip()
            min_p = pd.to_numeric(r.get("Min_P%"), errors="coerce")
            worst_raw = str(r.get("Worst_Regime", "")).strip()
            worst_friendly = (
                REGIME_LABELS.get(worst_raw, worst_raw.replace("_", " ").lower())
                if worst_raw and worst_raw.lower() != "nan"
                else ""
            )
            if grade and grade.lower() != "nan" and pd.notna(min_p):
                risk_part = f"Confidence **Grade {grade}** (stays **{min_p:.1f}%+** even in bad game scripts"
                if worst_friendly:
                    risk_part += f"; main risk: {worst_friendly})"
                else:
                    risk_part += ")"
            else:
                risk_part = "Stress test: N/A"

            kelly_v = pd.to_numeric(r.get("Kelly_025x"), errors="coerce")
            if pd.notna(kelly_v) and kelly_v > 0:
                kelly_pct = kelly_v * 100.0
                per_1k = kelly_v * 1000.0
                size_label = "Small bet" if kelly_pct < 1.0 else "Standard bet"
                stake_part = f"{size_label} (~{kelly_pct:.1f}% bankroll, or **${per_1k:.2f} per $1,000**)"
            else:
                stake_part = "Quarter-Kelly size: N/A"

            flags_part = _explain_triggers_plain(r.get("Triggers"))
            ticket = f"`{mkt} {side} {r.get('Milestone')} ({odds_str} @ {book_name})`"

            card_val = (
                f"{ticket}{action_note}\n"
                f"**Why We Like It:** {why_line}\n"
                f"**Win Chance & Value:** {win_line}\n"
                f"**Risk & Bet Size:** {risk_part}. {flags_part}. {stake_part}."
            )
            buy_fields.append({
                "name": f"{idx}. {r.get('Player')} -- {header_tag}"[:256],
                "value": card_val[:1024],
                "inline": False,
            })

    buy_embed = {
        "title": f"[2/2] Today's Recommended Plays ({slate_date})",
        "description": "\n".join(buy_desc_lines),
        "color": buy_color,
        "fields": buy_fields,
        "footer": {"text": f"nba_logic_engine | Actionable BUY Brief ({slate_date} America/New_York)"},
    }

    # --- EMBED B (Amber): 4-Market Scan & Watchlist (Why We Passed) ---
    status_lines = [_summarize_market_status(mkt, enriched[enriched["Market"] == mkt]) for mkt in MARKETS_ORDER]
    watch_fields: list[dict] = [{
        "name": f"4-Market Status ({len(enriched)} Total Props Checked)",
        "value": "\n".join(status_lines)[:1024],
        "inline": False,
    }]

    if not passes.empty:
        passes["_raw"] = pd.to_numeric(passes.get("Raw_Model_Prob_%"), errors="coerce").fillna(0.0)
        passes["_ret"] = pd.to_numeric(passes.get("EV_Return"), errors="coerce").fillna(-1.0)
        passes["_conv"] = pd.to_numeric(passes.get("Conviction"), errors="coerce").fillna(0.0)
        passes["_hi"] = (passes["_raw"] >= 58.0).astype(int)

        watch_rows: list[pd.Series] = []
        seen_w: set[tuple[str, str, str]] = set()

        # Guarantee 1 strongest lean from each of the 4 markets
        for mkt in MARKETS_ORDER:
            sub = passes[passes["Market"] == mkt].sort_values(
                by=["_hi", "_ret", "_conv"], ascending=[False, False, False]
            )
            if not sub.empty:
                pick = sub.iloc[0]
                if pick["_k"] not in seen_w:
                    watch_rows.append(pick)
                    seen_w.add(pick["_k"])

        # Add highest-conviction remaining leans across any market
        extra_sub = passes[passes["_raw"] >= 60.0].sort_values(by=["_ret", "_conv"], ascending=[False, False])
        for _, er in extra_sub.iterrows():
            if len(watch_rows) >= max(4, max_watch):
                break
            if er["_k"] not in seen_w:
                watch_rows.append(er)
                seen_w.add(er["_k"])

        if watch_rows:
            watch_lines: list[str] = []
            for wr in watch_rows:
                mkt = _norm_mkt(wr.get("Market"))
                unit = MARKET_UNITS.get(mkt, "stat")
                book_name = _fmt_book(wr.get("Book"))
                ticket = f"`{mkt} {wr.get('Side')} {wr.get('Milestone')} ({_fmt_odds(wr.get('Odds'))} @ {book_name})`"
                l5_w = _fmt_num(wr.get("L5"))
                l10_w = _fmt_num(wr.get("L10"))
                form_w = f" (avg {l5_w} last 5, {l10_w} last 10)" if l5_w != "N/A" else ""
                why = _diagnose_watchlist_reason(wr)
                watch_lines.append(
                    f"- **{wr.get('Player')}** -- {ticket}\n"
                    f"  Projected **{_fmt_num(wr.get('Expected_Target'))} {unit}**{form_w}. "
                    f"Model win chance: **{_fmt_pct(wr.get('Model_Prob_%'), True)}**.\n"
                    f"  **Why we passed:** {why}"
                )
            watch_fields.extend(
                _chunk_lines_to_fields("Top Watchlist Leans (Held Back by Safety Rules -- Do Not Force)", watch_lines)
            )

    watchlist_embed = {
        "title": f"4-Market Scan & Watchlist -- Why We Passed ({slate_date})",
        "description": "Every market (Points, Rebounds, Assists, 3PT) is evaluated daily. Lines below had strong model leans but tripped a safety guardrail.",
        "color": 0xF39C12,
        "fields": watch_fields,
        "timestamp": ts_iso,
        "footer": {"text": f"nba_logic_engine | Two-Stage Quantile Simulation ({slate_date} America/New_York)"},
    }

    combined_chars = _embed_char_count(buy_embed) + _embed_char_count(watchlist_embed)
    if combined_chars > split_threshold:
        buy_embed["title"] = f"[2/3] Today's Recommended Plays ({slate_date})"
        buy_embed["timestamp"] = ts_iso
        watchlist_embed["title"] = f"[3/3] 4-Market Scan & Watchlist -- Why We Passed ({slate_date})"
        return [
            _enforce_message_embed_budget([buy_embed]),
            _enforce_message_embed_budget([watchlist_embed]),
        ], True

    return [_enforce_message_embed_budget([buy_embed, watchlist_embed])], False


def fetch_recent_messages(token: str, channel_id: str, limit: int = 20) -> list[dict]:
    """Reads recent messages from DISCORD_CHANNEL_ID via Discord REST API v10."""
    url = f"{DISCORD_API_BASE}/channels/{channel_id}/messages"
    headers = {
        "Authorization": f"Bot {token}",
        "User-Agent": USER_AGENT,
    }
    resp = requests.get(url, headers=headers, params={"limit": max(1, min(100, limit))}, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, list) else []


def has_duplicate_title(messages: list[dict], expected_title: str) -> bool:
    """Checks whether an embed with expected_title already exists in recent channel history."""
    for msg in messages:
        for emb in msg.get("embeds") or []:
            if str(emb.get("title") or "").strip() == expected_title.strip():
                return True
    return False


def send_embeds_message(token: str, channel_id: str, embeds: list[dict]) -> dict:
    """Posts a Discord message containing one or more stacked embeds via REST API v10."""
    url = f"{DISCORD_API_BASE}/channels/{channel_id}/messages"
    headers = {
        "Authorization": f"Bot {token}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }
    resp = requests.post(url, headers=headers, json={"embeds": embeds}, timeout=15)
    resp.raise_for_status()
    return resp.json()


def main() -> int:
    load_env_file()

    parser = argparse.ArgumentParser(description="Post user-friendly Market & Simulation briefings to Discord.")
    parser.add_argument("--date", type=str, default="", help="Target slate date (YYYY-MM-DD in America/New_York).")
    parser.add_argument("--mode", choices=["both", "market", "sim"], default="both", help="Which message(s) to send.")
    parser.add_argument("--max-legs", type=int, default=8, help="Max BUY picks / offers per embed (default: 8).")
    parser.add_argument("--max-watch", type=int, default=6, help="Max Watchlist picks across all 4 markets (default: 6).")
    parser.add_argument(
        "--split-threshold",
        type=int,
        default=AUTO_SPLIT_THRESHOLD,
        help=f"Auto-split Simulation + Watchlist into 2 posts when combined chars exceed this limit (default: {AUTO_SPLIT_THRESHOLD}).",
    )
    parser.add_argument("--mention", type=str, default="", help="Optional role/user mention on Simulation message.")
    parser.add_argument("--dedupe", action="store_true", help="Skip posting a message if its primary embed title already exists.")
    parser.add_argument("--dry-run", action="store_true", help="Preview built embeds without calling Discord.")
    args = parser.parse_args()

    slate_date = args.date.strip() or datetime.now(NY_TZ).strftime("%Y-%m-%d")
    token = os.getenv("DISCORD_BOT_TOKEN", "").strip()
    channel_id = os.getenv("DISCORD_CHANNEL_ID", "").strip()

    sim_messages: list[list[dict]] = []
    did_split = False
    if args.mode in ("both", "sim"):
        sim_messages, did_split = build_simulation_messages(
            slate_date,
            max_legs=args.max_legs,
            max_watch=args.max_watch,
            mention=args.mention,
            split_threshold=args.split_threshold,
        )

    messages_to_send: list[list[dict]] = []
    if args.mode in ("both", "market"):
        total_parts = 3 if did_split else 2
        messages_to_send.append([build_market_embed(slate_date, max_offers=args.max_legs, total_parts=total_parts)])
    if args.mode in ("both", "sim"):
        messages_to_send.extend(sim_messages)

    if args.dry_run:
        if did_split:
            print(f"[*] Heavy-slate auto-split active (> {args.split_threshold} chars): sending Recommended Plays and Watchlist as separate posts.")
        for m_idx, emb_list in enumerate(messages_to_send, start=1):
            total_chars = sum(_embed_char_count(e) for e in emb_list)
            print(
                f"\n================ [DRY-RUN MESSAGE {m_idx}/{len(messages_to_send)} | "
                f"{len(emb_list)} embed(s) | {total_chars} chars] ================"
            )
            for e_idx, emb in enumerate(emb_list, start=1):
                print(f"\n--- Embed {e_idx}: {emb['title']} (color={hex(emb['color'])}) ---")
                print(emb["description"])
                for f in emb.get("fields") or []:
                    print(f"\n[{f['name']}]\n{f['value']}")
                if emb.get("footer"):
                    print(f"\nFooter: {emb['footer']['text']}")
        return 0

    if not token:
        print("[-] Missing DISCORD_BOT_TOKEN in environment or .env", file=sys.stderr)
        return 1
    if not channel_id:
        print("[-] Missing DISCORD_CHANNEL_ID in environment or .env", file=sys.stderr)
        return 1

    recent_messages: list[dict] = []
    if args.dedupe:
        try:
            recent_messages = fetch_recent_messages(token, channel_id, limit=20)
        except requests.HTTPError as exc:
            print(f"[!] Warning: channel read failed during dedupe ({exc}); proceeding to send.", file=sys.stderr)

    for idx, emb_list in enumerate(messages_to_send):
        primary_title = emb_list[0]["title"]
        if args.dedupe and has_duplicate_title(recent_messages, primary_title):
            print(f"[*] Duplicate guard: '{primary_title}' already posted in channel {channel_id}; skipping.")
            continue
        try:
            posted = send_embeds_message(token, channel_id, emb_list)
            print(
                f"[+] Posted '{primary_title}' ({len(emb_list)} embed(s)) -> "
                f"channel {channel_id} (message_id={posted.get('id')})"
            )
            if idx + 1 < len(messages_to_send):
                time.sleep(0.6)
        except requests.HTTPError as exc:
            body = exc.response.text if exc.response is not None else ""
            print(f"[-] Discord API error on '{primary_title}' ({exc}): {body}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())