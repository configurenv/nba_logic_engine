#!/usr/bin/env python3
"""
NBA LOGIC ENGINE -- 4-MARKET BOOK-SPECIFIC FINAL VERDICT & DIAGNOSTIC BOARD (V2.0)
Zero external API calls. Evaluates every 2-way line on --book using that book's OWN
power no-vig probability against calibrated 10-book consensus probabilities in APEX_SLATE.
Outputs:
  1. 4-Market Coverage & Gate Breakdown (PTS, REB, AST, FG3M)
  2. Best Available Play Per Market (ensuring visibility across all 4 stats)
  3. Actionable Final Verdict Board (PLAY STRAIGHT vs LEAN / MONITOR)
  4. Executable Same-Book Cross-Game 2-Leg Combinations
"""
import argparse
from itertools import combinations
import re
import sys
import unicodedata
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from Scripts.run_daily_apex_ev import american_to_decimal, compute_novig_probs

SIM_DIR = BASE_DIR / "Logs" / "Simulations"
INTEL_PATH = BASE_DIR / "Logs" / "QUANTUM_STABILIZED_INTEL.csv"
MANUAL_PATH = BASE_DIR / "Prop Master" / "manual_prop_master_backup.csv"
PLAYABLE_PATH = BASE_DIR / "Prop Master" / "playable_book_board.csv"

MKT_MAP = {
    "POINTS": "PTS", "PTS": "PTS", "PLAYER_POINTS": "PTS", "POINTS O/U": "PTS",
    "REBOUNDS": "REB", "REB": "REB", "PLAYER_REBOUNDS": "REB", "REBOUNDS O/U": "REB",
    "ASSISTS": "AST", "AST": "AST", "PLAYER_ASSISTS": "AST", "ASSISTS O/U": "AST",
    "THREES": "FG3M", "3PT FG": "FG3M", "3PT_FG": "FG3M", "3PT FG O/U": "FG3M", "FG3M": "FG3M", "PLAYER_THREES": "FG3M",
}


def skey(val) -> str:
    if pd.isna(val):
        return ""
    s = unicodedata.normalize("NFKD", str(val)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Z0-9]+", "", s.upper())


def dec_to_am(d: float) -> int:
    return round((d - 1.0) * 100) if d >= 2.0 else round(-100.0 / (d - 1.0))


def load_book_offers(slate_date: str, book: str) -> pd.DataFrame:
    rows = []
    if book == "williamhill_us" and MANUAL_PATH.exists():
        m = pd.read_csv(MANUAL_PATH, encoding="utf-8-sig")
        m = m[m["Game_Date"].astype(str).str.strip() == slate_date]
        for _, r in m.iterrows():
            mkt = MKT_MAP.get(str(r.get("Prop Type", "")).upper().strip())
            if not mkt or pd.isna(r.get("BetMGM_Milestone")):
                continue
            rows.append({
                "P_KEY": skey(r["Player"]),
                "Market": mkt,
                "Book_Line": float(r["BetMGM_Milestone"]),
                "Over_Odds": pd.to_numeric(r.get("BetMGM_Odds"), errors="coerce"),
                "Under_Odds": pd.to_numeric(r.get("BetMGM_Under_Odds"), errors="coerce"),
            })
    elif PLAYABLE_PATH.exists():
        p = pd.read_csv(PLAYABLE_PATH, encoding="utf-8-sig")
        p = p[(p["Game_Date"].astype(str).str.strip() == slate_date) & (p["Book"].astype(str).str.lower() == book)]
        for _, r in p.iterrows():
            mkt = MKT_MAP.get(str(r.get("Prop Type", "")).upper().strip())
            if not mkt or pd.isna(r.get("Milestone")):
                continue
            rows.append({
                "P_KEY": skey(r["Player"]),
                "Market": mkt,
                "Book_Line": float(r["Milestone"]),
                "Over_Odds": pd.to_numeric(r.get("Over_Odds"), errors="coerce"),
                "Under_Odds": pd.to_numeric(r.get("Under_Odds"), errors="coerce"),
            })
    return pd.DataFrame(rows).drop_duplicates(subset=["P_KEY", "Market"]) if rows else pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser(description="4-market book-specific final verdict & diagnostic report.")
    parser.add_argument("--date", required=True, help="Slate date YYYY-MM-DD")
    parser.add_argument("--book", default="williamhill_us", help="Target book (default: williamhill_us)")
    parser.add_argument("--haircut", type=float, default=0.02, help="Per-leg haircut (default: 0.02)")
    args = parser.parse_args()

    slate_path = SIM_DIR / f"APEX_SLATE_{args.date}.csv"
    if not slate_path.exists():
        print(f"[!] Missing {slate_path}")
        return

    slate = pd.read_csv(slate_path, encoding="utf-8-sig")
    slate["P_KEY"] = slate["Player"].apply(skey)
    intel_map: dict[str, dict] = {}
    if INTEL_PATH.exists():
        idf = pd.read_csv(INTEL_PATH, encoding="utf-8-sig")
        idf.columns = [str(c).strip().upper() for c in idf.columns]
        for _, ir in idf.iterrows():
            pk_i = skey(ir.get("PLAYER_NAME", ""))
            if pk_i:
                intel_map[pk_i] = {
                    "MIN_L5": pd.to_numeric(ir.get("MIN_L5"), errors="coerce"),
                    "FG3A_L10": pd.to_numeric(ir.get("FG3A_L10"), errors="coerce"),
                    "GP_LOGS": pd.to_numeric(ir.get("GP_LOGS"), errors="coerce"),
                }

    book_df = load_book_offers(args.date, args.book.lower())
    if book_df.empty:
        print(f"[!] No offers found for {args.book} on {args.date}.")
        return

    merged = slate.merge(book_df, on=["P_KEY", "Market"], how="inner")
    all_eval = []
    mkt_stats = {m: {"Total": 0, "Exact_2Way": 0, "Clean_Pool": 0, "Plays": 0, "Leans": 0, "Max_EV%": -99.0} for m in ["PTS", "REB", "AST", "FG3M"]}

    for _, r in merged.iterrows():
        mkt = str(r["Market"]).upper()
        if mkt not in mkt_stats:
            continue
        mkt_stats[mkt]["Total"] += 1
        if abs(float(r["Book_Line"]) - float(r["Milestone"])) > 1e-6:
            continue
        fair_o, fair_u, two_way = compute_novig_probs(r["Over_Odds"], r["Under_Odds"])
        if not two_way or fair_o is None or fair_u is None:
            continue
        mkt_stats[mkt]["Exact_2Way"] += 1

        side_s = str(r["Side"]).upper()
        p_mod_o = float(r["Model_Prob_%"]) / 100.0 if side_s == "OVER" else (1.0 - float(r["Model_Prob_%"]) / 100.0)
        p_raw_o = float(r.get("Raw_Model_Prob_%", r["Model_Prob_%"])) / 100.0 if side_s == "OVER" else (1.0 - float(r.get("Raw_Model_Prob_%", r["Model_Prob_%"])) / 100.0)
        p_pri_o = float(r.get("Prior_Prob_%", r["NoVig_Prob_%"])) / 100.0 if side_s == "OVER" else (1.0 - float(r.get("Prior_Prob_%", r["NoVig_Prob_%"])) / 100.0)
        trig = str(r.get("Triggers", "BASE"))
        iprof = intel_map.get(r["P_KEY"], {})
        min_l10 = float(r["MIN_L10"])
        min_l5 = float(iprof["MIN_L5"]) if pd.notna(iprof.get("MIN_L5")) else min_l10
        fg3a_l10 = float(iprof["FG3A_L10"]) if pd.notna(iprof.get("FG3A_L10")) else 0.0
        gp_logs = float(iprof["GP_LOGS"]) if pd.notna(iprof.get("GP_LOGS")) else 10.0
        min_floor_ok = max(min_l5, min_l10) >= 16.0
        role_ok = min_floor_ok and (gp_logs >= 5.0) and (
            (min_l10 >= 18.0) if mkt == "REB"
            else ((min_l10 >= 18.0 and fg3a_l10 >= 2.5) if mkt == "FG3M" else (float(r["USG_PCT"]) >= 0.15))
        )
        has_min_cap = "MIN_CAP(" in trig
        clean_base = ("GTD" not in trig) and ("MKT_SHOCK_TRAP" not in trig) and role_ok

        best_side_rec = None
        for side, p_mod, p_raw, p_pri, p_bk_nv, o_raw in [
            ("OVER", p_mod_o, p_raw_o, p_pri_o, fair_o, r["Over_Odds"]),
            ("UNDER", 1.0 - p_mod_o, 1.0 - p_raw_o, 1.0 - p_pri_o, fair_u, r["Under_Odds"]),
        ]:
            if mkt == "AST" and side == "UNDER" and not has_min_cap:
                continue
            odds = int(float(o_raw))
            dec = american_to_decimal(odds)
            ev = p_mod * dec - 1.0
            hc_ev = (p_mod - args.haircut) * dec - 1.0
            under_ok = (side != "UNDER") or (min(p_pri, p_bk_nv) >= 0.500) or has_min_cap
            if not (clean_base and under_ok and p_raw >= 0.55 and 0.48 <= p_mod <= 0.62):
                continue
            rec = {
                "Matchup": r["Matchup"], "Player": r["Player"], "Mkt": mkt, "Side": side,
                "Line": float(r["Book_Line"]), "Odds": odds, "Proj": round(float(r["Expected_Target"]), 2),
                "MIN_HAT": round(float(r["MIN_HAT"]), 1), "Raw_P%": round(p_raw * 100.0, 1),
                "Mod_P%": round(p_mod * 100.0, 2), "Bk_NV%": round(p_bk_nv * 100.0, 2),
                "EV%": round(ev * 100.0, 2), "HC2_EV%": round(hc_ev * 100.0, 2),
            }
            if best_side_rec is None or rec["EV%"] > best_side_rec["EV%"]:
                best_side_rec = rec

        if best_side_rec:
            mkt_stats[mkt]["Clean_Pool"] += 1
            mkt_stats[mkt]["Max_EV%"] = max(mkt_stats[mkt]["Max_EV%"], best_side_rec["EV%"])
            if best_side_rec["HC2_EV%"] > 0.0 and best_side_rec["EV%"] >= 2.0:
                best_side_rec["Verdict"] = "PLAY STRAIGHT"
                mkt_stats[mkt]["Plays"] += 1
            elif best_side_rec["EV%"] >= 0.5:
                best_side_rec["Verdict"] = "LEAN / MONITOR"
                mkt_stats[mkt]["Leans"] += 1
            else:
                best_side_rec["Verdict"] = "WATCH (VIG)"
            all_eval.append(best_side_rec)

    print("=" * 120)
    print(f"1. 4-MARKET COVERAGE & GATE AUDIT ({args.date} | Book: {args.book} | Own-Book Power No-Vig)")
    print("=" * 120)
    st_rows = [{"Market": m, **v, "Max_EV%": (v["Max_EV%"] if v["Max_EV%"] > -90 else None)} for m, v in mkt_stats.items()]
    print(pd.DataFrame(st_rows).to_string(index=False))

    if not all_eval:
        print("\n  [No clean 2-way lines cleared role & performance gates on this book.]")
        return

    df_all = pd.DataFrame(all_eval)
    cols = ["Verdict", "Mkt", "Matchup", "Player", "Side", "Line", "Odds", "Proj", "MIN_HAT", "Raw_P%", "Mod_P%", "Bk_NV%", "EV%", "HC2_EV%"]

    print("\n" + "=" * 120)
    print("2. BEST AVAILABLE CANDIDATE PER MARKET (PTS / REB / AST / FG3M)")
    print("=" * 120)
    best_per_mkt = df_all.sort_values(["HC2_EV%", "EV%"], ascending=[False, False]).drop_duplicates(subset=["Mkt"], keep="first")
    print(best_per_mkt[cols].to_string(index=False))

    df_v = df_all[df_all["Verdict"].isin(["PLAY STRAIGHT", "LEAN / MONITOR"])].sort_values(by=["HC2_EV%", "EV%"], ascending=[False, False])
    print("\n" + "=" * 120)
    print(f"3. ACTIONABLE FINAL VERDICT BOARD (Haircut: -{args.haircut:.1%})")
    print("=" * 120)
    if df_v.empty:
        print("  [No lines cleared >= +0.5% EV on this book.]")
        return
    print(df_v[cols].to_string(index=False))

    pool = df_v.drop_duplicates(subset=["Matchup"], keep="first").reset_index(drop=True)
    combos = []
    for i, j in combinations(range(len(pool)), 2):
        a, b = pool.iloc[i], pool.iloc[j]
        dec = american_to_decimal(a["Odds"]) * american_to_decimal(b["Odds"])
        pb = (a["Mod_P%"] / 100.0) * (b["Mod_P%"] / 100.0)
        phc = ((a["Mod_P%"] / 100.0) - args.haircut) * ((b["Mod_P%"] / 100.0) - args.haircut)
        combos.append({
            "Same_Book_2Leg": f"{a['Player']} {a['Mkt']} {a['Side'][0]}{a['Line']} ({a['Odds']:+d}) + {b['Player']} {b['Mkt']} {b['Side'][0]}{b['Line']} ({b['Odds']:+d})",
            "Odds": f"{dec_to_am(dec):+d}",
            "Hit%": round(pb * 100.0, 2),
            "Base_EV%": round((pb * dec - 1.0) * 100.0, 2),
            "HC2_EV%": round((phc * dec - 1.0) * 100.0, 2),
            "Call": "EXECUTABLE" if (phc * dec - 1.0) > 0 else "STRAIGHTS ONLY",
        })
    if combos:
        print("\n--- 4. TOP SAME-BOOK CROSS-GAME 2-LEG COMBINATIONS ---")
        print(pd.DataFrame(combos).sort_values("HC2_EV%", ascending=False).head(6).to_string(index=False))
    print("=" * 120)


if __name__ == "__main__":
    main()
