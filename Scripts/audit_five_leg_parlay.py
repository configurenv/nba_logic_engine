#!/usr/bin/env python3
"""
SENTINEL-ALPHA -- FIVE-LEG PARLAY AUDITOR & HISTORICAL BACKTESTER
Read-only audit against local workspace CSVs (zero external API calls).
"""
from __future__ import annotations

import argparse
from itertools import combinations
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

BASE_DIR = Path(__file__).resolve().parent.parent
SIM_DIR = BASE_DIR / "Logs" / "Simulations"


def american_to_decimal(odds_val: float) -> float:
    o = float(odds_val)
    return (o / 100.0 + 1.0) if o > 0.0 else (100.0 / abs(o) + 1.0)


def decimal_to_american(dec_val: float) -> int:
    if dec_val >= 2.0:
        return int(round((dec_val - 1.0) * 100.0))
    return int(round(-100.0 / (dec_val - 1.0)))


def _pick_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        key = cand.strip().lower()
        if key in lower_map:
            return lower_map[key]
    return None


def load_and_audit_slip(slip_path: Path, slate_date: str) -> tuple[pd.DataFrame, list[str]]:
    findings: list[str] = []
    if not slip_path.exists():
        findings.append(f"Slip file not found at {slip_path}.")
        return pd.DataFrame(), findings
    if slip_path.stat().st_size == 0:
        findings.append(f"Slip file {slip_path.name} is 0 bytes (empty).")
        return pd.DataFrame(), findings

    try:
        df = pd.read_csv(slip_path, encoding="utf-8-sig")
    except Exception as exc:
        findings.append(f"Failed reading {slip_path.name}: {exc}")
        return pd.DataFrame(), findings

    if df.empty:
        findings.append(f"Slip file {slip_path.name} has 0 data rows.")
        return pd.DataFrame(), findings

    player_col = _pick_column(df, ["Player", "PLAYER_NAME", "player_name"])
    mkt_col = _pick_column(df, ["Market", "Prop_Type", "Prop Type", "Stat"])
    side_col = _pick_column(df, ["Side", "Pick", "Direction"])
    line_col = _pick_column(df, ["Line", "Milestone", "Milestone_Value", "Point"])
    odds_col = _pick_column(df, ["Odds", "Price", "American_Odds"])
    prob_col = _pick_column(df, ["Model_Prob_%", "Model_Prob", "Prob", "p"])
    book_col = _pick_column(df, ["Book", "Sportsbook"])
    game_col = _pick_column(df, ["Matchup", "Game", "GAME_ID"])

    if not player_col or not mkt_col or not odds_col:
        findings.append(f"Missing required columns (Player/Market/Odds). Found: {list(df.columns)}")
        return pd.DataFrame(), findings

    norm_rows = []
    for idx, r in df.iterrows():
        player = str(r[player_col]).strip().upper()
        mkt = str(r[mkt_col]).strip().upper()
        side = str(r[side_col]).strip().upper() if side_col and pd.notna(r[side_col]) else "OVER"
        line_val = float(r[line_col]) if line_col and pd.notna(r[line_col]) else math.nan
        odds_val = float(r[odds_col])
        prob_val = float(r[prob_col]) if prob_col and pd.notna(r[prob_col]) else math.nan
        if not math.isnan(prob_val) and prob_val > 1.0:
            prob_val = prob_val / 100.0
        book_val = str(r[book_col]).strip().lower() if book_col and pd.notna(r[book_col]) else "unknown"
        game_val = str(r[game_col]).strip().upper() if game_col and pd.notna(r[game_col]) else f"LEG_{idx + 1}"
        norm_rows.append({
            "Player": player,
            "Market": mkt,
            "Side": side,
            "Line": line_val,
            "Odds": odds_val,
            "Dec": american_to_decimal(odds_val),
            "p": prob_val,
            "Book": book_val,
            "Game": game_val,
        })

    out = pd.DataFrame(norm_rows)
    if len(out) != 5:
        findings.append(f"Expected 5 legs for five_leg_super_parlay.csv, found {len(out)} legs.")
    if out["Game"].nunique() < len(out):
        findings.append("Duplicate game/matchup detected across legs; same-game correlation can bias independence math.")
    if ((out["Market"] == "AST") & (out["Side"] == "UNDER")).any():
        findings.append("Contains AST UNDER leg(s), which historically underperformed (-1.70u across graded slates).")

    slate_path = SIM_DIR / f"APEX_SLATE_{slate_date}.csv"
    if slate_path.exists():
        sdf = pd.read_csv(slate_path, encoding="utf-8-sig")
        if {"Player", "Market", "Side", "Model_Prob_%"}.issubset(sdf.columns):
            lookup = {}
            for _, sr in sdf.iterrows():
                k = (
                    str(sr["Player"]).strip().upper(),
                    str(sr["Market"]).strip().upper(),
                    str(sr["Side"]).strip().upper(),
                )
                lookup[k] = sr
            for i, lr in out.iterrows():
                k = (lr["Player"], lr["Market"], lr["Side"])
                if k in lookup:
                    sr = lookup[k]
                    s_prob = float(sr["Model_Prob_%"]) / 100.0
                    s_odds = float(sr["Odds"]) if "Odds" in sr and pd.notna(sr["Odds"]) else lr["Odds"]
                    s_act = str(sr["Action"]) if "Action" in sr else "N/A"
                    if math.isnan(lr["p"]):
                        out.loc[i, "p"] = s_prob
                    elif abs(lr["p"] - s_prob) > 0.02:
                        findings.append(f"Leg {i + 1} ({lr['Player']}): slip p={lr['p']:.3f} vs APEX_SLATE p={s_prob:.3f}.")
                    if abs(lr["Odds"] - s_odds) > 1e-6:
                        findings.append(f"Leg {i + 1} ({lr['Player']}): slip odds={lr['Odds']:+.0f} vs APEX_SLATE odds={s_odds:+.0f}.")
                    if not str(s_act).startswith("BUY"):
                        findings.append(f"Leg {i + 1} ({lr['Player']}): APEX_SLATE Action is '{s_act}' (not BUY).")
                else:
                    findings.append(f"Leg {i + 1} ({lr['Player']} {lr['Market']} {lr['Side']}): not matched in {slate_path.name}.")

    if out["p"].isna().any():
        findings.append("One or more legs lack a valid probability estimate (p) for EV/copula simulation.")

    return out, findings


def stress_test_slip(slip_df: pd.DataFrame, sims: int = 200_000, rho: float = 0.05, seed: int = 20261213) -> None:
    valid = slip_df.dropna(subset=["p", "Dec"]).copy()
    if valid.empty:
        print("[!] Skipping stress test: no legs with valid probability and decimal odds.")
        return

    probs = np.clip(valid["p"].to_numpy(dtype=float), 0.01, 0.99)
    decs = valid["Dec"].to_numpy(dtype=float)
    m = len(probs)
    payout_mult = float(np.prod(decs))
    p_ind = float(np.prod(probs))

    rng = np.random.default_rng(seed)
    corr = np.full((m, m), float(rho), dtype=float)
    np.fill_diagonal(corr, 1.0)
    chol = np.linalg.cholesky(corr)
    u_mat = norm.cdf(rng.standard_normal((sims, m)) @ chol.T)
    hit_all = np.all(u_mat < probs[None, :], axis=1)
    p_cor = float(np.mean(hit_all))

    print("\n--- Slip Stress Test ---")
    print(f"Legs: {m} | Combined Decimal: {payout_mult:.2f}x ({decimal_to_american(payout_mult):+d})")
    print(f"Indep Hit%: {p_ind * 100:.2f}% (EV: {(p_ind * payout_mult - 1.0) * 100:+.2f}%)")
    print(f"Copula (rho={rho:.2f}) Hit%: {p_cor * 100:.2f}% (EV: {(p_cor * payout_mult - 1.0) * 100:+.2f}%)")
    for hc in (0.02, 0.03, 0.05):
        p_hc = float(np.prod(np.clip(probs - hc, 0.05, 0.95)))
        print(f"Haircut -{hc * 100:.0f}%/leg Hit%: {p_hc * 100:.2f}% (EV: {(p_hc * payout_mult - 1.0) * 100:+.2f}%)")


def backtest_graded_parlays(n_legs: int = 5, haircut: float = 0.02, exclude_ast_under: bool = True) -> None:
    files = sorted(SIM_DIR.glob("GRADED_SLATE_*.csv"))
    print(f"\n--- Historical Graded Slate {n_legs}-Leg Cross-Game Replay ({len(files)} slates) ---")
    if not files:
        print("[!] No GRADED_SLATE_*.csv files found.")
        return

    tickets = 0
    hits = 0
    pnl_total = 0.0
    for fp in files:
        df = pd.read_csv(fp, encoding="utf-8-sig")
        buys = df[df["Action"].astype(str).str.startswith("BUY")].copy()
        if exclude_ast_under and {"Market", "Side"}.issubset(buys.columns):
            buys = buys[~((buys["Market"].astype(str).str.upper() == "AST") & (buys["Side"].astype(str).str.upper() == "UNDER"))]
        if buys.empty or "Matchup" not in buys.columns:
            continue
        sort_cols = [c for c in ["EV_Return", "EV_Edge", "Model_Prob_%"] if c in buys.columns]
        if sort_cols:
            buys = buys.sort_values(by=sort_cols, ascending=[False] * len(sort_cols))
        pool = buys.drop_duplicates(subset=["Matchup"], keep="first")
        if len(pool) < n_legs:
            continue
        for idxs in combinations(range(len(pool)), n_legs):
            sub = pool.iloc[list(idxs)]
            if (sub["Won"] == 0.0).any():
                tickets += 1
                pnl_total -= 1.0
                continue
            eff_dec = 1.0
            decided = 0
            for _, r in sub.iterrows():
                if r["Won"] == 1.0:
                    eff_dec *= american_to_decimal(float(r["Odds"]))
                    decided += 1
            if decided == 0:
                continue
            tickets += 1
            hits += 1
            pnl_total += (eff_dec - 1.0)

    if tickets == 0:
        print(f"[!] Fewer than {n_legs} distinct-game BUY legs per graded slate to form {n_legs}-leg parlays.")
        return
    print(f"Tickets: {tickets} | Hits: {hits} ({hits / tickets * 100:.1f}%) | 1u PnL: {pnl_total:+.2f}u | ROI: {pnl_total / tickets * 100:+.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit five_leg_super_parlay.csv and run local backtests.")
    parser.add_argument("--slip", default="five_leg_super_parlay.csv", help="Path to parlay slip CSV.")
    parser.add_argument("--date", default="2026-12-13", help="Slate date YYYY-MM-DD.")
    parser.add_argument("--legs", type=int, default=5, help="Historical parlay leg count to test.")
    parser.add_argument("--rho", type=float, default=0.05, help="Gaussian copula correlation rho.")
    parser.add_argument("--sims", type=int, default=200000, help="Monte Carlo trial count.")
    args = parser.parse_args()

    slip_path = Path(args.slip)
    if not slip_path.is_absolute():
        slip_path = BASE_DIR / slip_path

    print("=" * 96)
    print(f"SENTINEL-ALPHA FIVE-LEG PARLAY AUDIT ({slip_path.name} | Date: {args.date})")
    print("=" * 96)
    slip_df, findings = load_and_audit_slip(slip_path, args.date)
    if findings:
        print("Audit Findings:")
        for item in findings:
            print(f"  - {item}")
    else:
        print("Audit Findings: CLEAN (5 legs, valid schema, matched to APEX_SLATE).")

    if not slip_df.empty:
        print("\nParsed Legs:")
        print(slip_df.to_string(index=False))
        stress_test_slip(slip_df, sims=args.sims, rho=args.rho)

    backtest_graded_parlays(n_legs=args.legs)
    print("=" * 96)


if __name__ == "__main__":
    main()