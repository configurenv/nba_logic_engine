#!/usr/bin/env python3
"""
NBA LOGIC ENGINE — UNIFIED QUANTILE APEX SIMULATION & NO-VIG EV ENGINE (V7.0)
Inputs:
  - Prop Master/hybrid_prop_master.csv
  - Logs/QUANTUM_STABILIZED_INTEL.csv
  - Logs/League_Advanced_Stats.csv
  - Logs/Injury_report.csv
  - Logs/Referee_Tracker_V2.csv
  - Models/model_feature_manifest.json
  - Models/omega_actual_{pts,ast,reb,fg3m}_brain.json
Outputs:
  - Logs/Simulations/APEX_SLATE_<DATE>.csv
  - Logs/Simulations/PARLAY_EV_SELECTIONS_<DATE>.csv
"""

import argparse
import json
import math
import re
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from nba_api.stats.static import teams as nba_static_teams
from scipy.stats import nbinom, poisson, skewnorm

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent.parent
PROPS_PATH = BASE_DIR / "Prop Master" / "hybrid_prop_master.csv"
INTEL_PATH = BASE_DIR / "Logs" / "QUANTUM_STABILIZED_INTEL.csv"
TEAM_STATS_PATH = BASE_DIR / "Logs" / "League_Advanced_Stats.csv"
INJURY_PATH = BASE_DIR / "Logs" / "Injury_report.csv"
REFEREE_PATH = BASE_DIR / "Logs" / "Referee_Tracker_V2.csv"
MANIFEST_PATH = BASE_DIR / "Models" / "model_feature_manifest.json"
SIM_DIR = BASE_DIR / "Logs" / "Simulations"

BRAIN_PATHS = {
    "PTS": BASE_DIR / "Models" / "omega_actual_pts_brain.json",
    "AST": BASE_DIR / "Models" / "omega_actual_ast_brain.json",
    "REB": BASE_DIR / "Models" / "omega_actual_reb_brain.json",
    "FG3M": BASE_DIR / "Models" / "omega_actual_fg3m_brain.json",
}


def sanitize_name(name_obj) -> str:
    if pd.isna(name_obj):
        return ""
    decomposed = unicodedata.normalize("NFKD", str(name_obj))
    ascii_str = decomposed.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[.\s'\-]+", "", ascii_str.upper().strip())


def build_team_name_lookup() -> dict[str, str]:
    lookup = {}
    for t in nba_static_teams.get_teams():
        abbr = str(t["abbreviation"]).upper()
        lookup[str(t["full_name"]).upper()] = abbr
        lookup[str(t["nickname"]).upper()] = abbr
        lookup[str(t["city"]).upper()] = abbr
        lookup[abbr] = abbr
    lookup["LA CLIPPERS"] = "LAC"
    lookup["LOS ANGELES CLIPPERS"] = "LAC"
    lookup["LOS ANGELES LAKERS"] = "LAL"
    return lookup


def normalize_market(raw_prop_type: str, include_alternates: bool = False) -> str | None:
    m = str(raw_prop_type).upper().strip()
    if "ALTERNATE" in m:
        if not include_alternates:
            return None
        m = m.replace("_ALTERNATE", "")
    if "_" in m:
        return None
    mapping = {
        "POINTS": "PTS",
        "PTS": "PTS",
        "ASSISTS": "AST",
        "AST": "AST",
        "REBOUNDS": "REB",
        "REB": "REB",
        "THREES": "FG3M",
        "3P_MADE": "FG3M",
        "FG3M": "FG3M",
    }
    return mapping.get(m)


def odds_to_implied_prob(american_odds) -> float | None:
    if american_odds is None or (isinstance(american_odds, float) and math.isnan(american_odds)):
        return None
    text = str(american_odds).strip()
    if not text:
        return None
    try:
        odds = float(text)
        if odds > 0:
            return 100.0 / (odds + 100.0)
        return abs(odds) / (abs(odds) + 100.0)
    except (ValueError, TypeError):
        return None


def compute_novig_probs(over_odds, under_odds) -> tuple[float | None, float | None]:
    p_over = odds_to_implied_prob(over_odds)
    p_under = odds_to_implied_prob(under_odds)
    if p_over is None:
        return None, None
    if p_under is not None and (p_over + p_under) > 0:
        fair_over = p_over / (p_over + p_under)
        return fair_over, 1.0 - fair_over
    return p_over, 1.0 - p_over


def interp_quantile_over_prob(
    milestone: float,
    quantiles: list[float],
    q_vals: list[float],
    scale_ratio: float = 1.0,
) -> float:
    """Computes P(Y > milestone) directly from shifted empirical quantile predictions."""
    shifted = np.maximum(0.0, np.array(q_vals, dtype=float) * scale_ratio)
    shifted = np.maximum.accumulate(shifted)
    qs = np.array(quantiles, dtype=float)

    # Deduplicate flat quantile plateaus with tiny epsilon so np.interp is strictly monotonic
    for i in range(1, len(shifted)):
        if shifted[i] <= shifted[i - 1]:
            shifted[i] = shifted[i - 1] + 1e-3

    if milestone <= shifted[0]:
        span = max(0.5, shifted[1] - shifted[0])
        tail_drop = qs[0] * math.exp(-max(0.0, shifted[0] - milestone) / span)
        cdf_val = tail_drop
    elif milestone >= shifted[-1]:
        span = max(0.5, shifted[-1] - shifted[-2])
        tail_rem = (1.0 - qs[-1]) * math.exp(-max(0.0, milestone - shifted[-1]) / span)
        cdf_val = 1.0 - tail_rem
    else:
        cdf_val = float(np.interp(milestone, shifted, qs))

    return float(max(0.055, min(0.945, 1.0 - cdf_val)))


def fallback_over_prob(milestone: float, mean: float, std: float, market: str) -> float:
    k = math.floor(milestone)
    if market == "FG3M" or mean < 4.0:
        mu = max(0.05, mean)
        var = max(mu * 1.05, min(std ** 2, mu * 1.35))
        if var <= mu * 1.02:
            return float(1.0 - poisson.cdf(k, mu))
        r = (mu ** 2) / (var - mu)
        prob_p = r / (r + mu)
        return float(1.0 - nbinom.cdf(k, r, prob_p))
    mkt_skew = 0.20 if market in ("AST", "REB") else 0.10
    return float(1.0 - skewnorm.cdf(milestone, a=mkt_skew, loc=mean, scale=max(1.25, std)))


class UnifiedApexEngine:
    def __init__(self, min_ev: float = 0.025, max_ev: float = 0.12, min_usage: float = 0.15, side: str = "both"):
        self.min_ev = min_ev
        self.max_ev = max_ev
        self.min_usage = min_usage
        self.side = side.lower()
        self.team_lookup = build_team_name_lookup()
        self.intel_db: dict[str, dict] = {}
        self.team_stats: dict[str, dict] = {}
        self.scratched_keys: set[str] = set()
        self.team_vacated_usg: dict[str, float] = {}
        self.penalties: dict[str, float] = {}
        self.referee_mods: dict[str, dict] = {}
        self.xgb_models: dict = {}
        self.feature_cols: list[str] = []
        self.quantiles: list[float] = [0.15, 0.50, 0.85]
        self.is_quantile_model: bool = False

    def load_dependencies(self, slate_date: str) -> None:
        if not INTEL_PATH.exists():
            raise FileNotFoundError(f"Missing intel file: {INTEL_PATH}")

        # 1. Player Intel & Rolling Features
        intel_df = pd.read_csv(INTEL_PATH, encoding="utf-8-sig")
        intel_df.columns = [str(c).strip().upper() for c in intel_df.columns]
        for _, row in intel_df.iterrows():
            p_key = sanitize_name(row.get("PLAYER_NAME", ""))
            if p_key:
                self.intel_db[p_key] = {k: row[k] for k in intel_df.columns}
        print(f"[+] Loaded {len(self.intel_db)} player profiles from {INTEL_PATH.name}")

        # 2. Team Advanced Ratings (Opponent Context)
        if TEAM_STATS_PATH.exists():
            t_df = pd.read_csv(TEAM_STATS_PATH, encoding="utf-8-sig")
            t_df.columns = [str(c).strip().upper() for c in t_df.columns]
            if "TEAM_ABBREVIATION" in t_df.columns:
                for _, row in t_df.iterrows():
                    abbr = str(row["TEAM_ABBREVIATION"]).strip().upper()
                    self.team_stats[abbr] = {
                        "OPP_DEF_RATING": float(row.get("DEF_RATING", 112.0)),
                        "OPP_PACE": float(row.get("PACE", 99.0)),
                        "OPP_REB_PCT": float(row.get("REB_PCT", 0.50)),
                    }
                print(f"[+] Loaded {len(self.team_stats)} team defensive/pace profiles.")

        # 3. Injury Report (Rule 0 Scratches & Minute Restrictions)
        if INJURY_PATH.exists():
            inj_df = pd.read_csv(INJURY_PATH, encoding="utf-8-sig")
            inj_df.columns = [str(c).strip().upper() for c in inj_df.columns]
            status_col = next((c for c in ["INJURY_STATUS", "STATUS"] if c in inj_df.columns), None)
            team_col = next((c for c in ["TEAM_ABBREVIATION", "TEAM"] if c in inj_df.columns), None)
            for _, row in inj_df.iterrows():
                p_key = sanitize_name(row.get("PLAYER_NAME", ""))
                if not p_key or not status_col:
                    continue
                status = str(row.get(status_col, "")).upper().strip()
                if "OUT" in status or "SCRATCH" in status:
                    self.scratched_keys.add(p_key)
                    p_prof = self.intel_db.get(p_key, {})
                    t_abbr = (
                        str(row.get(team_col, "")).strip().upper()
                        if team_col and pd.notna(row.get(team_col))
                        else str(p_prof.get("TEAM_ABBR", "")).strip().upper()
                    )
                    vac_usg = float(p_prof.get("USG_PCT_STABLE", 0.0) or 0.0)
                    if t_abbr and vac_usg >= 0.18:
                        self.team_vacated_usg[t_abbr] = self.team_vacated_usg.get(t_abbr, 0.0) + vac_usg
                elif any(k in status for k in ("QUESTIONABLE", "DOUBTFUL", "RESTRICTION", "GTD")):
                    limit_min = pd.to_numeric(row.get("RESTRICTION_LIMIT_MIN", 0.0), errors="coerce")
                    base_min = float(self.intel_db.get(p_key, {}).get("MIN_L10", 28.0) or 28.0)
                    if pd.notna(limit_min) and limit_min > 0 and base_min > limit_min:
                        self.penalties[p_key] = max(0.65, float(limit_min) / base_min)
                    else:
                        self.penalties[p_key] = 0.85
            print(f"[+] Injuries loaded: {len(self.scratched_keys)} OUT, {len(self.penalties)} penalized")

        # 4. Referee Tracker (Date-Guarded & Normalized Both Directions)
        if REFEREE_PATH.exists():
            ref_df = pd.read_csv(REFEREE_PATH, encoding="utf-8-sig")
            ref_df.columns = [str(c).strip() for c in ref_df.columns]
            if "Date" in ref_df.columns:
                today_refs = ref_df[ref_df["Date"].astype(str).str.strip() == slate_date]
                for _, row in today_refs.iterrows():
                    raw_game = str(row.get("Game", "")).upper().replace(" ", "")
                    mod = {
                        "PTS": float(row.get("PTS_Modifier", 1.0)),
                        "AST": float(row.get("AST_Modifier", 1.0)),
                        "REB": float(row.get("REB_Modifier", 1.0)),
                        "FG3M": float(row.get("3PM_Modifier", 1.0)),
                        "PACE": float(row.get("Pace_Factor", 99.0)) / 99.0,
                    }
                    self.referee_mods[raw_game] = mod
                    if "@" in raw_game:
                        a, h = raw_game.split("@", 1)
                        self.referee_mods[f"{h}@{a}"] = mod
                print(f"[+] Referee crew modifiers active for {slate_date}: {len(today_refs)} games")

        # 5. Load Feature Manifest & XGBoost Models
        if MANIFEST_PATH.exists():
            manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            self.feature_cols = manifest.get("features", [])
            self.quantiles = manifest.get("quantiles", [0.15, 0.50, 0.85])
            self.is_quantile_model = str(manifest.get("model_type", "")).startswith("xgb_quantile")

        if XGB_AVAILABLE:
            for market, path in BRAIN_PATHS.items():
                if path.exists():
                    try:
                        bst = xgb.Booster()
                        bst.load_model(str(path))
                        self.xgb_models[market] = bst
                    except Exception as exc:
                        print(f"[-] Failed loading {market} brain: {exc}")
            print(f"[+] Mounted {len(self.xgb_models)} XGBoost brains (quantiles={self.quantiles})")

    def _resolve_matchup_context(
        self, player_team: str, matchup: str, last_game_date: str, slate_date: str
    ) -> tuple[str, float, str, float, float, bool]:
        """Resolves team/opponent cleanly and detects newly traded players whose intel TEAM_ABBR lags."""
        resolved_team = player_team
        is_home = 0.0
        opp_abbr = "UNK"
        trade_synced = False

        if "@" in matchup:
            parts = [p.strip() for p in matchup.split("@", 1)]
            away_abbr = self.team_lookup.get(parts[0], parts[0][:3])
            home_abbr = self.team_lookup.get(parts[1], parts[1][:3])
            if player_team == home_abbr:
                is_home = 1.0
                opp_abbr = away_abbr
            elif player_team == away_abbr:
                is_home = 0.0
                opp_abbr = home_abbr
            else:
                # Newly traded player debuting before box-score log updates TEAM_ABBR
                resolved_team = home_abbr
                opp_abbr = away_abbr
                is_home = 1.0
                trade_synced = True

        rest_days = 3.0
        if last_game_date and str(last_game_date) != "nan":
            try:
                d_slate = datetime.strptime(slate_date, "%Y-%m-%d")
                d_last = datetime.strptime(str(last_game_date)[:10], "%Y-%m-%d")
                diff = (d_slate - d_last).days
                if diff >= 1:
                    rest_days = float(min(diff, 7))
            except ValueError:
                pass
        is_b2b = 1.0 if rest_days == 1.0 else 0.0
        return resolved_team, is_home, opp_abbr, rest_days, is_b2b, trade_synced

    def _build_feature_row(self, profile: dict, is_home: float, opp_abbr: str, rest_days: float, is_b2b: float) -> list[float]:
        opp_ctx = self.team_stats.get(opp_abbr, {"OPP_DEF_RATING": 112.0, "OPP_PACE": 99.0, "OPP_REB_PCT": 0.50})
        combined = {
            "IS_HOME": is_home,
            "REST_DAYS": rest_days,
            "IS_B2B": is_b2b,
            "GP_PRIOR": float(profile.get("GP_LOGS", 10.0) or 10.0),
            "MIN_L5": float(profile.get("MIN_L5", 20.0) or 20.0),
            "MIN_L10": float(profile.get("MIN_L10", 20.0) or 20.0),
            "MIN_SEASON": float(profile.get("MIN_STABLE", profile.get("MIN_L10", 20.0)) or 20.0),
            "PTS_L5": float(profile.get("PTS_L5", profile.get("PTS_STABLE", 10.0))),
            "PTS_L10": float(profile.get("PTS_L10", profile.get("PTS_STABLE", 10.0))),
            "PTS_STD10": float(profile.get("PTS_STD_10", 3.5)),
            "PTS_SEASON": float(profile.get("PTS_STABLE", 10.0)),
            "REB_L5": float(profile.get("REB_L5", profile.get("REB_STABLE", 3.5))),
            "REB_L10": float(profile.get("REB_L10", profile.get("REB_STABLE", 3.5))),
            "REB_STD10": float(profile.get("REB_STD_10", 2.25)),
            "REB_SEASON": float(profile.get("REB_STABLE", 3.5)),
            "AST_L5": float(profile.get("AST_L5", profile.get("AST_STABLE", 2.5))),
            "AST_L10": float(profile.get("AST_L10", profile.get("AST_STABLE", 2.5))),
            "AST_STD10": float(profile.get("AST_STD_10", 1.75)),
            "AST_SEASON": float(profile.get("AST_STABLE", 2.5)),
            "FG3M_L5": float(profile.get("FG3M_L5", 1.0)),
            "EFG_DELTA_L5": float(profile.get("EFG_DELTA_L5", 0.0)),
            "USG_PCT_STABLE": float(profile.get("USG_PCT_STABLE", 0.20)),
            "PACE_STABLE": float(profile.get("PACE_STABLE", 99.0)),
            "KINETIC_RATIO": float(profile.get("KINETIC_RATIO", 0.85)),
            "FDI": float(profile.get("FDI", 0.68)),
            "WHISTLE_MULTIPLIER": float(profile.get("WHISTLE_MULTIPLIER", 0.98)),
            **opp_ctx,
        }
        cols = self.feature_cols or list(combined.keys())
        return [float(combined.get(c, 0.0)) for c in cols]

    def run(self, include_alternates: bool = False, target_date: str = "") -> None:
        if not PROPS_PATH.exists():
            print(f"[!] Missing props file: {PROPS_PATH}")
            return

        props_df = pd.read_csv(PROPS_PATH, encoding="utf-8-sig")
        props_df.columns = [str(c).strip() for c in props_df.columns]
        if props_df.empty:
            print("[!] hybrid_prop_master.csv is empty.")
            return

        file_date = (
            str(props_df["Game_Date"].dropna().iloc[0]).strip()
            if "Game_Date" in props_df.columns and not props_df["Game_Date"].dropna().empty
            else ""
        )
        if target_date and file_date and file_date != target_date:
            print(f"[!] Stale props: hybrid_prop_master.csv is {file_date}, expected {target_date}. Aborting.")
            return
        slate_date = target_date or file_date or datetime.now().strftime("%Y-%m-%d")

        print("=" * 80)
        print(f"NBA LOGIC ENGINE — QUANTILE APEX SIMULATION & NO-VIG EV ENGINE ({slate_date})")
        print("=" * 80)
        self.load_dependencies(slate_date)

        sim_records = []

        for _, row in props_df.iterrows():
            raw_prop = str(row.get("Prop Type", "")).upper().strip()
            market = normalize_market(raw_prop, include_alternates=include_alternates)
            if not market:
                continue

            player = str(row.get("Player", "")).strip().upper()
            matchup = str(row.get("Matchup", "")).strip().upper()
            p_key = sanitize_name(player)
            if p_key in self.scratched_keys:
                continue

            profile = self.intel_db.get(p_key)
            if not profile:
                continue

            raw_team = str(profile.get("TEAM_ABBR", "UNK")).strip().upper()
            last_dt = str(profile.get("LAST_GAME_DATE", ""))
            player_team, is_home, opp_abbr, rest_days, is_b2b, trade_synced = self._resolve_matchup_context(
                raw_team, matchup, last_dt, slate_date
            )
            if opp_abbr == "UNK":
                continue

            rolling_std = float(profile.get(f"{market}_STD_10", 0.95 if market == "FG3M" else 2.5) or 0.95)
            std_floor = 0.65 if market == "FG3M" else 1.50
            std_val = max(std_floor, rolling_std)

            q_vec: list[float] | None = None
            mean_val: float | None = None

            if XGB_AVAILABLE and market in self.xgb_models and self.feature_cols:
                try:
                    feat_row = self._build_feature_row(profile, is_home, opp_abbr, rest_days, is_b2b)
                    dmat = xgb.DMatrix(np.array([feat_row]), feature_names=self.feature_cols)
                    raw_pred = self.xgb_models[market].predict(dmat)[0]
                    if self.is_quantile_model and hasattr(raw_pred, "__len__") and len(raw_pred) == len(self.quantiles):
                        q_vec = [max(0.0, float(v)) for v in raw_pred]
                        mid_idx = len(q_vec) // 2
                        mean_val = max(0.1, q_vec[mid_idx])
                        q_std = max(0.65, (q_vec[-1] - q_vec[0]) / 2.56)
                        std_val = max(std_floor, 0.60 * q_std + 0.40 * rolling_std)
                    else:
                        mean_val = max(0.1, float(raw_pred))
                except Exception:
                    mean_val = None

            if mean_val is None:
                l10 = float(profile.get(f"{market}_L10", profile.get(f"{market}_STABLE", 5.0)))
                sea = float(profile.get(f"{market}_STABLE", l10))
                mean_val = 0.65 * l10 + 0.35 * sea

            baseline_mean = mean_val
            triggers = []
            if trade_synced:
                triggers.append("TRADE_DEBUT")

            # --- Exogenous Real-Time Context Only (No Double-Counting XGBoost Features) ---
            # 1. Injury / Minute Restriction Penalty
            if p_key in self.penalties:
                mean_val *= self.penalties[p_key]
                triggers.append(f"INJ({self.penalties[p_key]:.2f}x)")

            # 2. Referee Crew Modifiers (Active)
            game_key = f"{player_team}@{opp_abbr}"
            if game_key in self.referee_mods:
                rmod = self.referee_mods[game_key]
                ref_mult = rmod.get(market, 1.0) * rmod.get("PACE", 1.0)
                if abs(ref_mult - 1.0) >= 0.005:
                    mean_val *= ref_mult
                    triggers.append(f"REF({ref_mult:.2f}x)")

            # 3. Usage Vacuum Redistribution (Filter 09 — capped at 1.15x)
            usg_pct = float(profile.get("USG_PCT_STABLE", 0.20))
            vacated_usg = self.team_vacated_usg.get(player_team, 0.0)
            if vacated_usg >= 0.22 and usg_pct >= 0.16:
                vac_boost = min(1.15, 1.0 + (vacated_usg * 0.22))
                mean_val *= vac_boost
                triggers.append(f"F09_VAC({vac_boost:.2f}x)")

            # 4. Blowout Early-Exit Shield (Filter 24)
            spread_raw = pd.to_numeric(row.get("Spread_Home"), errors="coerce")
            if pd.notna(spread_raw) and abs(float(spread_raw)) >= 10.5 and usg_pct >= 0.25:
                mean_val *= 0.93
                triggers.append(f"F24_BLOWOUT({abs(float(spread_raw)):.1f})")

            # Anti-Poisoning Governor: cap post-model drift to +/-25%
            shift = mean_val / max(0.1, baseline_mean)
            if shift > 1.25:
                mean_val = baseline_mean * 1.25
            elif shift < 0.75:
                mean_val = baseline_mean * 0.75

            exog_ratio = mean_val / max(0.1, baseline_mean)

            book_candidates = [
                (
                    str(row.get("Book1_Key", "betmgm") or "betmgm"),
                    row.get("BetMGM_Milestone"),
                    row.get("BetMGM_Odds"),
                    row.get("BetMGM_Under_Odds"),
                ),
                (
                    str(row.get("Book2_Key", "draftkings") or "draftkings"),
                    row.get("Book2_Milestone"),
                    row.get("Book2_Odds"),
                    row.get("Book2_Under_Odds"),
                ),
            ]

            best_offer = None
            for book_name, pt_raw, over_odds_raw, under_odds_raw in book_candidates:
                if pd.isna(pt_raw) or str(pt_raw).strip() == "":
                    continue
                milestone = float(pt_raw)

                fair_over, fair_under = compute_novig_probs(over_odds_raw, under_odds_raw)
                vig_over = odds_to_implied_prob(over_odds_raw)
                vig_under = odds_to_implied_prob(under_odds_raw)
                if fair_over is None or vig_over is None:
                    continue

                if q_vec is not None:
                    raw_over = interp_quantile_over_prob(milestone, self.quantiles, q_vec, scale_ratio=exog_ratio)
                else:
                    raw_over = fallback_over_prob(milestone, mean_val, std_val, market)

                # Probability-space Bayesian shrinkage (40% empirical model + 60% no-vig market prior)
                cal_over = (0.40 * raw_over) + (0.60 * fair_over)
                prob_over = round(max(5.50, min(94.50, cal_over * 100.0)), 2)
                prob_under = round(100.0 - prob_over, 2)

                ev_over = round((prob_over / 100.0) - fair_over, 4)
                cand_over = {
                    "Side": "OVER",
                    "Book": book_name,
                    "Milestone": milestone,
                    "Odds": int(float(over_odds_raw)),
                    "Model_Prob_%": prob_over,
                    "NoVig_Prob_%": round(fair_over * 100.0, 2),
                    "Vig_Prob_%": round(vig_over * 100.0, 2),
                    "EV_Edge": ev_over,
                }
                if best_offer is None or cand_over["EV_Edge"] > best_offer["EV_Edge"]:
                    best_offer = cand_over

                if self.side == "both" and fair_under is not None and vig_under is not None:
                    ev_under = round((prob_under / 100.0) - fair_under, 4)
                    cand_under = {
                        "Side": "UNDER",
                        "Book": book_name,
                        "Milestone": milestone,
                        "Odds": int(float(under_odds_raw)),
                        "Model_Prob_%": prob_under,
                        "NoVig_Prob_%": round(fair_under * 100.0, 2),
                        "Vig_Prob_%": round(vig_under * 100.0, 2),
                        "EV_Edge": ev_under,
                    }
                    if best_offer is None or cand_under["EV_Edge"] > best_offer["EV_Edge"]:
                        best_offer = cand_under

            if best_offer is None:
                continue

            # Exclude trade-debut rows from automated BUY until first team box score is logged
            is_actionable = (
                not trade_synced
                and best_offer["Model_Prob_%"] >= 54.0
                and self.min_ev <= best_offer["EV_Edge"] <= self.max_ev
            )
            action = f"BUY {best_offer['Side']}" if is_actionable else "PASS"

            sim_records.append(
                {
                    "Game_Date": slate_date,
                    "Matchup": matchup,
                    "Team": player_team,
                    "Opp": opp_abbr,
                    "Player": player,
                    "Market": market,
                    "Side": best_offer["Side"],
                    "Book": best_offer["Book"],
                    "Milestone": best_offer["Milestone"],
                    "Odds": best_offer["Odds"],
                    "Expected_Target": round(mean_val, 2),
                    "Proj_Std": round(std_val, 2),
                    "Model_Prob_%": best_offer["Model_Prob_%"],
                    "NoVig_Prob_%": best_offer["NoVig_Prob_%"],
                    "EV_Edge": best_offer["EV_Edge"],
                    "USG_PCT": round(usg_pct, 3),
                    "Triggers": "|".join(triggers) if triggers else "BASE",
                    "Action": action,
                }
            )

        if not sim_records:
            print("[!] Zero predictions generated.")
            return

        SIM_DIR.mkdir(parents=True, exist_ok=True)
        df_all = pd.DataFrame(sim_records).sort_values(by=["EV_Edge", "Model_Prob_%"], ascending=[False, False])
        slate_out = SIM_DIR / f"APEX_SLATE_{slate_date}.csv"
        df_all.to_csv(slate_out, index=False, encoding="utf-8-sig")

        df_ev = df_all[
            (df_all["Action"].str.startswith("BUY"))
            & (df_all["USG_PCT"] >= self.min_usage)
        ].copy()

        df_parlay = (
            df_ev.sort_values(by=["Team", "Market", "EV_Edge"], ascending=[True, True, False])
            .drop_duplicates(subset=["Team", "Market"], keep="first")
            .sort_values(by="EV_Edge", ascending=False)
        )
        parlay_out = SIM_DIR / f"PARLAY_EV_SELECTIONS_{slate_date}.csv"
        df_parlay.to_csv(parlay_out, index=False, encoding="utf-8-sig")

        print(f"\n[+] Full Calibrated Slate ({len(df_all)} lines) -> {slate_out}")
        print(f"[+] High-EV Parlay Picks ({len(df_parlay)} lines) -> {parlay_out}")
        if not df_parlay.empty:
            print("\n--- TOP CALIBRATED NO-VIG EV SELECTIONS ---")
            cols = [
                "Matchup", "Player", "Market", "Side", "Book",
                "Milestone", "Odds", "Expected_Target", "Model_Prob_%", "NoVig_Prob_%", "EV_Edge", "Triggers"
            ]
            print(df_parlay[cols].head(15).to_string(index=False))
        print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified Quantile Apex Simulation & No-Vig EV Engine (V7.0)")
    parser.add_argument("--include-alternates", action="store_true", help="Include alternate ladder lines.")
    parser.add_argument("--min-ev", type=float, default=0.025, help="Minimum no-vig EV edge threshold (default: 0.025).")
    parser.add_argument("--max-ev", type=float, default=0.12, help="Maximum plausible no-vig EV edge threshold (default: 0.12).")
    parser.add_argument("--side", choices=["over", "both"], default="both", help="Evaluate Overs only or both Overs and Unders.")
    parser.add_argument("--date", type=str, default="", help="Expected slate date (YYYY-MM-DD).")
    args = parser.parse_args()

    engine = UnifiedApexEngine(min_ev=args.min_ev, max_ev=args.max_ev, side=args.side)
    engine.run(include_alternates=args.include_alternates, target_date=args.date)
