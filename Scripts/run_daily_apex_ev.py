#!/usr/bin/env python3
"""
NBA LOGIC ENGINE — UNIFIED QUANTILE APEX SIMULATION & NO-VIG EV ENGINE (V7.5)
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
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from nba_api.stats.static import teams as nba_static_teams
from scipy.optimize import brentq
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

MARKET_MODEL_WEIGHTS = {
    "PTS": 0.22,
    "REB": 0.22,
    "AST": 0.20,
    "FG3M": 0.16,
}

NEUTRAL_SITE_GAMES: set[tuple[str, frozenset[str]]] = {
    ("2026-12-11", frozenset({"SAS", "BOS"})),
}


def _safe_float(val, default: float) -> float:
    if val is None or pd.isna(val):
        return float(default)
    try:
        out = float(val)
        return float(default) if math.isnan(out) else out
    except (ValueError, TypeError):
        return float(default)


def _safe_int(val, default: int) -> int:
    return int(round(_safe_float(val, float(default))))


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


def american_to_decimal(american_odds: float) -> float:
    return (american_odds / 100.0 + 1.0) if american_odds > 0 else (100.0 / abs(american_odds) + 1.0)


def compute_novig_probs(over_odds, under_odds) -> tuple[float | None, float | None, bool]:
    """Power de-vigging (p_over^k + p_under^k = 1); applies conservative 2.4% half-vig haircut on 1-way lines."""
    p_over = odds_to_implied_prob(over_odds)
    p_under = odds_to_implied_prob(under_odds)
    if p_over is None:
        return None, None, False
    if p_under is not None and (p_over + p_under) > 0:
        total_imp = p_over + p_under
        if total_imp <= 1.0:
            return p_over / total_imp, p_under / total_imp, True
        try:
            k = float(brentq(lambda exp: (p_over ** exp) + (p_under ** exp) - 1.0, 0.1, 5.0))
            fair_over = float(p_over ** k)
            return fair_over, 1.0 - fair_over, True
        except Exception:
            fair_over = p_over / total_imp
            return fair_over, 1.0 - fair_over, True
    fair_one_way = max(0.03, min(0.97, p_over - 0.024))
    return fair_one_way, 1.0 - fair_one_way, False


def calc_fractional_kelly(prob_win: float, american_odds: float, fraction: float = 0.25, cap: float = 0.02) -> float:
    b = american_to_decimal(american_odds) - 1.0
    if b <= 0:
        return 0.0
    q = 1.0 - prob_win
    full_kelly = max(0.0, (b * prob_win - q) / b)
    return round(min(cap, full_kelly * fraction), 4)


def log_odds_pool(p_model: float, p_market: float, weight_model: float = 0.18) -> float:
    """Logarithmic opinion pool (Genest & Zidek 1986) preserving external Bayesian calibration."""
    pm = max(1e-4, min(1.0 - 1e-4, float(p_model)))
    pk = max(1e-4, min(1.0 - 1e-4, float(p_market)))
    logit_m = math.log(pm / (1.0 - pm))
    logit_k = math.log(pk / (1.0 - pk))
    pooled_logit = (weight_model * logit_m) + ((1.0 - weight_model) * logit_k)
    return 1.0 / (1.0 + math.exp(-pooled_logit))


def interp_quantile_over_prob(
    milestone: float,
    quantiles: list[float],
    q_vals: list[float],
    scale_mult: float = 1.0,
) -> float:
    """Computes P(Y > milestone) with proportional multiplicative exogenous scaling."""
    shifted = np.sort(np.maximum(0.0, np.array(q_vals, dtype=float) * max(0.5, float(scale_mult))))
    qs = np.array(quantiles, dtype=float)

    for i in range(1, len(shifted)):
        if shifted[i] <= shifted[i - 1]:
            shifted[i] = shifted[i - 1] + 1e-3

    if milestone <= shifted[0]:
        span = max(0.5, shifted[1] - shifted[0])
        cdf_val = qs[0] * math.exp(-max(0.0, shifted[0] - milestone) / span)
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
    def __init__(self, min_ev: float = 0.025, max_ev: float = 0.12, min_usage: float = 0.15, side: str = "both", max_per_game: int = 1, allow_gtd: bool = False):
        self.min_ev = min_ev
        self.max_ev = max_ev
        self.min_usage = min_usage
        self.side = side.lower()
        self.max_per_game = max(1, int(max_per_game))
        self.allow_gtd = bool(allow_gtd)
        self.team_lookup = build_team_name_lookup()
        self.intel_db: dict[str, dict] = {}
        self.team_stats: dict[str, dict] = {}
        self.team_off_rating: dict[str, float] = {}
        self.scratched_keys: set[str] = set()
        self.team_vacated_usg: dict[str, float] = {}
        self.penalties: dict[str, float] = {}
        self.gtd_status: dict[str, str] = {}
        self.referee_mods: dict[str, dict] = {}
        self.xgb_models: dict = {}
        self.feature_cols: list[str] = []
        self.quantiles: list[float] = [0.10, 0.25, 0.50, 0.75, 0.90]
        self.is_quantile_model: bool = False
        self.dispersion_scales: dict[str, float] = {}

    def load_dependencies(self, slate_date: str) -> None:
        if not INTEL_PATH.exists():
            raise FileNotFoundError(f"Missing intel file: {INTEL_PATH}")

        intel_df = pd.read_csv(INTEL_PATH, encoding="utf-8-sig")
        intel_df.columns = [str(c).strip().upper() for c in intel_df.columns]
        for _, row in intel_df.iterrows():
            p_key = sanitize_name(row.get("PLAYER_NAME", ""))
            if p_key:
                self.intel_db[p_key] = {k: row[k] for k in intel_df.columns}
        print(f"[+] Loaded {len(self.intel_db)} player profiles from {INTEL_PATH.name}")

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
                    self.team_off_rating[abbr] = float(row.get("OFF_RATING", 113.0))
                print(f"[+] Loaded {len(self.team_stats)} team defensive/pace profiles.")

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
                    vac_usg = _safe_float(p_prof.get("USG_PCT_STABLE"), 0.0)
                    last_g = str(p_prof.get("LAST_GAME_DATE", "")).strip()
                    days_out = 999
                    if last_g and last_g.lower() != "nan":
                        try:
                            days_out = (
                                datetime.strptime(slate_date, "%Y-%m-%d")
                                - datetime.strptime(last_g[:10], "%Y-%m-%d")
                            ).days
                        except ValueError:
                            days_out = 999
                    gp_absent = _safe_int(p_prof.get("GP_LOGS"), 0)
                    # Strictly fresh absences (1-3 days); 4+ day absences are already baked into L5 rolling stats
                    if t_abbr and vac_usg >= 0.22 and gp_absent >= 5 and 1 <= days_out <= 3:
                        self.team_vacated_usg[t_abbr] = self.team_vacated_usg.get(t_abbr, 0.0) + vac_usg
                elif any(k in status for k in ("QUESTIONABLE", "DOUBTFUL", "RESTRICTION", "GTD", "DAY-TO-DAY")):
                    limit_min = pd.to_numeric(row.get("RESTRICTION_LIMIT_MIN", 0.0), errors="coerce")
                    base_min = _safe_float(self.intel_db.get(p_key, {}).get("MIN_L10"), 28.0)
                    if pd.notna(limit_min) and limit_min > 0 and base_min > limit_min:
                        self.penalties[p_key] = max(0.65, float(limit_min) / base_min)
                    else:
                        # Props void on DNP: never fabricate a -15% conditional haircut without a verified minutes cap
                        self.gtd_status[p_key] = status
            print(
                f"[+] Injuries loaded: {len(self.scratched_keys)} OUT, "
                f"{len(self.penalties)} min-capped, {len(self.gtd_status)} GTD/Q flagged"
            )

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

        if MANIFEST_PATH.exists():
            manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            self.feature_cols = manifest.get("features", [])
            self.quantiles = manifest.get("quantiles", [0.10, 0.25, 0.50, 0.75, 0.90])
            self.is_quantile_model = str(manifest.get("model_type", "")).startswith("xgb_quantile")
            val_m = manifest.get("validation_metrics", {})
            self.dispersion_scales = {
                m: float(info.get("dispersion_scale", 1.08 if m in ("PTS", "AST", "REB") else 1.0))
                for m, info in val_m.items()
                if isinstance(info, dict)
            }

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
        resolved_team = player_team
        is_home = 0.0
        opp_abbr = "UNK"
        trade_synced = False

        if "@" in matchup:
            parts = [p.strip() for p in matchup.split("@", 1)]
            away_abbr = self.team_lookup.get(parts[0], parts[0][:3])
            home_abbr = self.team_lookup.get(parts[1], parts[1][:3])
            is_neutral_cup = (slate_date, frozenset({away_abbr, home_abbr})) in NEUTRAL_SITE_GAMES
            if player_team == home_abbr:
                is_home = 0.0 if is_neutral_cup else 1.0
                opp_abbr = away_abbr
            elif player_team == away_abbr:
                is_home = 0.0
                opp_abbr = home_abbr
            else:
                # Unknown team post-trade: flag trade_synced and skip speculative home assignment
                resolved_team = "UNK"
                opp_abbr = "UNK"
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
            "GP_PRIOR": _safe_float(profile.get("GP_LOGS"), 10.0),
            "MIN_L5": _safe_float(profile.get("MIN_L5"), _safe_float(profile.get("MIN_STABLE"), 20.0)),
            "MIN_L10": _safe_float(profile.get("MIN_L10"), _safe_float(profile.get("MIN_STABLE"), 20.0)),
            "MIN_SEASON": _safe_float(profile.get("MIN_STABLE"), _safe_float(profile.get("MIN_L10"), 20.0)),
            "PTS_L5": _safe_float(profile.get("PTS_L5"), _safe_float(profile.get("PTS_STABLE"), 10.0)),
            "PTS_L10": _safe_float(profile.get("PTS_L10"), _safe_float(profile.get("PTS_STABLE"), 10.0)),
            "PTS_STD10": _safe_float(profile.get("PTS_STD_10"), 3.5),
            "PTS_SEASON": _safe_float(profile.get("PTS_STABLE"), 10.0),
            "REB_L5": _safe_float(profile.get("REB_L5"), _safe_float(profile.get("REB_STABLE"), 3.5)),
            "REB_L10": _safe_float(profile.get("REB_L10"), _safe_float(profile.get("REB_STABLE"), 3.5)),
            "REB_STD10": _safe_float(profile.get("REB_STD_10"), 2.25),
            "REB_SEASON": _safe_float(profile.get("REB_STABLE"), 3.5),
            "AST_L5": _safe_float(profile.get("AST_L5"), _safe_float(profile.get("AST_STABLE"), 2.5)),
            "AST_L10": _safe_float(profile.get("AST_L10"), _safe_float(profile.get("AST_STABLE"), 2.5)),
            "AST_STD10": _safe_float(profile.get("AST_STD_10"), 1.75),
            "AST_SEASON": _safe_float(profile.get("AST_STABLE"), 2.5),
            "FG3M_L5": _safe_float(profile.get("FG3M_L5"), _safe_float(profile.get("FG3M_STABLE"), 1.0)),
            "FG3M_L10": _safe_float(profile.get("FG3M_L10"), _safe_float(profile.get("FG3M_STABLE"), 1.0)),
            "FG3M_STD10": _safe_float(profile.get("FG3M_STD_10"), 0.95),
            "FG3M_SEASON": _safe_float(profile.get("FG3M_STABLE"), 1.0),
            "EFG_DELTA_L5": _safe_float(profile.get("EFG_DELTA_L5"), 0.0),
            "USG_PCT_STABLE": _safe_float(profile.get("USG_PCT_STABLE"), 0.20),
            "PACE_STABLE": _safe_float(profile.get("PACE_STABLE"), 99.0),
            "KINETIC_RATIO": _safe_float(profile.get("KINETIC_RATIO"), 0.85),
            "FDI": _safe_float(profile.get("FDI"), 0.68),
            "WHISTLE_MULTIPLIER": _safe_float(profile.get("WHISTLE_MULTIPLIER"), 0.98),
            **opp_ctx,
        }
        cols = self.feature_cols or list(combined.keys())
        if not getattr(self, "_warned_missing_feats", False):
            missing = [c for c in cols if c not in combined]
            if missing:
                print(f"[!] Feature contract note: {len(missing)} manifest features defaulted to 0.0: {missing}")
            self._warned_missing_feats = True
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

        if "Is_Live" in props_df.columns:
            props_df = props_df[pd.to_numeric(props_df["Is_Live"], errors="coerce").fillna(0) == 0].copy()

        file_mtime_utc = datetime.fromtimestamp(PROPS_PATH.stat().st_mtime, tz=timezone.utc)
        props_captured_iso = file_mtime_utc.isoformat()
        # Guard against cached in-play props captured after tip-off even when Is_Live is absent
        if "Commence_Time_UTC" in props_df.columns:
            commence_dt = pd.to_datetime(props_df["Commence_Time_UTC"], utc=True, errors="coerce")
            pregame_mask = commence_dt.isna() | (commence_dt > file_mtime_utc)
            dropped_live = int((~pregame_mask).sum())
            if dropped_live > 0:
                print(f"[!] Filtered {dropped_live} in-play prop rows captured after tip-off ({file_mtime_utc.strftime('%H:%M UTC')}).")
            props_df = props_df[pregame_mask].copy()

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
            if opp_abbr == "UNK" or trade_synced:
                continue

            rolling_std = _safe_float(profile.get(f"{market}_STD_10"), 0.95 if market == "FG3M" else 2.5)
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
                        q_raw = [max(0.0, float(v)) for v in raw_pred]
                        # Split-conformal per-market dispersion scale loaded from model_feature_manifest.json
                        disp_scale = self.dispersion_scales.get(market, 1.08 if market in ("PTS", "AST", "REB") else 1.0)
                        if len(q_raw) == 5 and market in ("PTS", "AST", "REB") and abs(disp_scale - 1.0) > 1e-6:
                            q_med = q_raw[2]
                            q_vec = [max(0.0, q_med + disp_scale * (v - q_med)) for v in q_raw]
                        else:
                            q_vec = q_raw
                        if len(q_vec) == 5:
                            mean_val = max(0.1, float(np.dot(q_vec, [0.15, 0.225, 0.25, 0.225, 0.15])))
                        else:
                            mean_val = max(0.1, q_vec[len(q_vec) // 2])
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

            # --- Exogenous Real-Time Context Only (Zero Double-Counting) ---
            if p_key in self.penalties:
                mean_val *= self.penalties[p_key]
                triggers.append(f"MIN_CAP({self.penalties[p_key]:.2f}x)")
            elif p_key in self.gtd_status:
                triggers.append(f"GTD({self.gtd_status[p_key][:1]})")

            # Referee crew heuristics disabled (degraded graded Brier 0.2426 vs BASE 0.2368)
            usg_pct = _safe_float(profile.get("USG_PCT_STABLE"), 0.20)
            vacated_usg = self.team_vacated_usg.get(player_team, 0.0)
            if market == "PTS" and vacated_usg >= 0.25 and usg_pct >= 0.20:
                vac_boost = 1.0 + min(0.025, vacated_usg * 0.06)
                mean_val *= vac_boost
                triggers.append(f"F09_VAC({vac_boost:.3f}x)")

            spread_raw = pd.to_numeric(row.get("Spread_Home"), errors="coerce")
            if pd.notna(spread_raw) and abs(float(spread_raw)) >= 12.5 and usg_pct >= 0.26:
                mean_val *= 0.97
                triggers.append(f"F24_BLOWOUT({abs(float(spread_raw)):.1f})")

            # Residual Game-Total Anchor (damped surprise vs team-rating implied total; neutral on REB)
            total_raw = pd.to_numeric(row.get("Game_Total"), errors="coerce")
            if pd.notna(total_raw) and 170.0 <= float(total_raw) <= 275.0 and market in ("PTS", "AST", "FG3M"):
                tm_off = self.team_off_rating.get(player_team, 113.0)
                tm_def = self.team_stats.get(player_team, {}).get("OPP_DEF_RATING", 113.0)
                tm_pace = self.team_stats.get(player_team, {}).get("OPP_PACE", 99.0)
                opp_off = self.team_off_rating.get(opp_abbr, 113.0)
                opp_def = self.team_stats.get(opp_abbr, {}).get("OPP_DEF_RATING", 113.0)
                opp_pace = self.team_stats.get(opp_abbr, {}).get("OPP_PACE", 99.0)
                exp_pace = 0.5 * (tm_pace + opp_pace)
                exp_total = (0.5 * (tm_off + opp_def) + 0.5 * (opp_off + tm_def)) * (exp_pace / 100.0)
                if exp_total > 150.0:
                    total_surprise = (float(total_raw) / exp_total) - 1.0
                    if abs(total_surprise) >= 0.025:
                        elast = {"PTS": 0.50, "AST": 0.45, "FG3M": 0.40}[market]
                        tot_mult = max(0.93, min(1.07, 1.0 + elast * total_surprise))
                        mean_val *= tot_mult
                        triggers.append(f"TOT({tot_mult:.3f}x)")

            garbage_share = _safe_float(profile.get("GARBAGE_SHOT_SHARE"), 0.0)
            if market in ("PTS", "FG3M") and garbage_share > 0.25:
                mean_val *= 0.95
                triggers.append(f"PBP_GARB({garbage_share:.0%})")

            # Anti-Poisoning Governor: cap post-model drift to +/-25%
            shift = mean_val / max(0.1, baseline_mean)
            if shift > 1.25:
                mean_val = baseline_mean * 1.25
            elif shift < 0.75:
                mean_val = baseline_mean * 0.75

            exog_mult = mean_val / max(0.1, baseline_mean)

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

                fair_over, fair_under, is_two_way = compute_novig_probs(over_odds_raw, under_odds_raw)
                vig_over = odds_to_implied_prob(over_odds_raw)
                vig_under = odds_to_implied_prob(under_odds_raw)
                if fair_over is None or vig_over is None:
                    continue

                if q_vec is not None and market != "FG3M":
                    raw_over = interp_quantile_over_prob(milestone, self.quantiles, q_vec, scale_mult=exog_mult)
                else:
                    raw_over = fallback_over_prob(milestone, mean_val, std_val, market)

                # Anchor Bayesian pooling to multi-book consensus when available at the same milestone
                cons_ms = pd.to_numeric(row.get("Consensus_Milestone"), errors="coerce")
                cons_p = pd.to_numeric(row.get("Consensus_NoVig_Over"), errors="coerce")
                prior_over = (
                    float(cons_p)
                    if (pd.notna(cons_ms) and pd.notna(cons_p) and abs(float(cons_ms) - milestone) < 1e-6)
                    else fair_over
                )
                base_w = MARKET_MODEL_WEIGHTS.get(market, 0.18)
                model_weight = base_w if is_two_way else round(base_w * 0.70, 3)
                cal_over = log_odds_pool(raw_over, prior_over, weight_model=model_weight)
                prob_over = round(max(0.50, min(99.50, cal_over * 100.0)), 2)
                prob_under = round(100.0 - prob_over, 2)

                over_american = int(float(over_odds_raw))
                ev_over = round((prob_over / 100.0) - fair_over, 4)
                ret_over = round((prob_over / 100.0) * american_to_decimal(over_american) - 1.0, 4)
                cand_over = {
                    "Side": "OVER",
                    "Book": book_name,
                    "Milestone": milestone,
                    "Odds": over_american,
                    "Model_Prob_%": prob_over,
                    "NoVig_Prob_%": round(fair_over * 100.0, 2),
                    "Vig_Prob_%": round(vig_over * 100.0, 2),
                    "EV_Edge": ev_over,
                    "EV_Return": ret_over,
                    "Two_Way": is_two_way,
                }
                if best_offer is None or cand_over["EV_Return"] > best_offer["EV_Return"]:
                    best_offer = cand_over

                if self.side == "both" and is_two_way and fair_under is not None and vig_under is not None:
                    under_american = int(float(under_odds_raw))
                    ev_under = round((prob_under / 100.0) - fair_under, 4)
                    ret_under = round((prob_under / 100.0) * american_to_decimal(under_american) - 1.0, 4)
                    cand_under = {
                        "Side": "UNDER",
                        "Book": book_name,
                        "Milestone": milestone,
                        "Odds": under_american,
                        "Model_Prob_%": prob_under,
                        "NoVig_Prob_%": round(fair_under * 100.0, 2),
                        "Vig_Prob_%": round(vig_under * 100.0, 2),
                        "EV_Edge": ev_under,
                        "EV_Return": ret_under,
                        "Two_Way": is_two_way,
                    }
                    if best_offer is None or cand_under["EV_Return"] > best_offer["EV_Return"]:
                        best_offer = cand_under

            if best_offer is None:
                continue

            gp_prior = _safe_float(profile.get("GP_LOGS"), 0.0)
            req_edge = self.min_ev if best_offer["Side"] == "OVER" else (self.min_ev + 0.005)
            gtd_ok = self.allow_gtd or (p_key not in self.gtd_status)
            min_l10 = _safe_float(profile.get("MIN_L10"), _safe_float(profile.get("MIN_STABLE"), 0.0))
            role_ok = (min_l10 >= 18.0) if market == "REB" else (usg_pct >= self.min_usage)
            base_gate = (
                gtd_ok
                and role_ok
                and gp_prior >= 5.0
                and 42.0 <= best_offer["Model_Prob_%"] <= 72.0
                and best_offer["EV_Edge"] <= self.max_ev
            )
            is_buy = (
                base_gate
                and best_offer["EV_Edge"] >= req_edge
                and best_offer["EV_Return"] >= 0.020
            )
            is_lean = (
                not is_buy
                and base_gate
                and best_offer["EV_Edge"] >= max(0.035, req_edge)
                and 0.010 <= best_offer["EV_Return"] < 0.020
            )
            action = (
                f"BUY {best_offer['Side']}"
                if is_buy
                else (f"LEAN {best_offer['Side']}" if is_lean else "PASS")
            )
            kelly_stake = (
                calc_fractional_kelly(best_offer["Model_Prob_%"] / 100.0, best_offer["Odds"], fraction=0.25, cap=0.02)
                if is_buy
                else (
                    calc_fractional_kelly(best_offer["Model_Prob_%"] / 100.0, best_offer["Odds"], fraction=0.10, cap=0.01)
                    if is_lean
                    else 0.0
                )
            )

            sim_records.append(
                {
                    "Game_Date": slate_date,
                    "Props_Captured_UTC": props_captured_iso,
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
                    "EV_Return": best_offer["EV_Return"],
                    "Kelly_025x": kelly_stake,
                    "USG_PCT": round(usg_pct, 3),
                    "Triggers": "|".join(triggers) if triggers else "BASE",
                    "Action": action,
                }
            )

        if not sim_records:
            print("[!] Zero new pre-tipoff predictions generated (all games on cached board already commenced).")
            return

        SIM_DIR.mkdir(parents=True, exist_ok=True)
        slate_out = SIM_DIR / f"APEX_SLATE_{slate_date}.csv"

        df_new = pd.DataFrame(sim_records)

        # Preserve earlier pre-tipoff rows for games that have already commenced
        if slate_out.exists():
            df_prev = pd.read_csv(slate_out, encoding="utf-8-sig")
            if not df_prev.empty and "Matchup" in df_prev.columns:
                active_matchups = set(df_new["Matchup"].unique())
                df_locked = df_prev[~df_prev["Matchup"].isin(active_matchups)]
                df_all = pd.concat([df_locked, df_new], ignore_index=True)
            else:
                df_all = df_new
        else:
            df_all = df_new

        df_all = df_all.sort_values(by=["EV_Return", "Model_Prob_%"], ascending=[False, False])
        df_all.to_csv(slate_out, index=False, encoding="utf-8-sig")

        df_ev = df_all[df_all["Action"].str.startswith("BUY")].copy()

        df_parlay = (
            df_ev.sort_values(by=["Team", "Market", "EV_Return"], ascending=[True, True, False])
            .drop_duplicates(subset=["Team", "Market"], keep="first")
            .sort_values(by="EV_Return", ascending=False)
        )
        if self.max_per_game > 0 and "Matchup" in df_parlay.columns:
            df_parlay = df_parlay.groupby("Matchup", as_index=False).head(self.max_per_game).sort_values(by="EV_Return", ascending=False)
        parlay_out = SIM_DIR / f"PARLAY_EV_SELECTIONS_{slate_date}.csv"
        df_parlay.to_csv(parlay_out, index=False, encoding="utf-8-sig")

        print(f"\n[+] Full Calibrated Slate ({len(df_all)} lines) -> {slate_out}")
        print(f"[+] High-EV Parlay Picks ({len(df_parlay)} lines) -> {parlay_out}")
        cols = [
            "Matchup", "Player", "Market", "Side", "Book",
            "Milestone", "Odds", "Expected_Target", "Model_Prob_%", "NoVig_Prob_%", "EV_Edge", "EV_Return", "Kelly_025x", "Triggers"
        ]
        if not df_parlay.empty:
            print("\n--- TOP CALIBRATED NO-VIG EV SELECTIONS (BUY | 0.25x KELLY) ---")
            print(df_parlay[cols].head(15).to_string(index=False))
        df_lean = df_all[df_all["Action"].str.startswith("LEAN", na=False)].copy()
        if not df_lean.empty:
            print("\n--- TOP LEAN STRAIGHT PLAYS (0.10x KELLY | EXCLUDED FROM PARLAYS) ---")
            print(df_lean[cols].head(10).to_string(index=False))
        print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified Quantile Apex Simulation & No-Vig EV Engine (V7.5)")
    parser.add_argument("--include-alternates", action="store_true", help="Include alternate ladder lines.")
    parser.add_argument("--min-ev", type=float, default=0.025, help="Minimum no-vig probability edge threshold (default: 0.025).")
    parser.add_argument("--max-ev", type=float, default=0.10, help="Maximum plausible no-vig probability edge threshold (default: 0.10).")
    parser.add_argument("--side", choices=["over", "both"], default="both", help="Evaluate Overs only or both Overs and Unders.")
    parser.add_argument("--max-per-game", type=int, default=1, help="Max parlay legs per matchup (default: 1).")
    parser.add_argument("--date", type=str, default="", help="Expected slate date (YYYY-MM-DD).")
    parser.add_argument("--allow-gtd", action="store_true", help="Allow BUY signals on QUESTIONABLE/GTD players without verified minutes caps.")
    args = parser.parse_args()

    engine = UnifiedApexEngine(
        min_ev=args.min_ev,
        max_ev=args.max_ev,
        side=args.side,
        max_per_game=args.max_per_game,
        allow_gtd=args.allow_gtd,
    )
    engine.run(include_alternates=args.include_alternates, target_date=args.date)
