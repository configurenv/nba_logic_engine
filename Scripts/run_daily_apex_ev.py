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
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from nba_api.stats.static import teams as nba_static_teams
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.stats import nbinom, norm, poisson, skewnorm

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent.parent
PROPS_PATH = BASE_DIR / "Prop Master" / "hybrid_prop_master.csv"
PLAYABLE_BOARD_PATH = BASE_DIR / "Prop Master" / "playable_book_board.csv"
MANUAL_PROPS_PATH = BASE_DIR / "Prop Master" / "manual_prop_master_backup.csv"
INTEL_PATH = BASE_DIR / "Logs" / "QUANTUM_STABILIZED_INTEL.csv"
TEAM_STATS_PATH = BASE_DIR / "Logs" / "League_Advanced_Stats.csv"
OPP_ALLOW_PATH = BASE_DIR / "Logs" / "Team_Opponent_Allowances.csv"
INJURY_PATH = BASE_DIR / "Logs" / "Injury_report.csv"
REFEREE_PATH = BASE_DIR / "Logs" / "Referee_Tracker_V2.csv"
MANIFEST_PATH = BASE_DIR / "Models" / "model_feature_manifest.json"
SIM_DIR = BASE_DIR / "Logs" / "Simulations"

MIN_BRAIN_PATH = BASE_DIR / "Models" / "omega_actual_min_brain.json"
BRAIN_PATHS = {
    "PTS": BASE_DIR / "Models" / "omega_actual_pts_brain.json",
    "AST": BASE_DIR / "Models" / "omega_actual_ast_brain.json",
    "REB": BASE_DIR / "Models" / "omega_actual_reb_brain.json",
    "FG3M": BASE_DIR / "Models" / "omega_actual_fg3m_brain.json",
}

MARKET_MODEL_WEIGHTS = {
    "PTS": 0.15,
    "REB": 0.22,
    "AST": 0.15,
    "FG3M": 0.12,
}
MAX_SHOCK_LOGIT_DIV = 1.35

# Out-of-sample logit recalibration fallback (intercept, slope) applied before Bayesian pooling
MARKET_LOGIT_CALIBRATION = {
    "PTS": (0.00, 0.85),
    "REB": (0.00, 0.85),
    "AST": (0.00, 0.85),
    "FG3M": (0.00, 0.82),
}
# Live-market residual temperature dampening (aligned to V3.9 Test B OOS BSS_Prior optimum)
MARKET_RESIDUAL_TEMP = {
    "PTS": 0.96,
    "REB": 0.98,
    "AST": 0.85,
    "FG3M": 0.85,
}
MANIFEST_INTERCEPT_SHRINK = 0.65
MANIFEST_INTERCEPT_CAP = 0.065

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
    lookup["SA SPURS"] = "SAS"
    lookup["CLE CAVALIERS"] = "CLE"
    lookup["DEN NUGGETS"] = "DEN"
    lookup["POR TRAIL BLAZERS"] = "POR"
    lookup["GS WARRIORS"] = "GSW"
    lookup["NO PELICANS"] = "NOP"
    lookup["NY KNICKS"] = "NYK"
    lookup["OKC THUNDER"] = "OKC"
    return lookup


def normalize_market(raw_prop_type: str, include_alternates: bool = False) -> str | None:
    m = re.sub(r"[\s\-]+", "_", str(raw_prop_type).upper().strip())
    m = re.sub(r"_(?:O/U|OVER/UNDER|OU)$", "", m)
    if "ALTERNATE" in m:
        if not include_alternates:
            return None
        m = m.replace("_ALTERNATE", "").replace("ALTERNATE_", "")
    if m.startswith("PLAYER_"):
        m = m[len("PLAYER_"):]
    mapping = {
        "POINTS": "PTS",
        "PTS": "PTS",
        "ASSISTS": "AST",
        "AST": "AST",
        "REBOUNDS": "REB",
        "REB": "REB",
        "THREES": "FG3M",
        "THREES_MADE": "FG3M",
        "THREE_POINTERS": "FG3M",
        "THREE_POINTERS_MADE": "FG3M",
        "3_POINTERS": "FG3M",
        "3_POINTERS_MADE": "FG3M",
        "3P_MADE": "FG3M",
        "3PT_MADE": "FG3M",
        "3PT_FG": "FG3M",
        "3P_FG": "FG3M",
        "3PT_FGM": "FG3M",
        "3P_FGM": "FG3M",
        "3_PT_FG": "FG3M",
        "3_PT_FGM": "FG3M",
        "3PM": "FG3M",
        "3PT": "FG3M",
        "3PTM": "FG3M",
        "FG3M": "FG3M",
    }
    if m in mapping:
        return mapping[m]
    return None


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
    # Power de-vig for 1-way offers: k=1.072 matches -110/-110 half-vig with favorite-longshot scaling
    fair_one_way = max(0.03, min(0.97, float(p_over ** 1.072)))
    return fair_one_way, 1.0 - fair_one_way, False


def calc_fractional_kelly(prob_win: float, american_odds: float, fraction: float = 0.25, cap: float = 0.02) -> float:
    b = american_to_decimal(american_odds) - 1.0
    if b <= 0:
        return 0.0
    q = 1.0 - prob_win
    full_kelly = max(0.0, (b * prob_win - q) / b)
    return round(min(cap, full_kelly * fraction), 4)


def apply_logit_calibration(p_raw: float, intercept: float = 0.0, slope: float = 1.0) -> float:
    """Applies out-of-sample Platt logit calibration before Bayesian pooling."""
    rc = max(1e-4, min(1.0 - 1e-4, float(p_raw)))
    z = max(-10.0, min(10.0, float(intercept) + float(slope) * math.log(rc / (1.0 - rc))))
    return 1.0 / (1.0 + math.exp(-z))


def log_odds_pool(
    p_model: float,
    p_market: float,
    weight_model: float = 0.16,
    huber_core: float = 0.90,
    huber_tail: float = 0.50,
) -> float:
    """Piecewise Soft-Huber log-odds pool: exact linear inside +/-0.90 logits, smooth cap at 1.40."""
    pm = max(1e-4, min(1.0 - 1e-4, float(p_model)))
    pk = max(1e-4, min(1.0 - 1e-4, float(p_market)))
    logit_m = math.log(pm / (1.0 - pm))
    logit_k = math.log(pk / (1.0 - pk))
    delta = logit_m - logit_k
    if huber_core > 0.0 and abs(delta) > huber_core:
        sign = 1.0 if delta >= 0.0 else -1.0
        delta = sign * (huber_core + huber_tail * math.tanh((abs(delta) - huber_core) / huber_tail))
    pooled_logit = logit_k + (weight_model * delta)
    return 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, pooled_logit))))


def interp_quantile_over_prob(
    milestone: float,
    quantiles: list[float],
    q_vals: list[float],
    scale_mult: float = 1.0,
) -> float:
    """Computes P(Y > milestone) via monotone PCHIP CDF with right-continuous tie collapse."""
    shifted = np.sort(np.maximum(0.0, np.array(q_vals, dtype=float) * max(0.5, float(scale_mult))))
    qs = np.array(quantiles, dtype=float)

    # Collapse identical knots (e.g., zero-inflated FG3M/AST) to highest CDF probability
    knot_map: dict[float, float] = {}
    for x_val, q_prob in zip(shifted, qs):
        xk = round(float(x_val), 6)
        knot_map[xk] = max(knot_map.get(xk, 0.0), float(q_prob))
    ux = np.array(sorted(knot_map.keys()), dtype=float)
    uq = np.array([knot_map[k] for k in ux], dtype=float)

    if len(ux) < 2:
        base_x = float(ux[0]) if len(ux) == 1 else 0.0
        if milestone <= base_x:
            cdf_deg = float(uq[0]) * math.exp(-max(0.0, base_x - milestone) / 0.75) if len(uq) == 1 else 0.50
        else:
            tail_q = float(uq[0]) if len(uq) == 1 else 0.50
            cdf_deg = 1.0 - max(0.055, (1.0 - min(0.90, tail_q)) * math.exp(-(milestone - base_x) / 0.75))
        return float(max(0.055, min(0.945, 1.0 - max(0.0, min(1.0, cdf_deg)))))

    iqr_span = max(0.75, (ux[-1] - ux[0]) / 2.56)
    if milestone <= ux[0]:
        left_span = max(0.75, ux[1] - ux[0], 0.5 * iqr_span)
        cdf_val = uq[0] * math.exp(-max(0.0, ux[0] - milestone) / left_span)
    elif milestone >= ux[-1]:
        right_span = max(0.75, ux[-1] - ux[-2], 0.5 * iqr_span)
        tail_rem = (1.0 - uq[-1]) * math.exp(-max(0.0, milestone - ux[-1]) / right_span)
        cdf_val = 1.0 - tail_rem
    elif len(ux) >= 3:
        pchip = PchipInterpolator(ux, uq, extrapolate=False)
        cdf_val = float(pchip(milestone))
    else:
        cdf_val = float(np.interp(milestone, ux, uq))

    cdf_val = max(0.0, min(1.0, cdf_val))
    return float(max(0.055, min(0.945, 1.0 - cdf_val)))


def fallback_over_prob(milestone: float, mean: float, std: float, market: str) -> float:
    k = math.floor(milestone)
    if market == "FG3M" or mean < 4.0:
        mu = max(0.05, mean)
        var = max(mu * 1.05, min(std ** 2, mu * 2.25))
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
        self.opp_allowances: dict[str, dict] = {}
        self.team_off_rating: dict[str, float] = {}
        self.scratched_keys: set[str] = set()
        self.team_vacated_usg: dict[str, float] = {}
        self.player_vac_usg_contrib: dict[str, float] = {}
        self.team_vacated_min: dict[str, float] = {}
        self.player_vac_min_contrib: dict[str, float] = {}
        self.penalties: dict[str, float] = {}
        self.min_caps: dict[str, float] = {}
        self.gtd_status: dict[str, str] = {}
        self.referee_mods: dict[str, dict] = {}
        self.xgb_models: dict = {}
        self.min_model = None
        self.min_feature_cols: list[str] = []
        self.feature_cols: list[str] = []
        self.market_feature_cols: dict[str, list[str]] = {}
        self.quantiles: list[float] = [0.10, 0.25, 0.50, 0.75, 0.90]
        self.is_quantile_model: bool = False
        self.dispersion_scales: dict[str, float] = {}
        self.logit_calibration: dict[str, tuple[float, float]] = {}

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

        if OPP_ALLOW_PATH.exists():
            oa_df = pd.read_csv(OPP_ALLOW_PATH, encoding="utf-8-sig")
            oa_df.columns = [str(c).strip().upper() for c in oa_df.columns]
            if "TEAM_ABBREVIATION" in oa_df.columns:
                for _, row in oa_df.iterrows():
                    abbr = str(row["TEAM_ABBREVIATION"]).strip().upper()
                    self.opp_allowances[abbr] = {
                        "OPP_PTS_ALLOWED_PG": _safe_float(row.get("OPP_PTS_ALLOWED_PG"), 113.5),
                        "OPP_REB_ALLOWED_PG": _safe_float(row.get("OPP_REB_ALLOWED_PG"), 44.0),
                        "OPP_AST_ALLOWED_PG": _safe_float(row.get("OPP_AST_ALLOWED_PG"), 26.0),
                        "OPP_FG3M_ALLOWED_PG": _safe_float(row.get("OPP_FG3M_ALLOWED_PG"), 13.0),
                        "TEAM_NET_RTG_PIT": _safe_float(row.get("TEAM_NET_RTG_PIT"), 0.0),
                    }
                print(f"[+] Loaded {len(self.opp_allowances)} team opponent-allowance profiles.")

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
                    # Fresh absences (0-12 days, aligned with team_vacated_min before L10 absorbs star usage)
                    if t_abbr and vac_usg >= 0.22 and gp_absent >= 5 and 0 <= days_out <= 12:
                        self.team_vacated_usg[t_abbr] = self.team_vacated_usg.get(t_abbr, 0.0) + vac_usg
                        self.player_vac_usg_contrib[p_key] = vac_usg
                    vac_min = _safe_float(p_prof.get("MIN_L5"), _safe_float(p_prof.get("MIN_STABLE"), 0.0))
                    if t_abbr and vac_min >= 15.0 and gp_absent >= 3 and 0 <= days_out <= 12:
                        self.team_vacated_min[t_abbr] = self.team_vacated_min.get(t_abbr, 0.0) + vac_min
                        self.player_vac_min_contrib[p_key] = vac_min
                elif "DOUBTFUL" in status:
                    # Rule C: Block betting on DOUBTFUL player; only redistribute fresh absences (0-3 days)
                    self.gtd_status[p_key] = "DOUBTFUL"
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
                    if t_abbr and vac_usg >= 0.22 and gp_absent >= 5 and 0 <= days_out <= 12:
                        self.team_vacated_usg[t_abbr] = self.team_vacated_usg.get(t_abbr, 0.0) + (0.65 * vac_usg)
                        self.player_vac_usg_contrib[p_key] = 0.65 * vac_usg
                    vac_min = _safe_float(p_prof.get("MIN_L5"), _safe_float(p_prof.get("MIN_STABLE"), 0.0))
                    if t_abbr and vac_min >= 15.0 and gp_absent >= 3 and 0 <= days_out <= 12:
                        self.team_vacated_min[t_abbr] = self.team_vacated_min.get(t_abbr, 0.0) + (0.65 * vac_min)
                        self.player_vac_min_contrib[p_key] = 0.65 * vac_min
                else:
                    # Apply verified RESTRICTION_LIMIT_MIN regardless of PROBABLE/AVAILABLE/GTD status
                    limit_min = pd.to_numeric(row.get("RESTRICTION_LIMIT_MIN", 0.0), errors="coerce")
                    base_min = _safe_float(self.intel_db.get(p_key, {}).get("MIN_L10"), 28.0)
                    if pd.notna(limit_min) and float(limit_min) > 0.0 and base_min > float(limit_min):
                        self.min_caps[p_key] = float(limit_min)
                        self.penalties[p_key] = max(0.50, float(limit_min) / base_min)
                    elif any(k in status for k in ("QUESTIONABLE", "RESTRICTION", "GTD", "DAY-TO-DAY")):
                        self.gtd_status[p_key] = status
            print(
                f"[+] Injuries loaded: {len(self.scratched_keys)} OUT, "
                f"{len(self.min_caps)} min-capped, {len(self.gtd_status)} GTD/Q flagged"
            )

        if REFEREE_PATH.exists():
            ref_df = pd.read_csv(REFEREE_PATH, encoding="utf-8-sig")
            ref_df.columns = [str(c).strip() for c in ref_df.columns]
            if "Date" in ref_df.columns:
                today_refs = ref_df[ref_df["Date"].astype(str).str.strip() == slate_date]
                for _, row in today_refs.iterrows():
                    raw_game = str(row.get("Game", "")).upper().replace(" ", "")
                    mod = {
                        "PTS": _safe_float(row.get("PTS_Modifier"), 1.0),
                        "AST": _safe_float(row.get("AST_Modifier"), 1.0),
                        "REB": _safe_float(row.get("REB_Modifier"), 1.0),
                        "FG3M": _safe_float(row.get("3PM_Modifier"), 1.0),
                        "PACE": _safe_float(row.get("Pace_Factor"), 99.0) / 99.0,
                    }
                    self.referee_mods[raw_game] = mod
                    if "@" in raw_game:
                        a, h = raw_game.split("@", 1)
                        self.referee_mods[f"{h}@{a}"] = mod
                print(f"[+] Referee crew sheet loaded for {slate_date}: {len(today_refs)} games (post-hoc mult disabled)")

        if MANIFEST_PATH.exists():
            manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            self.feature_cols = manifest.get("features", [])
            self.market_feature_cols = manifest.get("market_features", {})
            self.min_feature_cols = manifest.get("min_features", [])
            self.quantiles = manifest.get("quantiles", [0.10, 0.25, 0.50, 0.75, 0.90])
            self.is_quantile_model = str(manifest.get("model_type", "")).startswith("xgb_quantile")
            val_m = manifest.get("validation_metrics", {})
            self.dispersion_scales = {
                m: float(info.get("dispersion_scale", 1.08 if m in ("PTS", "AST", "REB") else 1.0))
                for m, info in val_m.items()
                if isinstance(info, dict)
            }
            self.logit_calibration = {}
            for m, info in val_m.items():
                if isinstance(info, dict) and ("logit_slope" in info):
                    raw_a = float(info.get("logit_intercept", 0.0))
                    raw_b = float(info.get("logit_slope", 1.0))
                    shrunk_a = max(-MANIFEST_INTERCEPT_CAP, min(MANIFEST_INTERCEPT_CAP, raw_a * MANIFEST_INTERCEPT_SHRINK))
                    damped_b = max(0.55, min(1.00, raw_b * MARKET_RESIDUAL_TEMP.get(m, 0.85)))
                    self.logit_calibration[m] = (round(shrunk_a, 4), round(damped_b, 4))

        if XGB_AVAILABLE:
            for market, path in BRAIN_PATHS.items():
                if path.exists():
                    try:
                        bst = xgb.Booster()
                        bst.load_model(str(path))
                        self.xgb_models[market] = bst
                    except Exception as exc:
                        print(f"[-] Failed loading {market} brain: {exc}")
            if MIN_BRAIN_PATH.exists():
                try:
                    mbst = xgb.Booster()
                    mbst.load_model(str(MIN_BRAIN_PATH))
                    self.min_model = mbst
                except Exception as exc:
                    print(f"[-] Failed loading MIN brain: {exc}")
            min_tag = " + Stage-1 MIN brain" if self.min_model is not None else ""
            print(f"[+] Mounted {len(self.xgb_models)} XGBoost brains{min_tag} (quantiles={self.quantiles})")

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

    def _build_feature_row(self, profile: dict, is_home: float, opp_abbr: str, rest_days: float, is_b2b: float, cols: list[str] | None = None, min_hat: float | None = None, team_vac_min: float = 0.0) -> list[float]:
        opp_ctx = self.team_stats.get(opp_abbr, {"OPP_DEF_RATING": 112.0, "OPP_PACE": 99.0, "OPP_REB_PCT": 0.50})
        opp_all = self.opp_allowances.get(
            opp_abbr,
            {
                "OPP_PTS_ALLOWED_PG": 113.5,
                "OPP_REB_ALLOWED_PG": 44.0,
                "OPP_AST_ALLOWED_PG": 26.0,
                "OPP_FG3M_ALLOWED_PG": 13.0,
                "TEAM_NET_RTG_PIT": 0.0,
            },
        )
        tm_abbr = str(profile.get("TEAM_ABBR", "")).strip().upper()
        tm_net_rtg = self.opp_allowances.get(tm_abbr, {}).get("TEAM_NET_RTG_PIT", 0.0)
        opp_net_rtg = opp_all.get("TEAM_NET_RTG_PIT", 0.0)
        abs_net_rtg_diff = round(abs(tm_net_rtg - opp_net_rtg), 3)
        eff_min = float(min_hat) if min_hat is not None else _safe_float(profile.get("MIN_L10"), 20.0)
        tsa_pm = _safe_float(profile.get("TSA_PM_PIT"), 0.400)
        ts_pct = _safe_float(profile.get("TS_PCT_PIT"), 0.575)
        fg3a_pm = _safe_float(profile.get("FG3A_PM_PIT"), 0.155)
        fg3_pct = _safe_float(profile.get("FG3_PCT_PIT"), 0.360)
        pts_sea = _safe_float(profile.get("PTS_STABLE"), 10.0)
        reb_sea = _safe_float(profile.get("REB_STABLE"), 3.5)
        fg3m_sea = _safe_float(profile.get("FG3M_STABLE"), 1.0)
        combined = {
            "IS_HOME": is_home,
            "REST_DAYS": rest_days,
            "IS_B2B": is_b2b,
            "GP_PRIOR": _safe_float(profile.get("GP_LOGS"), 10.0),
            "MIN_L3": _safe_float(profile.get("MIN_L3"), _safe_float(profile.get("MIN_L5"), _safe_float(profile.get("MIN_STABLE"), 20.0))),
            "MIN_L5": _safe_float(profile.get("MIN_L5"), _safe_float(profile.get("MIN_STABLE"), 20.0)),
            "MIN_L10": _safe_float(profile.get("MIN_L10"), _safe_float(profile.get("MIN_STABLE"), 20.0)),
            "MIN_L3_DELTA": _safe_float(profile.get("MIN_L3_DELTA"), _safe_float(profile.get("MIN_L3"), 20.0) - _safe_float(profile.get("MIN_L10"), 20.0)),
            "MIN_STD10": _safe_float(profile.get("MIN_STD_10"), 4.5),
            "MIN_SEASON": _safe_float(profile.get("MIN_STABLE"), _safe_float(profile.get("MIN_L10"), 20.0)),
            "PTS_L5": _safe_float(profile.get("PTS_L5"), pts_sea),
            "PTS_L10": _safe_float(profile.get("PTS_L10"), pts_sea),
            "PTS_STD10": _safe_float(profile.get("PTS_STD_10"), 3.5),
            "PTS_SEASON": pts_sea,
            "REB_L5": _safe_float(profile.get("REB_L5"), reb_sea),
            "REB_L10": _safe_float(profile.get("REB_L10"), reb_sea),
            "REB_STD10": _safe_float(profile.get("REB_STD_10"), 2.25),
            "REB_SEASON": reb_sea,
            "AST_L5": _safe_float(profile.get("AST_L5"), _safe_float(profile.get("AST_STABLE"), 2.5)),
            "AST_L10": _safe_float(profile.get("AST_L10"), _safe_float(profile.get("AST_STABLE"), 2.5)),
            "AST_STD10": _safe_float(profile.get("AST_STD_10"), 1.75),
            "AST_SEASON": _safe_float(profile.get("AST_STABLE"), 2.5),
            "FG3M_L5": _safe_float(profile.get("FG3M_L5"), fg3m_sea),
            "FG3M_L10": _safe_float(profile.get("FG3M_L10"), fg3m_sea),
            "FG3M_STD10": _safe_float(profile.get("FG3M_STD_10"), 0.95),
            "FG3M_SEASON": fg3m_sea,
            "FGA_L5": _safe_float(profile.get("FGA_L5"), pts_sea * 0.80),
            "FGA_L10": _safe_float(profile.get("FGA_L10"), pts_sea * 0.80),
            "FG3A_L5": _safe_float(profile.get("FG3A_L5"), fg3m_sea * 2.75),
            "FG3A_L10": _safe_float(profile.get("FG3A_L10"), fg3m_sea * 2.75),
            "FTA_L10": _safe_float(profile.get("FTA_L10"), pts_sea * 0.22),
            "OREB_L10": _safe_float(profile.get("OREB_L10"), reb_sea * 0.25),
            "DREB_L10": _safe_float(profile.get("DREB_L10"), reb_sea * 0.75),
            "TOV_L10": _safe_float(profile.get("TOV_L10"), 1.2),
            "PF_L10": _safe_float(profile.get("PF_L10"), 2.0),
            "FG3_PCT_PIT": _safe_float(profile.get("FG3_PCT_PIT"), 0.360),
            "FG3A_RATE_PIT": _safe_float(profile.get("FG3A_RATE_PIT"), 0.380),
            "FTA_RATE_PIT": _safe_float(profile.get("FTA_RATE_PIT"), 0.240),
            "DREB_SHARE_PIT": _safe_float(profile.get("DREB_SHARE_PIT"), 0.121),
            "REB_SHARE_PIT": _safe_float(profile.get("REB_SHARE_PIT"), 0.118),
            "AST_SHARE_PIT": _safe_float(profile.get("AST_SHARE_PIT"), 0.073),
            "EFG_DELTA_L5": _safe_float(profile.get("EFG_DELTA_L5"), 0.0),
            "USG_PCT_STABLE": _safe_float(profile.get("USG_PCT_STABLE"), 0.20),
            "PACE_STABLE": _safe_float(profile.get("PACE_STABLE"), 99.0),
            "KINETIC_RATIO": _safe_float(profile.get("KINETIC_RATIO"), 0.85),
            "FDI": _safe_float(profile.get("FDI"), 0.68),
            "WHISTLE_MULTIPLIER": _safe_float(profile.get("WHISTLE_MULTIPLIER"), 0.98),
            "EARLY_FOUL_RATE_PIT": _safe_float(profile.get("EARLY_FOUL_RATE_PIT"), 0.060),
            "Q4_SHOT_SHARE_PIT": _safe_float(profile.get("Q4_SHOT_SHARE_PIT"), 0.240),
            "TEAM_VACATED_MIN_PIT": float(team_vac_min),
            "MIN_HAT": float(min_hat) if min_hat is not None else _safe_float(profile.get("MIN_L10"), 20.0),
            "PTS_PM_PIT": _safe_float(profile.get("PTS_PM_PIT"), 0.460),
            "REB_PM_PIT": _safe_float(profile.get("REB_PM_PIT"), 0.180),
            "AST_PM_PIT": _safe_float(profile.get("AST_PM_PIT"), 0.110),
            "FG3M_PM_PIT": _safe_float(profile.get("FG3M_PM_PIT"), 0.055),
            "PTS_RXM_PROJ": round(_safe_float(profile.get("PTS_PM_PIT"), 0.460) * (float(min_hat) if min_hat is not None else _safe_float(profile.get("MIN_L10"), 20.0)), 3),
            "REB_RXM_PROJ": round(_safe_float(profile.get("REB_PM_PIT"), 0.180) * (float(min_hat) if min_hat is not None else _safe_float(profile.get("MIN_L10"), 20.0)), 3),
            "AST_RXM_PROJ": round(_safe_float(profile.get("AST_PM_PIT"), 0.110) * (float(min_hat) if min_hat is not None else _safe_float(profile.get("MIN_L10"), 20.0)), 3),
            "FG3M_RXM_PROJ": round(_safe_float(profile.get("FG3M_PM_PIT"), 0.055) * eff_min, 3),
            "ABS_NET_RTG_DIFF_PIT": abs_net_rtg_diff,
            "TSA_PM_PIT": tsa_pm,
            "PTS_EFF_PROJ": round(tsa_pm * eff_min * 2.0 * ts_pct, 3),
            "DREB_PCT_PIT": _safe_float(profile.get("DREB_PCT_PIT"), 0.150),
            "REB_PCT_PIT": _safe_float(profile.get("REB_PCT_PIT"), 0.100),
            "AST_PCT_PIT": _safe_float(profile.get("AST_PCT_PIT"), 0.145),
            "FG3A_PM_PIT": fg3a_pm,
            "FG3M_EFF_PROJ": round(fg3a_pm * eff_min * fg3_pct, 3),
            "OREB_SHARE_PIT": _safe_float(profile.get("OREB_SHARE_PIT"), 0.1091),
            "FG3M_SHARE_PIT": _safe_float(profile.get("FG3M_SHARE_PIT"), 0.0923),
            "PTS_3PT_SHARE_PIT": _safe_float(profile.get("PTS_3PT_SHARE_PIT"), 0.300),
            "PTS_2PT_SHARE_PIT": _safe_float(profile.get("PTS_2PT_SHARE_PIT"), 0.500),
            "BLK_PM_PIT": _safe_float(profile.get("BLK_PM_PIT"), 0.0200),
            "AST_TO_PIT": _safe_float(profile.get("AST_TO_PIT"), 1.8000),
            **opp_ctx,
            **opp_all,
        }
        cols = cols or self.feature_cols or list(combined.keys())
        warned_set = getattr(self, "_warned_missing_feats_set", None)
        if warned_set is None:
            warned_set = set()
            self._warned_missing_feats_set = warned_set
        new_missing = [c for c in cols if c not in combined and c not in warned_set]
        if new_missing:
            print(f"[!] Feature contract note: {len(new_missing)} manifest features defaulted to 0.0: {new_missing}")
            warned_set.update(new_missing)
        return [float(combined.get(c, 0.0)) for c in cols]

    def run(self, include_alternates: bool = False, target_date: str = "", props_file: str = "", force_overwrite: bool = False) -> None:
        active_props_path = Path(props_file) if props_file else PROPS_PATH
        if not active_props_path.exists():
            print(f"[!] Missing props file: {active_props_path}")
            return

        props_df = pd.read_csv(active_props_path, encoding="utf-8-sig")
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
            print(f"[!] Stale props: {active_props_path.name} is {file_date}, expected {target_date}. Aborting.")
            return
        slate_date = target_date or file_date or datetime.now().strftime("%Y-%m-%d")

        graded_lock = SIM_DIR / f"GRADED_SLATE_{slate_date}.csv"
        if graded_lock.exists() and not force_overwrite:
            print(
                f"[!] Immutability Guard: {graded_lock.name} already exists (slate finalized/graded). "
                f"Aborting to protect pre-tip APEX_SLATE_{slate_date}.csv (pass --force-overwrite to override)."
            )
            return

        if "Is_Live" in props_df.columns:
            props_df = props_df[pd.to_numeric(props_df["Is_Live"], errors="coerce").fillna(0) == 0].copy()

        now_utc = datetime.now(timezone.utc)
        file_mtime_utc = datetime.fromtimestamp(active_props_path.stat().st_mtime, tz=timezone.utc)
        cutoff_utc = max(file_mtime_utc, now_utc)
        props_captured_iso = file_mtime_utc.isoformat()
        # Guard against in-play/commenced props using max(file_mtime_utc, now_utc) so started games stay locked
        if "Commence_Time_UTC" in props_df.columns:
            commence_dt = pd.to_datetime(props_df["Commence_Time_UTC"], utc=True, errors="coerce")
            pregame_mask = commence_dt.isna() | (commence_dt > cutoff_utc)
            dropped_live = int((~pregame_mask).sum())
            if dropped_live > 0:
                print(f"[!] Filtered {dropped_live} commenced/in-play prop rows (cutoff {cutoff_utc.strftime('%H:%M UTC')}).")
            props_df = props_df[pregame_mask].copy()

        if props_df.empty:
            print(f"[!] Zero pre-tipoff prop rows remaining for {slate_date}; existing APEX_SLATE preserved.")
            return

        # Guard against next-day/prior-day games stamped under wrong Game_Date across UTC midnight
        if "Commence_Time_UTC" in props_df.columns and not props_df.empty:
            com_utc = pd.to_datetime(props_df["Commence_Time_UTC"], utc=True, errors="coerce")
            com_ny_date = com_utc.dt.tz_convert(ZoneInfo("America/New_York")).dt.strftime("%Y-%m-%d")
            date_ok_mask = com_utc.isna() | (com_ny_date == slate_date)
            dropped_xdate = int((~date_ok_mask).sum())
            if dropped_xdate > 0:
                print(f"[!] Filtered {dropped_xdate} cross-date prop rows whose NY tip-off date != {slate_date}.")
            props_df = props_df[date_ok_mask].copy()

        print("=" * 80)
        print(f"NBA LOGIC ENGINE — QUANTILE APEX SIMULATION & NO-VIG EV ENGINE ({slate_date})")
        print("=" * 80)
        self.load_dependencies(slate_date)

        # Lookahead Guard: abort if QUANTUM_STABILIZED_INTEL.csv already ingested box scores on/after slate_date
        lookahead_n = sum(
            1
            for prof in self.intel_db.values()
            if str(prof.get("LAST_GAME_DATE", "")).strip()[:10] >= slate_date
            and str(prof.get("LAST_GAME_DATE", "")).strip().lower() not in ("", "nan")
        )
        if lookahead_n >= 5 and not force_overwrite:
            print(
                f"[!] Lookahead Guard: {lookahead_n} profiles in QUANTUM_STABILIZED_INTEL.csv already include "
                f"box scores on/after {slate_date}. Aborting to prevent lookahead leakage."
            )
            return

        def _norm_book_key(raw_bk, default_key: str = "williamhill_us") -> str:
            bk = re.sub(r"[^a-z0-9_]+", "", str(raw_bk or "").strip().lower())
            if not bk or bk == "nan":
                return default_key
            if bk in ("williamhill", "william_hill", "wh", "caesars", "czr", "williamhill_us", "pdf_source", "pdf", "manual", "manual_source"):
                return "williamhill_us"
            return bk

        sim_records = []
        book_offer_records = []
        playable_map: dict[tuple[str, str], list[tuple]] = {}
        if not props_file and PLAYABLE_BOARD_PATH.exists():
            try:
                pb_df = pd.read_csv(PLAYABLE_BOARD_PATH, encoding="utf-8-sig")
                if not pb_df.empty and "Game_Date" in pb_df.columns:
                    pb_day = pb_df[pb_df["Game_Date"].astype(str).str.strip() == slate_date].copy()
                    if "Is_Live" in pb_day.columns:
                        pb_day = pb_day[pd.to_numeric(pb_day["Is_Live"], errors="coerce").fillna(0) == 0]
                    if "Commence_Time_UTC" in pb_day.columns:
                        pb_mtime_utc = datetime.fromtimestamp(PLAYABLE_BOARD_PATH.stat().st_mtime, tz=timezone.utc)
                        pb_cutoff_utc = max(pb_mtime_utc, now_utc)
                        pb_com = pd.to_datetime(pb_day["Commence_Time_UTC"], utc=True, errors="coerce")
                        pb_day = pb_day[pb_com.isna() | (pb_com > pb_cutoff_utc)]
                    for _, pr in pb_day.iterrows():
                        pb_mkt = normalize_market(str(pr.get("Prop Type", "")), include_alternates=include_alternates)
                        pb_pk = sanitize_name(pr.get("Player", ""))
                        if not pb_mkt or not pb_pk:
                            continue
                        playable_map.setdefault((pb_pk, pb_mkt), []).append((
                            _norm_book_key(pr.get("Book", ""), "draftkings"),
                            pr.get("Milestone"),
                            pr.get("Over_Odds"),
                            pr.get("Under_Odds"),
                        ))
            except Exception:
                playable_map = {}

        # Auto-merge manual William Hill prop board (strictly matching slate_date)
        manual_map: dict[tuple[str, str], list[tuple]] = {}
        if not props_file and MANUAL_PROPS_PATH.exists():
            try:
                m_df = pd.read_csv(MANUAL_PROPS_PATH, encoding="utf-8-sig")
                m_df.columns = [str(c).strip() for c in m_df.columns]
                if not m_df.empty and "Game_Date" in m_df.columns:
                    m_day = m_df[m_df["Game_Date"].astype(str).str.strip() == slate_date].copy()
                    if "Is_Live" in m_day.columns:
                        m_day = m_day[pd.to_numeric(m_day["Is_Live"], errors="coerce").fillna(0) == 0].copy()
                    if not m_day.empty:
                        existing_keys = {
                            (
                                sanitize_name(r.get("Player", "")),
                                normalize_market(str(r.get("Prop Type", "")), include_alternates=include_alternates),
                            )
                            for _, r in props_df.iterrows()
                        }
                        extra_manual_rows = []
                        n_manual_offers = 0
                        for _, mr in m_day.iterrows():
                            m_matchup = str(mr.get("Matchup", "")).strip().upper()
                            m_pkey = sanitize_name(mr.get("Player", ""))
                            m_mkt = normalize_market(str(mr.get("Prop Type", "")), include_alternates=include_alternates)
                            if not m_matchup or not m_pkey or not m_mkt:
                                continue
                            k_m = (m_pkey, m_mkt)
                            extracted = []
                            if {"Book", "Milestone", "Over_Odds"}.issubset(m_day.columns):
                                if pd.notna(mr.get("Milestone")) and str(mr.get("Milestone")).strip() != "":
                                    extracted.append((
                                        _norm_book_key(mr.get("Book"), "williamhill_us"),
                                        mr.get("Milestone"),
                                        mr.get("Over_Odds"),
                                        mr.get("Under_Odds"),
                                    ))
                            else:
                                slot_defs = [
                                    (mr.get("Book1_Key"), "betmgm", "BetMGM_Milestone", "BetMGM_Odds", "BetMGM_Under_Odds"),
                                    (mr.get("Book2_Key"), "williamhill_us", "Book2_Milestone", "Book2_Odds", "Book2_Under_Odds"),
                                    ("williamhill_us", "williamhill_us", "WilliamHill_Milestone", "WilliamHill_Odds", "WilliamHill_Under_Odds"),
                                ]
                                for raw_bk, def_bk, ms_c, o_c, u_c in slot_defs:
                                    if ms_c in m_day.columns and pd.notna(mr.get(ms_c)) and str(mr.get(ms_c)).strip() != "":
                                        extracted.append((
                                            _norm_book_key(raw_bk, def_bk),
                                            mr.get(ms_c),
                                            mr.get(o_c),
                                            mr.get(u_c),
                                        ))
                            for offer_t in extracted:
                                manual_map.setdefault(k_m, []).append(offer_t)
                                n_manual_offers += 1
                            if k_m not in existing_keys and extracted:
                                extra_manual_rows.append(mr.to_dict())
                                existing_keys.add(k_m)
                        if extra_manual_rows:
                            props_df = pd.concat([props_df, pd.DataFrame(extra_manual_rows)], ignore_index=True)
                        print(
                            f"[+] Merged manual prop board ({MANUAL_PROPS_PATH.name}): "
                            f"{n_manual_offers} offers (+{len(extra_manual_rows)} manual-only rows) for {slate_date}"
                        )
            except Exception as exc:
                print(f"[!] Manual prop board merge warning: {exc}")

        for _, row in props_df.iterrows():
            raw_prop = str(row.get("Prop Type", "")).upper().strip()
            market = normalize_market(raw_prop, include_alternates=include_alternates)
            if not market:
                continue

            player = str(row.get("Player", "")).strip().upper()
            matchup = re.sub(r"\bLA\s+CLIPPERS\b", "LOS ANGELES CLIPPERS", str(row.get("Matchup", "")).strip().upper())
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

            raw_vac_min = max(0.0, self.team_vacated_min.get(player_team, 0.0) - self.player_vac_min_contrib.get(p_key, 0.0))
            team_vac_min = min(96.0, raw_vac_min)
            min_l5_est = _safe_float(profile.get("MIN_L5"), _safe_float(profile.get("MIN_STABLE"), 20.0))
            min_l10_est = _safe_float(profile.get("MIN_L10"), _safe_float(profile.get("MIN_STABLE"), 20.0))
            min_hat = float(max(4.0, min(44.0, 0.55 * min_l5_est + 0.45 * min_l10_est)))
            if XGB_AVAILABLE and self.min_model is not None and self.min_feature_cols:
                try:
                    m_row = self._build_feature_row(
                        profile, is_home, opp_abbr, rest_days, is_b2b,
                        cols=self.min_feature_cols, min_hat=min_hat, team_vac_min=team_vac_min,
                    )
                    m_dmat = xgb.DMatrix(np.array([m_row]), feature_names=self.min_feature_cols)
                    min_hat = float(max(4.0, min(44.0, self.min_model.predict(m_dmat)[0])))
                except Exception:
                    pass

            triggers = []
            min_hat_uncapped = min_hat
            applied_stage1_cap = False
            if p_key in self.min_caps and min_hat > self.min_caps[p_key]:
                min_hat = float(max(4.0, self.min_caps[p_key]))
                applied_stage1_cap = True
                triggers.append(f"MIN_CAP({min_hat:.0f}m)")
            elif p_key in self.gtd_status:
                triggers.append(f"GTD({self.gtd_status[p_key][:1]})")

            m_cols = self.market_feature_cols.get(market, self.feature_cols)
            mean_uncapped: float | None = None
            if XGB_AVAILABLE and market in self.xgb_models and m_cols:
                try:
                    feat_row = self._build_feature_row(
                        profile, is_home, opp_abbr, rest_days, is_b2b,
                        cols=m_cols, min_hat=min_hat, team_vac_min=team_vac_min,
                    )
                    dmat = xgb.DMatrix(np.array([feat_row]), feature_names=m_cols)
                    raw_pred = self.xgb_models[market].predict(dmat)[0]
                    if self.is_quantile_model and hasattr(raw_pred, "__len__") and len(raw_pred) == len(self.quantiles):
                        q_raw = sorted(max(0.0, float(v)) for v in raw_pred)
                        disp_scale = self.dispersion_scales.get(market, 1.05)
                        if len(q_raw) == 5 and abs(disp_scale - 1.0) > 1e-6:
                            q_med = q_raw[2]
                            q_vec = sorted(max(0.0, q_med + disp_scale * (v - q_med)) for v in q_raw)
                        else:
                            q_vec = q_raw
                        if len(q_vec) == 5:
                            mean_val = max(0.1, float(np.dot(q_vec, [0.13, 0.215, 0.25, 0.235, 0.17])))
                        else:
                            mean_val = max(0.1, q_vec[len(q_vec) // 2])
                        q_std = max(0.65, (q_vec[-1] - q_vec[0]) / 2.56)
                        std_val = max(std_floor, 0.60 * q_std + 0.40 * rolling_std)
                        if applied_stage1_cap and len(q_vec) == 5:
                            f_unc = self._build_feature_row(
                                profile, is_home, opp_abbr, rest_days, is_b2b,
                                cols=m_cols, min_hat=min_hat_uncapped, team_vac_min=team_vac_min,
                            )
                            raw_unc = sorted(max(0.0, float(v)) for v in self.xgb_models[market].predict(xgb.DMatrix(np.array([f_unc]), feature_names=m_cols))[0])
                            if len(raw_unc) == 5 and abs(disp_scale - 1.0) > 1e-6:
                                unc_med = raw_unc[2]
                                raw_unc = sorted(max(0.0, unc_med + disp_scale * (v - unc_med)) for v in raw_unc)
                            mean_uncapped = max(0.1, float(np.dot(raw_unc, [0.13, 0.215, 0.25, 0.235, 0.17])))
                    else:
                        mean_val = max(0.1, float(raw_pred))
                except Exception:
                    mean_val = None

            if mean_val is None:
                l10 = float(profile.get(f"{market}_L10", profile.get(f"{market}_STABLE", 5.0)))
                sea = float(profile.get(f"{market}_STABLE", l10))
                mean_val = 0.65 * l10 + 0.35 * sea

            baseline_mean = mean_val
            # Decouple scalar post-hoc scaling from direct q_vec mutations to eliminate double-shifting
            scalar_exog_mult = 1.0

            if applied_stage1_cap and mean_uncapped is not None and min_hat_uncapped > 4.0:
                target_ratio = min_hat / min_hat_uncapped
                desired_ratio = 1.0 - 0.85 * (1.0 - target_ratio)
                stage2_ratio = mean_val / max(0.1, mean_uncapped)
                if stage2_ratio > desired_ratio:
                    res_mult = max(0.55, desired_ratio / stage2_ratio)
                    scalar_exog_mult *= res_mult
                    mean_val *= res_mult
            elif (not applied_stage1_cap) and (p_key in self.penalties) and (q_vec is None):
                scalar_exog_mult *= self.penalties[p_key]
                mean_val *= self.penalties[p_key]
                triggers.append(f"MIN_CAP({self.penalties[p_key]:.2f}x)")

            usg_pct = _safe_float(profile.get("USG_PCT_STABLE"), 0.20)
            cons_books_n = _safe_int(row.get("Consensus_Books"), 0)

            vacated_usg = max(0.0, self.team_vacated_usg.get(player_team, 0.0) - self.player_vac_usg_contrib.get(p_key, 0.0))
            if vacated_usg >= 0.14:
                triggers.append(f"STAR_VAC({vacated_usg:.2f})")
            if self.min_model is None and cons_books_n < 3 and vacated_usg >= 0.25 and usg_pct >= 0.18:
                f09_rates = {"PTS": 0.03, "AST": 0.035, "REB": 0.025}
                f09_caps = {"PTS": 0.015, "AST": 0.020, "REB": 0.015}
                if market in f09_rates:
                    vac_boost = 1.0 + min(f09_caps[market], vacated_usg * f09_rates[market])
                    scalar_exog_mult *= vac_boost
                    mean_val *= vac_boost
                    triggers.append(f"F09_VAC({vac_boost:.3f}x)")

            spread_raw = pd.to_numeric(row.get("Spread_Home"), errors="coerce")
            if 1 <= cons_books_n < 3 and pd.notna(spread_raw) and abs(float(spread_raw)) >= 12.5 and usg_pct >= 0.26:
                if q_vec is not None and len(q_vec) == 5:
                    q_vec = sorted([
                        max(0.0, q_vec[0] * 0.93),
                        max(0.0, q_vec[1] * 0.95),
                        max(0.0, q_vec[2] * 0.98),
                        q_vec[3],
                        q_vec[4],
                    ])
                    mean_val = max(0.1, float(np.dot(q_vec, [0.13, 0.215, 0.25, 0.235, 0.17])) * scalar_exog_mult)
                else:
                    scalar_exog_mult *= 0.97
                    mean_val *= 0.97
                triggers.append(f"F24_BLOWOUT({abs(float(spread_raw)):.1f})")

            # Anti-Poisoning Governor applies only to unverified scalar modifiers (never overrides hard MIN_CAP)
            min_scalar_floor = 0.55 if applied_stage1_cap else 0.75
            scalar_exog_mult = max(min_scalar_floor, min(1.25, scalar_exog_mult))
            if q_vec is None:
                shift = mean_val / max(0.1, baseline_mean)
                if shift > 1.25:
                    mean_val = baseline_mean * 1.25
                elif shift < min_scalar_floor:
                    mean_val = baseline_mean * min_scalar_floor
            else:
                mean_val = max(0.1, float(np.dot(q_vec, [0.13, 0.215, 0.25, 0.235, 0.17])) * scalar_exog_mult)

            extra_pb = playable_map.get((p_key, market), [])
            base_cands = list(extra_pb) if extra_pb else [
                (
                    _norm_book_key(row.get("Book1_Key", "betmgm"), "betmgm"),
                    row.get("BetMGM_Milestone"),
                    row.get("BetMGM_Odds"),
                    row.get("BetMGM_Under_Odds"),
                ),
                (
                    _norm_book_key(row.get("Book2_Key", "draftkings"), "draftkings"),
                    row.get("Book2_Milestone"),
                    row.get("Book2_Odds"),
                    row.get("Book2_Under_Odds"),
                ),
            ]
            gp_prior = _safe_float(profile.get("GP_LOGS"), 0.0)
            b2b_pen = 0.010 if is_b2b >= 0.5 else 0.0
            if is_b2b >= 0.5:
                triggers.append("B2B")
            gtd_ok = self.allow_gtd or (p_key not in self.gtd_status)
            min_l3 = _safe_float(profile.get("MIN_L3"), _safe_float(profile.get("MIN_L5"), _safe_float(profile.get("MIN_STABLE"), 0.0)))
            min_l5 = _safe_float(profile.get("MIN_L5"), _safe_float(profile.get("MIN_STABLE"), 0.0))
            min_l10 = _safe_float(profile.get("MIN_L10"), _safe_float(profile.get("MIN_STABLE"), 0.0))
            min_floor_ok = max(min_l5, min_l10) >= 16.0
            fg3a_l10_val = _safe_float(profile.get("FG3A_L10"), 0.0)
            stat_l5_val = _safe_float(profile.get(f"{market}_L5"), 0.0)
            stat_l10_val = _safe_float(profile.get(f"{market}_L10"), 0.0)
            fga_l10_val = _safe_float(profile.get("FGA_L10"), 0.0)
            role_ok = min_floor_ok and (
                (min_l10 >= 18.0) if market == "REB"
                else ((min_l10 >= 18.0 and fg3a_l10_val >= 2.5) if market == "FG3M"
                else (((usg_pct >= self.min_usage) or (min_l10 >= 24.0 and fga_l10_val >= 6.0)) if market == "PTS"
                else (usg_pct >= self.min_usage)))
            )

            def _eval_offer_gates(off: dict) -> tuple[int, str, bool, bool, bool]:
                req_e = (self.min_ev if off["Side"] == "OVER" else (self.min_ev + 0.005)) + b2b_pen
                u_shock_z = (off["Milestone"] - mean_val) / max(1.0, std_val)
                u_shock_ratio = off["Milestone"] / max(0.5, mean_val)
                uncapped_player = (p_key not in self.min_caps) and (p_key not in self.penalties)
                under_trap = off["Side"] == "UNDER" and (
                    (u_shock_ratio >= 1.30 and u_shock_z >= 1.00)
                    or (uncapped_player and off["Milestone"] >= 4.5 and u_shock_ratio >= 1.35)
                    or (uncapped_player and stat_l5_val >= off["Milestone"] and stat_l5_val > (stat_l10_val + 0.5))
                    or (u_shock_z >= 1.35)
                    or (min_l10 < 20.0 and u_shock_z > 1.10)
                )
                over_trap = off["Side"] == "OVER" and (
                    (u_shock_ratio <= 0.77 and u_shock_z <= -0.85)
                    or (u_shock_ratio <= 0.82 and (min_l3 - min_l10) <= -1.5)
                    or (u_shock_z <= -1.35)
                    or (min_l10 < 20.0 and u_shock_z < -1.10)
                )
                s_ok = (
                    off.get("Logit_Div", 0.0) <= MAX_SHOCK_LOGIT_DIV
                    and not under_trap
                    and not over_trap
                )
                p_aligned = (off["Raw_Model_Prob_%"] >= 52.0) and (off["Perf_Z_Score"] >= 0.10)
                # Require non-negative model alpha vs 10-book sharp prior (blocks negative-alpha shop-only BUY leaks)
                alpha_ok = (off["Model_Prob_%"] >= off["Prior_Prob_%"]) or (p_key in self.min_caps) or (p_key in self.penalties)
                # Block BUY UNDER into fresh star-teammate usage vacuums (0-12 days OUT/DOUBTFUL; includes MIN_HAT surge >= 22m)
                vac_under_ok = not (
                    off["Side"] == "UNDER"
                    and vacated_usg >= 0.14
                    and (usg_pct >= 0.16 or min_l10 >= 22.0 or min_hat >= 22.0)
                    and (p_key not in self.min_caps)
                    and (p_key not in self.penalties)
                )
                # Dual-market UNDER alignment (>=50%) + sharp-prior floor on OVER (>=48%) to block heavy Vegas fades
                u_mkt_aligned = (off["Side"] != "UNDER") or (min(off["Prior_Prob_%"], off["NoVig_Prob_%"]) >= 50.0) or (p_key in self.min_caps) or (p_key in self.penalties)
                o_mkt_aligned = (off["Side"] != "OVER") or (off["Prior_Prob_%"] >= 48.0)
                # Exclude unverified AST:UNDER from BUY/LEAN in parity with optimize_parlays/final_verdict
                ast_under_ok = (
                    not (market == "AST" and off["Side"] == "UNDER")
                    or (p_key in self.min_caps)
                    or (p_key in self.penalties)
                )
                b_gate = (
                    off["Two_Way"]
                    and p_aligned
                    and alpha_ok
                    and vac_under_ok
                    and u_mkt_aligned
                    and o_mkt_aligned
                    and ast_under_ok
                    and gtd_ok
                    and role_ok
                    and s_ok
                    and gp_prior >= 5.0
                    and 48.0 <= off["Model_Prob_%"] <= 60.0
                    and off["EV_Edge"] <= self.max_ev
                )
                buy_flag = b_gate and off["EV_Edge"] >= req_e and off["EV_Return"] >= 0.020
                # Retired LEAN tier (historical 2/10, BSS=-0.1009, -6.19u); demoted to PASS
                lean_flag = False
                if buy_flag:
                    return 2, f"BUY {off['Side']}", True, False, s_ok
                if lean_flag:
                    return 1, f"LEAN {off['Side']}", False, True, s_ok
                return 0, "PASS", False, False, s_ok

            manual_cands = manual_map.get((p_key, market), [])
            book_candidates = []
            seen_cands = set()
            for cand_t in base_cands + manual_cands:
                c_key = (str(cand_t[0]), round(_safe_float(cand_t[1], -999.0), 2), _safe_int(cand_t[2], 0), _safe_int(cand_t[3], 0))
                if c_key not in seen_cands:
                    seen_cands.add(c_key)
                    book_candidates.append(cand_t)

            best_offer = None
            per_book_best: dict[str, dict] = {}
            for book_name, pt_raw, over_odds_raw, under_odds_raw in book_candidates:
                if pd.isna(pt_raw) or str(pt_raw).strip() == "":
                    continue
                milestone = float(pt_raw)

                fair_over, fair_under, is_two_way = compute_novig_probs(over_odds_raw, under_odds_raw)
                vig_over = odds_to_implied_prob(over_odds_raw)
                vig_under = odds_to_implied_prob(under_odds_raw)
                if fair_over is None or vig_over is None:
                    continue

                if q_vec is not None and (q_vec[-1] - q_vec[0]) >= 0.10:
                    raw_over = interp_quantile_over_prob(milestone, self.quantiles, q_vec, scale_mult=scalar_exog_mult)
                else:
                    raw_over = fallback_over_prob(milestone, mean_val, std_val, market)

                cons_ms = pd.to_numeric(row.get("Consensus_Milestone"), errors="coerce")
                cons_p = pd.to_numeric(row.get("Consensus_NoVig_Over"), errors="coerce")
                if pd.notna(cons_ms) and pd.notna(cons_p) and 0.01 <= float(cons_p) <= 0.99:
                    ms_diff = float(cons_ms) - milestone
                    if abs(ms_diff) < 1e-6:
                        prior_over = float(cons_p)
                    elif abs(ms_diff) <= 1.0 and cons_books_n >= 3:
                        z_c = float(norm.ppf(max(1e-4, min(1.0 - 1e-4, float(cons_p)))))
                        cons_shifted = float(norm.cdf(z_c + (ms_diff / max(0.65, std_val))))
                        prior_over = log_odds_pool(cons_shifted, fair_over, weight_model=0.50)
                    else:
                        prior_over = fair_over
                else:
                    prior_over = fair_over
                cal_a, cal_b = self.logit_calibration.get(market, MARKET_LOGIT_CALIBRATION.get(market, (0.0, 0.85)))
                raw_cal_over = apply_logit_calibration(raw_over, cal_a, cal_b)
                p_rc_c = max(1e-4, min(1.0 - 1e-4, raw_cal_over))
                p_pr_c = max(1e-4, min(1.0 - 1e-4, prior_over))
                logit_div = abs(math.log(p_rc_c / (1.0 - p_rc_c)) - math.log(p_pr_c / (1.0 - p_pr_c)))
                if cons_books_n == 0:
                    liq_mult = 0.85
                elif cons_books_n < 4:
                    liq_mult = 1.12
                else:
                    liq_mult = 1.00
                base_w = MARKET_MODEL_WEIGHTS.get(market, 0.16) * liq_mult
                model_weight = round(base_w if is_two_way else (base_w * 0.70), 4)
                cal_over = log_odds_pool(raw_cal_over, prior_over, weight_model=model_weight)
                prob_over = round(max(0.50, min(99.50, cal_over * 100.0)), 2)
                prob_under = round(100.0 - prob_over, 2)

                overround = round((vig_over + vig_under) - 1.0, 4) if (is_two_way and vig_under is not None) else 0.09
                over_american = int(float(over_odds_raw))
                ev_over = round((prob_over / 100.0) - fair_over, 4)
                ret_over = round((prob_over / 100.0) * american_to_decimal(over_american) - 1.0, 4)
                perf_z_over = round(float(norm.ppf(max(0.01, min(0.99, raw_cal_over)))), 3)
                cand_over = {
                    "Side": "OVER",
                    "Book": book_name,
                    "Milestone": milestone,
                    "Odds": over_american,
                    "Raw_Model_Prob_%": round(raw_cal_over * 100.0, 2),
                    "Perf_Z_Score": perf_z_over,
                    "Model_Prob_%": prob_over,
                    "Prior_Prob_%": round(prior_over * 100.0, 2),
                    "NoVig_Prob_%": round(fair_over * 100.0, 2),
                    "Vig_Prob_%": round(vig_over * 100.0, 2),
                    "Overround": overround,
                    "EV_Edge": ev_over,
                    "EV_Return": ret_over,
                    "Model_Weight": model_weight,
                    "Logit_Div": round(logit_div, 3),
                    "Two_Way": is_two_way,
                }
                po_pr, po_ac, po_by, po_ln, po_sk = _eval_offer_gates(cand_over)
                cand_over.update({"_prio": po_pr, "_action": po_ac, "_is_buy": po_by, "_is_lean": po_ln, "_shock_ok": po_sk})
                rk_o = (po_pr, cand_over["Two_Way"], cand_over["EV_Return"])
                if best_offer is None or rk_o > (best_offer["_prio"], best_offer["Two_Way"], best_offer["EV_Return"]):
                    best_offer = cand_over
                if book_name not in per_book_best or rk_o > (per_book_best[book_name]["_prio"], per_book_best[book_name]["Two_Way"], per_book_best[book_name]["EV_Return"]):
                    per_book_best[book_name] = cand_over

                if self.side == "both" and is_two_way and fair_under is not None and vig_under is not None:
                    under_american = int(float(under_odds_raw))
                    ev_under = round((prob_under / 100.0) - fair_under, 4)
                    ret_under = round((prob_under / 100.0) * american_to_decimal(under_american) - 1.0, 4)
                    perf_z_under = round(float(norm.ppf(max(0.01, min(0.99, 1.0 - raw_cal_over)))), 3)
                    cand_under = {
                        "Side": "UNDER",
                        "Book": book_name,
                        "Milestone": milestone,
                        "Odds": under_american,
                        "Raw_Model_Prob_%": round((1.0 - raw_cal_over) * 100.0, 2),
                        "Perf_Z_Score": perf_z_under,
                        "Model_Prob_%": prob_under,
                        "Prior_Prob_%": round((1.0 - prior_over) * 100.0, 2),
                        "NoVig_Prob_%": round(fair_under * 100.0, 2),
                        "Vig_Prob_%": round(vig_under * 100.0, 2),
                        "Overround": overround,
                        "EV_Edge": ev_under,
                        "EV_Return": ret_under,
                        "Model_Weight": model_weight,
                        "Logit_Div": round(logit_div, 3),
                        "Two_Way": is_two_way,
                    }
                    pu_pr, pu_ac, pu_by, pu_ln, pu_sk = _eval_offer_gates(cand_under)
                    cand_under.update({"_prio": pu_pr, "_action": pu_ac, "_is_buy": pu_by, "_is_lean": pu_ln, "_shock_ok": pu_sk})
                    rk_u = (pu_pr, cand_under["Two_Way"], cand_under["EV_Return"])
                    if best_offer is None or rk_u > (best_offer["_prio"], best_offer["Two_Way"], best_offer["EV_Return"]):
                        best_offer = cand_under
                    if book_name not in per_book_best or rk_u > (per_book_best[book_name]["_prio"], per_book_best[book_name]["Two_Way"], per_book_best[book_name]["EV_Return"]):
                        per_book_best[book_name] = cand_under

            if best_offer is None:
                continue

            if not best_offer["_shock_ok"]:
                triggers.append("MKT_SHOCK_TRAP")
            is_buy = best_offer["_is_buy"]
            is_lean = best_offer["_is_lean"]
            action = best_offer["_action"]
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
                    "MIN_L10": round(min_l10, 1),
                    "MIN_HAT": round(min_hat, 1),
                    "Vacated_Team_Min": round(team_vac_min, 1),
                    "Vacated_Team_USG": round(vacated_usg, 3),
                    "Raw_Model_Prob_%": best_offer["Raw_Model_Prob_%"],
                    "Perf_Z_Score": best_offer["Perf_Z_Score"],
                    "Model_Prob_%": best_offer["Model_Prob_%"],
                    "Prior_Prob_%": best_offer["Prior_Prob_%"],
                    "Model_Weight": best_offer["Model_Weight"],
                    "Logit_Div": best_offer["Logit_Div"],
                    "NoVig_Prob_%": best_offer["NoVig_Prob_%"],
                    "Overround": best_offer["Overround"],
                    "Alpha_Edge": round((best_offer["Model_Prob_%"] - best_offer["Prior_Prob_%"]) / 100.0, 4),
                    "Shop_Edge": round((best_offer["Prior_Prob_%"] - best_offer["NoVig_Prob_%"]) / 100.0, 4),
                    "EV_Edge": best_offer["EV_Edge"],
                    "EV_Return": best_offer["EV_Return"],
                    "Kelly_025x": kelly_stake,
                    "USG_PCT": round(usg_pct, 3),
                    "Triggers": "|".join(triggers) if triggers else "BASE",
                    "Action": action,
                }
            )

            for bk_name, bk_off in per_book_best.items():
                if bk_off["_is_buy"]:
                    book_offer_records.append({
                        "Game_Date": slate_date,
                        "Matchup": matchup,
                        "Team": player_team,
                        "Opp": opp_abbr,
                        "Player": player,
                        "Market": market,
                        "Side": bk_off["Side"],
                        "Book": bk_name,
                        "Milestone": bk_off["Milestone"],
                        "Odds": bk_off["Odds"],
                        "Expected_Target": round(mean_val, 2),
                        "MIN_L10": round(min_l10, 1),
                        "MIN_HAT": round(min_hat, 1),
                        "Raw_Model_Prob_%": bk_off["Raw_Model_Prob_%"],
                        "Perf_Z_Score": bk_off["Perf_Z_Score"],
                        "Model_Prob_%": bk_off["Model_Prob_%"],
                        "Prior_Prob_%": bk_off["Prior_Prob_%"],
                        "NoVig_Prob_%": bk_off["NoVig_Prob_%"],
                        "Overround": bk_off["Overround"],
                        "Alpha_Edge": round((bk_off["Model_Prob_%"] - bk_off["Prior_Prob_%"]) / 100.0, 4),
                        "Shop_Edge": round((bk_off["Prior_Prob_%"] - bk_off["NoVig_Prob_%"]) / 100.0, 4),
                        "EV_Edge": bk_off["EV_Edge"],
                        "EV_Return": bk_off["EV_Return"],
                        "Action": f"BUY {bk_off['Side']}",
                    })

        if not sim_records:
            print("[!] Zero new pre-tipoff predictions generated (all games on cached board already commenced).")
            return

        SIM_DIR.mkdir(parents=True, exist_ok=True)
        slate_out = SIM_DIR / f"APEX_SLATE_{slate_date}.csv"

        df_new = pd.DataFrame(sim_records)

        # Preserve earlier pre-tipoff rows for commenced games AND earliest capture timestamps for unbiased CLV
        df_new["First_Captured_UTC"] = df_new["Props_Captured_UTC"]
        if slate_out.exists():
            df_prev = pd.read_csv(slate_out, encoding="utf-8-sig")
            if not df_prev.empty and "Matchup" in df_prev.columns:
                df_prev["Matchup"] = (
                    df_prev["Matchup"]
                    .astype(str)
                    .str.strip()
                    .str.upper()
                    .str.replace(r"\bLA\s+CLIPPERS\b", "LOS ANGELES CLIPPERS", regex=True)
                )
                if "First_Captured_UTC" not in df_prev.columns and "Props_Captured_UTC" in df_prev.columns:
                    df_prev["First_Captured_UTC"] = df_prev["Props_Captured_UTC"]
                req_ts_cols = {"Matchup", "Player", "Market", "Book", "Side", "Milestone", "Odds", "Props_Captured_UTC"}
                if req_ts_cols.issubset(df_prev.columns):
                    prev_offer_ts: dict[tuple, pd.Timestamp] = {}
                    prev_prop_first_ts: dict[tuple, pd.Timestamp] = {}
                    first_col = "First_Captured_UTC" if "First_Captured_UTC" in df_prev.columns else "Props_Captured_UTC"
                    for _, pr in df_prev.iterrows():
                        m_str = str(pr["Matchup"]).strip().upper()
                        p_str = str(pr["Player"]).strip().upper()
                        mk_str = str(pr["Market"]).strip().upper()
                        k_off = (
                            m_str,
                            p_str,
                            mk_str,
                            str(pr["Book"]).strip().lower(),
                            str(pr["Side"]).strip().upper(),
                            round(_safe_float(pr["Milestone"], -999.0), 2),
                            _safe_int(pr["Odds"], 0),
                        )
                        k_prop = (m_str, p_str, mk_str)
                        ts_dt = pd.to_datetime(pr["Props_Captured_UTC"], utc=True, errors="coerce")
                        first_dt = pd.to_datetime(pr[first_col], utc=True, errors="coerce")
                        if pd.isna(first_dt):
                            first_dt = ts_dt
                        if pd.notna(ts_dt):
                            if k_off not in prev_offer_ts or ts_dt < prev_offer_ts[k_off]:
                                prev_offer_ts[k_off] = ts_dt
                        if pd.notna(first_dt):
                            if k_prop not in prev_prop_first_ts or first_dt < prev_prop_first_ts[k_prop]:
                                prev_prop_first_ts[k_prop] = first_dt

                    resolved_offer_ts = []
                    resolved_first_ts = []
                    for _, r in df_new.iterrows():
                        m_str = str(r["Matchup"]).strip().upper()
                        p_str = str(r["Player"]).strip().upper()
                        mk_str = str(r["Market"]).strip().upper()
                        k_off = (
                            m_str,
                            p_str,
                            mk_str,
                            str(r["Book"]).strip().lower(),
                            str(r["Side"]).strip().upper(),
                            round(_safe_float(r["Milestone"], -999.0), 2),
                            _safe_int(r["Odds"], 0),
                        )
                        k_prop = (m_str, p_str, mk_str)
                        cur_dt = pd.to_datetime(r["Props_Captured_UTC"], utc=True, errors="coerce")
                        if k_off in prev_offer_ts and pd.notna(cur_dt):
                            resolved_offer_ts.append(min(cur_dt, prev_offer_ts[k_off]).isoformat())
                        else:
                            resolved_offer_ts.append(str(r["Props_Captured_UTC"]))
                        if k_prop in prev_prop_first_ts and pd.notna(cur_dt):
                            resolved_first_ts.append(min(cur_dt, prev_prop_first_ts[k_prop]).isoformat())
                        else:
                            resolved_first_ts.append(str(r["Props_Captured_UTC"]))
                    df_new["Props_Captured_UTC"] = resolved_offer_ts
                    df_new["First_Captured_UTC"] = resolved_first_ts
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

        if book_offer_records:
            bo_out = SIM_DIR / f"BOOK_OFFERS_{slate_date}.csv"
            bo_new = pd.DataFrame(book_offer_records)
            if bo_out.exists():
                bo_prev = pd.read_csv(bo_out, encoding="utf-8-sig")
                if not bo_prev.empty and "Matchup" in bo_prev.columns:
                    bo_prev["Matchup"] = (
                        bo_prev["Matchup"]
                        .astype(str)
                        .str.strip()
                        .str.upper()
                        .str.replace(r"\bLA\s+CLIPPERS\b", "LOS ANGELES CLIPPERS", regex=True)
                    )
                    bo_locked = bo_prev[~bo_prev["Matchup"].isin(set(df_new["Matchup"].unique()))]
                    bo_all = pd.concat([bo_locked, bo_new], ignore_index=True)
                else:
                    bo_all = bo_new
            else:
                bo_all = bo_new
            bo_all.sort_values(
                by=["Book", "EV_Return", "Model_Prob_%"], ascending=[True, False, False]
            ).to_csv(bo_out, index=False, encoding="utf-8-sig")
            print(f"[+] Multi-Book Same-Book BUY Pool ({len(bo_all)} offers) -> {bo_out}")

        print(f"\n[+] Full Calibrated Slate ({len(df_all)} lines) -> {slate_out}")
        print(f"[+] High-EV Parlay Picks ({len(df_parlay)} lines) -> {parlay_out}")
        cols = [
            "Matchup", "Player", "Market", "Side", "Book",
            "Milestone", "Odds", "Expected_Target", "MIN_L10", "Raw_Model_Prob_%", "Perf_Z_Score", "Model_Prob_%", "NoVig_Prob_%", "EV_Edge", "EV_Return", "Triggers"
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
    parser.add_argument("--props-file", type=str, default="", help="Optional custom prop board CSV path (defaults to Prop Master/hybrid_prop_master.csv).")
    parser.add_argument("--force-overwrite", action="store_true", help="Override graded-slate immutability and lookahead guards (deliberate replay only).")
    args = parser.parse_args()

    engine = UnifiedApexEngine(
        min_ev=args.min_ev,
        max_ev=args.max_ev,
        side=args.side,
        max_per_game=args.max_per_game,
        allow_gtd=args.allow_gtd,
    )
    engine.run(
        include_alternates=args.include_alternates,
        target_date=args.date,
        props_file=args.props_file,
        force_overwrite=args.force_overwrite,
    )
