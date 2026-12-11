# NBA Logic Engine

A quantitative NBA player-prop modeling, multi-book odds ingestion, and no-vig expected value (EV) simulation pipeline for the **2026–2027 NBA season**.

The system harvests league-wide box scores, player tracking telemetry, and team advanced ratings from NBA.com, trains 5-quantile XGBoost models (`[0.10, 0.25, 0.50, 0.75, 0.90]`) across **Points (`PTS`)**, **Rebounds (`REB`)**, **Assists (`AST`)**, and **Three-Pointers Made (`FG3M`)**, ingests live two-way player prop markets across major US sportsbooks via The Odds API v4, and ranks positive-EV selections using PCHIP empirical quantile interpolation, logarithmic opinion pooling, and domain-specific risk guardrails.

---

## Repository Architecture

```text
nba_logic_engine/
├── run_pipeline.py                     # Master end-to-end daily CLI orchestrator
├── audit_workspace_health.py           # Static AST, secret-hygiene & data-lineage auditor
├── build_agent_context.py              # Context dossier packer for code/data reviews
├── requirements.txt                    # Pinned Python dependencies
├── ingestion/
│   ├── extract_player_stats.py         # NBA.com player tracking & box-score telemetry harvester
│   ├── fetch_dual_book_props.py        # Multi-book two-way odds & game lines ingress (The Odds API v4)
│   └── generate_season_prop_master.py  # Historical milestone generator for backtesting
├── process/
│   ├── audit_league_forensics.py       # Full-league game logs & team advanced stats harvester
│   ├── prepare_quantum_intel.py        # Rolling L5/L10 feature refinery & kinetic/whistle metrics
│   └── train_prop_models.py            # Leak-free quantile XGBoost trainer (PTS, AST, REB, FG3M)
├── Scripts/
│   ├── run_daily_apex_ev.py            # Quantile simulation, domain guards & no-vig EV selector
│   ├── grade_slate.py                  # Post-slate box-score grader (MAE, Brier score, flat-1u ROI)
│   └── full_season_backtest.py         # Historical season stress-test simulator
├── Models/
│   ├── model_feature_manifest.json     # 32-feature contract & validation metrics
│   └── omega_actual_*_brain.json       # Trained quantile XGBoost models (pts, ast, reb, fg3m)
├── Logs/                               # Runtime telemetry, injury/referee trackers & daily simulations
├── Prop Master/                        # Active multi-book prop board (hybrid_prop_master.csv)
└── archive/legacy_scripts/             # Deprecated V28–V43 scripts preserved for reference
