A daily Python tool built for the **2026–2027 NBA season** to project player stats, compare them against live sportsbook lines, and find good value plays.

## What It Does

- Pulls daily NBA box scores, team stats, and ESPN play-by-play data.
- Tracks live injury reports and referee assignments so picks don't get caught off guard.
- Pulls live player prop lines from major US sportsbooks and saves snapshots to track line movement.
- Uses a two-step model (predicting minutes first, then stat ranges using 78 features) for **Points**, **Rebounds**, **Assists**, and **3-Pointers**.
- Flags value plays, stress-tests parlay combos against blowouts or foul trouble, grades past results, and posts a clean daily summary straight to Discord.

---

## Project Structure

```text
nba_logic_engine/
├── run_pipeline.py                      # Main script to run the daily workflow
├── requirements.txt                     # Required Python packages
├── ingestion/
│   ├── extract_player_stats.py          # Pulls season player stats from NBA.com
│   ├── extract_play_by_play.py          # Pulls ESPN play-by-play (foul trouble & 4th-quarter usage)
│   ├── fetch_dual_book_props.py         # Pulls live sportsbook player props and game lines
│   ├── update_daily_context.py          # Updates daily injury reports and referee crews
│   ├── archive_market_snapshot.py       # Saves odds snapshots to track line movement
│   ├── generate_season_prop_master.py   # Builds historical prop lines for testing
│   └── notify_discord_parlays.py        # Sends daily picks, odds board, and watchlist to Discord
├── process/
│   ├── audit_league_forensics.py        # Pulls full-league game logs and team ratings
│   ├── prepare_quantum_intel.py         # Builds 5- and 10-game player trends and opponent defense stats
│   └── train_prop_models.py             # Trains the minutes model and the 4 stat models
├── Scripts/
│   ├── run_daily_apex_ev.py             # Runs daily projections, safety checks, and picks
│   ├── player_prop_decision_board.py    # Builds the Over/Under decision board with recent form
│   ├── final_verdict.py                 # Checks the best playable lines on a specific sportsbook
│   ├── optimize_parlays.py              # Builds same-book 2- to 4-leg parlay combos
│   ├── build_resilient_combos.py        # Stress-tests picks for blowouts, foul trouble, and injuries
│   ├── simulate_pbp_scenarios.py        # Runs "what-if" scenarios for individual players
│   ├── suggest_win_combos.py            # Ranks high-probability multi-leg combos
│   ├── top_hit_combos.py                # Ranks top 2- and 3-leg combos by hit rate
│   ├── test_parlay_scenarios.py         # Stress-tests custom or daily parlays
│   ├── verify_five_leg_lock.py          # Double-checks a 5-leg slip against projections and injuries
│   ├── grade_slate.py                   # Grades past picks against actual box scores
│   ├── walkforward_ou_backtest.py       # Tests the models on past games and saved odds
│   ├── full_season_backtest.py          # Runs a full-season historical test
│   ├── rank_successful_players.py       # Ranks the most consistent and predictable players
│   ├── recommend_next_actions.py        # Shows what to tune next based on recent results
│   └── audit_*.py                       # Checkup scripts for data health, missed picks, and accuracy
├── Models/
│   ├── model_feature_manifest.json      # Current 78-feature list and model checkups
│   └── omega_actual_*_brain.json        # Trained models (minutes, points, rebounds, assists, 3-pointers)
├── Logs/                                # Game logs, play-by-play data, injuries, refs, and daily outputs
└── Prop Master/                         # Active sportsbook prop boards and manual backups

```
==================================================================================================
## Run the full daily pipeline (stats, odds, injuries, refs, and picks):
    python run_pipeline.py --date YYYY-MM-DD

## Retrain the models before running today's picks:
    python run_pipeline.py --retrain --date YYYY-MM-DD

## Refresh odds, injuries, and picks without re-pulling NBA stats:
    python run_pipeline.py --skip-nba --date YYYY-MM-DD

## Run offline using saved/manual props (uses zero Odds API credits):
    python run_pipeline.py --offline --date YYYY-MM-DD

## Save pre-tip closing odds only (keeps your morning picks intact):
    python run_pipeline.py --close-only --date YYYY-MM-DD

## Manually refresh injuries and referees:
    python ingestion/update_daily_context.py --date YYYY-MM-DD

## Grade a finished slate against actual box scores:
    python Scripts/grade_slate.py --date YYYY-MM-DD

## Post today's briefing to Discord:
    python ingestion/notify_discord_parlays.py --date YYYY-MM-DD
==================================================================================================
```
```
---

## Disclaimer

This project is for educational, research, and entertainment purposes only and is not financial or betting advice. Sports are unpredictable, and no model or projection is guaranteed to be right. Use this tool at your own risk. not responsible or liable for any financial losses or decisions made using this project. Please play responsibly.
```