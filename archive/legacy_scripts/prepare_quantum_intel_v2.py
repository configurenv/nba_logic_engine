#!/usr/bin/env python3
# =================================================================================================
# NBA LOGIC ENGINE — CONSOLIDATED INTELLIGENCE LAKE GENERATOR (DECOUPLED)
# TARGET: Merges Intel, Injury, Referee, and Macro Game Context into master_quantum_intel.csv
# =================================================================================================

import pandas as pd
import json
import os

# --- NEW WORKSPACE PATHING ---
BASE_DIR = "/home/configurehnv/WSL_Backups/nba_logic_engine"
INTEL_FILE = os.path.join(BASE_DIR, "Logs", "QUANTUM_STABILIZED_INTEL.csv")
INJURY_FILE = os.path.join(BASE_DIR, "Logs", "Injury_report.csv")
REF_FILE = os.path.join(BASE_DIR, "Logs", "Referee_Tracker_V2.csv")
MACRO_FILE = os.path.join(BASE_DIR, "Models", "macro_game_context.json")
OUTPUT_FILE = os.path.join(BASE_DIR, "master_quantum_intel.csv")

def compile_master_intel():
    print("=================================================================")
    print("🧠 NBA LOGIC ENGINE: MASTER QUANTUM INTEL COMPILER")
    print("=================================================================")
    
    # 1. Load Base Quantum Intel
    if not os.path.exists(INTEL_FILE):
        print(f"[!] Base intel file missing: {INTEL_FILE}")
        return
    
    df_base = pd.read_csv(INTEL_FILE)
    df_base.rename(columns={'PLAYER_NAME': 'Player', 'TEAM_ABBR': 'Team'}, inplace=True)
    print(f"[*] Loaded Base Quantum Intel: {len(df_base)} players.")

    # 2. Join Injury Report (Active/Out Status)
    if os.path.exists(INJURY_FILE):
        df_injury = pd.read_csv(INJURY_FILE)
        if 'PLAYER_NAME' in df_injury.columns and 'INJURY_STATUS' in df_injury.columns:
            df_injury = df_injury[['PLAYER_NAME', 'INJURY_STATUS']].rename(columns={'PLAYER_NAME': 'Player', 'INJURY_STATUS': 'Status'})
            df_base = pd.merge(df_base, df_injury, on='Player', how='left')
            df_base['Status'] = df_base['Status'].fillna('Active')
            print(f"[+] Joined Injury Report constraints.")
        else:
            df_base['Status'] = 'Active'
    else:
        df_base['Status'] = 'Active'

    # 3. Join Referee Tracker (Whistle Multiplier)
    if os.path.exists(REF_FILE):
        df_ref = pd.read_csv(REF_FILE)
        team_col = next((c for c in df_ref.columns if 'TEAM' in c.upper()), None)
        if team_col and 'Whistle_Multiplier' in df_ref.columns:
            df_ref = df_ref[[team_col, 'Whistle_Multiplier']].rename(columns={team_col: 'Team'})
            df_ref = df_ref.groupby('Team', as_index=False).mean(numeric_only=True)
            df_base = pd.merge(df_base, df_ref, on='Team', how='left')
            df_base['Whistle_Multiplier'] = df_base['Whistle_Multiplier'].fillna(1.0)
            print(f"[+] Joined Referee Whistle Multipliers.")
        else:
             if 'Whistle_Multiplier' not in df_base.columns:
                 df_base['Whistle_Multiplier'] = 1.0
    else:
        if 'Whistle_Multiplier' not in df_base.columns:
            df_base['Whistle_Multiplier'] = 1.0

    # 4. Extract Macro Game Context (Pace & Defense)
    if os.path.exists(MACRO_FILE):
        try:
            with open(MACRO_FILE, 'r') as f:
                macro_data = json.load(f)
            
            pace = macro_data.get('adjusted_target_pace', 1.0)
            def_eff = macro_data.get('defensive_efficiency_multiplier', 1.0)
            
            df_base['Pace_Multiplier'] = pace
            
            # Defensive Efficiency Multiplier requires mapping to team if structured as dict
            if isinstance(def_eff, dict):
                 df_base['Opp_Def_Rating'] = df_base['Team'].map(def_eff).fillna(1.0)
            else:
                 df_base['Opp_Def_Rating'] = def_eff
                 
            print(f"[+] Applied Macro Context: Pace ({pace}), Def ({def_eff}).")
        except Exception as e:
            print(f"[!] Failed to parse Macro Context: {e}")
            df_base['Pace_Multiplier'] = 1.0
            df_base['Opp_Def_Rating'] = 110.0
    else:
        df_base['Pace_Multiplier'] = 1.0
        df_base['Opp_Def_Rating'] = 110.0

    # 5. Map existing Model Projections
    col_mapping = {
        'PTS_STABLE': 'PTS_Model_Proj',
        'REB_STABLE': 'REB_Model_Proj',
        'AST_STABLE': 'AST_Model_Proj',
        'ACTUAL_3PM': '3PM_Model_Proj',
        'USG_PCT_STABLE': 'USG_PCT'
    }
    for old_col, new_col in col_mapping.items():
        if old_col in df_base.columns and new_col not in df_base.columns:
            df_base.rename(columns={old_col: new_col}, inplace=True)
        elif new_col not in df_base.columns:
            df_base[new_col] = 0.0

    if '3PM_Model_Proj' not in df_base.columns:
        df_base['3PM_Model_Proj'] = 0.0

    # 6. Finalize Schema (Strict Output)
    final_columns = [
        'Player', 'Team', 'Status', 
        'PTS_Model_Proj', 'REB_Model_Proj', 'AST_Model_Proj', '3PM_Model_Proj', 
        'USG_PCT', 'Pace_Multiplier', 'Whistle_Multiplier', 'Opp_Def_Rating'
    ]
    
    for col in final_columns:
        if col not in df_base.columns:
            df_base[col] = 0.0
            
    df_final = df_base[final_columns]
    
    df_final.to_csv(OUTPUT_FILE, index=False)
    print(f"\n[✅] Master Quantum Intel consolidated successfully!")
    print(f"📂 Output locked to: {OUTPUT_FILE}")
    print("=================================================================")

if __name__ == "__main__":
    compile_master_intel()