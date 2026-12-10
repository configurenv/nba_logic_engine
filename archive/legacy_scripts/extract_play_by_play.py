#!/usr/bin/env python3
# =================================================================================================
# NBA LOGIC ENGINE — INGESTION LAYER
# FILE: ingestion/extract_play_by_play.py
# ROLE: Hardened Play-by-Play Event Stream Harvester
# =================================================================================================

import os
import time
import json
import random
import requests

# --- DYNAMIC ENVIRONMENT & PATH RESOLUTION ---
BASE_DIR = os.getenv('BASE_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOGS_DIR = os.path.join(BASE_DIR, "Logs")
STAGING_FILE = os.path.join(LOGS_DIR, "ALL_PLAYS_RAW_STAGING.json")
ESPN_CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{}/competitions/{}/plays?limit=1000"

# --- HISTORICAL GAME MASTER DICTIONARY ---
GAME_MAP = {
    # --- Oct 20, 2026 ---
    "401889001": "0022600001",
    "401889002": "0022600002",
    "401889003": "0022600003",
}

# --- ACTIVE LIVE SLATES ---
LIVE_SLATE_MAP = {
    "401889001": "0022600001",
    "401889002": "0022600002",
    "401889003": "0022600003",
}

def build_http_session():
    """Constructs a stateful session with standard HTTP headers for connection stability."""
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Connection": "keep-alive"
    })
    return session

def run_harvest():
    print("=================================================================")
    print("      NBA LOGIC ENGINE: PLAY-BY-PLAY EVENT STREAM HARVESTER      ")
    print("=================================================================")
    
    os.makedirs(LOGS_DIR, exist_ok=True)

    master_data = {}
    if os.path.exists(STAGING_FILE):
        try:
            with open(STAGING_FILE, "r", encoding="utf-8") as f:
                master_data = json.load(f)
            print(f"[INFO] Existing staging database loaded. Game records: {len(master_data)}")
        except Exception:
            master_data = {}

    full_target_map = {**GAME_MAP, **LIVE_SLATE_MAP}
    session = build_http_session()

    for espn_id, nba_id in full_target_map.items():
        if espn_id in master_data and espn_id not in LIVE_SLATE_MAP:
            continue

        if espn_id in LIVE_SLATE_MAP:
            print(f"🔄 [LIVE REFRESH] Querying event stream for NBA Game ID: {nba_id}...")
        else:
            print(f"📥 [HISTORICAL INGRESS] Pulling datasets for NBA Game ID: {nba_id}...")

        success = False
        for attempt in range(1, 4):
            try:
                time.sleep(random.uniform(1.2, 2.5))
                response = session.get(ESPN_CORE.format(espn_id, espn_id), timeout=20)
                
                if response.status_code == 200:
                    plays = response.json().get("items", [])
                    master_data[espn_id] = {
                        "nba_id": nba_id,
                        "plays": plays
                    }
                    print(f"✅ [SUCCESS] Captured {len(plays)} play events for Game ID: {nba_id}")
                    success = True
                    break
                elif response.status_code in [429, 503]:
                    time.sleep(4 * attempt)
            except Exception as e:
                print(f"⚠️ [WARNING] Attempt {attempt} failed for Game ID {nba_id}: {e}")
                time.sleep(2)
                
        if not success:
            print(f"❌ [ERROR] Abandoning fetch for ESPN Event ID: {espn_id}")

    try:
        with open(STAGING_FILE, "w", encoding="utf-8") as f:
            json.dump(master_data, f, indent=4, ensure_ascii=False)
        print("=================================================================")
        print(f"💾 [STAGING LOCKED] Payload successfully written to: {STAGING_FILE}")
        print("=================================================================")
    except Exception as e:
        print(f"❌ [CRITICAL] Failed to write staging file to disk: {e}")

if __name__ == "__main__":
    run_harvest()