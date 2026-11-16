import os
import json
import requests
from datetime import datetime
import pytz

def setup_directories():
    os.makedirs("data/snapshots", exist_ok=True)
    os.makedirs("docs", exist_ok=True)
    with open("data/snapshots/.gitkeep", "w") as f:
        f.write("")

def fetch_nhl_schedule(date_str):
    print(f"Fetching NHL Schedule for {date_str}...")
    url = f"https://api-web.nhle.com/v1/schedule/{date_str}"
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers)
    resp.raise_for_status()
    data = resp.json()
    
    with open(f"data/snapshots/{date_str}_nhl_schedule.json", "w") as f:
        json.dump(data, f, indent=2)
    
    game_week = data.get("gameWeek", [])
    if game_week:
        games = game_week[0].get("games", [])
        print(f"-> SUCCESS: Found {len(games)} games for {date_str}.")
    else:
        print(f"-> SUCCESS: No games scheduled for {date_str}.")

def fetch_odds_api(date_str):
    print(f"Fetching Odds API (h2h) for {date_str}...")
    api_key = os.environ.get("ODDS_API_KEY")
    if not api_key:
        print("-> ERROR: ODDS_API_KEY not found in environment. Failing loudly.")
        exit(1)
        
    url = "https://api.the-odds-api.com/v4/sports/icehockey_nhl/odds/"
    params = {
        "regions": "us",
        "markets": "h2h",
        "oddsFormat": "american",
        "apiKey": api_key
    }
    resp = requests.get(url, params=params)
    resp.raise_for_status()
    data = resp.json()
    
    with open(f"data/snapshots/{date_str}_odds.json", "w") as f:
        json.dump(data, f, indent=2)
        
    print(f"-> SUCCESS: Retrieved {len(data)} NHL events from Odds API.")

def fetch_dfo_goalies(date_str):
    print(f"Fetching Daily Faceoff Goalies for {date_str}...")
    url = "https://www.dailyfaceoff.com/starting-goalies"
    headers = {
        "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 16_6 like Mac OS X) AppleWebKit/605.1.15",
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "Pragma": "no-cache",
        "Expires": "0"
    }
    resp = requests.get(url, headers=headers)
    resp.raise_for_status()
    
    with open(f"data/snapshots/{date_str}_dfo.html", "w", encoding="utf-8") as f:
        f.write(resp.text)
        
    print(f"-> SUCCESS: Saved Daily Faceoff raw HTML ({len(resp.text)} bytes) for discovery.")

def update_state(date_str):
    state_content = f"""# STATE
Phase: 0
Last Run Date: {date_str}
Status: Snapshot logger completed successfully.
"""
    with open("docs/STATE.md", "w") as f:
        f.write(state_content)

if __name__ == "__main__":
    setup_directories()
    
    tz = pytz.timezone("US/Eastern")
    today = datetime.now(tz).strftime("%Y-%m-%d")
    print(f"--- RUNNING PHASE 0 SNAPSHOT LOGGER FOR {today} ---")
    
    try:
        fetch_nhl_schedule(today)
        fetch_odds_api(today)
        fetch_dfo_goalies(today)
        update_state(today)
        print("--- PHASE 0 SNAPSHOT COMPLETE ---")
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
