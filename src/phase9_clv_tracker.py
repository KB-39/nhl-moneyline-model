import os
import pandas as pd
import requests
from datetime import datetime
import pytz
import sys

# Import betting math from Phase 6
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from betting_math import remove_vig, american_to_prob

ODDS_TO_MP = {
    "Anaheim Ducks": "ANA", "Boston Bruins": "BOS", "Buffalo Sabres": "BUF",
    "Carolina Hurricanes": "CAR", "Columbus Blue Jackets": "CBJ", "Calgary Flames": "CGY",
    "Chicago Blackhawks": "CHI", "Colorado Avalanche": "COL", "Dallas Stars": "DAL",
    "Detroit Red Wings": "DET", "Edmonton Oilers": "EDM", "Florida Panthers": "FLA",
    "Los Angeles Kings": "L.A", "Minnesota Wild": "MIN", "Montreal Canadiens": "MTL",
    "New Jersey Devils": "N.J", "Nashville Predators": "NSH", "New York Islanders": "NYI",
    "New York Rangers": "NYR", "Ottawa Senators": "OTT", "Philadelphia Flyers": "PHI",
    "Pittsburgh Penguins": "PIT", "San Jose Sharks": "S.J", "Seattle Kraken": "SEA",
    "St. Louis Blues": "STL", "Tampa Bay Lightning": "T.B", "Toronto Maple Leafs": "TOR",
    "Utah Hockey Club": "UTA", "Vancouver Canucks": "VAN", "Vegas Golden Knights": "VGK",
    "Washington Capitals": "WSH", "Winnipeg Jets": "WPG"
}

def fetch_current_odds():
    api_key = os.environ.get("ODDS_API_KEY")
    if not api_key:
        print("ERROR: ODDS_API_KEY not set.")
        exit(1)
        
    url = "https://api.the-odds-api.com/v4/sports/icehockey_nhl/odds/"
    params = {"regions": "us", "markets": "h2h", "oddsFormat": "american", "apiKey": api_key}
    resp = requests.get(url, params=params)
    resp.raise_for_status()
    
    odds_dict = {}
    for ev in resp.json():
        home = ODDS_TO_MP.get(ev['home_team'])
        away = ODDS_TO_MP.get(ev['away_team'])
        if not home or not away or not ev.get('bookmakers'):
            continue
            
        bm = ev['bookmakers'][0]
        outcomes = bm.get('markets', [])[0].get('outcomes', [])
        h_odds, a_odds = None, None
        for oc in outcomes:
            team_name = ODDS_TO_MP.get(oc['name'])
            if team_name == home: h_odds = oc['price']
            if team_name == away: a_odds = oc['price']
            
        if h_odds and a_odds:
            odds_dict[f"{away}@{home}"] = (h_odds, a_odds)
    return odds_dict

def run_clv_tracker():
    tz = pytz.timezone("US/Eastern")
    today_str = datetime.now(tz).strftime("%Y-%m-%d")
    
    preds_path = "data/predictions.csv"
    clv_path = "data/clv_tracker.csv"
    
    if not os.path.exists(preds_path):
        print("No predictions file found. Exiting.")
        update_state("Ran successfully. No predictions file.")
        return
        
    df_preds = pd.read_csv(preds_path)
    # Filter for today's action only
    df_today = df_preds[(df_preds['date'] == today_str) & (df_preds['bet'].isin(['PAPER_BET_HOME', 'PAPER_BET_AWAY']))].copy()
    
    if df_today.empty:
        print(f"No bets found for {today_str}. Exiting.")
        update_state("Ran successfully. No bets to track CLV today.")
        return
        
    odds_dict = fetch_current_odds()
    new_clv_records = []
    
    for _, row in df_today.iterrows():
        matchup_key = f"{row['away']}@{row['home']}"
        if matchup_key not in odds_dict:
            print(f"Odds off-board for {matchup_key}, skipping.")
            continue
            
        c_home_odds, c_away_odds = odds_dict[matchup_key]
        c_home_nv, c_away_nv = remove_vig(c_home_odds, c_away_odds)
        
        bet = row['bet']
        if bet == 'PAPER_BET_HOME':
            bet_implied_prob = american_to_prob(row['home_moneyline_odds'])
            # CLV = True No-Vig Closing Probability - Implied Probability of our Bet Ticket
            clv_value = c_home_nv - bet_implied_prob
            closing_odds = c_home_odds
            bet_odds = row['home_moneyline_odds']
            closing_prob = c_home_nv
        else:
            bet_implied_prob = american_to_prob(row['away_moneyline_odds'])
            clv_value = c_away_nv - bet_implied_prob
            closing_odds = c_away_odds
            bet_odds = row['away_moneyline_odds']
            closing_prob = c_away_nv
            
        new_clv_records.append({
            "prediction_id": row['prediction_id'],
            "date": today_str,
            "matchup": matchup_key,
            "bet": bet,
            "bet_odds": bet_odds,
            "closing_odds": closing_odds,
            "bet_implied_prob": round(bet_implied_prob, 4),
            "closing_no_vig_prob": round(closing_prob, 4),
            "CLV": round(clv_value, 4)
        })
        
    if new_clv_records:
        df_new = pd.DataFrame(new_clv_records)
        if os.path.exists(clv_path):
            df_clv = pd.read_csv(clv_path)
            # Idempotent: Overwrite if running multiple times today
            df_clv = df_clv[~df_clv['prediction_id'].isin(df_new['prediction_id'])]
            df_final = pd.concat([df_clv, df_new], ignore_index=True)
        else:
            df_final = df_new
            
        df_final.to_csv(clv_path, index=False)
        print(f"-> SUCCESS: Logged CLV for {len(new_clv_records)} bets.")
        update_state(f"Ran successfully. Tracked CLV for {len(new_clv_records)} bets.")
    else:
        print("No matching odds found to track CLV.")
        update_state("Ran successfully. Missing odds for CLV.")

def update_state(msg):
    with open("docs/STATE.md", "w") as f:
        f.write(f"# STATE\nPhase: 9\nStatus: CLV Tracker - {msg}\n")

if __name__ == "__main__":
    try:
        run_clv_tracker()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
