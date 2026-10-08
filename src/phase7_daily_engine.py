import os
import json
import requests
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import pytz
import sys

# Import betting math from Phase 6
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from betting_math import evaluate_game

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

NHL_TO_MP = {
    "ANA": "ANA", "BOS": "BOS", "BUF": "BUF", "CAR": "CAR", "CBJ": "CBJ", "CGY": "CGY",
    "CHI": "CHI", "COL": "COL", "DAL": "DAL", "DET": "DET", "EDM": "EDM", "FLA": "FLA",
    "LAK": "L.A", "MIN": "MIN", "MTL": "MTL", "NJD": "N.J", "NSH": "NSH", "NYI": "NYI",
    "NYR": "NYR", "OTT": "OTT", "PHI": "PHI", "PIT": "PIT", "SJS": "S.J", "SEA": "SEA",
    "STL": "STL", "TBL": "T.B", "TOR": "TOR", "UTA": "UTA", "VAN": "VAN", "VGK": "VGK",
    "WSH": "WSH", "WPG": "WPG"
}

def get_current_features(today_date_obj):
    print("Downloading latest MoneyPuck data for feature calculation...")
    df = pd.read_csv("https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv")
    
    # 5v5 Metrics
    df_5v5 = df[df['situation'] == '5on5']
    cum_xgf = df_5v5.groupby('team')['xGoalsFor'].sum()
    cum_xga = df_5v5.groupby('team')['xGoalsAgainst'].sum()
    xgf_ratio = (cum_xgf + 50.0) / (cum_xgf + cum_xga + 100.0)
    
    # GSAx
    df_all = df[df['situation'] == 'all']
    gsax_total = df_all.groupby('team')['xGoalsAgainst'].sum() - df_all.groupby('team')['goalsAgainst'].sum()
    gp = df_all.groupby('team').size()
    gsax_per_game = gsax_total / (gp + 10.0)
    
    # PP xGF
    df_5v4 = df[df['situation'] == '5on4']
    pp_xgf_total = df_5v4.groupby('team')['xGoalsFor'].sum()
    gp_pp = df_5v4.groupby('team').size()
    pp_xgf_per_game = (pp_xgf_total + 5.0) / (gp_pp + 10.0)
    
    # Rest / B2B
    df_all_sorted = df_all.sort_values('gameDate')
    last_dates = df_all_sorted.groupby('team')['gameDate'].last().astype(str)
    
    features = {}
    for team in df['team'].unique():
        # Date math for B2B
        try:
            last_dt = datetime.strptime(last_dates[team], "%Y%m%d").date()
            is_b2b = 1 if (today_date_obj - last_dt).days == 1 else 0
        except:
            is_b2b = 0

        features[team] = {
            'xGF_ratio': xgf_ratio.get(team, 0.5),
            'GSAx': gsax_per_game.get(team, 0.0),
            'PP_xGF': pp_xgf_per_game.get(team, 0.0),
            'b2b': is_b2b
        }
    return features

def fetch_odds():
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
            
        bm = ev['bookmakers'][0] # Take first available US bookmaker
        outcomes = bm.get('markets', [])[0].get('outcomes', [])
        h_odds, a_odds = None, None
        
        for oc in outcomes:
            team_name = ODDS_TO_MP.get(oc['name'])
            if team_name == home: h_odds = oc['price']
            if team_name == away: a_odds = oc['price']
            
        if h_odds and a_odds:
            odds_dict[f"{away}@{home}"] = (h_odds, a_odds)
            
    return odds_dict

def run_daily_engine():
    tz = pytz.timezone("US/Eastern")
    today = datetime.now(tz)
    date_str = today.strftime("%Y-%m-%d")
    
    print(f"--- RUNNING PREDICTION ENGINE FOR {date_str} ---")
    
    model_path = "data/historical/calibrated_model.pkl"
    if not os.path.exists(model_path):
        print("CRITICAL: Calibrated model missing. Fail loudly.")
        exit(1)
    model = joblib.load(model_path)
    
    features_dict = get_current_features(today.date())
    odds_dict = fetch_odds()
    
    sched_url = f"https://api-web.nhle.com/v1/schedule/{date_str}"
    resp = requests.get(sched_url)
    resp.raise_for_status()
    games = resp.json().get('gameWeek', [])
    
    if not games or not games[0].get('games'):
        print(f"No games scheduled for {date_str}.")
        update_state(f"Ran successfully. No games today.")
        exit(0)
        
    todays_games = games[0]['games']
    new_predictions = []
    
    for g in todays_games:
        game_id = g['id']
        away_nhl = g['awayTeam']['abbrev']
        home_nhl = g['homeTeam']['abbrev']
        
        away_mp = NHL_TO_MP.get(away_nhl)
        home_mp = NHL_TO_MP.get(home_nhl)
        if not away_mp or not home_mp:
            continue
            
        matchup_key = f"{away_mp}@{home_mp}"
        if matchup_key not in odds_dict:
            print(f"WARNING: No odds posted for {matchup_key}. Skipping.")
            continue
            
        home_odds, away_odds = odds_dict[matchup_key]
        
        hf = features_dict[home_mp]
        af = features_dict[away_mp]
        X = pd.DataFrame([{
            'home_xGF_ratio': hf['xGF_ratio'], 'away_xGF_ratio': af['xGF_ratio'],
            'home_GSAx': hf['GSAx'], 'away_GSAx': af['GSAx'],
            'home_PP_xGF': hf['PP_xGF'], 'away_PP_xGF': af['PP_xGF'],
            'home_b2b': hf['b2b'], 'away_b2b': af['b2b']
        }])
        
        home_win_prob = model.predict_proba(X)[0][1]
        
        # Betting Math Module
        eval_data = evaluate_game(home_win_prob, home_odds, away_odds)
        
        pred = {
            "date": date_str,
            "game_id": game_id,
            "away": away_mp,
            "home": home_mp,
            "away_xg_ratio": round(af['xGF_ratio'], 4),
            "home_xg_ratio": round(hf['xGF_ratio'], 4),
            "goalie_away": away_mp, # R1: Team-level GSAx used, no goalie fabricated
            "goalie_home": home_mp,
            "goalie_status": "TEAM_AGGREGATE",
            "home_moneyline_odds": home_odds,
            "away_moneyline_odds": away_odds,
            "model_home_win_prob": round(home_win_prob, 4),
            "market_home_win_prob": eval_data['home_no_vig_prob'],
            "edge_home": eval_data['home_edge'],
            "edge_away": eval_data['away_edge'],
            "EV": eval_data['home_ev'] if eval_data['bet'] == 'PAPER_BET_HOME' else (eval_data['away_ev'] if eval_data['bet'] == 'PAPER_BET_AWAY' else 0.0),
            "bet": eval_data['bet'],
            "units": eval_data['units'],
            "prediction_id": f"{date_str}_{game_id}"
        }
        new_predictions.append(pred)
        print(f"[{matchup_key}] Model: {home_win_prob:.1%} Home | Odds: {home_odds}/{away_odds} | Decision: {pred['bet']} ({pred['units']}u)")

    # Idempotent Tracker Updates
    tracker_path = "data/predictions.csv"
    if os.path.exists(tracker_path):
        df_hist = pd.read_csv(tracker_path)
    else:
        df_hist = pd.DataFrame()

    if new_predictions:
        df_new = pd.DataFrame(new_predictions)
        if not df_hist.empty:
            # Overwrite any previous runs for today to keep odds fresh
            df_hist = df_hist[~df_hist['prediction_id'].isin(df_new['prediction_id'])]
            df_final = pd.concat([df_hist, df_new], ignore_index=True)
        else:
            df_final = df_new
            
        df_final.to_csv(tracker_path, index=False)
        print(f"-> SUCCESS: {len(new_predictions)} predictions saved to tracker.")
    
    update_state(f"Ran successfully. Processed {len(new_predictions)} games.")

def update_state(status_msg):
    with open("docs/STATE.md", "w") as f:
        f.write(f"# STATE\nPhase: 7\nStatus: Daily Engine - {status_msg}\n")

if __name__ == "__main__":
    try:
        run_daily_engine()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
