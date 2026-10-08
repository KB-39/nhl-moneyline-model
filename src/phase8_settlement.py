import os
import requests
import pandas as pd
from datetime import datetime
import pytz

def run_settlement():
    preds_path = "data/predictions.csv"
    settle_path = "data/settlements.csv"

    if not os.path.exists(preds_path):
        print("-> SUCCESS: No predictions file found to settle.")
        update_state("Ran successfully. No predictions file.")
        return

    df_preds = pd.read_csv(preds_path)
    if df_preds.empty:
        print("-> SUCCESS: Predictions file is empty.")
        update_state("Ran successfully. Empty predictions.")
        return

    if os.path.exists(settle_path):
        df_settle = pd.read_csv(settle_path)
        settled_ids = set(df_settle['prediction_id'].tolist())
    else:
        df_settle = pd.DataFrame()
        settled_ids = set()

    unsettled = df_preds[~df_preds['prediction_id'].isin(settled_ids)].copy()
    tz = pytz.timezone("US/Eastern")
    today_str = datetime.now(tz).strftime("%Y-%m-%d")

    new_settlements = []

    for date_str, group in unsettled.groupby('date'):
        if date_str >= today_str:
            continue # Never settle games that haven't happened yet

        print(f"Fetching NHL API scores for {date_str}...")
        url = f"https://api-web.nhle.com/v1/score/{date_str}"
        resp = requests.get(url)
        resp.raise_for_status()
        
        games = resp.json().get('games', [])
        score_dict = {}
        for g in games:
            if g.get('gameState') in ['FINAL', 'OFF']:
                score_dict[g['id']] = {
                    'home': g['homeTeam']['score'],
                    'away': g['awayTeam']['score']
                }

        for _, row in group.iterrows():
            g_id = row['game_id']
            if g_id in score_dict:
                h_score = score_dict[g_id]['home']
                a_score = score_dict[g_id]['away']
                home_win = 1 if h_score > a_score else 0
                
                pnl = 0.0
                bet = row['bet']
                units = row['units']
                
                def decimal(odds):
                    if odds > 0: return (odds / 100.0) + 1.0
                    return (100.0 / abs(odds)) + 1.0

                if bet == 'PAPER_BET_HOME':
                    if home_win == 1:
                        pnl = units * (decimal(row['home_moneyline_odds']) - 1.0)
                    else:
                        pnl = -units
                elif bet == 'PAPER_BET_AWAY':
                    if home_win == 0:
                        pnl = units * (decimal(row['away_moneyline_odds']) - 1.0)
                    else:
                        pnl = -units

                new_settlements.append({
                    'prediction_id': row['prediction_id'],
                    'date': date_str,
                    'game_id': g_id,
                    'home_score': h_score,
                    'away_score': a_score,
                    'home_win': home_win,
                    'bet': bet,
                    'units': units,
                    'pnl': round(pnl, 4)
                })

    if new_settlements:
        df_new = pd.DataFrame(new_settlements)
        df_final = pd.concat([df_settle, df_new], ignore_index=True) if not df_settle.empty else df_new
        df_final.to_csv(settle_path, index=False)
        print(f"-> SUCCESS: Settled {len(new_settlements)} games.")
        update_state(f"Settled {len(new_settlements)} games.")
    else:
        print("-> SUCCESS: No new completed games to settle.")
        update_state("Ran successfully. 0 new games to settle.")

def update_state(msg):
    with open("docs/STATE.md", "w") as f:
        f.write(f"# STATE\nPhase: 8\nStatus: Settlement Engine - {msg}\n")

if __name__ == "__main__":
    try:
        run_settlement()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
