import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
import json
import os

def run_phase3():
    print("Loading MoneyPuck Team Data...")
    url_teams = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv"
    df = pd.read_csv(url_teams)
    
    # 1. Base 5v5 Features (From Phase 2)
    df_5v5 = df[df['situation'] == '5on5'].copy()
    df_5v5.sort_values(by=['team', 'gameDate', 'gameId'], inplace=True)
    df_5v5['xGF_prev'] = df_5v5.groupby('team')['xGoalsFor'].shift(1).fillna(0)
    df_5v5['xGA_prev'] = df_5v5.groupby('team')['xGoalsAgainst'].shift(1).fillna(0)
    df_5v5['cum_xGF'] = df_5v5.groupby('team')['xGF_prev'].cumsum()
    df_5v5['cum_xGA'] = df_5v5.groupby('team')['xGA_prev'].cumsum()
    SHRINK_XG = 50.0
    df_5v5['xGF_ratio_5v5'] = (df_5v5['cum_xGF'] + SHRINK_XG) / (df_5v5['cum_xGF'] + df_5v5['cum_xGA'] + 2 * SHRINK_XG)
    team_stats = df_5v5[['gameId', 'team', 'xGF_ratio_5v5']].copy()
    
    # 2. Ablation Candidate: GSAx
    # GSAx is evaluated in all situations. GSAx = xGoalsAgainst - goalsAgainst.
    df_all = df[df['situation'] == 'all'].copy()
    df_all.sort_values(by=['team', 'gameDate', 'gameId'], inplace=True)
    df_all['GSAx'] = df_all['xGoalsAgainst'] - df_all['goalsAgainst']
    
    # Strict shift(1) for temporal integrity
    df_all['GSAx_prev'] = df_all.groupby('team')['GSAx'].shift(1).fillna(0)
    df_all['cum_GSAx'] = df_all.groupby('team')['GSAx_prev'].cumsum()
    df_all['gp'] = df_all.groupby('team').cumcount()
    
    # Shrink to league average (0 GSAx) by adding 10 games of 0
    SHRINK_GP = 10.0
    df_all['GSAx_per_game'] = df_all['cum_GSAx'] / (df_all['gp'] + SHRINK_GP)
    
    team_stats = team_stats.merge(df_all[['gameId', 'team', 'GSAx_per_game']], on=['gameId', 'team'], how='inner')
    
    # 3. Construct Game Dataset
    df_home = df_all[df_all['home_or_away'] == 'HOME'].copy()
    df_home['home_win'] = (df_home['goalsFor'] > df_home['goalsAgainst']).astype(int)
    games = df_home[['gameId', 'season', 'gameDate', 'team', 'opposingTeam', 'home_win']].copy()
    games.rename(columns={'team': 'home_team', 'opposingTeam': 'away_team'}, inplace=True)
    
    games = games.merge(team_stats, left_on=['gameId', 'home_team'], right_on=['gameId', 'team'], how='inner').drop(columns=['team'])
    games.rename(columns={'xGF_ratio_5v5': 'home_xGF_ratio_5v5', 'GSAx_per_game': 'home_GSAx'}, inplace=True)
    
    games = games.merge(team_stats, left_on=['gameId', 'away_team'], right_on=['gameId', 'team'], how='inner').drop(columns=['team'])
    games.rename(columns={'xGF_ratio_5v5': 'away_xGF_ratio_5v5', 'GSAx_per_game': 'away_GSAx'}, inplace=True)
    
    games.sort_values('gameDate', inplace=True)
    games.dropna(inplace=True)
    
    # 4. Train/Test Split
    train = games[games['season'] < 2023].copy()
    test = games[games['season'] >= 2023].copy()
    target = 'home_win'
    
    # 5. Base Model (From Phase 2)
    base_features = ['home_xGF_ratio_5v5', 'away_xGF_ratio_5v5']
    clf_base = LogisticRegression()
    clf_base.fit(train[base_features], train[target])
    test['prob_base'] = clf_base.predict_proba(test[base_features])[:, 1]
    brier_base = brier_score_loss(test[target], test['prob_base'])
    
    # 6. Ablation Model (Base + GSAx)
    abl_features = ['home_xGF_ratio_5v5', 'away_xGF_ratio_5v5', 'home_GSAx', 'away_GSAx']
    clf_abl = LogisticRegression()
    clf_abl.fit(train[abl_features], train[target])
    test['prob_abl'] = clf_abl.predict_proba(test[abl_features])[:, 1]
    brier_abl = brier_score_loss(test[target], test['prob_abl'])
    
    # 7. Block Bootstrap Evaluation
    np.random.seed(42)
    n_iterations = 1000
    block_size = 50
    n_blocks = len(test) // block_size + 1
    brier_diffs = []
    
    print("Running 1,000-iteration Block Bootstrap on Goalie Ablation...")
    y_true = test[target].values
    p_base = test['prob_base'].values
    p_abl = test['prob_abl'].values
    
    for _ in range(n_iterations):
        start_indices = np.random.choice(len(test) - block_size + 1, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(i, i + block_size) for i in start_indices])[:len(test)]
        
        # Improvement: Base Brier - Ablation Brier (Positive is good)
        diff = brier_score_loss(y_true[idx], p_base[idx]) - brier_score_loss(y_true[idx], p_abl[idx])
        brier_diffs.append(diff)
        
    ci_lower = np.percentile(brier_diffs, 2.5)
    ci_upper = np.percentile(brier_diffs, 97.5)
    edge_validated = ci_lower > 0
    
    # 8. Schema Discovery for all_goalies.csv (Phase 7 Prep)
    goalie_schema = "UNVERIFIED: Endpoint failed or schema missing"
    try:
        url_goalies = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_goalies.csv"
        df_g = pd.read_csv(url_goalies, nrows=100)
        goalie_schema = {col: str(dtype) for col, dtype in df_g.dtypes.items()}
    except Exception as e:
        goalie_schema = f"UNVERIFIED: {e}"
        
    report = f"""PHASE 3 GOALIE ABLATION EVALUATION
----------------------------------
Test games (2023-Present): {len(test)}

Base Model Brier Score : {brier_base:.5f}
GSAx Model Brier Score : {brier_abl:.5f}

Bootstrap Brier Reduction (Base - GSAx Model):
Mean Reduction: {np.mean(brier_diffs):.5f}
95% CI: [{ci_lower:.5f}, {ci_upper:.5f}]
Statistically Significant Improvement: {edge_validated}
DECISION: {'KEEP Goalie GSAx' if edge_validated else 'DROP Goalie GSAx'}

Individual Goalie File Schema Discovery:
{json.dumps(goalie_schema, indent=2) if isinstance(goalie_schema, dict) else goalie_schema}
"""
    print(report)
    os.makedirs('data/historical', exist_ok=True)
    with open('data/historical/phase3_report.txt', 'w') as f:
        f.write(report)
        
    with open("docs/STATE.md", "w") as f:
        f.write(f"# STATE\nPhase: 3\nStatus: Goalie Ablation complete. Feature {'Kept' if edge_validated else 'Dropped'}.\n")

if __name__ == "__main__":
    try:
        run_phase3()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
