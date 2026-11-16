import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
import json
import os

# ASSUMPTION: Using infinite expanding window across all seasons (no decay), shrunk to league mean. 
# ASSUMPTION: Holdout evaluation uses 2023, 2024, 2025 seasons (MoneyPuck uses start year, so 2023 = 23-24 season).

def run_phase2():
    print("Downloading MoneyPuck data...")
    url = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv"
    df = pd.read_csv(url)
    
    # 1. Target Definition (R5: Final Game Winners)
    df_all = df[df['situation'] == 'all'].copy()
    df_home = df_all[df_all['home_or_away'] == 'HOME'].copy()
    df_home['home_win'] = (df_home['goalsFor'] > df_home['goalsAgainst']).astype(int)
    games = df_home[['gameId', 'season', 'gameDate', 'team', 'opposingTeam', 'home_win']].copy()
    games.rename(columns={'team': 'home_team', 'opposingTeam': 'away_team'}, inplace=True)
    
    # 2. Base Features: 5v5 Expanding Shrunk Metrics (R2: Temporal Integrity)
    df_5v5 = df[df['situation'] == '5on5'].copy()
    df_5v5.sort_values(by=['team', 'gameDate', 'gameId'], inplace=True)
    
    # Shift(1) guarantees we only know what happened BEFORE the current game
    df_5v5['xGF_prev'] = df_5v5.groupby('team')['xGoalsFor'].shift(1).fillna(0)
    df_5v5['xGA_prev'] = df_5v5.groupby('team')['xGoalsAgainst'].shift(1).fillna(0)
    
    df_5v5['cum_xGF'] = df_5v5.groupby('team')['xGF_prev'].cumsum()
    df_5v5['cum_xGA'] = df_5v5.groupby('team')['xGA_prev'].cumsum()
    
    # Bayesian Shrinkage: Add 50 expected goals (~25 games of league average)
    SHRINK_XG = 50.0
    df_5v5['xGF_ratio_5v5'] = (df_5v5['cum_xGF'] + SHRINK_XG) / (df_5v5['cum_xGF'] + df_5v5['cum_xGA'] + 2 * SHRINK_XG)
    
    team_stats = df_5v5[['gameId', 'team', 'xGF_ratio_5v5']]
    
    # 3. Merge Features to Games
    games = games.merge(team_stats, left_on=['gameId', 'home_team'], right_on=['gameId', 'team'], how='inner').drop(columns=['team'])
    games.rename(columns={'xGF_ratio_5v5': 'home_xGF_ratio_5v5'}, inplace=True)
    
    games = games.merge(team_stats, left_on=['gameId', 'away_team'], right_on=['gameId', 'team'], how='inner').drop(columns=['team'])
    games.rename(columns={'xGF_ratio_5v5': 'away_xGF_ratio_5v5'}, inplace=True)
    
    games.sort_values('gameDate', inplace=True)
    games.dropna(inplace=True)
    
    # 4. Baseline: Expanding Trailing Home Ice Advantage (Shifted for Temporal Integrity)
    games['baseline_home_prob'] = games['home_win'].expanding().mean().shift(1).fillna(0.54)
    
    # 5. Train / Holdout Split
    train = games[games['season'] < 2023].copy()
    test = games[games['season'] >= 2023].copy()
    
    features = ['home_xGF_ratio_5v5', 'away_xGF_ratio_5v5']
    target = 'home_win'
    
    print("Fitting Logistic Regression Model...")
    clf = LogisticRegression()
    clf.fit(train[features], train[target])
    test['model_home_prob'] = clf.predict_proba(test[features])[:, 1]
    
    # 6. Evaluation Metrics
    brier_model = brier_score_loss(test[target], test['model_home_prob'])
    brier_base = brier_score_loss(test[target], test['baseline_home_prob'])
    ll_model = log_loss(test[target], test['model_home_prob'])
    auc_model = roc_auc_score(test[target], test['model_home_prob'])
    
    # 7. Block Bootstrap (1,000 iterations, Block Size = 50 games)
    np.random.seed(42)
    n_iterations = 1000
    block_size = 50
    n_blocks = len(test) // block_size + 1
    brier_diffs = []
    
    print("Running 1,000-iteration Block Bootstrap...")
    test_target_arr = test[target].values
    model_prob_arr = test['model_home_prob'].values
    base_prob_arr = test['baseline_home_prob'].values
    
    for _ in range(n_iterations):
        start_indices = np.random.choice(len(test) - block_size + 1, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(i, i + block_size) for i in start_indices])[:len(test)]
        
        y_true = test_target_arr[idx]
        p_mod = model_prob_arr[idx]
        p_base = base_prob_arr[idx]
        
        diff = brier_score_loss(y_true, p_base) - brier_score_loss(y_true, p_mod)
        brier_diffs.append(diff)
        
    ci_lower = np.percentile(brier_diffs, 2.5)
    ci_upper = np.percentile(brier_diffs, 97.5)
    edge_validated = ci_lower > 0
    
    # 8. Report Generation
    report = f"""PHASE 2 MODEL EVALUATION
--------------------------
Train games (pre-2023): {len(train)}
Test games (2023-Present): {len(test)}

Model Brier Score: {brier_model:.5f}
Base Brier Score : {brier_base:.5f}
Log Loss         : {ll_model:.5f}
ROC-AUC          : {auc_model:.5f}

Bootstrap Brier Reduction (Base - Model):
Mean Reduction: {np.mean(brier_diffs):.5f}
95% CI: [{ci_lower:.5f}, {ci_upper:.5f}]
Statistically Significant Edge: {edge_validated}

Coefficients:
Intercept (HFA): {clf.intercept_[0]:.4f}
Home 5v5 xGF%: {clf.coef_[0][0]:.4f}
Away 5v5 xGF%: {clf.coef_[0][1]:.4f}
"""
    
    print(report)
    os.makedirs('data/historical', exist_ok=True)
    with open('data/historical/phase2_report.txt', 'w') as f:
        f.write(report)
        
    weights = {
        'intercept': float(clf.intercept_[0]),
        'home_xgf_ratio': float(clf.coef_[0][0]),
        'away_xgf_ratio': float(clf.coef_[0][1]),
        'shrinkage_c': float(SHRINK_XG)
    }
    with open('data/historical/model_weights.json', 'w') as f:
        json.dump(weights, f, indent=2)

    with open("docs/STATE.md", "w") as f:
        f.write("# STATE\nPhase: 2\nStatus: Base model trained and evaluated. Output saved.\n")

if __name__ == "__main__":
    try:
        run_phase2()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
