import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
import json
import os

def run_phase4():
    print("Loading MoneyPuck Team Data...")
    url = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv"
    df = pd.read_csv(url)

    # 1. Base Features (5v5)
    df_5v5 = df[df['situation'] == '5on5'].copy()
    df_5v5.sort_values(by=['team', 'gameDate', 'gameId'], inplace=True)
    df_5v5['xGF_prev'] = df_5v5.groupby('team')['xGoalsFor'].shift(1).fillna(0)
    df_5v5['xGA_prev'] = df_5v5.groupby('team')['xGoalsAgainst'].shift(1).fillna(0)
    df_5v5['cum_xGF'] = df_5v5.groupby('team')['xGF_prev'].cumsum()
    df_5v5['cum_xGA'] = df_5v5.groupby('team')['xGA_prev'].cumsum()
    df_5v5['xGF_ratio_5v5'] = (df_5v5['cum_xGF'] + 50.0) / (df_5v5['cum_xGF'] + df_5v5['cum_xGA'] + 100.0)
    team_stats = df_5v5[['gameId', 'team', 'xGF_ratio_5v5']].copy()

    # 2. Goalie GSAx (Kept from Phase 3)
    df_all = df[df['situation'] == 'all'].copy()
    df_all.sort_values(by=['team', 'gameDate', 'gameId'], inplace=True)
    df_all['GSAx_prev'] = df_all.groupby('team')['xGoalsAgainst'].shift(1).fillna(0) - df_all.groupby('team')['goalsAgainst'].shift(1).fillna(0)
    df_all['cum_GSAx'] = df_all.groupby('team')['GSAx_prev'].cumsum()
    df_all['gp'] = df_all.groupby('team').cumcount()
    df_all['GSAx_per_game'] = df_all['cum_GSAx'] / (df_all['gp'] + 10.0)
    team_stats = team_stats.merge(df_all[['gameId', 'team', 'GSAx_per_game']], on=['gameId', 'team'], how='inner')

    # 3. Special Teams: PP xGF (5on4)
    df_5v4 = df[df['situation'] == '5on4'].copy()
    df_5v4.sort_values(by=['team', 'gameDate', 'gameId'], inplace=True)
    df_5v4['PP_xGF_prev'] = df_5v4.groupby('team')['xGoalsFor'].shift(1).fillna(0)
    df_5v4['cum_PP_xGF'] = df_5v4.groupby('team')['PP_xGF_prev'].cumsum()
    df_5v4['gp_pp'] = df_5v4.groupby('team').cumcount()
    df_5v4['PP_xGF_per_game'] = (df_5v4['cum_PP_xGF'] + 5.0) / (df_5v4['gp_pp'] + 10.0)
    team_stats = team_stats.merge(df_5v4[['gameId', 'team', 'PP_xGF_per_game']], on=['gameId', 'team'], how='inner')

    # 4. Rest / Back-to-Back (R2: Known exactly before puck drop)
    df_all['date_dt'] = pd.to_datetime(df_all['gameDate'].astype(str), format='%Y%m%d')
    df_all['prev_date'] = df_all.groupby('team')['date_dt'].shift(1)
    df_all['days_rest'] = (df_all['date_dt'] - df_all['prev_date']).dt.days.fillna(100)
    df_all['is_b2b'] = (df_all['days_rest'] == 1).astype(int)
    team_stats = team_stats.merge(df_all[['gameId', 'team', 'is_b2b']], on=['gameId', 'team'], how='inner')

    # 5. Build Games Dataset
    df_home = df_all[df_all['home_or_away'] == 'HOME'].copy()
    df_home['home_win'] = (df_home['goalsFor'] > df_home['goalsAgainst']).astype(int)
    games = df_home[['gameId', 'season', 'gameDate', 'team', 'opposingTeam', 'home_win']].copy()
    games.rename(columns={'team': 'home_team', 'opposingTeam': 'away_team'}, inplace=True)

    games = games.merge(team_stats, left_on=['gameId', 'home_team'], right_on=['gameId', 'team'], how='inner').drop(columns=['team'])
    games.rename(columns={'xGF_ratio_5v5': 'home_xGF_ratio', 'GSAx_per_game': 'home_GSAx', 'PP_xGF_per_game': 'home_PP_xGF', 'is_b2b': 'home_b2b'}, inplace=True)
    
    games = games.merge(team_stats, left_on=['gameId', 'away_team'], right_on=['gameId', 'team'], how='inner').drop(columns=['team'])
    games.rename(columns={'xGF_ratio_5v5': 'away_xGF_ratio', 'GSAx_per_game': 'away_GSAx', 'PP_xGF_per_game': 'away_PP_xGF', 'is_b2b': 'away_b2b'}, inplace=True)

    games.sort_values('gameDate', inplace=True)
    games.dropna(inplace=True)

    # 6. Train/Test Split
    train = games[games['season'] < 2023].copy()
    test = games[games['season'] >= 2023].copy()
    target = 'home_win'

    # Current Champion Model (Base + GSAx)
    champ_features = ['home_xGF_ratio', 'away_xGF_ratio', 'home_GSAx', 'away_GSAx']
    clf_champ = LogisticRegression()
    clf_champ.fit(train[champ_features], train[target])
    test['prob_champ'] = clf_champ.predict_proba(test[champ_features])[:, 1]
    brier_champ = brier_score_loss(test[target], test['prob_champ'])

    # Ablation Model (Champ + Special Teams + Rest)
    abl_features = champ_features + ['home_PP_xGF', 'away_PP_xGF', 'home_b2b', 'away_b2b']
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
    
    y_true = test[target].values
    p_champ = test['prob_champ'].values
    p_abl = test['prob_abl'].values

    for _ in range(n_iterations):
        start_indices = np.random.choice(len(test) - block_size + 1, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(i, i + block_size) for i in start_indices])[:len(test)]
        diff = brier_score_loss(y_true[idx], p_champ[idx]) - brier_score_loss(y_true[idx], p_abl[idx])
        brier_diffs.append(diff)
        
    ci_lower = np.percentile(brier_diffs, 2.5)
    ci_upper = np.percentile(brier_diffs, 97.5)
    edge_validated = ci_lower > 0

    # 8. Final Model Selection and Export
    final_features = abl_features if edge_validated else champ_features
    final_clf = LogisticRegression()
    final_clf.fit(train[final_features], train[target])
    
    report = f"PHASE 4 SITUATIONAL ABLATION EVALUATION\n"
    report += f"---------------------------------------\n"
    report += f"Test games (2023-Present): {len(test)}\n\n"
    report += f"Base+GSAx (Champ) Brier : {brier_champ:.5f}\n"
    report += f"Situational Model Brier : {brier_abl:.5f}\n\n"
    report += f"Bootstrap Brier Reduction (Champ - Situational):\n"
    report += f"Mean Reduction: {np.mean(brier_diffs):.5f}\n"
    report += f"95% CI: [{ci_lower:.5f}, {ci_upper:.5f}]\n"
    report += f"Statistically Significant Improvement: {edge_validated}\n"
    report += f"DECISION: {'KEEP' if edge_validated else 'DROP'} Special Teams & Rest\n\n"
    report += f"FINAL MODEL FEATURES:\n{', '.join(final_features)}\n"

    print(report)
    os.makedirs('data/historical', exist_ok=True)
    with open('data/historical/phase4_report.txt', 'w') as f:
        f.write(report)
        
    weights = { "intercept": float(final_clf.intercept_[0]) }
    for i, feat in enumerate(final_features):
        weights[feat] = float(final_clf.coef_[0][i])
        
    with open('data/historical/final_model_weights.json', 'w') as f:
        json.dump(weights, f, indent=2)

    with open("docs/STATE.md", "w") as f:
        f.write(f"# STATE\nPhase: 4\nStatus: Situational Ablation complete. Final model locked.\n")

if __name__ == "__main__":
    try:
        run_phase4()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
