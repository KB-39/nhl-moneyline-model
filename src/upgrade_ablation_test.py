import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, accuracy_score

# ASSUMPTION: Window=60 and Platt=True from Step 1 remain the base architecture.
# R2/R4: All feature candidates are selected on 2021-2022 validation before testing once on 2023-2026 holdout.

BASE_FEATURES = [
    'home_xGF_ratio', 'away_xGF_ratio',
    'home_GSAx', 'away_GSAx',
    'home_PP_xGF', 'away_PP_xGF',
    'home_b2b', 'away_b2b'
]

def build_all_candidate_features(df):
    W = 60

    # 1. 5v5 Features (Raw + Flurry/Score/Venue-Adjusted + 15g Recent + Finishing)
    df_5v5 = df[df['situation'] == '5on5'].copy()
    df_5v5.sort_values(by=['team', 'gameDate', 'gameId'], inplace=True)

    # Current Champion Raw 5v5 xGF%
    raw_gf = df_5v5.groupby('team')['xGoalsFor'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).sum()).fillna(0)
    raw_ga = df_5v5.groupby('team')['xGoalsAgainst'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).sum()).fillna(0)
    df_5v5['xGF_ratio'] = (raw_gf + 20.0) / (raw_gf + raw_ga + 40.0)

    # U1a: Flurry, Score & Venue Adjusted 5v5 xGF%
    adj_gf = df_5v5.groupby('team')['flurryScoreVenueAdjustedxGoalsFor'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).sum()).fillna(0)
    adj_ga = df_5v5.groupby('team')['flurryScoreVenueAdjustedxGoalsAgainst'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).sum()).fillna(0)
    df_5v5['adj_xGF_ratio'] = (adj_gf + 20.0) / (adj_gf + adj_ga + 40.0)

    # U1c: 5v5 Finishing Talent (Goals For - xGF per game, shrunk by 20 games)
    act_gf = df_5v5.groupby('team')['goalsFor'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).sum()).fillna(0)
    gp_5v5 = df_5v5.groupby('team')['goalsFor'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).count()).fillna(0)
    df_5v5['finishing_5v5'] = (act_gf - raw_gf) / (gp_5v5 + 20.0)

    # U2: Dual-Window Recent Form (15-game Adjusted 5v5 xGF%)
    rec_gf = df_5v5.groupby('team')['flurryScoreVenueAdjustedxGoalsFor'].transform(lambda s: s.shift(1).rolling(15, min_periods=1).sum()).fillna(0)
    rec_ga = df_5v5.groupby('team')['flurryScoreVenueAdjustedxGoalsAgainst'].transform(lambda s: s.shift(1).rolling(15, min_periods=1).sum()).fillna(0)
    df_5v5['rec15_adj_xGF_ratio'] = (rec_gf + 10.0) / (rec_gf + rec_ga + 20.0)

    # 2. All-Situations Team GSAx + Deeper Schedule Fatigue (U3)
    df_all = df[df['situation'] == 'all'].copy()
    df_all.sort_values(by=['team', 'gameDate', 'gameId'], inplace=True)
    df_all['GSAx_raw'] = df_all['xGoalsAgainst'] - df_all['goalsAgainst']
    s_gsax = df_all.groupby('team')['GSAx_raw'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).sum()).fillna(0)
    s_gp = df_all.groupby('team')['GSAx_raw'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).count()).fillna(0)
    df_all['GSAx_per_game'] = s_gsax / (s_gp + 10.0)

    df_all['date_dt'] = pd.to_datetime(df_all['gameDate'].astype(str), format='%Y%m%d')
    df_all['prev_date'] = df_all.groupby('team')['date_dt'].shift(1)
    df_all['prev2_date'] = df_all.groupby('team')['date_dt'].shift(2)

    raw_rest = (df_all['date_dt'] - df_all['prev_date']).dt.days
    df_all['is_b2b'] = (raw_rest.fillna(100) == 1).astype(int)
    df_all['days_rest'] = raw_rest.fillna(4).clip(lower=1, upper=4)
    df_all['is_3in4'] = ((df_all['date_dt'] - df_all['prev2_date']).dt.days.fillna(99) <= 3).astype(int)

    # 3. Powerplay 5on4 xGF
    df_5v4 = df[df['situation'] == '5on4'].copy()
    df_5v4.sort_values(by=['team', 'gameDate', 'gameId'], inplace=True)
    s_pp = df_5v4.groupby('team')['xGoalsFor'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).sum()).fillna(0)
    s_gp_pp = df_5v4.groupby('team')['xGoalsFor'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).count()).fillna(0)
    df_5v4['PP_xGF_per_game'] = (s_pp + 5.0) / (s_gp_pp + 10.0)

    # 4. Penalty Kill 4on5 xGA (U1b)
    df_4v5 = df[df['situation'] == '4on5'].copy()
    df_4v5.sort_values(by=['team', 'gameDate', 'gameId'], inplace=True)
    s_pk = df_4v5.groupby('team')['xGoalsAgainst'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).sum()).fillna(0)
    s_gp_pk = df_4v5.groupby('team')['xGoalsAgainst'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).count()).fillna(0)
    df_4v5['PK_xGA_per_game'] = (s_pk + 5.0) / (s_gp_pk + 10.0)

    # Combine team-game table
    team_stats = df_5v5[[
        'gameId', 'team', 'xGF_ratio', 'adj_xGF_ratio', 'finishing_5v5', 'rec15_adj_xGF_ratio'
    ]].merge(
        df_all[['gameId', 'team', 'GSAx_per_game', 'is_b2b', 'days_rest', 'is_3in4']],
        on=['gameId', 'team'], how='inner'
    ).merge(
        df_5v4[['gameId', 'team', 'PP_xGF_per_game']],
        on=['gameId', 'team'], how='left'
    ).merge(
        df_4v5[['gameId', 'team', 'PK_xGA_per_game']],
        on=['gameId', 'team'], how='left'
    )
    team_stats['PP_xGF_per_game'] = team_stats['PP_xGF_per_game'].fillna(0.5)
    team_stats['PK_xGA_per_game'] = team_stats['PK_xGA_per_game'].fillna(0.5)

    # Merge onto game-level table
    df_home = df_all[df_all['home_or_away'] == 'HOME'].copy()
    df_home['home_win'] = (df_home['goalsFor'] > df_home['goalsAgainst']).astype(int)
    games = df_home[['gameId', 'season', 'gameDate', 'team', 'opposingTeam', 'home_win']].copy()
    games.rename(columns={'team': 'home_team', 'opposingTeam': 'away_team'}, inplace=True)

    home_rename = {c: f"home_{c}" for c in team_stats.columns if c not in ['gameId', 'team']}
    away_rename = {c: f"away_{c}" for c in team_stats.columns if c not in ['gameId', 'team']}
    home_rename['home_GSAx_per_game'] = 'home_GSAx'
    away_rename['away_GSAx_per_game'] = 'away_GSAx'
    home_rename['home_PP_xGF_per_game'] = 'home_PP_xGF'
    away_rename['away_PP_xGF_per_game'] = 'away_PP_xGF'

    games = games.merge(team_stats, left_on=['gameId', 'home_team'], right_on=['gameId', 'team'], how='inner').drop(columns=['team'])
    games.rename(columns={
        'xGF_ratio': 'home_xGF_ratio', 'adj_xGF_ratio': 'home_adj_xGF_ratio',
        'finishing_5v5': 'home_finishing', 'rec15_adj_xGF_ratio': 'home_rec15_xGF_ratio',
        'GSAx_per_game': 'home_GSAx', 'is_b2b': 'home_b2b', 'days_rest': 'home_rest',
        'is_3in4': 'home_3in4', 'PP_xGF_per_game': 'home_PP_xGF', 'PK_xGA_per_game': 'home_PK_xGA'
    }, inplace=True)

    games = games.merge(team_stats, left_on=['gameId', 'away_team'], right_on=['gameId', 'team'], how='inner').drop(columns=['team'])
    games.rename(columns={
        'xGF_ratio': 'away_xGF_ratio', 'adj_xGF_ratio': 'away_adj_xGF_ratio',
        'finishing_5v5': 'away_finishing', 'rec15_adj_xGF_ratio': 'away_rec15_xGF_ratio',
        'GSAx_per_game': 'away_GSAx', 'is_b2b': 'away_b2b', 'days_rest': 'away_rest',
        'is_3in4': 'away_3in4', 'PP_xGF_per_game': 'away_PP_xGF', 'PK_xGA_per_game': 'away_PK_xGA'
    }, inplace=True)

    games.sort_values(['gameDate', 'gameId'], inplace=True)
    games.dropna(inplace=True)
    return games

def fit_and_eval(train_df, test_df, features):
    clf = CalibratedClassifierCV(estimator=LogisticRegression(max_iter=1000), method='sigmoid', cv=5)
    clf.fit(train_df[features], train_df['home_win'])
    probs = clf.predict_proba(test_df[features])[:, 1]
    brier = brier_score_loss(test_df['home_win'], probs)
    ll = log_loss(test_df['home_win'], probs)
    acc = accuracy_score(test_df['home_win'], (probs >= 0.5).astype(int))
    return probs, brier, ll, acc

def run_ablation():
    print("Downloading MoneyPuck team data...")
    df = pd.read_csv("https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv")
    games = build_all_candidate_features(df)

    # Validation split for sequential feature selection (R4)
    tr_val = games[games['season'] < 2021]
    va_val = games[(games['season'] >= 2021) & (games['season'] < 2023)]

    current_feats = BASE_FEATURES.copy()
    _, best_brier, best_ll, best_acc = fit_and_eval(tr_val, va_val, current_feats)
    lines = [
        "UPGRADES 1-3 ABLATION TEST REPORT",
        "=================================",
        "STEP A — SEQUENTIAL FEATURE SELECTION (Train <2021, Val 2021-2022):",
        f"  Champion Baseline -> Brier: {best_brier:.5f} | LogLoss: {best_ll:.5f} | Acc: {best_acc:.2%}"
    ]

    # U1a: Swap raw 5v5 xG -> Flurry/Score/Venue-Adjusted 5v5 xG
    u1a_feats = [f.replace('xGF_ratio', 'adj_xGF_ratio') if 'xGF_ratio' in f else f for f in current_feats]
    _, b1a, ll1a, a1a = fit_and_eval(tr_val, va_val, u1a_feats)
    keep_1a = b1a < best_brier
    lines.append(f"  U1a (Flurry/Score/Venue Adj 5v5) -> Brier: {b1a:.5f} | LogLoss: {ll1a:.5f} | Acc: {a1a:.2%} -> {'KEEP' if keep_1a else 'DROP'}")
    if keep_1a:
        current_feats, best_brier = u1a_feats, b1a

    # Stepwise additions
    candidates = [
        ("U1b (4on5 Penalty Kill xGA)", ['home_PK_xGA', 'away_PK_xGA']),
        ("U1c (5v5 Finishing GF-xGF)", ['home_finishing', 'away_finishing']),
        ("U2  (15-Game Recent Form)", ['home_rec15_xGF_ratio', 'away_rec15_xGF_ratio']),
        ("U3  (Rest Days + 3-in-4 Fatigue)", ['home_rest', 'away_rest', 'home_3in4', 'away_3in4']),
    ]

    for name, cols in candidates:
        test_feats = current_feats + cols
        _, b_cand, ll_cand, a_cand = fit_and_eval(tr_val, va_val, test_feats)
        keep = b_cand < best_brier
        lines.append(f"  {name} -> Brier: {b_cand:.5f} | LogLoss: {ll_cand:.5f} | Acc: {a_cand:.2%} -> {'KEEP' if keep else 'DROP'}")
        if keep:
            current_feats, best_brier = test_feats, b_cand

    # STEP B: Untouched Holdout Comparison (2023-2026)
    tr_ho = games[games['season'] < 2023]
    te_ho = games[games['season'] >= 2023]

    p_champ, b_champ, ll_champ, a_champ = fit_and_eval(tr_ho, te_ho, BASE_FEATURES)
    p_upg, b_upg, ll_upg, a_upg = fit_and_eval(tr_ho, te_ho, current_feats)

    auc_champ = roc_auc_score(te_ho['home_win'], p_champ)
    auc_upg = roc_auc_score(te_ho['home_win'], p_upg)

    np.random.seed(42)
    block_size = 50
    n_blocks = len(te_ho) // block_size + 1
    y_true = te_ho['home_win'].values
    diffs = []
    for _ in range(1000):
        starts = np.random.choice(len(te_ho) - block_size + 1, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(i, i + block_size) for i in starts])[:len(te_ho)]
        diffs.append(brier_score_loss(y_true[idx], p_champ[idx]) - brier_score_loss(y_true[idx], p_upg[idx]))

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    passed = bool(ci_low > 0)

    lines.extend([
        "",
        f"STEP B — UNTOUCHED HOLDOUT (2023-2026, n={len(te_ho)}):",
        f"  Live Champion : Brier={b_champ:.5f} | LogLoss={ll_champ:.5f} | AUC={auc_champ:.5f} | Acc={a_champ:.2%}",
        f"  Upgraded Model: Brier={b_upg:.5f} | LogLoss={ll_upg:.5f} | AUC={auc_upg:.5f} | Acc={a_upg:.2%}",
        f"  Bootstrap Brier Reduction (Champ - Upg): {np.mean(diffs):.5f} | 95% CI [{ci_low:.5f}, {ci_high:.5f}]",
        f"  STATISTICALLY CREDIBLE UPGRADE: {passed}",
        "",
        "SELECTED FEATURES:",
        f"  {', '.join(current_feats)}"
    ])

    report = "\n".join(lines)
    print(report)
    os.makedirs("data/historical", exist_ok=True)
    with open("data/historical/upgrade_ablation_report.txt", "w") as f:
        f.write(report)

    with open("docs/STATE.md", "w") as f:
        f.write(f"# STATE\nPhase: Option A - Upgrade Ablation Test\nStatus: Tested Upgrades 1-3 (Holdout Pass={passed}, Upg Brier={b_upg:.5f} vs Champ={b_champ:.5f}).\n")

if __name__ == "__main__":
    try:
        run_ablation()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
