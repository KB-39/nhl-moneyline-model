import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, accuracy_score

# ASSUMPTION: Rolling window carries across the off-season so October games use prior-season form
# rather than resetting to 50/50 or summing 18 years back to 2008.
# LIMITATION: Uses Team-level GSAx (individual goalie endpoints unverified due to MoneyPuck 403).

FEATURES = [
    'home_xGF_ratio', 'away_xGF_ratio',
    'home_GSAx', 'away_GSAx',
    'home_PP_xGF', 'away_PP_xGF',
    'home_b2b', 'away_b2b'
]

def build_dataset(df, window):
    # 1. 5v5 xGF Ratio (strictly grouped by team & shifted by 1)
    df_5v5 = df[df['situation'] == '5on5'].copy()
    df_5v5.sort_values(by=['team', 'gameDate', 'gameId'], inplace=True)

    if window is None:
        s_xgf = df_5v5.groupby('team')['xGoalsFor'].transform(lambda s: s.shift(1).expanding().sum()).fillna(0)
        s_xga = df_5v5.groupby('team')['xGoalsAgainst'].transform(lambda s: s.shift(1).expanding().sum()).fillna(0)
        shrink_xg = 50.0
    else:
        s_xgf = df_5v5.groupby('team')['xGoalsFor'].transform(lambda s: s.shift(1).rolling(window, min_periods=1).sum()).fillna(0)
        s_xga = df_5v5.groupby('team')['xGoalsAgainst'].transform(lambda s: s.shift(1).rolling(window, min_periods=1).sum()).fillna(0)
        shrink_xg = 20.0

    df_5v5['xGF_ratio'] = (s_xgf + shrink_xg) / (s_xgf + s_xga + 2.0 * shrink_xg)

    # 2. All-situations Team GSAx + Rest/B2B
    df_all = df[df['situation'] == 'all'].copy()
    df_all.sort_values(by=['team', 'gameDate', 'gameId'], inplace=True)
    df_all['GSAx_raw'] = df_all['xGoalsAgainst'] - df_all['goalsAgainst']

    if window is None:
        s_gsax = df_all.groupby('team')['GSAx_raw'].transform(lambda s: s.shift(1).expanding().sum()).fillna(0)
        s_gp = df_all.groupby('team')['GSAx_raw'].transform(lambda s: s.shift(1).expanding().count()).fillna(0)
    else:
        s_gsax = df_all.groupby('team')['GSAx_raw'].transform(lambda s: s.shift(1).rolling(window, min_periods=1).sum()).fillna(0)
        s_gp = df_all.groupby('team')['GSAx_raw'].transform(lambda s: s.shift(1).rolling(window, min_periods=1).count()).fillna(0)

    df_all['GSAx_per_game'] = s_gsax / (s_gp + 10.0)

    df_all['date_dt'] = pd.to_datetime(df_all['gameDate'].astype(str), format='%Y%m%d')
    df_all['prev_date'] = df_all.groupby('team')['date_dt'].shift(1)
    df_all['is_b2b'] = ((df_all['date_dt'] - df_all['prev_date']).dt.days.fillna(100) == 1).astype(int)

    # 3. Powerplay 5on4 xGF
    df_5v4 = df[df['situation'] == '5on4'].copy()
    df_5v4.sort_values(by=['team', 'gameDate', 'gameId'], inplace=True)

    if window is None:
        s_pp = df_5v4.groupby('team')['xGoalsFor'].transform(lambda s: s.shift(1).expanding().sum()).fillna(0)
        s_gp_pp = df_5v4.groupby('team')['xGoalsFor'].transform(lambda s: s.shift(1).expanding().count()).fillna(0)
    else:
        s_pp = df_5v4.groupby('team')['xGoalsFor'].transform(lambda s: s.shift(1).rolling(window, min_periods=1).sum()).fillna(0)
        s_gp_pp = df_5v4.groupby('team')['xGoalsFor'].transform(lambda s: s.shift(1).rolling(window, min_periods=1).count()).fillna(0)

    df_5v4['PP_xGF_per_game'] = (s_pp + 5.0) / (s_gp_pp + 10.0)

    # Combine team features
    team_stats = df_5v5[['gameId', 'team', 'xGF_ratio']].merge(
        df_all[['gameId', 'team', 'GSAx_per_game', 'is_b2b']], on=['gameId', 'team'], how='inner'
    ).merge(
        df_5v4[['gameId', 'team', 'PP_xGF_per_game']], on=['gameId', 'team'], how='left'
    )
    team_stats['PP_xGF_per_game'] = team_stats['PP_xGF_per_game'].fillna(0.5)

    # Build game-level dataset
    df_home = df_all[df_all['home_or_away'] == 'HOME'].copy()
    df_home['home_win'] = (df_home['goalsFor'] > df_home['goalsAgainst']).astype(int)
    games = df_home[['gameId', 'season', 'gameDate', 'team', 'opposingTeam', 'home_win']].copy()
    games.rename(columns={'team': 'home_team', 'opposingTeam': 'away_team'}, inplace=True)

    games = games.merge(
        team_stats, left_on=['gameId', 'home_team'], right_on=['gameId', 'team'], how='inner'
    ).drop(columns=['team']).rename(columns={
        'xGF_ratio': 'home_xGF_ratio',
        'GSAx_per_game': 'home_GSAx',
        'PP_xGF_per_game': 'home_PP_xGF',
        'is_b2b': 'home_b2b'
    })

    games = games.merge(
        team_stats, left_on=['gameId', 'away_team'], right_on=['gameId', 'team'], how='inner'
    ).drop(columns=['team']).rename(columns={
        'xGF_ratio': 'away_xGF_ratio',
        'GSAx_per_game': 'away_GSAx',
        'PP_xGF_per_game': 'away_PP_xGF',
        'is_b2b': 'away_b2b'
    })

    games.sort_values(['gameDate', 'gameId'], inplace=True)
    games.dropna(inplace=True)
    games['baseline_home_prob'] = games['home_win'].expanding().mean().shift(1).fillna(0.54)
    return games

def fit_model(train_df, use_platt):
    base_clf = LogisticRegression(max_iter=1000)
    if use_platt:
        clf = CalibratedClassifierCV(estimator=base_clf, method='sigmoid', cv=5)
        clf.fit(train_df[FEATURES], train_df['home_win'])
        return clf
    base_clf.fit(train_df[FEATURES], train_df['home_win'])
    return base_clf

def run_step1():
    print("Downloading MoneyPuck team data...")
    url = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv"
    df = pd.read_csv(url)

    # 1. Chronological Window & Calibration Selection (Train < 2021, Validate 2021-2022)
    candidates = [20, 30, 40, 60, 82, None]
    val_lines = ["VALIDATION SEARCH (Train <2021, Val 2021-2022):"]
    best_score = 999.0
    best_cfg = (40, False)

    for w in candidates:
        games = build_dataset(df, w)
        tr = games[games['season'] < 2021]
        va = games[(games['season'] >= 2021) & (games['season'] < 2023)]

        for use_platt in [False, True]:
            clf = fit_model(tr, use_platt)
            probs = clf.predict_proba(va[FEATURES])[:, 1]
            brier = brier_score_loss(va['home_win'], probs)
            ll = log_loss(va['home_win'], probs)
            acc = accuracy_score(va['home_win'], (probs >= 0.5).astype(int))
            label = f"W={w if w else 'EXP'} | Platt={str(use_platt):5s}"
            val_lines.append(f"  {label} -> Brier: {brier:.5f} | LogLoss: {ll:.5f} | Acc: {acc:.2%}")

            if brier < best_score:
                best_score = brier
                best_cfg = (w, use_platt)

    best_w, best_platt = best_cfg
    val_lines.append(f"SELECTED CONFIG: Window={best_w if best_w else 'EXP'}, Platt={best_platt}")

    # 2. Untouched Holdout Evaluation (Train < 2023, Test >= 2023)
    games_final = build_dataset(df, best_w)
    train_ho = games_final[games_final['season'] < 2023].copy()
    test_ho = games_final[games_final['season'] >= 2023].copy()

    ho_clf = fit_model(train_ho, best_platt)
    test_ho['model_prob'] = ho_clf.predict_proba(test_ho[FEATURES])[:, 1]
    test_ho['pred_home_win'] = (test_ho['model_prob'] >= 0.5).astype(int)
    test_ho['correct'] = (test_ho['pred_home_win'] == test_ho['home_win']).astype(int)
    test_ho['confidence'] = np.maximum(test_ho['model_prob'], 1.0 - test_ho['model_prob'])

    brier_mod = brier_score_loss(test_ho['home_win'], test_ho['model_prob'])
    brier_base = brier_score_loss(test_ho['home_win'], test_ho['baseline_home_prob'])
    ll_mod = log_loss(test_ho['home_win'], test_ho['model_prob'])
    auc_mod = roc_auc_score(test_ho['home_win'], test_ho['model_prob'])
    acc_mod = test_ho['correct'].mean()
    acc_base = accuracy_score(test_ho['home_win'], (test_ho['baseline_home_prob'] >= 0.5).astype(int))

    # 1,000-iteration Block Bootstrap
    np.random.seed(42)
    block_size = 50
    n_blocks = len(test_ho) // block_size + 1
    y_true = test_ho['home_win'].values
    p_mod = test_ho['model_prob'].values
    p_base = test_ho['baseline_home_prob'].values
    diffs = []

    for _ in range(1000):
        starts = np.random.choice(len(test_ho) - block_size + 1, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(i, i + block_size) for i in starts])[:len(test_ho)]
        diffs.append(brier_score_loss(y_true[idx], p_base[idx]) - brier_score_loss(y_true[idx], p_mod[idx]))

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    accepted = bool(ci_low > 0)

    # Confidence tier breakdown
    tier_lines = ["HOLDOUT ACCURACY BY CONFIDENCE TIER:"]
    bins = [(0.50, 0.55, "50-55%"), (0.55, 0.60, "55-60%"), (0.60, 0.65, "60-65%"), (0.65, 1.01, "65%+  ")]
    for lo, hi, name in bins:
        sub = test_ho[(test_ho['confidence'] >= lo) & (test_ho['confidence'] < hi)]
        if len(sub) > 0:
            tier_lines.append(f"  {name}: {int(sub['correct'].sum())}-{len(sub)-int(sub['correct'].sum())} ({sub['correct'].mean():.2%}) | n={len(sub)}")
        else:
            tier_lines.append(f"  {name}: 0-0 (N/A) | n=0")

    # Season breakdown
    season_lines = ["HOLDOUT BY SEASON:"]
    for ssn, grp in test_ho.groupby('season'):
        s_brier = brier_score_loss(grp['home_win'], grp['model_prob'])
        s_acc = grp['correct'].mean()
        season_lines.append(f"  Season {ssn}: Games={len(grp)} | Acc={s_acc:.2%} | Brier={s_brier:.5f}")

    # 3. Fit Production Model on all completed prior seasons (< 2026)
    if not accepted:
        print("CRITICAL FAILURE: Model did not beat baseline with 95% confidence.")
        exit(1)

    train_prod = games_final[games_final['season'] < 2026].copy()
    prod_clf = fit_model(train_prod, best_platt)

    os.makedirs("data/historical", exist_ok=True)
    joblib.dump(prod_clf, "data/historical/winner_model.pkl")

    cfg_out = {
        "window": int(best_w) if best_w is not None else None,
        "shrink_xg": 20.0 if best_w is not None else 50.0,
        "use_platt": bool(best_platt),
        "features": FEATURES,
        "trained_through_season": 2025
    }
    with open("data/historical/winner_model_config.json", "w") as f:
        json.dump(cfg_out, f, indent=2)

    report = "\n".join([
        "OPTION A — STEP 1: GAME WINNER MODEL REBUILD & VALIDATION",
        "==========================================================",
        *val_lines,
        "",
        f"UNTOUCHED HOLDOUT (Seasons 2023-2026, n={len(test_ho)}):",
        f"  Model Brier Score : {brier_mod:.5f}",
        f"  Base Brier Score  : {brier_base:.5f}",
        f"  Log Loss          : {ll_mod:.5f}",
        f"  ROC-AUC           : {auc_mod:.5f}",
        f"  Winner Accuracy   : {acc_mod:.2%} (Baseline HFA: {acc_base:.2%})",
        f"  Bootstrap Brier Reduction: {np.mean(diffs):.5f} | 95% CI [{ci_low:.5f}, {ci_high:.5f}]",
        f"  Acceptance Passed : {accepted}",
        "",
        *tier_lines,
        "",
        *season_lines
    ])

    print(report)
    with open("data/historical/rework_step1_report.txt", "w") as f:
        f.write(report)

    with open("docs/STATE.md", "w") as f:
        f.write(
            f"# STATE\nPhase: Option A - Step 1\n"
            f"Status: Winner model rebuilt and validated (Window={best_w}, Platt={best_platt}, Holdout Acc={acc_mod:.2%}, Brier={brier_mod:.5f}).\n"
        )

if __name__ == "__main__":
    try:
        run_step1()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
