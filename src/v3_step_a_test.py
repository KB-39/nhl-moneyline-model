import os
import io
import json
import requests
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, accuracy_score

# R1/R2/R4: Validates NHL Elo, Dual-Speed Decay, Corsi, and Tree/Logistic Ensemble
# on 2021-2022 validation before testing once on 2023-2026 holdout vs v2 champion.

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}

def compute_dynamic_elo(targets_df):
    print("Computing dynamic chronological NHL Elo (2015-2026)...")
    df = targets_df.sort_values(['gameDate', 'gameId']).copy()
    
    elo_dict = {}
    HFA = 40.0
    K = 12.0
    OFFSEASON_REVERT = 0.33
    
    home_elos = np.zeros(len(df))
    away_elos = np.zeros(len(df))
    
    cur_season = None
    for idx, row in enumerate(df.itertuples()):
        ssn = row.season
        if cur_season is None:
            cur_season = ssn
        elif ssn != cur_season:
            cur_season = ssn
            for tm in elo_dict:
                elo_dict[tm] = elo_dict[tm] * (1.0 - OFFSEASON_REVERT) + 1500.0 * OFFSEASON_REVERT
                
        h_tm = row.home_team if hasattr(row, 'home_team') else row.team
        a_tm = row.away_team if hasattr(row, 'away_team') else row.opposingTeam
        
        h_elo = elo_dict.get(h_tm, 1500.0)
        a_elo = elo_dict.get(a_tm, 1500.0)
        
        home_elos[idx] = h_elo
        away_elos[idx] = a_elo
        
        # Win probability & update
        dr = (h_elo + HFA) - a_elo
        p_home = 1.0 / (1.0 + 10.0 ** (-dr / 400.0))
        y_home = float(row.home_win)
        
        # Margin of victory multiplier
        diff = abs(row.nhl_home_score - row.nhl_away_score)
        mov = np.log(max(diff, 1) + 1.0) * (2.2 / ((dr if y_home == 1 else -dr) * 0.001 + 2.2))
        
        shift = K * mov * (y_home - p_home)
        elo_dict[h_tm] = h_elo + shift
        elo_dict[a_tm] = a_elo - shift
        
    df['home_elo'] = home_elos
    df['away_elo'] = away_elos
    df['elo_diff'] = (df['home_elo'] + HFA) - df['away_elo']
    return df[['gameId', 'home_elo', 'away_elo', 'elo_diff']]

def prepare_data():
    print("Loading reconciled targets...")
    targets = pd.read_csv("data/historical/nhl_targets_2015_2026.csv.gz")

    print("Downloading MoneyPuck all_teams.csv...")
    r = requests.get(
        "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv",
        headers=HEADERS, timeout=60
    )
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df = df[df['season'] >= 2015].copy()

    # 5v5 shot volume + xG + finishing
    df_5v5 = df[df['situation'] == '5on5'][[
        'gameId', 'team', 'xGoalsFor', 'flurryScoreVenueAdjustedxGoalsFor',
        'flurryScoreVenueAdjustedxGoalsAgainst', 'goalsFor',
        'scoreAdjustedShotsAttemptsFor', 'scoreAdjustedShotsAttemptsAgainst'
    ]].rename(columns={
        'xGoalsFor': 'xgf_raw',
        'flurryScoreVenueAdjustedxGoalsFor': 'xgf_adj',
        'flurryScoreVenueAdjustedxGoalsAgainst': 'xga_adj',
        'goalsFor': 'gf_5v5',
        'scoreAdjustedShotsAttemptsFor': 'cf',
        'scoreAdjustedShotsAttemptsAgainst': 'ca'
    })

    df_all = df[df['situation'] == 'all'][[
        'gameId', 'season', 'gameDate', 'team', 'opposingTeam', 'home_or_away',
        'xGoalsAgainst', 'goalsAgainst'
    ]].copy()
    df_all['gsax_raw'] = df_all['xGoalsAgainst'] - df_all['goalsAgainst']

    df_5v4 = df[df['situation'] == '5on4'][['gameId', 'team', 'xGoalsFor']].rename(columns={'xGoalsFor': 'pp_xgf'})
    df_4v5 = df[df['situation'] == '4on5'][['gameId', 'team', 'xGoalsAgainst']].rename(columns={'xGoalsAgainst': 'pk_xga'})

    tg = df_all.merge(df_5v5, on=['gameId', 'team'], how='inner')
    tg = tg.merge(df_5v4, on=['gameId', 'team'], how='left')
    tg = tg.merge(df_4v5, on=['gameId', 'team'], how='left')
    tg['pp_xgf'] = tg['pp_xgf'].fillna(0.0)
    tg['pk_xga'] = tg['pk_xga'].fillna(0.0)
    tg = tg[tg['gameId'].isin(targets['gameId'])].copy()
    tg.sort_values(['team', 'gameDate', 'gameId'], inplace=True)

    # Rest / B2B
    tg['date_dt'] = pd.to_datetime(tg['gameDate'].astype(str), format='%Y%m%d')
    tg['prev_date'] = tg.groupby('team')['date_dt'].shift(1)
    tg['is_b2b'] = ((tg['date_dt'] - tg['prev_date']).dt.days.fillna(100) == 1).astype(int)

    # Compute Dual-Speed Decay
    # Fast: HL=18 (xG & Corsi shot share) | Slow: HL=45 (GSAx, PP, PK, Finishing)
    decay_fast = 0.5 ** (1.0 / 18.0)
    decay_slow = 0.5 ** (1.0 / 45.0)
    offseason_keep = 0.35

    teams = tg['team'].values
    seasons = tg['season'].values
    xgf_adj = tg['xgf_adj'].values
    xga_adj = tg['xga_adj'].values
    cf = tg['cf'].values
    ca = tg['ca'].values
    gsax = tg['gsax_raw'].values
    pp = tg['pp_xgf'].values
    pk = tg['pk_xga'].values
    gf = tg['gf_5v5'].values
    xgf_raw = tg['xgf_raw'].values

    n = len(tg)
    out_xgf_adj = np.zeros(n)
    out_corsi = np.zeros(n)
    out_gsax = np.zeros(n)
    out_pp = np.zeros(n)
    out_pk = np.zeros(n)
    out_fin = np.zeros(n)

    cur_team = None
    cur_season = None
    # Fast state
    d_xgf = d_xga = d_cf = d_ca = d_gp_fast = 0.0
    # Slow state
    d_gs = d_p = d_k = d_fn = d_gp_slow = 0.0

    shrink_xg = 12.0
    shrink_corsi = 30.0
    shrink_gp = 10.0
    shrink_fin = 15.0

    for i in range(n):
        tm = teams[i]
        ssn = seasons[i]
        if tm != cur_team:
            cur_team = tm
            cur_season = ssn
            d_xgf = d_xga = d_cf = d_ca = d_gp_fast = 0.0
            d_gs = d_p = d_k = d_fn = d_gp_slow = 0.0
        elif ssn != cur_season:
            cur_season = ssn
            d_xgf *= offseason_keep
            d_xga *= offseason_keep
            d_cf *= offseason_keep
            d_ca *= offseason_keep
            d_gp_fast *= offseason_keep
            d_gs *= offseason_keep
            d_p *= offseason_keep
            d_k *= offseason_keep
            d_fn *= offseason_keep
            d_gp_slow *= offseason_keep

        # Strictly pre-game stats
        out_xgf_adj[i] = (d_xgf + shrink_xg) / (d_xgf + d_xga + 2.0 * shrink_xg)
        out_corsi[i] = (d_cf + shrink_corsi) / (d_cf + d_ca + 2.0 * shrink_corsi)
        out_gsax[i] = d_gs / (d_gp_slow + shrink_gp)
        out_pp[i] = (d_p + 0.5 * shrink_gp) / (d_gp_slow + shrink_gp)
        out_pk[i] = (d_k + 0.5 * shrink_gp) / (d_gp_slow + shrink_gp)
        out_fin[i] = d_fn / (d_gp_slow + shrink_fin)

        # Update fast state
        d_xgf = decay_fast * d_xgf + xgf_adj[i]
        d_xga = decay_fast * d_xga + xga_adj[i]
        d_cf = decay_fast * d_cf + cf[i]
        d_ca = decay_fast * d_ca + ca[i]
        d_gp_fast = decay_fast * d_gp_fast + 1.0

        # Update slow state
        d_gs = decay_slow * d_gs + gsax[i]
        d_p = decay_slow * d_p + pp[i]
        d_k = decay_slow * d_k + pk[i]
        d_fn = decay_slow * d_fn + (gf[i] - xgf_raw[i])
        d_gp_slow = decay_slow * d_gp_slow + 1.0

    feats_df = pd.DataFrame({
        'gameId': tg['gameId'].values,
        'team': tg['team'].values,
        'home_or_away': tg['home_or_away'].values,
        'xgf_adj': out_xgf_adj,
        'corsi': out_corsi,
        'gsax': out_gsax,
        'pp': out_pp,
        'pk': out_pk,
        'fin': out_fin,
        'is_b2b': tg['is_b2b'].values
    })

    hf = feats_df[feats_df['home_or_away'] == 'HOME'].drop(columns=['home_or_away', 'team']).rename(columns={
        'xgf_adj': 'home_xgf_adj', 'corsi': 'home_corsi', 'gsax': 'home_gsax',
        'pp': 'home_pp', 'pk': 'home_pk', 'fin': 'home_fin', 'is_b2b': 'home_b2b'
    })
    af = feats_df[feats_df['home_or_away'] == 'AWAY'].drop(columns=['home_or_away', 'team']).rename(columns={
        'xgf_adj': 'away_xgf_adj', 'corsi': 'away_corsi', 'gsax': 'away_gsax',
        'pp': 'away_pp', 'pk': 'away_pk', 'fin': 'away_fin', 'is_b2b': 'away_b2b'
    })

    # Prepare home game targets for Elo
    home_meta = tg[tg['home_or_away'] == 'HOME'][['gameId', 'team', 'opposingTeam']].rename(columns={
        'team': 'home_team', 'opposingTeam': 'away_team'
    })
    targets_with_teams = targets.merge(home_meta, on='gameId', how='inner')
    elo_df = compute_dynamic_elo(targets_with_teams)

    games = targets.merge(hf, on='gameId', how='inner').merge(af, on='gameId', how='inner').merge(elo_df, on='gameId', how='inner')
    games = games[games['season'] >= 2016].sort_values(['gameDate', 'gameId']).copy()
    return games

def run_v3_step_a():
    games = prepare_data()

    # Feature subsets
    v2_feats = [
        'home_xgf_adj', 'away_xgf_adj', 'home_gsax', 'away_gsax',
        'home_pp', 'away_pp', 'home_b2b', 'away_b2b',
        'home_pk', 'away_pk', 'home_fin', 'away_fin'
    ]
    
    v3_linear_feats = v2_feats + ['home_corsi', 'away_corsi', 'elo_diff']

    # Splits
    tr_v = games[games['season'] < 2021]
    va_v = games[(games['season'] >= 2021) & (games['season'] < 2023)]
    
    tr_ho = games[games['season'] < 2023]
    te_ho = games[games['season'] >= 2023]

    print("\n--- STAGE 1: VALIDATION SELECTION (2021-2022) ---")
    val_lines = ["STAGE 1 — VALIDATION COMPARISON (Val 2021-2022):"]
    
    # 1. v2 Baseline Model
    pipe_v2 = make_pipeline(StandardScaler(), LogisticRegression(C=2.0, max_iter=1000))
    pipe_v2.fit(tr_v[v2_feats], tr_v['home_win'])
    p_v2_val = pipe_v2.predict_proba(va_v[v2_feats])[:, 1]
    b_v2_val = brier_score_loss(va_v['home_win'], p_v2_val)
    val_lines.append(f"  v2 Baseline (12 feats, C=2.0)               -> Brier={b_v2_val:.5f} | Acc={accuracy_score(va_v['home_win'], (p_v2_val>=0.5).astype(int)):.2%}")

    # 2. Candidate A: Add Corsi + Dual-Speed Decay + Elo (Linear LogReg)
    pipe_v3_lin = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    pipe_v3_lin.fit(tr_v[v3_linear_feats], tr_v['home_win'])
    p_v3_lin_val = pipe_v3_lin.predict_proba(va_v[v3_linear_feats])[:, 1]
    b_v3_lin_val = brier_score_loss(va_v['home_win'], p_v3_lin_val)
    val_lines.append(f"  v3 Linear (+DualDecay +Corsi +Elo, C=1.0)   -> Brier={b_v3_lin_val:.5f} | Acc={accuracy_score(va_v['home_win'], (p_v3_lin_val>=0.5).astype(int)):.2%}")

    # 3. Candidate B: HistGradientBoosting (Non-Linear Tree)
    hgb = HistGradientBoostingClassifier(max_iter=80, min_samples_leaf=40, l2_regularization=2.0, random_state=42)
    cal_hgb = CalibratedClassifierCV(estimator=hgb, method='sigmoid', cv=3)
    cal_hgb.fit(tr_v[v3_linear_feats], tr_v['home_win'])
    p_hgb_val = cal_hgb.predict_proba(va_v[v3_linear_feats])[:, 1]
    b_hgb_val = brier_score_loss(va_v['home_win'], p_hgb_val)
    val_lines.append(f"  v3 Calibrated Tree (HistGradientBoosting)   -> Brier={b_hgb_val:.5f} | Acc={accuracy_score(va_v['home_win'], (p_hgb_val>=0.5).astype(int)):.2%}")

    # 4. Candidate C: 50/50 Ensemble (Linear + Tree)
    p_ens_val = 0.5 * p_v3_lin_val + 0.5 * p_hgb_val
    b_ens_val = brier_score_loss(va_v['home_win'], p_ens_val)
    val_lines.append(f"  v3 Ensemble (50% Linear + 50% Tree)         -> Brier={b_ens_val:.5f} | Acc={accuracy_score(va_v['home_win'], (p_ens_val>=0.5).astype(int)):.2%}")

    cand_scores = [
        ("v3_linear", b_v3_lin_val, "Linear LogReg (+DualDecay +Corsi +Elo)"),
        ("v3_tree", b_hgb_val, "Calibrated HistGradientBoosting"),
        ("v3_ensemble", b_ens_val, "50/50 Linear + Tree Ensemble")
    ]
    best_cand_key, best_val_brier, best_cand_desc = min(cand_scores, key=lambda x: x[1])
    val_lines.append(f"VALIDATION WINNER: {best_cand_desc} (Brier={best_val_brier:.5f} vs v2={b_v2_val:.5f})")

    print("\n--- STAGE 2: UNTOUCHED HOLDOUT (2023-2026, n=4,550) ---")
    # Train production models on 2016-2022
    pipe_v2_prod = make_pipeline(StandardScaler(), LogisticRegression(C=2.0, max_iter=1000))
    pipe_v2_prod.fit(tr_ho[v2_feats], tr_ho['home_win'])
    p_v2_ho = pipe_v2_prod.predict_proba(te_ho[v2_feats])[:, 1]

    pipe_v3_prod = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    pipe_v3_prod.fit(tr_ho[v3_linear_feats], tr_ho['home_win'])
    p_v3_lin_ho = pipe_v3_prod.predict_proba(te_ho[v3_linear_feats])[:, 1]

    cal_hgb_prod = CalibratedClassifierCV(
        estimator=HistGradientBoostingClassifier(max_iter=80, min_samples_leaf=40, l2_regularization=2.0, random_state=42),
        method='sigmoid', cv=3
    )
    cal_hgb_prod.fit(tr_ho[v3_linear_feats], tr_ho['home_win'])
    p_hgb_ho = cal_hgb_prod.predict_proba(te_ho[v3_linear_feats])[:, 1]

    p_ens_ho = 0.5 * p_v3_lin_ho + 0.5 * p_hgb_ho

    y_true = te_ho['home_win'].values
    brier_v2 = brier_score_loss(y_true, p_v2_ho)
    
    if best_cand_key == "v3_linear":
        p_winner_ho = p_v3_lin_ho
    elif best_cand_key == "v3_tree":
        p_winner_ho = p_hgb_ho
    else:
        p_winner_ho = p_ens_ho

    brier_winner = brier_score_loss(y_true, p_winner_ho)
    ll_v2 = log_loss(y_true, p_v2_ho)
    ll_winner = log_loss(y_true, p_winner_ho)
    auc_v2 = roc_auc_score(y_true, p_v2_ho)
    auc_winner = roc_auc_score(y_true, p_winner_ho)
    acc_v2 = accuracy_score(y_true, (p_v2_ho >= 0.5).astype(int))
    acc_winner = accuracy_score(y_true, (p_winner_ho >= 0.5).astype(int))

    # 1,000-iteration Block Bootstrap vs v2
    np.random.seed(42)
    block_size = 50
    n_blocks = len(te_ho) // block_size + 1
    diffs = []
    for _ in range(1000):
        starts = np.random.choice(len(te_ho) - block_size + 1, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(i, i + block_size) for i in starts])[:len(te_ho)]
        # Improvement: v2 Brier - v3 Brier (Positive = v3 beats v2)
        diffs.append(brier_score_loss(y_true[idx], p_v2_ho[idx]) - brier_score_loss(y_true[idx], p_winner_ho[idx]))

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    beats_v2 = bool(ci_low > 0)

    # Confidence tier calibration for the winner
    te_ho_copy = te_ho.copy()
    te_ho_copy['conf'] = np.maximum(p_winner_ho, 1.0 - p_winner_ho)
    te_ho_copy['correct'] = ((p_winner_ho >= 0.5).astype(int) == y_true).astype(int)

    tier_lines = ["", f"{best_cand_desc.upper()} CALIBRATION (2023-2026):"]
    for lo, hi, lbl in [(0.50, 0.55, "50-55%"), (0.55, 0.60, "55-60%"), (0.60, 0.65, "60-65%"), (0.65, 1.01, "65%+  ")]:
        sub = te_ho_copy[(te_ho_copy['conf'] >= lo) & (te_ho_copy['conf'] < hi)]
        if len(sub) > 0:
            actual = sub['correct'].mean()
            exp_avg = sub['conf'].mean()
            tier_lines.append(f"  {lbl}: {int(sub['correct'].sum())}-{len(sub)-int(sub['correct'].sum())} ({actual:.2%}) | ModelAvg={exp_avg:.2%} | Diff={actual-exp_avg:+.2%} | n={len(sub)}")

    # Season breakdown
    season_lines = ["", "V3 CANDIDATE ACCURACY BY SEASON:"]
    for ssn, grp in te_ho_copy.groupby('season'):
        p_sub = p_winner_ho[grp.index - te_ho_copy.index[0]]
        sb = brier_score_loss(grp['home_win'], p_sub)
        sa = accuracy_score(grp['home_win'], (p_sub >= 0.5).astype(int))
        season_lines.append(f"  Season {ssn}: Games={len(grp)} | Acc={sa:.2%} | Brier={sb:.5f}")

    report = "\n".join([
        "V3 STEP A — ARCHITECTURAL ABLATION REPORT",
        "=========================================",
        *val_lines,
        "",
        f"STAGE 2 — UNTOUCHED HOLDOUT (2023-2026, n={len(te_ho)}):",
        f"  v2 Live Champion : Brier={brier_v2:.5f} | LogLoss={ll_v2:.5f} | AUC={auc_v2:.5f} | Acc={acc_v2:.2%}",
        f"  v3 Winner ({best_cand_key}): Brier={brier_winner:.5f} | LogLoss={ll_winner:.5f} | AUC={auc_winner:.5f} | Acc={acc_winner:.2%}",
        f"  Bootstrap Improvement (v2 - v3): {np.mean(diffs):.5f} | 95% CI [{ci_low:.5f}, {ci_high:.5f}]",
        f"  STATISTICALLY BEATS V2 CHAMPION : {beats_v2}",
        *tier_lines,
        *season_lines
    ])

    print(report)
    os.makedirs("data/historical", exist_ok=True)
    with open("data/historical/v3_step_a_report.txt", "w") as f:
        f.write(report)

    with open("docs/STATE.md", "w") as f:
        f.write(
            f"# STATE\nPhase: v3 Step A Tested\n"
            f"Status: Tested ({best_cand_desc}, Beats v2={beats_v2}, v3 Brier={brier_winner:.5f} vs v2={brier_v2:.5f}).\n"
        )

if __name__ == "__main__":
    try:
        run_v3_step_a()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
