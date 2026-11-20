import os
import io
import json
import joblib
import requests
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, accuracy_score

# R2/R4: Uses 100% NHL-API reconciled targets (2015-2026). 2015 warms up decayed state;
# validation tunes on 2021-2022; untouched holdout tests 2023-2026.

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}

def prepare_base_tables():
    print("Loading reconciled NHL API targets...")
    targets = pd.read_csv("data/historical/nhl_targets_2015_2026.csv.gz")

    print("Downloading MoneyPuck all_teams.csv...")
    r = requests.get(
        "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv",
        headers=HEADERS, timeout=60
    )
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df = df[df['season'] >= 2015].copy()

    df_5v5 = df[df['situation'] == '5on5'][[
        'gameId', 'team', 'xGoalsFor', 'xGoalsAgainst',
        'flurryScoreVenueAdjustedxGoalsFor', 'flurryScoreVenueAdjustedxGoalsAgainst', 'goalsFor'
    ]].rename(columns={
        'xGoalsFor': 'xgf_raw', 'xGoalsAgainst': 'xga_raw',
        'flurryScoreVenueAdjustedxGoalsFor': 'xgf_adj',
        'flurryScoreVenueAdjustedxGoalsAgainst': 'xga_adj',
        'goalsFor': 'gf_5v5'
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

    # Keep only reconciled games
    tg = tg[tg['gameId'].isin(targets['gameId'])].copy()
    tg.sort_values(['team', 'gameDate', 'gameId'], inplace=True)

    tg['date_dt'] = pd.to_datetime(tg['gameDate'].astype(str), format='%Y%m%d')
    tg['prev_date'] = tg.groupby('team')['date_dt'].shift(1)
    raw_rest = (tg['date_dt'] - tg['prev_date']).dt.days
    tg['is_b2b'] = (raw_rest.fillna(100) == 1).astype(int)
    tg['days_rest'] = raw_rest.fillna(4).clip(lower=1, upper=4).astype(float)

    return tg, targets

def build_decayed_games(tg, targets, halflife, offseason_keep):
    decay = 0.5 ** (1.0 / halflife)
    shrink_xg = 12.0
    shrink_gp = 10.0
    shrink_fin = 15.0

    # Pre-extract numpy arrays for fast exact recursive state computation
    teams = tg['team'].values
    gids = tg['gameId'].values
    seasons = tg['season'].values
    xgf_raw_a = tg['xgf_raw'].values
    xga_raw_a = tg['xga_raw'].values
    xgf_adj_a = tg['xgf_adj'].values
    xga_adj_a = tg['xga_adj'].values
    gf_5v5_a = tg['gf_5v5'].values
    gsax_a = tg['gsax_raw'].values
    pp_a = tg['pp_xgf'].values
    pk_a = tg['pk_xga'].values

    n = len(tg)
    out_xgf_raw = np.zeros(n)
    out_xgf_adj = np.zeros(n)
    out_gsax = np.zeros(n)
    out_pp = np.zeros(n)
    out_pk = np.zeros(n)
    out_fin = np.zeros(n)

    cur_team = None
    cur_season = None
    d_xgf_r = d_xga_r = d_xgf_a = d_xga_a = d_gsax = d_pp = d_pk = d_fin = d_gp = 0.0

    for i in range(n):
        tm = teams[i]
        ssn = seasons[i]
        if tm != cur_team:
            cur_team = tm
            cur_season = ssn
            d_xgf_r = d_xga_r = d_xgf_a = d_xga_a = d_gsax = d_pp = d_pk = d_fin = d_gp = 0.0
        elif ssn != cur_season:
            cur_season = ssn
            d_xgf_r *= offseason_keep
            d_xga_r *= offseason_keep
            d_xgf_a *= offseason_keep
            d_xga_a *= offseason_keep
            d_gsax *= offseason_keep
            d_pp *= offseason_keep
            d_pk *= offseason_keep
            d_fin *= offseason_keep
            d_gp *= offseason_keep

        # Record strictly pre-game features (R2)
        out_xgf_raw[i] = (d_xgf_r + shrink_xg) / (d_xgf_r + d_xga_r + 2.0 * shrink_xg)
        out_xgf_adj[i] = (d_xgf_a + shrink_xg) / (d_xgf_a + d_xga_a + 2.0 * shrink_xg)
        out_gsax[i] = d_gsax / (d_gp + shrink_gp)
        out_pp[i] = (d_pp + 0.5 * shrink_gp) / (d_gp + shrink_gp)
        out_pk[i] = (d_pk + 0.5 * shrink_gp) / (d_gp + shrink_gp)
        out_fin[i] = d_fin / (d_gp + shrink_fin)

        # Update decayed state AFTER recording features
        d_xgf_r = decay * d_xgf_r + xgf_raw_a[i]
        d_xga_r = decay * d_xga_r + xga_raw_a[i]
        d_xgf_a = decay * d_xgf_a + xgf_adj_a[i]
        d_xga_a = decay * d_xga_a + xga_adj_a[i]
        d_gsax = decay * d_gsax + gsax_a[i]
        d_pp = decay * d_pp + pp_a[i]
        d_pk = decay * d_pk + pk_a[i]
        d_fin = decay * d_fin + (gf_5v5_a[i] - xgf_raw_a[i])
        d_gp = decay * d_gp + 1.0

    feats_df = pd.DataFrame({
        'gameId': gids,
        'team': teams,
        'home_or_away': tg['home_or_away'].values,
        'xgf_ratio_raw': out_xgf_raw,
        'xgf_ratio_adj': out_xgf_adj,
        'gsax': out_gsax,
        'pp_xgf': out_pp,
        'pk_xga': out_pk,
        'finishing': out_fin,
        'is_b2b': tg['is_b2b'].values,
        'days_rest': tg['days_rest'].values
    })

    home_f = feats_df[feats_df['home_or_away'] == 'HOME'].drop(columns=['home_or_away', 'team']).rename(columns={
        'xgf_ratio_raw': 'home_xgf_raw', 'xgf_ratio_adj': 'home_xgf_adj',
        'gsax': 'home_gsax', 'pp_xgf': 'home_pp', 'pk_xga': 'home_pk',
        'finishing': 'home_fin', 'is_b2b': 'home_b2b', 'days_rest': 'home_rest'
    })
    away_f = feats_df[feats_df['home_or_away'] == 'AWAY'].drop(columns=['home_or_away', 'team']).rename(columns={
        'xgf_ratio_raw': 'away_xgf_raw', 'xgf_ratio_adj': 'away_xgf_adj',
        'gsax': 'away_gsax', 'pp_xgf': 'away_pp', 'pk_xga': 'away_pk',
        'finishing': 'away_fin', 'is_b2b': 'away_b2b', 'days_rest': 'away_rest'
    })

    games = targets[targets['season'] >= 2016].merge(home_f, on='gameId', how='inner').merge(away_f, on='gameId', how='inner')
    games['rest_diff'] = games['home_rest'] - games['away_rest']
    games.sort_values(['gameDate', 'gameId'], inplace=True)
    games['baseline_hfa'] = games['home_win'].expanding().mean().shift(1).fillna(0.539)
    return games

def build_v1_flat60_games(tg, targets):
    W = 60
    df = tg.copy()
    s_xgf = df.groupby('team')['xgf_raw'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).sum()).fillna(0)
    s_xga = df.groupby('team')['xga_raw'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).sum()).fillna(0)
    df['v1_xgf'] = (s_xgf + 20.0) / (s_xgf + s_xga + 40.0)

    s_gsax = df.groupby('team')['gsax_raw'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).sum()).fillna(0)
    s_gp = df.groupby('team')['gsax_raw'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).count()).fillna(0)
    df['v1_gsax'] = s_gsax / (s_gp + 10.0)

    s_pp = df.groupby('team')['pp_xgf'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).sum()).fillna(0)
    df['v1_pp'] = (s_pp + 5.0) / (s_gp + 10.0)

    hf = df[df['home_or_away'] == 'HOME'][['gameId', 'v1_xgf', 'v1_gsax', 'v1_pp', 'is_b2b']].rename(columns={
        'v1_xgf': 'home_xGF_ratio', 'v1_gsax': 'home_GSAx', 'v1_pp': 'home_PP_xGF', 'is_b2b': 'home_b2b'
    })
    af = df[df['home_or_away'] == 'AWAY'][['gameId', 'v1_xgf', 'v1_gsax', 'v1_pp', 'is_b2b']].rename(columns={
        'v1_xgf': 'away_xGF_ratio', 'v1_gsax': 'away_GSAx', 'v1_pp': 'away_PP_xGF', 'is_b2b': 'away_b2b'
    })
    games = targets[targets['season'] >= 2016].merge(hf, on='gameId', how='inner').merge(af, on='gameId', how='inner')
    games.sort_values(['gameDate', 'gameId'], inplace=True)
    return games

def fit_model(train_df, features, C_val=1.0, use_platt=False):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C_val, max_iter=1000))
    if use_platt:
        clf = CalibratedClassifierCV(estimator=pipe, method='sigmoid', cv=5)
        clf.fit(train_df[features], train_df['home_win'])
        return clf
    pipe.fit(train_df[features], train_df['home_win'])
    return pipe

def run_v2_train():
    tg, targets = prepare_base_tables()

    # STAGE 1: Tune (halflife, offseason_keep) on 2021-2022 validation (trained 2016-2020)
    base_raw = ['home_xgf_raw', 'away_xgf_raw', 'home_gsax', 'away_gsax', 'home_pp', 'away_pp', 'home_b2b', 'away_b2b']
    decay_lines = ["STAGE 1 — DECAY & OFFSEASON REGRESSION SEARCH (Val 2021-2022):"]
    best_decay = (18, 0.35)
    best_b = 999.0

    for hl in [12, 18, 25, 35]:
        for off_keep in [0.0, 0.35, 0.60]:
            g = build_decayed_games(tg, targets, hl, off_keep)
            tr = g[g['season'] < 2021]
            va = g[(g['season'] >= 2021) & (g['season'] < 2023)]
            clf = fit_model(tr, base_raw, C_val=1.0, use_platt=False)
            p = clf.predict_proba(va[base_raw])[:, 1]
            b = brier_score_loss(va['home_win'], p)
            ll = log_loss(va['home_win'], p)
            acc = accuracy_score(va['home_win'], (p >= 0.5).astype(int))
            decay_lines.append(f"  HL={hl:2d} | OffKeep={off_keep:.2f} -> Brier={b:.5f} | LogLoss={ll:.5f} | Acc={acc:.2%}")
            if b < best_b:
                best_b = b
                best_decay = (hl, off_keep)

    best_hl, best_off = best_decay
    decay_lines.append(f"SELECTED DECAY: Halflife={best_hl}, OffseasonKeep={best_off:.2f}")

    # STAGE 2: Feature Selection + Regularization (C) & Platt Check on 2021-2022
    g_best = build_decayed_games(tg, targets, best_hl, best_off)
    tr_v = g_best[g_best['season'] < 2021]
    va_v = g_best[(g_best['season'] >= 2021) & (g_best['season'] < 2023)]

    feat_lines = ["", "STAGE 2 — FEATURE & REGULARIZATION ABLATION (Val 2021-2022):"]
    cur_feats = base_raw.copy()
    cur_b = best_b
    feat_lines.append(f"  Raw Base (8 feats)        -> Brier={cur_b:.5f}")

    adj_feats = [f.replace('xgf_raw', 'xgf_adj') for f in cur_feats]
    p_adj = fit_model(tr_v, adj_feats, C_val=1.0, use_platt=False).predict_proba(va_v[adj_feats])[:, 1]
    b_adj = brier_score_loss(va_v['home_win'], p_adj)
    keep_adj = b_adj < cur_b
    feat_lines.append(f"  Flurry/Score/Venue Adj 5v5 -> Brier={b_adj:.5f} -> {'KEEP' if keep_adj else 'DROP'}")
    if keep_adj:
        cur_feats, cur_b = adj_feats, b_adj

    for label, cols in [
        ("4on5 Penalty Kill xGA", ['home_pk', 'away_pk']),
        ("5v5 Finishing (GF-xGF)", ['home_fin', 'away_fin']),
        ("Rest Differential", ['rest_diff'])
    ]:
        cand = cur_feats + cols
        p_c = fit_model(tr_v, cand, C_val=1.0, use_platt=False).predict_proba(va_v[cand])[:, 1]
        b_c = brier_score_loss(va_v['home_win'], p_c)
        keep = b_c < cur_b
        feat_lines.append(f"  + {label:24s} -> Brier={b_c:.5f} -> {'KEEP' if keep else 'DROP'}")
        if keep:
            cur_feats, cur_b = cand, b_c

    best_reg = (1.0, False)
    best_reg_b = 999.0
    for c_val in [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]:
        for use_pl in [False, True]:
            p_r = fit_model(tr_v, cur_feats, C_val=c_val, use_platt=use_pl).predict_proba(va_v[cur_feats])[:, 1]
            b_r = brier_score_loss(va_v['home_win'], p_r)
            if b_r < best_reg_b:
                best_reg_b = b_r
                best_reg = (c_val, use_pl)

    best_c, best_platt = best_reg
    feat_lines.append(f"SELECTED REG & CALIB: C={best_c}, Platt={best_platt} (Val Brier={best_reg_b:.5f})")
    feat_lines.append(f"SELECTED FEATURES ({len(cur_feats)}): {', '.join(cur_feats)}")

    # STAGE 3: Untouched Holdout Evaluation (Train 2016-2022, Test 2023-2026)
    tr_ho = g_best[g_best['season'] < 2023].copy()
    te_ho = g_best[g_best['season'] >= 2023].copy()

    v2_clf = fit_model(tr_ho, cur_feats, C_val=best_c, use_platt=best_platt)
    te_ho['v2_prob'] = v2_clf.predict_proba(te_ho[cur_feats])[:, 1]

    # Benchmark vs v1 flat-60g features (also trained cleanly on 2016-2022 reconciled targets)
    g_v1 = build_v1_flat60_games(tg, targets)
    v1_feats = ['home_xGF_ratio', 'away_xGF_ratio', 'home_GSAx', 'away_GSAx', 'home_PP_xGF', 'away_PP_xGF', 'home_b2b', 'away_b2b']
    tr_v1 = g_v1[g_v1['season'] < 2023]
    te_v1 = g_v1[g_v1['season'] >= 2023]
    v1_clf = CalibratedClassifierCV(estimator=LogisticRegression(max_iter=1000), method='sigmoid', cv=5)
    v1_clf.fit(tr_v1[v1_feats], tr_v1['home_win'])
    te_ho['v1_prob'] = v1_clf.predict_proba(te_v1[v1_feats])[:, 1]

    y_true = te_ho['home_win'].values
    p_v2 = te_ho['v2_prob'].values
    p_v1 = te_ho['v1_prob'].values
    p_base = te_ho['baseline_hfa'].values

    b_v2 = brier_score_loss(y_true, p_v2)
    b_v1 = brier_score_loss(y_true, p_v1)
    b_base = brier_score_loss(y_true, p_base)

    ll_v2 = log_loss(y_true, p_v2)
    ll_v1 = log_loss(y_true, p_v1)
    auc_v2 = roc_auc_score(y_true, p_v2)
    auc_v1 = roc_auc_score(y_true, p_v1)
    acc_v2 = accuracy_score(y_true, (p_v2 >= 0.5).astype(int))
    acc_v1 = accuracy_score(y_true, (p_v1 >= 0.5).astype(int))
    acc_base = accuracy_score(y_true, (p_base >= 0.5).astype(int))

    np.random.seed(42)
    block_size = 50
    n_blocks = len(te_ho) // block_size + 1
    diffs_base, diffs_v1 = [], []
    for _ in range(1000):
        starts = np.random.choice(len(te_ho) - block_size + 1, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(i, i + block_size) for i in starts])[:len(te_ho)]
        diffs_base.append(brier_score_loss(y_true[idx], p_base[idx]) - brier_score_loss(y_true[idx], p_v2[idx]))
        diffs_v1.append(brier_score_loss(y_true[idx], p_v1[idx]) - brier_score_loss(y_true[idx], p_v2[idx]))

    ci_b_lo, ci_b_hi = np.percentile(diffs_base, [2.5, 97.5])
    ci_1_lo, ci_1_hi = np.percentile(diffs_v1, [2.5, 97.5])

    te_ho['pred_home'] = (te_ho['v2_prob'] >= 0.5).astype(int)
    te_ho['correct'] = (te_ho['pred_home'] == te_ho['home_win']).astype(int)
    te_ho['conf'] = np.maximum(te_ho['v2_prob'], 1.0 - te_ho['v2_prob'])

    tier_lines = ["", "V2 HOLDOUT CALIBRATION BY CONFIDENCE TIER:"]
    for lo, hi, lbl in [(0.50, 0.55, "50-55%"), (0.55, 0.60, "55-60%"), (0.60, 0.65, "60-65%"), (0.65, 1.01, "65%+  ")]:
        sub = te_ho[(te_ho['conf'] >= lo) & (te_ho['conf'] < hi)]
        if len(sub) > 0:
            tier_lines.append(
                f"  {lbl}: {int(sub['correct'].sum())}-{len(sub)-int(sub['correct'].sum())} "
                f"({sub['correct'].mean():.2%}) | ModelAvg={sub['conf'].mean():.2%} | "
                f"Diff={sub['correct'].mean()-sub['conf'].mean():+.2%} | n={len(sub)}"
            )
        else:
            tier_lines.append(f"  {lbl}: 0-0 (N/A) | n=0")

    season_lines = ["", "V2 HOLDOUT BY SEASON:"]
    for ssn, grp in te_ho.groupby('season'):
        sb = brier_score_loss(grp['home_win'], grp['v2_prob'])
        sa = grp['correct'].mean()
        season_lines.append(f"  Season {ssn}: Games={len(grp)} | Acc={sa:.2%} | Brier={sb:.5f}")

    # Fit v2 Production Model on all completed prior seasons (2016-2025)
    tr_prod = g_best[g_best['season'] < 2026].copy()
    prod_clf = fit_model(tr_prod, cur_feats, C_val=best_c, use_platt=best_platt)

    os.makedirs("data/historical", exist_ok=True)
    joblib.dump(prod_clf, "data/historical/v2_winner_model.pkl")
    cfg_out = {
        "halflife": int(best_hl),
        "offseason_keep": float(best_off),
        "shrink_xg": 12.0,
        "shrink_gp": 10.0,
        "shrink_fin": 15.0,
        "C": float(best_c),
        "use_platt": bool(best_platt),
        "features": cur_feats,
        "trained_seasons": "2016-2025"
    }
    with open("data/historical/v2_winner_config.json", "w") as f:
        json.dump(cfg_out, f, indent=2)

    report = "\n".join([
        "V2 FIX 2 & 3 — DECAYED MODEL REBUILD & HOLDOUT REPORT",
        "=====================================================",
        *decay_lines,
        *feat_lines,
        "",
        f"STAGE 3 — UNTOUCHED HOLDOUT (2023-2026, n={len(te_ho)}, Official NHL API Targets):",
        f"  Baseline HFA  : Brier={b_base:.5f} | Acc={acc_base:.2%}",
        f"  v1 Flat-60g   : Brier={b_v1:.5f} | LogLoss={ll_v1:.5f} | AUC={auc_v1:.5f} | Acc={acc_v1:.2%}",
        f"  v2 Decayed    : Brier={b_v2:.5f} | LogLoss={ll_v2:.5f} | AUC={auc_v2:.5f} | Acc={acc_v2:.2%}",
        f"  Bootstrap vs HFA (Base - v2): {np.mean(diffs_base):.5f} | 95% CI [{ci_b_lo:.5f}, {ci_b_hi:.5f}] | Pass={bool(ci_b_lo > 0)}",
        f"  Bootstrap vs v1  (v1   - v2): {np.mean(diffs_v1):.5f} | 95% CI [{ci_1_lo:.5f}, {ci_1_hi:.5f}] | Beats v1={bool(ci_1_lo > 0)}",
        *tier_lines,
        *season_lines
    ])

    print(report)
    with open("data/historical/v2_fix2_report.txt", "w") as f:
        f.write(report)

    with open("docs/STATE.md", "w") as f:
        f.write(
            f"# STATE\nPhase: v2 Fix 2 & 3 Complete\n"
            f"Status: v2 model trained (HL={best_hl}, OffKeep={best_off}, C={best_c}, Holdout Acc={acc_v2:.2%}, Brier={b_v2:.5f}).\n"
        )

if __name__ == "__main__":
    try:
        run_v2_train()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
