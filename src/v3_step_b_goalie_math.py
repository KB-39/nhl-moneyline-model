import os
import io
import time
import requests
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, accuracy_score

# R1/R2/R4: Evaluates Starting Goalie GSAx & Goalie Delta on top of clean v2 architecture
# using 100% NHL-API reconciled targets (2015-2026).

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Referer": "https://moneypuck.com/data.htm"
}

def polite_get(session, url, timeout=20, max_retries=3):
    for attempt in range(max_retries):
        resp = session.get(url, headers=HEADERS, timeout=timeout)
        if resp.status_code == 429:
            time.sleep(8 * (attempt + 1))
            continue
        return resp
    return resp

def fetch_active_goalie_ids(session):
    ids = set()
    for season in range(2015, 2027):
        url = f"https://moneypuck.com/moneypuck/playerData/seasonSummary/{season}/regular/goalies.csv"
        try:
            r = polite_get(session, url, timeout=15)
            if r.status_code == 200:
                df_s = pd.read_csv(io.StringIO(r.text), usecols=['playerId'])
                ids.update(df_s['playerId'].dropna().astype(int).tolist())
            time.sleep(0.15)
        except Exception:
            pass
    return sorted(ids)

def fetch_one_goalie(pid):
    time.sleep(0.20)
    url = f"https://moneypuck.com/moneypuck/playerData/careers/gameByGame/regular/goalies/{pid}.csv"
    with requests.Session() as s:
        try:
            r = polite_get(s, url, timeout=15)
            if r.status_code == 200:
                cols = ['playerId', 'gameId', 'playerTeam', 'gameDate', 'situation', 'icetime', 'xGoals', 'goals']
                df_g = pd.read_csv(io.StringIO(r.text), usecols=cols)
                df_g = df_g[df_g['situation'] == 'all']
                return df_g if not df_g.empty else None
        except Exception:
            pass
    return None

def build_starter_table(goalie_ids):
    all_frames = []
    print(f"Downloading career regular-season logs for {len(goalie_ids)} goalies politely...")
    with ThreadPoolExecutor(max_workers=2) as ex:
        futures = [ex.submit(fetch_one_goalie, pid) for pid in goalie_ids]
        done = 0
        for fut in as_completed(futures):
            done += 1
            res = fut.result()
            if res is not None:
                all_frames.append(res)
            if done % 60 == 0 or done == len(goalie_ids):
                print(f"  Goalie progress: {done}/{len(goalie_ids)}")

    df_g = pd.concat(all_frames, ignore_index=True)
    df_g.drop_duplicates(subset=['playerId', 'gameId'], inplace=True)
    df_g.sort_values(by=['playerId', 'gameDate', 'gameId'], inplace=True)

    df_g['gsax_raw'] = df_g['xGoals'] - df_g['goals']
    # Rolling 35 appearances, shrunk with 10 full games (36,000s) of league-average (0.0 GSAx)
    s_gsax = df_g.groupby('playerId')['gsax_raw'].transform(lambda s: s.shift(1).rolling(35, min_periods=1).sum()).fillna(0)
    s_ice = df_g.groupby('playerId')['icetime'].transform(lambda s: s.shift(1).rolling(35, min_periods=1).sum()).fillna(0)
    df_g['starter_gsax60'] = (s_gsax * 3600.0) / (s_ice + 10.0 * 3600.0)

    # Historical starter proxy: goalie with max icetime in that team-game
    starters = df_g.sort_values('icetime', ascending=False).drop_duplicates(subset=['gameId', 'playerTeam'])
    return starters[['gameId', 'playerTeam', 'starter_gsax60']]

def build_v2_features_with_starters(targets, starters_df):
    print("Downloading MoneyPuck all_teams.csv...")
    r = requests.get("https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv", headers=HEADERS, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df = df[df['season'] >= 2015].copy()

    df_5v5 = df[df['situation'] == '5on5'][[
        'gameId', 'team', 'xGoalsFor', 'flurryScoreVenueAdjustedxGoalsFor',
        'flurryScoreVenueAdjustedxGoalsAgainst', 'goalsFor'
    ]].rename(columns={
        'xGoalsFor': 'xgf_raw', 'flurryScoreVenueAdjustedxGoalsFor': 'xgf_adj',
        'flurryScoreVenueAdjustedxGoalsAgainst': 'xga_adj', 'goalsFor': 'gf_5v5'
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

    tg['date_dt'] = pd.to_datetime(tg['gameDate'].astype(str), format='%Y%m%d')
    tg['prev_date'] = tg.groupby('team')['date_dt'].shift(1)
    tg['is_b2b'] = ((tg['date_dt'] - tg['prev_date']).dt.days.fillna(100) == 1).astype(int)

    # v2 Decayed parameters
    halflife = 35.0
    offseason_keep = 0.35
    decay = 0.5 ** (1.0 / halflife)
    shrink_xg = 12.0
    shrink_gp = 10.0
    shrink_fin = 15.0

    teams = tg['team'].values
    seasons = tg['season'].values
    xgf_adj = tg['xgf_adj'].values
    xga_adj = tg['xga_adj'].values
    gsax = tg['gsax_raw'].values
    pp = tg['pp_xgf'].values
    pk = tg['pk_xga'].values
    gf = tg['gf_5v5'].values
    xgf_raw = tg['xgf_raw'].values

    n = len(tg)
    out_xgf_adj = np.zeros(n)
    out_gsax = np.zeros(n)
    out_pp = np.zeros(n)
    out_pk = np.zeros(n)
    out_fin = np.zeros(n)

    cur_team = None
    cur_season = None
    d_xgf = d_xga = d_gs = d_p = d_k = d_fn = d_gp = 0.0

    for i in range(n):
        tm = teams[i]
        ssn = seasons[i]
        if tm != cur_team:
            cur_team = tm
            cur_season = ssn
            d_xgf = d_xga = d_gs = d_p = d_k = d_fn = d_gp = 0.0
        elif ssn != cur_season:
            cur_season = ssn
            d_xgf *= offseason_keep
            d_xga *= offseason_keep
            d_gs *= offseason_keep
            d_p *= offseason_keep
            d_k *= offseason_keep
            d_fn *= offseason_keep
            d_gp *= offseason_keep

        out_xgf_adj[i] = (d_xgf + shrink_xg) / (d_xgf + d_xga + 2.0 * shrink_xg)
        out_gsax[i] = d_gs / (d_gp + shrink_gp)
        out_pp[i] = (d_p + 0.5 * shrink_gp) / (d_gp + shrink_gp)
        out_pk[i] = (d_k + 0.5 * shrink_gp) / (d_gp + shrink_gp)
        out_fin[i] = d_fn / (d_gp + shrink_fin)

        d_xgf = decay * d_xgf + xgf_adj[i]
        d_xga = decay * d_xga + xga_adj[i]
        d_gs = decay * d_gs + gsax[i]
        d_p = decay * d_p + pp[i]
        d_k = decay * d_k + pk[i]
        d_fn = decay * d_fn + (gf[i] - xgf_raw[i])
        d_gp = decay * d_gp + 1.0

    feats_df = pd.DataFrame({
        'gameId': tg['gameId'].values,
        'team': tg['team'].values,
        'home_or_away': tg['home_or_away'].values,
        'xgf_adj': out_xgf_adj,
        'gsax': out_gsax,
        'pp': out_pp,
        'pk': out_pk,
        'fin': out_fin,
        'is_b2b': tg['is_b2b'].values
    })

    # Merge individual starters to team table
    feats_df = feats_df.merge(
        starters_df, left_on=['gameId', 'team'], right_on=['gameId', 'playerTeam'], how='left'
    ).drop(columns=['playerTeam'])
    feats_df['starter_gsax60'] = feats_df['starter_gsax60'].fillna(feats_df['gsax'])
    feats_df['goalie_delta'] = feats_df['starter_gsax60'] - feats_df['gsax']

    hf = feats_df[feats_df['home_or_away'] == 'HOME'].drop(columns=['home_or_away', 'team']).rename(columns={
        'xgf_adj': 'home_xgf_adj', 'gsax': 'home_gsax', 'pp': 'home_pp', 'pk': 'home_pk',
        'fin': 'home_fin', 'is_b2b': 'home_b2b', 'starter_gsax60': 'home_starter_gsax',
        'goalie_delta': 'home_goalie_delta'
    })
    af = feats_df[feats_df['home_or_away'] == 'AWAY'].drop(columns=['home_or_away', 'team']).rename(columns={
        'xgf_adj': 'away_xgf_adj', 'gsax': 'away_gsax', 'pp': 'away_pp', 'pk': 'away_pk',
        'fin': 'away_fin', 'is_b2b': 'away_b2b', 'starter_gsax60': 'away_starter_gsax',
        'goalie_delta': 'away_goalie_delta'
    })

    games = targets.merge(hf, on='gameId', how='inner').merge(af, on='gameId', how='inner')
    games = games[games['season'] >= 2016].sort_values(['gameDate', 'gameId']).copy()
    return games

def run_v3_step_b():
    print("Loading reconciled targets...")
    targets = pd.read_csv("data/historical/nhl_targets_2015_2026.csv.gz")

    with requests.Session() as s:
        goalie_ids = fetch_active_goalie_ids(s)

    starters_df = build_starter_table(goalie_ids)
    games = build_v2_features_with_starters(targets, starters_df)

    v2_feats = [
        'home_xgf_adj', 'away_xgf_adj', 'home_gsax', 'away_gsax',
        'home_pp', 'away_pp', 'home_b2b', 'away_b2b',
        'home_pk', 'away_pk', 'home_fin', 'away_fin'
    ]
    raw_starter_feats = v2_feats + ['home_starter_gsax', 'away_starter_gsax']
    delta_starter_feats = v2_feats + ['home_goalie_delta', 'away_goalie_delta']

    tr_v = games[games['season'] < 2021]
    va_v = games[(games['season'] >= 2021) & (games['season'] < 2023)]

    tr_ho = games[games['season'] < 2023]
    te_ho = games[games['season'] >= 2023]

    print("\n--- STAGE 1: VALIDATION (2021-2022) ---")
    val_lines = ["STAGE 1 — VALIDATION COMPARISON (Val 2021-2022):"]

    # v2 Live Champion
    m_v2 = make_pipeline(StandardScaler(), LogisticRegression(C=2.0, max_iter=1000))
    m_v2.fit(tr_v[v2_feats], tr_v['home_win'])
    p_v2_v = m_v2.predict_proba(va_v[v2_feats])[:, 1]
    b_v2_v = brier_score_loss(va_v['home_win'], p_v2_v)
    val_lines.append(f"  v2 Live Champion (Team GSAx)               -> Brier={b_v2_v:.5f} | Acc={accuracy_score(va_v['home_win'], (p_v2_v>=0.5).astype(int)):.2%}")

    # Candidate 1: Raw Starter GSAx
    m_raw = make_pipeline(StandardScaler(), LogisticRegression(C=2.0, max_iter=1000))
    m_raw.fit(tr_v[raw_starter_feats], tr_v['home_win'])
    p_raw_v = m_raw.predict_proba(va_v[raw_starter_feats])[:, 1]
    b_raw_v = brier_score_loss(va_v['home_win'], p_raw_v)
    val_lines.append(f"  v3 Candidate 1 (+Raw Starter GSAx/60)       -> Brier={b_raw_v:.5f} | Acc={accuracy_score(va_v['home_win'], (p_raw_v>=0.5).astype(int)):.2%}")

    # Candidate 2: Goalie Delta (Starter vs Team)
    m_del = make_pipeline(StandardScaler(), LogisticRegression(C=2.0, max_iter=1000))
    m_del.fit(tr_v[delta_starter_feats], tr_v['home_win'])
    p_del_v = m_del.predict_proba(va_v[delta_starter_feats])[:, 1]
    b_del_v = brier_score_loss(va_v['home_win'], p_del_v)
    val_lines.append(f"  v3 Candidate 2 (+Goalie Delta vs Team GSAx) -> Brier={b_del_v:.5f} | Acc={accuracy_score(va_v['home_win'], (p_del_v>=0.5).astype(int)):.2%}")

    cands = [("raw", b_raw_v, raw_starter_feats, "Raw Starter GSAx"),
             ("delta", b_del_v, delta_starter_feats, "Goalie Delta (Starter vs Team)")]
    best_key, best_vb, best_feats, best_desc = min(cands, key=lambda x: x[1])
    val_lines.append(f"VALIDATION WINNER: {best_desc} (Brier={best_vb:.5f} vs v2={b_v2_v:.5f})")

    print("\n--- STAGE 2: UNTOUCHED HOLDOUT (2023-2026, n=4,550) ---")
    m_v2_prod = make_pipeline(StandardScaler(), LogisticRegression(C=2.0, max_iter=1000))
    m_v2_prod.fit(tr_ho[v2_feats], tr_ho['home_win'])
    p_v2_ho = m_v2_prod.predict_proba(te_ho[v2_feats])[:, 1]

    m_best_prod = make_pipeline(StandardScaler(), LogisticRegression(C=2.0, max_iter=1000))
    m_best_prod.fit(tr_ho[best_feats], tr_ho['home_win'])
    p_best_ho = m_best_prod.predict_proba(te_ho[best_feats])[:, 1]

    y_true = te_ho['home_win'].values
    b_v2 = brier_score_loss(y_true, p_v2_ho)
    b_best = brier_score_loss(y_true, p_best_ho)
    ll_v2 = log_loss(y_true, p_v2_ho)
    ll_best = log_loss(y_true, p_best_ho)
    auc_v2 = roc_auc_score(y_true, p_v2_ho)
    auc_best = roc_auc_score(y_true, p_best_ho)
    acc_v2 = accuracy_score(y_true, (p_v2_ho >= 0.5).astype(int))
    acc_best = accuracy_score(y_true, (p_best_ho >= 0.5).astype(int))

    # 1,000-iteration Block Bootstrap vs v2
    np.random.seed(42)
    block_size = 50
    n_blocks = len(te_ho) // block_size + 1
    diffs = []
    for _ in range(1000):
        starts = np.random.choice(len(te_ho) - block_size + 1, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(i, i + block_size) for i in starts])[:len(te_ho)]
        diffs.append(brier_score_loss(y_true[idx], p_v2_ho[idx]) - brier_score_loss(y_true[idx], p_best_ho[idx]))

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    beats_v2 = bool(ci_low > 0)

    report = "\n".join([
        "V3 STEP B — GOALIE MATH INTEGRATION REPORT",
        "==========================================",
        *val_lines,
        "",
        f"STAGE 2 — UNTOUCHED HOLDOUT (2023-2026, n={len(te_ho)}):",
        f"  v2 Live Champion : Brier={b_v2:.5f} | LogLoss={ll_v2:.5f} | AUC={auc_v2:.5f} | Acc={acc_v2:.2%}",
        f"  v3 ({best_key:7s}) : Brier={b_best:.5f} | LogLoss={ll_best:.5f} | AUC={auc_best:.5f} | Acc={acc_best:.2%}",
        f"  Bootstrap Improvement (v2 - v3): {np.mean(diffs):.5f} | 95% CI [{ci_low:.5f}, {ci_high:.5f}]",
        f"  STATISTICALLY BEATS V2 CHAMPION : {beats_v2}"
    ])

    print(report)
    os.makedirs("data/historical", exist_ok=True)
    with open("data/historical/v3_step_b_report.txt", "w") as f:
        f.write(report)

    with open("docs/STATE.md", "w") as f:
        f.write(
            f"# STATE\nPhase: v3 Step B Tested\n"
            f"Status: Tested ({best_desc}, Beats v2={beats_v2}, Brier={b_best:.5f} vs v2={b_v2:.5f}).\n"
        )

if __name__ == "__main__":
    try:
        run_v3_step_b()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
