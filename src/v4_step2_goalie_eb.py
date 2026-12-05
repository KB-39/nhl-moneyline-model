import os
import io
import json
import time
import requests
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, accuracy_score

# R1/R2/R4: Derives Sequential EB goalie shrinkage K strictly on pre-2023 seasons,
# then tests EB Starter GSAx/60 on 2023-2026 holdout vs v2 Live Champion.

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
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

def derive_empirical_k_pre2023(session):
    print("Fetching 2015-2022 seasonSummary goalies to derive empirical K...")
    frames = []
    ids = set()
    for season in range(2015, 2027):
        url = f"https://moneypuck.com/moneypuck/playerData/seasonSummary/{season}/regular/goalies.csv"
        try:
            r = polite_get(session, url, timeout=15)
            if r.status_code == 200:
                df_s = pd.read_csv(io.StringIO(r.text), usecols=['playerId', 'season', 'situation', 'icetime', 'xGoals', 'goals'])
                df_s = df_s[df_s['situation'] == 'all'].copy()
                ids.update(df_s['playerId'].dropna().astype(int).tolist())
                if season <= 2022:
                    df_s['mins'] = df_s['icetime'] / 60.0
                    df_s['gsax'] = df_s['xGoals'] - df_s['goals']
                    frames.append(df_s[df_s['mins'] >= 180.0])
            time.sleep(0.15)
        except Exception:
            pass

    df_all = pd.concat(frames, ignore_index=True)
    df_all['rate60'] = df_all['gsax'] / (df_all['mins'] / 60.0)
    df_next = df_all[['playerId', 'season', 'mins', 'rate60']].copy()
    df_next['season'] = df_next['season'] - 1
    df_next.rename(columns={'mins': 'next_mins', 'rate60': 'next_rate'}, inplace=True)

    pairs = df_all.merge(df_next, on=['playerId', 'season'], how='inner')

    def loss_fn(k_mins):
        pred = (pairs['mins'] * pairs['rate60']) / (pairs['mins'] + k_mins)
        return float(np.sum(pairs['next_mins'] * ((pairs['next_rate'] - pred) ** 2)))

    res = minimize_scalar(loss_fn, bounds=(500.0, 25000.0), method='bounded')
    k_opt = float(res.x)
    print(f"-> Derived Empirical K (2015-2022, n={len(pairs)} goalie-season pairs): {k_opt:.1f} mins")
    return round(k_opt, 1), sorted(ids)

def fetch_one_goalie(pid):
    time.sleep(0.18)
    url = f"https://moneypuck.com/moneypuck/playerData/careers/gameByGame/regular/goalies/{pid}.csv"
    with requests.Session() as s:
        try:
            r = polite_get(s, url, timeout=15)
            if r.status_code == 200:
                cols = ['playerId', 'season', 'gameId', 'playerTeam', 'gameDate', 'situation', 'icetime', 'xGoals', 'goals']
                df_g = pd.read_csv(io.StringIO(r.text), usecols=cols)
                df_g = df_g[df_g['situation'] == 'all']
                return df_g if not df_g.empty else None
        except Exception:
            pass
    return None

def build_seq_eb_starters(goalie_ids, k_mins):
    all_frames = []
    print(f"Downloading career logs for {len(goalie_ids)} goalies politely...")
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
    df_g = df_g[df_g['season'] >= 2015].copy()
    df_g.sort_values(by=['playerId', 'season', 'gameDate', 'gameId'], inplace=True)

    k_hrs = k_mins / 60.0
    pids = df_g['playerId'].values
    seasons = df_g['season'].values
    gsax_arr = (df_g['xGoals'] - df_g['goals']).values
    hrs_arr = (df_g['icetime'] / 3600.0).values

    eb_rates = np.zeros(len(df_g))
    cur_pid = None
    cur_ssn = None
    prior_rate = 0.0
    s_gsax = 0.0
    s_hrs = 0.0

    for i in range(len(df_g)):
        pid = pids[i]
        ssn = seasons[i]
        if pid != cur_pid:
            cur_pid = pid
            cur_ssn = ssn
            prior_rate = 0.0
            s_gsax = 0.0
            s_hrs = 0.0
        elif ssn != cur_ssn:
            if s_hrs > 0:
                prior_rate = (s_gsax + k_hrs * prior_rate) / (s_hrs + k_hrs)
            s_gsax = 0.0
            s_hrs = 0.0
            cur_ssn = ssn

        # Record strictly pre-game EB GSAx/60 (R2)
        eb_rates[i] = (s_gsax + k_hrs * prior_rate) / (s_hrs + k_hrs)

        s_gsax += gsax_arr[i]
        s_hrs += hrs_arr[i]

    df_g['eb_gsax60'] = eb_rates
    starters = df_g.sort_values('icetime', ascending=False).drop_duplicates(subset=['gameId', 'playerTeam'])
    return starters[['gameId', 'playerTeam', 'eb_gsax60']]

def build_v2_with_eb_goalies(targets, starters_df):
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
        'gameId', 'season', 'gameDate', 'team', 'home_or_away', 'xGoalsAgainst', 'goalsAgainst'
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

    decay = 0.5 ** (1.0 / 35.0)
    offseason_keep = 0.35
    shrink_xg, shrink_gp, shrink_fin = 12.0, 10.0, 15.0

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

    cur_team = cur_season = None
    d_xgf = d_xga = d_gs = d_p = d_k = d_fn = d_gp = 0.0

    for i in range(n):
        tm, ssn = teams[i], seasons[i]
        if tm != cur_team:
            cur_team, cur_season = tm, ssn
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
        'gameId': tg['gameId'].values, 'team': tg['team'].values,
        'home_or_away': tg['home_or_away'].values, 'xgf_adj': out_xgf_adj,
        'gsax': out_gsax, 'pp': out_pp, 'pk': out_pk, 'fin': out_fin,
        'is_b2b': tg['is_b2b'].values
    }).merge(starters_df, left_on=['gameId', 'team'], right_on=['gameId', 'playerTeam'], how='left').drop(columns=['playerTeam'])

    feats_df['eb_gsax60'] = feats_df['eb_gsax60'].fillna(0.0)

    hf = feats_df[feats_df['home_or_away'] == 'HOME'].drop(columns=['home_or_away', 'team']).rename(columns={
        'xgf_adj': 'home_xgf_adj', 'gsax': 'home_gsax', 'pp': 'home_pp', 'pk': 'home_pk',
        'fin': 'home_fin', 'is_b2b': 'home_b2b', 'eb_gsax60': 'home_eb_gsax'
    })
    af = feats_df[feats_df['home_or_away'] == 'AWAY'].drop(columns=['home_or_away', 'team']).rename(columns={
        'xgf_adj': 'away_xgf_adj', 'gsax': 'away_gsax', 'pp': 'away_pp', 'pk': 'away_pk',
        'fin': 'away_fin', 'is_b2b': 'away_b2b', 'eb_gsax60': 'away_eb_gsax'
    })

    games = targets.merge(hf, on='gameId', how='inner').merge(af, on='gameId', how='inner')
    games['eb_goalie_edge'] = games['home_eb_gsax'] - games['away_eb_gsax']
    games = games[games['season'] >= 2016].sort_values(['gameDate', 'gameId']).copy()
    return games

def run():
    targets = pd.read_csv("data/historical/nhl_targets_2015_2026.csv.gz")
    with requests.Session() as s:
        k_opt, goalie_ids = derive_empirical_k_pre2023(s)

    starters_df = build_seq_eb_starters(goalie_ids, k_opt)
    games = build_v2_with_eb_goalies(targets, starters_df)

    v2_feats = [
        'home_xgf_adj', 'away_xgf_adj', 'home_gsax', 'away_gsax',
        'home_pp', 'away_pp', 'home_b2b', 'away_b2b',
        'home_pk', 'away_pk', 'home_fin', 'away_fin'
    ]
    eb_both_feats = v2_feats + ['home_eb_gsax', 'away_eb_gsax']
    eb_edge_feats = v2_feats + ['eb_goalie_edge']
    eb_replace_feats = [
        'home_xgf_adj', 'away_xgf_adj', 'home_eb_gsax', 'away_eb_gsax',
        'home_pp', 'away_pp', 'home_b2b', 'away_b2b',
        'home_pk', 'away_pk', 'home_fin', 'away_fin'
    ]

    tr_v = games[games['season'] < 2021]
    va_v = games[(games['season'] >= 2021) & (games['season'] < 2023)]
    tr_ho = games[games['season'] < 2023]
    te_ho = games[games['season'] >= 2023]

    val_lines = [
        "V4 STEP 2 — SEQUENTIAL EB GOALIE GSAx/60 & TAIL CALIBRATION REPORT",
        "==================================================================",
        f"Derived Pre-2023 Empirical Bayes K: {k_opt:.1f} mins ({k_opt/60.0:.1f} hrs)",
        "",
        "STAGE 1 — VALIDATION (Train 2016-2020, Val 2021-2022):"
    ]

    m_v2 = make_pipeline(StandardScaler(), LogisticRegression(C=2.0, max_iter=1000))
    m_v2.fit(tr_v[v2_feats], tr_v['home_win'])
    p_v2_v = m_v2.predict_proba(va_v[v2_feats])[:, 1]
    b_v2_v = brier_score_loss(va_v['home_win'], p_v2_v)
    val_lines.append(f"  v2 Champion (Team GSAx, C=2.0)       -> Brier={b_v2_v:.5f} | Acc={accuracy_score(va_v['home_win'], (p_v2_v>=0.5).astype(int)):.2%}")

    best_cfg = ("v2", b_v2_v, v2_feats, 2.0, "v2 Champion")
    for key, desc, fset in [
        ("eb_edge", "v2 + EB Net Edge (home-away)", eb_edge_feats),
        ("eb_both", "v2 + EB Home/Away Goalies", eb_both_feats),
        ("eb_repl", "EB Goalies Replacing Team GSAx", eb_replace_feats)
    ]:
        for c_val in [0.1, 0.25, 0.5, 1.0, 2.0]:
            m = make_pipeline(StandardScaler(), LogisticRegression(C=c_val, max_iter=1000))
            m.fit(tr_v[fset], tr_v['home_win'])
            pv = m.predict_proba(va_v[fset])[:, 1]
            bv = brier_score_loss(va_v['home_win'], pv)
            if c_val == 2.0:
                val_lines.append(f"  {desc:32s} (C=2.0) -> Brier={bv:.5f} | Acc={accuracy_score(va_v['home_win'], (pv>=0.5).astype(int)):.2%}")
            if bv < best_cfg[1]:
                best_cfg = (key, bv, fset, c_val, f"{desc} (C={c_val})")

    # Also test C tuning on v2 itself for tail calibration
    best_v2_c = 2.0
    best_v2_cb = b_v2_v
    for c_val in [0.1, 0.25, 0.5, 1.0, 2.0]:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=c_val, max_iter=1000))
        m.fit(tr_v[v2_feats], tr_v['home_win'])
        bv = brier_score_loss(va_v['home_win'], m.predict_proba(va_v[v2_feats])[:, 1])
        if bv < best_v2_cb:
            best_v2_cb, best_v2_c = bv, c_val

    val_lines.append(f"  v2 Best Regularization C={best_v2_c}        -> Brier={best_v2_cb:.5f}")
    val_lines.append(f"VALIDATION WINNER: {best_cfg[4]} (Brier={best_cfg[1]:.5f})")

    # Stage 2: Untouched Holdout (2023-2026)
    m_v2_ho = make_pipeline(StandardScaler(), LogisticRegression(C=2.0, max_iter=1000))
    m_v2_ho.fit(tr_ho[v2_feats], tr_ho['home_win'])
    p_v2_ho = m_v2_ho.predict_proba(te_ho[v2_feats])[:, 1]

    m_win_ho = make_pipeline(StandardScaler(), LogisticRegression(C=best_cfg[3], max_iter=1000))
    m_win_ho.fit(tr_ho[best_cfg[2]], tr_ho['home_win'])
    p_win_ho = m_win_ho.predict_proba(te_ho[best_cfg[2]])[:, 1]

    y_true = te_ho['home_win'].values
    b_v2 = brier_score_loss(y_true, p_v2_ho)
    b_win = brier_score_loss(y_true, p_win_ho)
    ll_v2 = log_loss(y_true, p_v2_ho)
    ll_win = log_loss(y_true, p_win_ho)
    auc_v2 = roc_auc_score(y_true, p_v2_ho)
    auc_win = roc_auc_score(y_true, p_win_ho)
    acc_v2 = accuracy_score(y_true, (p_v2_ho >= 0.5).astype(int))
    acc_win = accuracy_score(y_true, (p_win_ho >= 0.5).astype(int))

    np.random.seed(42)
    block_size = 50
    n_blocks = len(te_ho) // block_size + 1
    diffs = []
    for _ in range(1000):
        starts = np.random.choice(len(te_ho) - block_size + 1, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(i, i + block_size) for i in starts])[:len(te_ho)]
        diffs.append(brier_score_loss(y_true[idx], p_v2_ho[idx]) - brier_score_loss(y_true[idx], p_win_ho[idx]))

    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    beats_v2 = bool(ci_lo > 0)

    # Calibration check at 65%+
    conf_v2 = np.maximum(p_v2_ho, 1.0 - p_v2_ho)
    conf_win = np.maximum(p_win_ho, 1.0 - p_win_ho)
    hi_v2 = conf_v2 >= 0.65
    hi_win = conf_win >= 0.65
    acc_hi_v2 = accuracy_score(y_true[hi_v2], (p_v2_ho[hi_v2] >= 0.5).astype(int)) if hi_v2.sum() > 0 else 0
    acc_hi_win = accuracy_score(y_true[hi_win], (p_win_ho[hi_win] >= 0.5).astype(int)) if hi_win.sum() > 0 else 0

    os.makedirs("data/historical", exist_ok=True)
    with open("data/historical/goalie_k.json", "w") as f:
        json.dump({"k_mins": k_opt, "derived_seasons": "2015-2022"}, f, indent=2)

    report = "\n".join([
        *val_lines,
        "",
        f"STAGE 2 — UNTOUCHED HOLDOUT (2023-2026, n={len(te_ho)}):",
        f"  v2 Live Champion : Brier={b_v2:.5f} | LogLoss={ll_v2:.5f} | AUC={auc_v2:.5f} | Acc={acc_v2:.2%} | 65%+={acc_hi_v2:.2%} (Avg={conf_v2[hi_v2].mean():.2%}, n={hi_v2.sum()})",
        f"  Candidate Winner : Brier={b_win:.5f} | LogLoss={ll_win:.5f} | AUC={auc_win:.5f} | Acc={acc_win:.2%} | 65%+={acc_hi_win:.2%} (Avg={conf_win[hi_win].mean():.2%}, n={hi_win.sum()})",
        f"  Bootstrap Improvement (v2 - Cand): {np.mean(diffs):.5f} | 95% CI [{ci_lo:.5f}, {ci_hi:.5f}]",
        f"  STATISTICALLY BEATS V2 CHAMPION  : {beats_v2}"
    ])

    print(report)
    with open("data/historical/v4_step2_goalie_report.txt", "w") as f:
        f.write(report)
    with open("docs/STATE.md", "w") as f:
        f.write(f"# STATE\nPhase: v4 Step 2 (Sequential EB Goalies Tested)\nStatus: K={k_opt} mins | Beats v2={beats_v2} | Brier={b_win:.5f} vs v2={b_v2:.5f}.\n")

if __name__ == "__main__":
    try:
        run()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
