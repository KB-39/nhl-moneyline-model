import os
import io
import time
import numpy as np
import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, accuracy_score

# ASSUMPTION: Historical starter proxy is the regular-season goalie with max icetime per team-game.
# LIMITATION: Evaluates regular-season games (playoffGame == 0) to halve MoneyPuck requests and avoid 429 rate limits.
# R2: Goalie GSAx/60 uses strictly shift(1) prior appearances.

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Referer": "https://moneypuck.com/data.htm"
}

BASE_FEATURES = [
    'home_xGF_ratio', 'away_xGF_ratio',
    'home_GSAx', 'away_GSAx',
    'home_PP_xGF', 'away_PP_xGF',
    'home_b2b', 'away_b2b'
]

def polite_get(session, url, timeout=20, max_retries=3):
    for attempt in range(max_retries):
        resp = session.get(url, headers=HEADERS, timeout=timeout)
        if resp.status_code == 429:
            wait = 10 * (attempt + 1)
            print(f"  Rate limited (429), sleeping {wait}s...")
            time.sleep(wait)
            continue
        return resp
    return resp

def fetch_active_goalie_ids(session):
    ids = set()
    for season in range(2014, 2027):
        url = f"https://moneypuck.com/moneypuck/playerData/seasonSummary/{season}/regular/goalies.csv"
        try:
            r = polite_get(session, url, timeout=15)
            if r.status_code == 200:
                df_s = pd.read_csv(io.StringIO(r.text), usecols=['playerId'])
                ids.update(df_s['playerId'].dropna().astype(int).tolist())
            time.sleep(0.2)
        except Exception:
            pass
    return sorted(ids)

def fetch_one_goalie(pid):
    time.sleep(0.25)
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

def build_starter_gsax_table(goalie_ids):
    all_frames = []
    # Polite max_workers=2 prevents MoneyPuck 429 throttling
    with ThreadPoolExecutor(max_workers=2) as ex:
        futures = [ex.submit(fetch_one_goalie, pid) for pid in goalie_ids]
        done = 0
        for fut in as_completed(futures):
            done += 1
            res = fut.result()
            if res is not None:
                all_frames.append(res)
            if done % 50 == 0 or done == len(goalie_ids):
                print(f"  Goalie progress: {done}/{len(goalie_ids)} (loaded {len(all_frames)})")

    if len(all_frames) < 0.8 * len(goalie_ids):
        print(f"CRITICAL FAILURE: Only loaded {len(all_frames)}/{len(goalie_ids)} goalies.")
        exit(1)

    df_g = pd.concat(all_frames, ignore_index=True)
    df_g.drop_duplicates(subset=['playerId', 'gameId'], inplace=True)
    df_g.sort_values(by=['playerId', 'gameDate', 'gameId'], inplace=True)

    df_g['gsax_raw'] = df_g['xGoals'] - df_g['goals']
    s_gsax = df_g.groupby('playerId')['gsax_raw'].transform(lambda s: s.shift(1).rolling(40, min_periods=1).sum()).fillna(0)
    s_ice = df_g.groupby('playerId')['icetime'].transform(lambda s: s.shift(1).rolling(40, min_periods=1).sum()).fillna(0)
    df_g['starter_gsax60'] = (s_gsax * 3600.0) / (s_ice + 15.0 * 3600.0)

    max_g_date = int(df_g['gameDate'].max())
    starters = df_g.sort_values('icetime', ascending=False).drop_duplicates(subset=['gameId', 'playerTeam'])
    return starters[['gameId', 'playerTeam', 'starter_gsax60']], max_g_date, len(all_frames)

def build_games_dataset(df_teams, starters_df):
    W = 60
    df_5v5 = df_teams[df_teams['situation'] == '5on5'].copy()
    df_5v5.sort_values(by=['team', 'gameDate', 'gameId'], inplace=True)
    s_xgf = df_5v5.groupby('team')['xGoalsFor'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).sum()).fillna(0)
    s_xga = df_5v5.groupby('team')['xGoalsAgainst'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).sum()).fillna(0)
    df_5v5['xGF_ratio'] = (s_xgf + 20.0) / (s_xgf + s_xga + 40.0)

    df_all = df_teams[df_teams['situation'] == 'all'].copy()
    df_all.sort_values(by=['team', 'gameDate', 'gameId'], inplace=True)
    df_all['GSAx_raw'] = df_all['xGoalsAgainst'] - df_all['goalsAgainst']
    s_gsax = df_all.groupby('team')['GSAx_raw'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).sum()).fillna(0)
    s_gp = df_all.groupby('team')['GSAx_raw'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).count()).fillna(0)
    df_all['GSAx_per_game'] = s_gsax / (s_gp + 10.0)

    df_all['date_dt'] = pd.to_datetime(df_all['gameDate'].astype(str), format='%Y%m%d')
    df_all['prev_date'] = df_all.groupby('team')['date_dt'].shift(1)
    df_all['is_b2b'] = ((df_all['date_dt'] - df_all['prev_date']).dt.days.fillna(100) == 1).astype(int)

    df_5v4 = df_teams[df_teams['situation'] == '5on4'].copy()
    df_5v4.sort_values(by=['team', 'gameDate', 'gameId'], inplace=True)
    s_pp = df_5v4.groupby('team')['xGoalsFor'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).sum()).fillna(0)
    s_gp_pp = df_5v4.groupby('team')['xGoalsFor'].transform(lambda s: s.shift(1).rolling(W, min_periods=1).count()).fillna(0)
    df_5v4['PP_xGF_per_game'] = (s_pp + 5.0) / (s_gp_pp + 10.0)

    team_stats = df_5v5[['gameId', 'team', 'xGF_ratio']].merge(
        df_all[['gameId', 'team', 'GSAx_per_game', 'is_b2b']], on=['gameId', 'team'], how='inner'
    ).merge(
        df_5v4[['gameId', 'team', 'PP_xGF_per_game']], on=['gameId', 'team'], how='left'
    )
    team_stats['PP_xGF_per_game'] = team_stats['PP_xGF_per_game'].fillna(0.5)

    df_home = df_all[df_all['home_or_away'] == 'HOME'].copy()
    df_home['home_win'] = (df_home['goalsFor'] > df_home['goalsAgainst']).astype(int)
    games = df_home[['gameId', 'season', 'gameDate', 'team', 'opposingTeam', 'home_win']].copy()
    games.rename(columns={'team': 'home_team', 'opposingTeam': 'away_team'}, inplace=True)

    games = games.merge(team_stats, left_on=['gameId', 'home_team'], right_on=['gameId', 'team'], how='inner').drop(columns=['team']).rename(columns={
        'xGF_ratio': 'home_xGF_ratio', 'GSAx_per_game': 'home_GSAx', 'PP_xGF_per_game': 'home_PP_xGF', 'is_b2b': 'home_b2b'
    })
    games = games.merge(team_stats, left_on=['gameId', 'away_team'], right_on=['gameId', 'team'], how='inner').drop(columns=['team']).rename(columns={
        'xGF_ratio': 'away_xGF_ratio', 'GSAx_per_game': 'away_GSAx', 'PP_xGF_per_game': 'away_PP_xGF', 'is_b2b': 'away_b2b'
    })

    games = games.merge(starters_df, left_on=['gameId', 'home_team'], right_on=['gameId', 'playerTeam'], how='left').drop(columns=['playerTeam']).rename(columns={
        'starter_gsax60': 'home_starter_gsax60'
    })
    games = games.merge(starters_df, left_on=['gameId', 'away_team'], right_on=['gameId', 'playerTeam'], how='left').drop(columns=['playerTeam']).rename(columns={
        'starter_gsax60': 'away_starter_gsax60'
    })

    games['has_both_starters'] = (~games['home_starter_gsax60'].isna()) & (~games['away_starter_gsax60'].isna())
    games['home_starter_gsax60'] = games['home_starter_gsax60'].fillna(0.0)
    games['away_starter_gsax60'] = games['away_starter_gsax60'].fillna(0.0)

    games.sort_values(['gameDate', 'gameId'], inplace=True)
    return games

def fit_and_eval(train_df, test_df, features):
    clf = CalibratedClassifierCV(estimator=LogisticRegression(max_iter=1000), method='sigmoid', cv=5)
    clf.fit(train_df[features], train_df['home_win'])
    probs = clf.predict_proba(test_df[features])[:, 1]
    return probs, brier_score_loss(test_df['home_win'], probs), log_loss(test_df['home_win'], probs), accuracy_score(test_df['home_win'], (probs >= 0.5).astype(int))

def run_goalie_ablation():
    with requests.Session() as session:
        print("Downloading MoneyPuck all_teams.csv first...")
        r_teams = polite_get(session, "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv", timeout=60)
        r_teams.raise_for_status()
        df_teams = pd.read_csv(io.StringIO(r_teams.text))
        df_teams = df_teams[(df_teams['season'] >= 2014) & (df_teams['playoffGame'] == 0)].copy()
        max_t_date = int(df_teams['gameDate'].max())

        print("Fetching goalie IDs (2014-2026)...")
        gids = fetch_active_goalie_ids(session)

    print(f"Downloading regular-season career logs for {len(gids)} goalies politely...")
    starters_df, max_g_date, loaded_cnt = build_starter_gsax_table(gids)

    games = build_games_dataset(df_teams, starters_df)

    tr_val = games[(games['season'] >= 2015) & (games['season'] < 2021)]
    va_val = games[(games['season'] >= 2021) & (games['season'] < 2023)]

    starter_only_feats = ['home_xGF_ratio', 'away_xGF_ratio', 'home_starter_gsax60', 'away_starter_gsax60', 'home_PP_xGF', 'away_PP_xGF', 'home_b2b', 'away_b2b']
    both_feats = BASE_FEATURES + ['home_starter_gsax60', 'away_starter_gsax60']

    _, b_champ_v, ll_champ_v, a_champ_v = fit_and_eval(tr_val, va_val, BASE_FEATURES)
    _, b_st_v, ll_st_v, a_st_v = fit_and_eval(tr_val, va_val, starter_only_feats)
    _, b_both_v, ll_both_v, a_both_v = fit_and_eval(tr_val, va_val, both_feats)

    cand_map = [
        ("Starter GSAx Only", starter_only_feats, b_st_v),
        ("Team + Starter GSAx", both_feats, b_both_v)
    ]
    best_name, best_feats, _ = min(cand_map, key=lambda x: x[2])

    tr_ho = games[(games['season'] >= 2015) & (games['season'] < 2023)]
    te_ho = games[games['season'] >= 2023]
    te_2026 = games[games['season'] == 2026]

    p_champ, b_champ, ll_champ, a_champ = fit_and_eval(tr_ho, te_ho, BASE_FEATURES)
    p_best, b_best, ll_best, a_best = fit_and_eval(tr_ho, te_ho, best_feats)

    auc_champ = roc_auc_score(te_ho['home_win'], p_champ)
    auc_best = roc_auc_score(te_ho['home_win'], p_best)

    np.random.seed(42)
    block_size = 50
    n_blocks = len(te_ho) // block_size + 1
    y_true = te_ho['home_win'].values
    diffs = []
    for _ in range(1000):
        starts = np.random.choice(len(te_ho) - block_size + 1, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(i, i + block_size) for i in starts])[:len(te_ho)]
        diffs.append(brier_score_loss(y_true[idx], p_champ[idx]) - brier_score_loss(y_true[idx], p_best[idx]))

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    passed = bool(ci_low > 0)

    cov_ho = te_ho['has_both_starters'].mean()
    cov_2026 = te_2026['has_both_starters'].mean() if len(te_2026) > 0 else 0.0

    report = "\n".join([
        "UPGRADE 4 — STARTING GOALIE GSAx ABLATION REPORT (REGULAR SEASON)",
        "=================================================================",
        f"Goalies Loaded: {loaded_cnt}/{len(gids)} | Max Team Date: {max_t_date} | Max Goalie Date: {max_g_date}",
        f"Starter Match Coverage: 2023-2026={cov_ho:.2%} (n={len(te_ho)}) | Season 2026={cov_2026:.2%} (n={len(te_2026)})",
        "",
        "STEP A — VALIDATION (Train 2015-2020, Val 2021-2022):",
        f"  Champion (Team GSAx Only) -> Brier: {b_champ_v:.5f} | LogLoss: {ll_champ_v:.5f} | Acc: {a_champ_v:.2%}",
        f"  Starter GSAx Only         -> Brier: {b_st_v:.5f} | LogLoss: {ll_st_v:.5f} | Acc: {a_st_v:.2%}",
        f"  Team + Starter GSAx       -> Brier: {b_both_v:.5f} | LogLoss: {ll_both_v:.5f} | Acc: {a_both_v:.2%}",
        f"  VALIDATION WINNER: {best_name}",
        "",
        f"STEP B — UNTOUCHED HOLDOUT (Train 2015-2022, Test 2023-2026, n={len(te_ho)}):",
        f"  Live Champion : Brier={b_champ:.5f} | LogLoss={ll_champ:.5f} | AUC={auc_champ:.5f} | Acc={a_champ:.2%}",
        f"  {best_name:14s}: Brier={b_best:.5f} | LogLoss={ll_best:.5f} | AUC={auc_best:.5f} | Acc={a_best:.2%}",
        f"  Bootstrap Brier Reduction (Champ - Goalie): {np.mean(diffs):.5f} | 95% CI [{ci_low:.5f}, {ci_high:.5f}]",
        f"  STATISTICALLY CREDIBLE UPGRADE: {passed}"
    ])

    print(report)
    os.makedirs("data/historical", exist_ok=True)
    with open("data/historical/goalie_ablation_report.txt", "w") as f:
        f.write(report)
    with open("docs/STATE.md", "w") as f:
        f.write(f"# STATE\nPhase: Option A - Upgrade 4 Goalie Ablation\nStatus: Tested ({best_name}, Holdout Pass={passed}, Brier={b_best:.5f} vs Champ={b_champ:.5f}).\n")

if __name__ == "__main__":
    try:
        run_goalie_ablation()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
