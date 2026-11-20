import os
import io
import re
import json
import joblib
import requests
import unicodedata
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import pytz

# V2 MODEL: HL=35, OffKeep=0.35, C=2.0, Platt=False (12 features, trained on 2016-2025 NHL-API reconciled targets).
# LIMITATION: Uses Team-level GSAx in model math; Daily Faceoff & MoneyPuck starter/backup roles displayed for QOL.

NHL_TO_MP = {
    "ANA": "ANA", "BOS": "BOS", "BUF": "BUF", "CAR": "CAR", "CBJ": "CBJ", "CGY": "CGY",
    "CHI": "CHI", "COL": "COL", "DAL": "DAL", "DET": "DET", "EDM": "EDM", "FLA": "FLA",
    "LAK": "L.A", "MIN": "MIN", "MTL": "MTL", "NJD": "N.J", "NSH": "NSH", "NYI": "NYI",
    "NYR": "NYR", "OTT": "OTT", "PHI": "PHI", "PIT": "PIT", "SJS": "S.J", "SEA": "SEA",
    "STL": "STL", "TBL": "T.B", "TOR": "TOR", "UTA": "UTA", "UTM": "UTA", "VAN": "VAN",
    "VGK": "VGK", "WSH": "WSH", "WPG": "WPG"
}

TIER_BADGES = {
    "65%+": "🔥 65%+",
    "60-65%": "🟢 60-65%",
    "55-60%": "🟡 55-60%",
    "50-55%": "🪙 50-55%"
}

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "Pragma": "no-cache"
}

PREDS_PATH = "data/winner_predictions.csv"
SETTLE_PATH = "data/winner_settlements.csv"
POWER_HIST_PATH = "data/power_ranks_history.json"
MODEL_PATH = "data/historical/v2_winner_model.pkl"
CONFIG_PATH = "data/historical/v2_winner_config.json"

def get_tier(prob):
    if prob >= 0.65: return "65%+"
    if prob >= 0.60: return "60-65%"
    if prob >= 0.55: return "55-60%"
    return "50-55%"

def prob_to_fair_odds(prob):
    if prob <= 0.0: return "+9999"
    if prob >= 1.0: return "-9999"
    if prob >= 0.50:
        return f"{int(round(-100.0 * prob / (1.0 - prob)))}"
    return f"+{int(round(100.0 * (1.0 - prob) / prob))}"

def normalize_name(name):
    if not name:
        return ""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.strip().lower().split())

def format_sv_pct(sv_raw):
    if sv_raw is None or str(sv_raw).strip() in ["", "None", "nan", "null"]:
        return ""
    try:
        val = float(sv_raw)
        if val <= 0:
            return ""
        return f"{val:.3f}".lstrip("0")
    except Exception:
        return ""

def format_start_ct(raw_utc):
    if not raw_utc:
        return "-"
    try:
        dt_utc = datetime.strptime(raw_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=pytz.utc)
        dt_ct = dt_utc.astimezone(pytz.timezone("US/Central"))
        s = dt_ct.strftime("%I:%M%p").lstrip("0").lower()
        return s.replace("am", "a").replace("pm", "p")
    except Exception:
        return "-"

def fetch_yesterday_b2b_teams(today_date_obj):
    yest_str = (today_date_obj - timedelta(days=1)).strftime("%Y-%m-%d")
    url = f"https://api-web.nhle.com/v1/schedule/{yest_str}"
    teams = set()
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        if resp.status_code == 200:
            for day in resp.json().get("gameWeek", []):
                if day.get("date") == yest_str:
                    for g in day.get("games", []):
                        if g.get("gameType") in [2, 3]:
                            a_raw = g.get("awayTeam", {}).get("abbrev")
                            h_raw = g.get("homeTeam", {}).get("abbrev")
                            if a_raw:
                                teams.add(NHL_TO_MP.get(a_raw, a_raw))
                            if h_raw:
                                teams.add(NHL_TO_MP.get(h_raw, h_raw))
                    break
            return teams, True
    except Exception as e:
        print(f"WARNING: Yesterday NHL schedule B2B fetch failed ({e}). Falling back to MoneyPuck dates.")
    return teams, False

def fetch_team_starters(today_date_obj):
    team_starters = {}
    season_year = today_date_obj.year if today_date_obj.month >= 9 else today_date_obj.year - 1
    url = f"https://moneypuck.com/moneypuck/playerData/seasonSummary/{season_year}/regular/goalies.csv"
    try:
        resp = requests.get(url, headers={**BROWSER_HEADERS, "Referer": "https://moneypuck.com/data.htm"}, timeout=15)
        if resp.status_code == 200:
            df_g = pd.read_csv(io.StringIO(resp.text))
            df_g = df_g[df_g['situation'] == 'all'].copy()
            for team, grp in df_g.groupby('team'):
                sorted_g = grp.sort_values(by='icetime', ascending=False)
                ranks = {}
                for idx, (_, r) in enumerate(sorted_g.iterrows(), start=1):
                    full_name = normalize_name(r['name'])
                    if not full_name:
                        continue
                    ranks.setdefault(full_name, idx)
                    parts = full_name.split()
                    if parts:
                        ranks.setdefault(parts[-1], idx)
                team_starters[team] = {
                    "starter_name": sorted_g.iloc[0]['name'],
                    "ranks": ranks
                }
    except Exception as e:
        print(f"WARNING: Team starters fetch failed ({e}). Proceeding without backup tags.")
    return team_starters

def format_goalie_badge(name, status, sv_raw, team_abbr, team_starters):
    if not name or str(name).strip() in ["", "None", "nan"]:
        return "TBD", False
    parts = str(name).strip().split()
    last_name = parts[-1] if parts else str(name)
    clean_full = normalize_name(name)
    clean_last = normalize_name(last_name)

    st = str(status).lower()
    if "confirm" in st:
        st_icon = "✅"
    elif any(k in st for k in ["project", "expect", "likely"]):
        st_icon = "⏳"
    elif "unconfirm" in st:
        st_icon = "❓"
    else:
        st_icon = ""

    is_backup = False
    t_info = team_starters.get(team_abbr)
    if t_info and t_info.get("ranks"):
        ranks = t_info["ranks"]
        rank = ranks.get(clean_full, ranks.get(clean_last, 99))
        if rank > 1:
            is_backup = True

    sv_str = format_sv_pct(sv_raw)
    bu_tag = "🚨" if is_backup else ""
    stat_part = f"{bu_tag}{sv_str}{st_icon}"
    return (f"{last_name} {stat_part}" if stat_part else last_name), is_backup

def fetch_dailyfaceoff_goalies(team_starters):
    goalie_map = {}
    url = "https://www.dailyfaceoff.com/starting-goalies"
    try:
        resp = requests.get(url, headers=BROWSER_HEADERS, timeout=15)
        if resp.status_code == 200:
            m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', resp.text, re.DOTALL)
            if m:
                data = json.loads(m.group(1))
                items = data.get("props", {}).get("pageProps", {}).get("data", [])
                for item in items:
                    raw_home = item.get("homeTeamAbbreviation")
                    raw_away = item.get("awayTeamAbbreviation")
                    home_mp = NHL_TO_MP.get(raw_home, raw_home)
                    away_mp = NHL_TO_MP.get(raw_away, raw_away)
                    if not home_mp or not away_mp:
                        continue

                    h_name = item.get("homeGoalieName")
                    h_status = item.get("homeNewsStrengthName", "")
                    h_sv = item.get("homeGoalieSavePercentage", "")
                    a_name = item.get("awayGoalieName")
                    a_status = item.get("awayNewsStrengthName", "")
                    a_sv = item.get("awayGoalieSavePercentage", "")

                    h_display, h_is_bu = format_goalie_badge(h_name, h_status, h_sv, home_mp, team_starters)
                    a_display, a_is_bu = format_goalie_badge(a_name, a_status, a_sv, away_mp, team_starters)

                    goalie_map[(away_mp, home_mp)] = {
                        "away_display": a_display,
                        "home_display": h_display,
                        "away_is_backup": int(a_is_bu),
                        "home_is_backup": int(h_is_bu),
                        "display": f"{a_display} @ {h_display}"
                    }
    except Exception as e:
        print(f"WARNING: Daily Faceoff goalie fetch failed ({e}). Proceeding without live goalies.")
    return goalie_map

def fetch_standings(today_str):
    url = f"https://api-web.nhle.com/v1/standings/{today_str}"
    standings = {}
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        if resp.status_code != 200:
            return standings
        for row in resp.json().get("standings", []):
            raw_abbr = row.get("teamAbbrev", {}).get("default", "")
            mp_abbr = NHL_TO_MP.get(raw_abbr, raw_abbr)
            if mp_abbr:
                standings[mp_abbr] = {
                    "pts_pct": float(row.get("pointPctg", 0.5)),
                    "rank": int(row.get("leagueSequence", 0)),
                    "record": f"{int(row.get('wins', 0))}-{int(row.get('losses', 0))}-{int(row.get('otLosses', 0))}"
                }
    except Exception as e:
        print(f"WARNING: Standings fetch failed ({e}). Continuing without underdog tags.")
    return standings

def build_drivers(p):
    pick_is_home = (p['predicted_winner'] == p['home'])
    pick_xg = p['home_xg_ratio'] if pick_is_home else p['away_xg_ratio']
    opp_xg = p['away_xg_ratio'] if pick_is_home else p['home_xg_ratio']
    pick_gs = p['home_gsax'] if pick_is_home else p['away_gsax']
    opp_gs = p['away_gsax'] if pick_is_home else p['home_gsax']
    pick_fin = p.get('home_fin', 0.0) if pick_is_home else p.get('away_fin', 0.0)
    opp_fin = p.get('away_fin', 0.0) if pick_is_home else p.get('home_fin', 0.0)
    pick_b2b = p['home_b2b'] if pick_is_home else p['away_b2b']
    opp_b2b = p['away_b2b'] if pick_is_home else p['home_b2b']

    pick_is_bu = p.get('home_is_backup', 0) if pick_is_home else p.get('away_is_backup', 0)
    opp_is_bu = p.get('away_is_backup', 0) if pick_is_home else p.get('home_is_backup', 0)

    tags = []
    if pick_is_bu == 1:
        tags.append("🚨 Pick Backup in Net")
    elif opp_is_bu == 1:
        tags.append("🎯 Opp Backup in Net")

    if p.get('is_underdog') == 1:
        pr = int(p.get('pick_rank', 0))
        opr = int(p.get('opp_rank', 0))
        if pr > 0 and opr > 0:
            tags.append(f"🐶 #{pr} vs #{opr}")
        else:
            tags.append("🐶 Underdog")
    if (pick_xg - opp_xg) >= 0.015:
        tags.append(f"📊 5v5 +{(pick_xg - opp_xg):.1%}")
    if (pick_gs - opp_gs) >= 0.15:
        tags.append(f"🧤 GSAx +{(pick_gs - opp_gs):.2f}")
    if (pick_fin - opp_fin) >= 0.20:
        tags.append(f"🎯 Finish +{(pick_fin - opp_fin):.2f}")
    if opp_b2b == 1 and pick_b2b == 0:
        tags.append("🔋 Rest Edge")
    elif pick_b2b == 1 and opp_b2b == 1:
        tags.append("😴 Both B2B")
    elif pick_b2b == 1:
        tags.append("⚠️ Pick B2B")
    if not tags:
        tags.append("🏠 Home Ice" if pick_is_home else "⚖️ Even")
    return " · ".join(tags)

def settle_past_games(today_str):
    if not os.path.exists(PREDS_PATH):
        return 0

    df_preds = pd.read_csv(PREDS_PATH)
    if df_preds.empty:
        return 0

    if os.path.exists(SETTLE_PATH):
        df_settle = pd.read_csv(SETTLE_PATH)
        settled_ids = set(df_settle['game_id'].astype(str).tolist())
    else:
        df_settle = pd.DataFrame()
        settled_ids = set()

    unsettled = df_preds[
        (df_preds['date'] < today_str) &
        (~df_preds['game_id'].astype(str).isin(settled_ids))
    ].copy()

    if unsettled.empty:
        return 0

    new_rows = []
    for date_str, group in unsettled.groupby('date'):
        print(f"Fetching NHL scores for {date_str}...")
        url = f"https://api-web.nhle.com/v1/score/{date_str}"
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        resp.raise_for_status()

        score_map = {}
        for g in resp.json().get('games', []):
            if g.get('gameState') in ['FINAL', 'OFF']:
                score_map[int(g['id'])] = {
                    'home_score': int(g['homeTeam']['score']),
                    'away_score': int(g['awayTeam']['score'])
                }

        for _, row in group.iterrows():
            gid = int(row['game_id'])
            if gid not in score_map:
                continue

            hs = score_map[gid]['home_score']
            aws = score_map[gid]['away_score']
            home_win = 1 if hs > aws else 0
            actual_winner = row['home'] if home_win == 1 else row['away']
            correct = 1 if row['predicted_winner'] == actual_winner else 0
            brier = (float(row['home_win_prob']) - home_win) ** 2
            is_dog = int(row['is_underdog']) if ('is_underdog' in row and pd.notna(row['is_underdog'])) else np.nan
            m_ver = str(row['model_version']) if ('model_version' in row and pd.notna(row['model_version'])) else "v1"

            new_rows.append({
                "date": date_str,
                "game_id": gid,
                "away": row['away'],
                "home": row['home'],
                "away_score": aws,
                "home_score": hs,
                "home_win": home_win,
                "home_win_prob": float(row['home_win_prob']),
                "predicted_winner": row['predicted_winner'],
                "winner_prob": float(row['winner_prob']),
                "confidence_tier": row['confidence_tier'],
                "is_underdog": is_dog,
                "correct": correct,
                "brier": round(brier, 5),
                "model_version": m_ver
            })

    if new_rows:
        df_new = pd.DataFrame(new_rows)
        df_final = pd.concat([df_settle, df_new], ignore_index=True) if not df_settle.empty else df_new
        df_final.to_csv(SETTLE_PATH, index=False)
        print(f"-> Settled {len(new_rows)} completed games.")
        return len(new_rows)
    return 0

def get_v2_features(today_date_obj, cfg, b2b_teams, b2b_api_ok):
    print("Downloading MoneyPuck team data for v2 decayed state...")
    r = requests.get(
        "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv",
        headers=BROWSER_HEADERS, timeout=60
    )
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))

    today_int = int(today_date_obj.strftime("%Y%m%d"))
    df = df[(df['season'] >= 2015) & (df['gameDate'] < today_int)].copy()

    df_5v5 = df[df['situation'] == '5on5'][[
        'gameId', 'team', 'xGoalsFor',
        'flurryScoreVenueAdjustedxGoalsFor', 'flurryScoreVenueAdjustedxGoalsAgainst', 'goalsFor'
    ]].rename(columns={
        'xGoalsFor': 'xgf_raw',
        'flurryScoreVenueAdjustedxGoalsFor': 'xgf_adj',
        'flurryScoreVenueAdjustedxGoalsAgainst': 'xga_adj',
        'goalsFor': 'gf_5v5'
    })

    df_all = df[df['situation'] == 'all'][[
        'gameId', 'season', 'gameDate', 'team', 'xGoalsAgainst', 'goalsAgainst'
    ]].copy()
    df_all['gsax_raw'] = df_all['xGoalsAgainst'] - df_all['goalsAgainst']

    df_5v4 = df[df['situation'] == '5on4'][['gameId', 'team', 'xGoalsFor']].rename(columns={'xGoalsFor': 'pp_xgf'})
    df_4v5 = df[df['situation'] == '4on5'][['gameId', 'team', 'xGoalsAgainst']].rename(columns={'xGoalsAgainst': 'pk_xga'})

    tg = df_all.merge(df_5v5, on=['gameId', 'team'], how='inner')
    tg = tg.merge(df_5v4, on=['gameId', 'team'], how='left')
    tg = tg.merge(df_4v5, on=['gameId', 'team'], how='left')
    tg['pp_xgf'] = tg['pp_xgf'].fillna(0.0)
    tg['pk_xga'] = tg['pk_xga'].fillna(0.0)
    tg.sort_values(['team', 'gameDate', 'gameId'], inplace=True)

    halflife = cfg['halflife']
    offseason_keep = cfg['offseason_keep']
    shrink_xg = cfg['shrink_xg']
    shrink_gp = cfg['shrink_gp']
    shrink_fin = cfg['shrink_fin']
    decay = 0.5 ** (1.0 / halflife)
    current_nhl_season = today_date_obj.year if today_date_obj.month >= 9 else today_date_obj.year - 1

    features = {}
    for team, grp in tg.groupby('team'):
        cur_season = None
        d_xgf_a = d_xga_a = d_gsax = d_pp = d_pk = d_fin = d_gp = 0.0
        last_gdate = None

        for _, row in grp.iterrows():
            ssn = int(row['season'])
            if cur_season is None:
                cur_season = ssn
            elif ssn != cur_season:
                cur_season = ssn
                d_xgf_a *= offseason_keep
                d_xga_a *= offseason_keep
                d_gsax *= offseason_keep
                d_pp *= offseason_keep
                d_pk *= offseason_keep
                d_fin *= offseason_keep
                d_gp *= offseason_keep

            d_xgf_a = decay * d_xgf_a + float(row['xgf_adj'])
            d_xga_a = decay * d_xga_a + float(row['xga_adj'])
            d_gsax = decay * d_gsax + float(row['gsax_raw'])
            d_pp = decay * d_pp + float(row['pp_xgf'])
            d_pk = decay * d_pk + float(row['pk_xga'])
            d_fin = decay * d_fin + (float(row['gf_5v5']) - float(row['xgf_raw']))
            d_gp = decay * d_gp + 1.0
            last_gdate = int(row['gameDate'])

        if cur_season is not None and current_nhl_season != cur_season:
            d_xgf_a *= offseason_keep
            d_xga_a *= offseason_keep
            d_gsax *= offseason_keep
            d_pp *= offseason_keep
            d_pk *= offseason_keep
            d_fin *= offseason_keep
            d_gp *= offseason_keep

        if b2b_api_ok:
            is_b2b = 1 if team in b2b_teams else 0
        else:
            is_b2b = 0
            if last_gdate is not None:
                last_dt = datetime.strptime(str(last_gdate), "%Y%m%d").date()
                if (today_date_obj - last_dt).days == 1:
                    is_b2b = 1

        features[team] = {
            'xgf_adj': float((d_xgf_a + shrink_xg) / (d_xgf_a + d_xga_a + 2.0 * shrink_xg)),
            'gsax': float(d_gsax / (d_gp + shrink_gp)),
            'pp': float((d_pp + 0.5 * shrink_gp) / (d_gp + shrink_gp)),
            'pk': float((d_pk + 0.5 * shrink_gp) / (d_gp + shrink_gp)),
            'fin': float(d_fin / (d_gp + shrink_fin)),
            'b2b': int(is_b2b)
        }
    return features

def compute_power_rankings(today_str, model, feature_cols, feat_dict, standings):
    active_teams = sorted(set(NHL_TO_MP.values()))
    rows = []
    for team in active_teams:
        tf = feat_dict.get(team)
        if not tf:
            continue
        X_home = pd.DataFrame([{
            'home_xgf_adj': tf['xgf_adj'], 'away_xgf_adj': 0.5,
            'home_gsax': tf['gsax'], 'away_gsax': 0.0,
            'home_pp': tf['pp'], 'away_pp': 0.5,
            'home_b2b': 0, 'away_b2b': 0,
            'home_pk': tf['pk'], 'away_pk': 0.5,
            'home_fin': tf['fin'], 'away_fin': 0.0
        }])[feature_cols]
        X_away = pd.DataFrame([{
            'home_xgf_adj': 0.5, 'away_xgf_adj': tf['xgf_adj'],
            'home_gsax': 0.0, 'away_gsax': tf['gsax'],
            'home_pp': 0.5, 'away_pp': tf['pp'],
            'home_b2b': 0, 'away_b2b': 0,
            'home_pk': 0.5, 'away_pk': tf['pk'],
            'home_fin': 0.0, 'away_fin': tf['fin']
        }])[feature_cols]

        p_h = float(model.predict_proba(X_home)[0][1])
        p_a = 1.0 - float(model.predict_proba(X_away)[0][1])
        power_pct = 0.5 * (p_h + p_a)

        st = standings.get(team, {})
        nhl_rank_num = int(st.get('rank', 0))
        nhl_rank = f"#{nhl_rank_num}" if nhl_rank_num > 0 else "-"
        rows.append({
            "team": team,
            "power_pct": power_pct,
            "xgf_pct": tf['xgf_adj'],
            "gsax": tf['gsax'],
            "nhl_rank_num": nhl_rank_num,
            "nhl_rank": nhl_rank
        })

    rows.sort(key=lambda x: x['power_pct'], reverse=True)
    for idx, r in enumerate(rows, start=1):
        r['model_rank'] = idx
        r['rank_diff'] = (r['nhl_rank_num'] - idx) if r['nhl_rank_num'] > 0 else 0

    current_ranks = {r['team']: r['model_rank'] for r in rows}
    prev_ranks = {}
    if os.path.exists(POWER_HIST_PATH):
        try:
            with open(POWER_HIST_PATH, "r") as f:
                hist = json.load(f)
            if hist.get("current_date") == today_str:
                prev_ranks = hist.get("prev", {})
            else:
                prev_ranks = hist.get("current", {})
        except Exception:
            prev_ranks = {}

    with open(POWER_HIST_PATH, "w") as f:
        json.dump({"current_date": today_str, "current": current_ranks, "prev": prev_ranks}, f, indent=2)

    for r in rows:
        tm = r['team']
        if tm in prev_ranks:
            delta = prev_ranks[tm] - r['model_rank']
            if delta > 0:
                r['move_str'] = f"▲+{delta}"
            elif delta < 0:
                r['move_str'] = f"▼{delta}"
            else:
                r['move_str'] = "•"
        else:
            r['move_str'] = "-"

    return rows

def predict_today(today_str, today_date_obj, standings, dfo_goalies, b2b_teams, b2b_api_ok):
    if not os.path.exists(MODEL_PATH) or not os.path.exists(CONFIG_PATH):
        print("CRITICAL FAILURE: v2_winner_model.pkl or v2_winner_config.json missing.")
        exit(1)

    model = joblib.load(MODEL_PATH)
    with open(CONFIG_PATH, "r") as f:
        cfg = json.load(f)

    feature_cols = cfg['features']
    feat_dict = get_v2_features(today_date_obj, cfg, b2b_teams, b2b_api_ok)
    power_rows = compute_power_rankings(today_str, model, feature_cols, feat_dict, standings)

    sched_url = f"https://api-web.nhle.com/v1/schedule/{today_str}"
    resp = requests.get(sched_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    resp.raise_for_status()
    game_week = resp.json().get('gameWeek', [])

    todays_games = []
    for day in game_week:
        if day.get('date') == today_str:
            todays_games = day.get('games', [])
            break

    todays_games = [g for g in todays_games if g.get('gameType') in [2, 3]]
    if not todays_games:
        print(f"No NHL games scheduled for {today_str}.")
        return [], power_rows

    default_stats = {'xgf_adj': 0.5, 'gsax': 0.0, 'pp': 0.5, 'pk': 0.5, 'fin': 0.0, 'b2b': 0}
    new_preds = []

    for g in todays_games:
        gid = int(g['id'])
        away_raw = g['awayTeam']['abbrev']
        home_raw = g['homeTeam']['abbrev']
        away_mp = NHL_TO_MP.get(away_raw, away_raw)
        home_mp = NHL_TO_MP.get(home_raw, home_raw)
        start_ct = format_start_ct(g.get("startTimeUTC"))

        hf = dict(feat_dict.get(home_mp, default_stats))
        af = dict(feat_dict.get(away_mp, default_stats))
        if b2b_api_ok:
            hf['b2b'] = 1 if home_mp in b2b_teams else 0
            af['b2b'] = 1 if away_mp in b2b_teams else 0

        X = pd.DataFrame([{
            'home_xgf_adj': hf['xgf_adj'], 'away_xgf_adj': af['xgf_adj'],
            'home_gsax': hf['gsax'], 'away_gsax': af['gsax'],
            'home_pp': hf['pp'], 'away_pp': af['pp'],
            'home_b2b': hf['b2b'], 'away_b2b': af['b2b'],
            'home_pk': hf['pk'], 'away_pk': af['pk'],
            'home_fin': hf['fin'], 'away_fin': af['fin']
        }])[feature_cols]

        home_prob = float(model.predict_proba(X)[0][1])
        away_prob = 1.0 - home_prob
        pred_winner = home_mp if home_prob >= 0.5 else away_mp
        opp_team = away_mp if pred_winner == home_mp else home_mp
        winner_prob = max(home_prob, away_prob)
        tier = get_tier(winner_prob)

        pick_st = standings.get(pred_winner)
        opp_st = standings.get(opp_team)
        is_underdog = 1 if (pick_st and opp_st and pick_st['pts_pct'] < opp_st['pts_pct']) else 0
        pick_rank = pick_st['rank'] if pick_st else 0
        opp_rank = opp_st['rank'] if opp_st else 0

        g_info = dfo_goalies.get((away_mp, home_mp), {})
        in_net_display = g_info.get("display", "TBD @ TBD")
        away_g_display = g_info.get("away_display", "TBD")
        home_g_display = g_info.get("home_display", "TBD")
        away_is_bu = g_info.get("away_is_backup", 0)
        home_is_bu = g_info.get("home_is_backup", 0)

        new_preds.append({
            "date": today_str,
            "game_id": gid,
            "start_ct": start_ct,
            "away": away_mp,
            "home": home_mp,
            "away_xg_ratio": round(af['xgf_adj'], 4),
            "home_xg_ratio": round(hf['xgf_adj'], 4),
            "away_gsax": round(af['gsax'], 4),
            "home_gsax": round(hf['gsax'], 4),
            "away_fin": round(af['fin'], 4),
            "home_fin": round(hf['fin'], 4),
            "away_b2b": af['b2b'],
            "home_b2b": hf['b2b'],
            "home_win_prob": round(home_prob, 4),
            "away_win_prob": round(away_prob, 4),
            "predicted_winner": pred_winner,
            "winner_prob": round(winner_prob, 4),
            "confidence_tier": tier,
            "is_underdog": is_underdog,
            "pick_rank": pick_rank,
            "opp_rank": opp_rank,
            "in_net": in_net_display,
            "away_goalie": away_g_display,
            "home_goalie": home_g_display,
            "away_is_backup": away_is_bu,
            "home_is_backup": home_is_bu,
            "model_version": "v2"
        })

    df_new = pd.DataFrame(new_preds)
    if os.path.exists(PREDS_PATH):
        df_hist = pd.read_csv(PREDS_PATH)
        if not df_hist.empty:
            df_hist = df_hist[~df_hist['game_id'].isin(df_new['game_id'])]
            df_final = pd.concat([df_hist, df_new], ignore_index=True)
        else:
            df_final = df_new
    else:
        df_final = df_new

    df_final.to_csv(PREDS_PATH, index=False)
    print(f"-> Saved {len(new_preds)} v2 predictions for {today_str}.")
    return new_preds, power_rows

def render_readme(today_str, today_date_obj, now_ct_str, todays_preds, power_rows):
    lines = [
        "# 🏒 NHL Game Winner Predictor (v2)",
        "",
        f"**Updated:** {now_ct_str} | **v2:** Decayed (`HL=35, Off=0.35`) · Adj 5v5 + GSAx + PP/PK + Finish + B2B",
        "",
        f"## 🎯 Today's Slate ({today_str})",
        ""
    ]

    if todays_preds:
        sorted_preds = sorted(todays_preds, key=lambda x: x['winner_prob'], reverse=True)
        top_pick = sorted_preds[0]
        top_opp = top_pick['away'] if top_pick['predicted_winner'] == top_pick['home'] else top_pick['home']
        top_fair = prob_to_fair_odds(top_pick['winner_prob'])

        if top_pick.get('is_underdog') == 1:
            lines.append(f"⭐🐶 **Top Pick & Underdog:** **{top_pick['predicted_winner']}** ({top_pick['winner_prob']:.1%}, `{top_fair}`) over {top_opp} — {build_drivers(top_pick)}")
            other_dogs = [p for p in sorted_preds if p.get('is_underdog') == 1 and p['game_id'] != top_pick['game_id']]
            if other_dogs:
                td = other_dogs[0]
                td_opp = td['away'] if td['predicted_winner'] == td['home'] else td['home']
                lines.append(f"🐶 **Next Underdog:** **{td['predicted_winner']}** ({td['winner_prob']:.1%}, `{prob_to_fair_odds(td['winner_prob'])}`) over {td_opp} — {build_drivers(td)}")
        else:
            lines.append(f"⭐ **Top Pick:** **{top_pick['predicted_winner']}** ({top_pick['winner_prob']:.1%}, `{top_fair}`) over {top_opp} — {build_drivers(top_pick)}")
            dogs_today = [p for p in sorted_preds if p.get('is_underdog') == 1]
            if dogs_today:
                td = dogs_today[0]
                td_opp = td['away'] if td['predicted_winner'] == td['home'] else td['home']
                lines.append(f"🐶 **Top Underdog:** **{td['predicted_winner']}** ({td['winner_prob']:.1%}, `{prob_to_fair_odds(td['winner_prob'])}`) over {td_opp} — {build_drivers(td)}")

        lines.append("")
        lines.append("| Game (CT) | Pick | Prob (Fair) | Goalies |")
        lines.append("| :--- | :---: | :---: | :--- |")
        for p in sorted_preds:
            badge_icon = TIER_BADGES.get(p['confidence_tier'], "🪙").split()[0]
            road_tag = " ✈️" if p['predicted_winner'] == p['away'] else ""
            dog_tag = " 🐶" if p.get('is_underdog') == 1 else ""
            fair_line = prob_to_fair_odds(p['winner_prob'])
            in_net = p.get('in_net', 'TBD @ TBD')
            lines.append(
                f"| {p['away']}@{p['home']} ({p.get('start_ct', '-')}) | {badge_icon} **{p['predicted_winner']}**{dog_tag}{road_tag} | **{p['winner_prob']:.1%}** (`{fair_line}`) | {in_net} |"
            )

        lines.extend(["", "*Legend: `🔥65%+` · `🟢60-65%` · `🟡55-60%` · `🪙50-55%` · `🚨` Backup · `✅` Confirmed · `⏳` Projected · `🐶` Dog · `✈️` Road*"])

        # Concise driver & backup alert bullets below the table for mobile clarity
        note_bullets = []
        for p in sorted_preds:
            has_bu = (p.get('away_is_backup', 0) == 1 or p.get('home_is_backup', 0) == 1)
            if p['winner_prob'] >= 0.55 or p.get('is_underdog') == 1 or has_bu:
                note_bullets.append(f"- **{p['predicted_winner']}** ({p['away']}@{p['home']}): {build_drivers(p)}")
        if note_bullets:
            lines.extend(["", "### 🔍 Key Drivers & Alerts", *note_bullets])
    else:
        lines.append(f"*No NHL games scheduled for {today_str}.*")

    # Separate v2 live forward records from v1 legacy archive
    df_s = pd.read_csv(SETTLE_PATH) if os.path.exists(SETTLE_PATH) else pd.DataFrame()
    if not df_s.empty:
        if 'model_version' not in df_s.columns:
            df_s['model_version'] = "v1"
        else:
            df_s['model_version'] = df_s['model_version'].fillna("v1")
        df_s = df_s.sort_values(['date', 'game_id']).reset_index(drop=True)
        df_v2 = df_s[df_s['model_version'] == "v2"].copy()
        df_v1 = df_s[df_s['model_version'] != "v2"].copy()
    else:
        df_v2 = pd.DataFrame()
        df_v1 = pd.DataFrame()

    # SECTION 2: v2 LIVE FORWARD RECORD
    lines.extend(["", "## 📊 v2 Live Forward Record", ""])
    if not df_v2.empty:
        total_g = len(df_v2)
        wins = int(df_v2['correct'].sum())
        losses = total_g - wins
        acc = wins / total_g
        brier = float(df_v2['brier'].mean())
        brier_skill = (0.25 - brier) / 0.25

        results_seq = df_v2['correct'].tolist()
        last_val = results_seq[-1]
        streak_cnt = 0
        for val in reversed(results_seq):
            if val == last_val:
                streak_cnt += 1
            else:
                break
        streak_str = f"{'🔥' if last_val == 1 else '❄️'} {'W' if last_val == 1 else 'L'}{streak_cnt}"

        yesterday_str = (today_date_obj - timedelta(days=1)).strftime("%Y-%m-%d")
        last_slate_date = str(df_v2['date'].iloc[-1])
        sub_last = df_v2[df_v2['date'].astype(str) == last_slate_date]
        lw = int(sub_last['correct'].sum())
        ll_cnt = len(sub_last) - lw
        slate_label = "Yesterday" if last_slate_date == yesterday_str else f"Last Slate ({last_slate_date})"

        cutoff_7d = (today_date_obj - timedelta(days=7)).strftime("%Y-%m-%d")
        sub_7d = df_v2[df_v2['date'] >= cutoff_7d]
        w7 = int(sub_7d['correct'].sum()) if not sub_7d.empty else 0
        l7 = len(sub_7d) - w7

        hi = df_v2[df_v2['winner_prob'] >= 0.60]
        hi_w = int(hi['correct'].sum()) if not hi.empty else 0
        hi_l = len(hi) - hi_w
        hi_pct = f" ({hi_w/len(hi):.1%})" if not hi.empty else ""

        home_picks = df_v2[df_v2['predicted_winner'] == df_v2['home']]
        away_picks = df_v2[df_v2['predicted_winner'] == df_v2['away']]
        hw = int(home_picks['correct'].sum()) if not home_picks.empty else 0
        hl = len(home_picks) - hw
        aw = int(away_picks['correct'].sum()) if not away_picks.empty else 0
        al = len(away_picks) - aw

        dogs = df_v2[df_v2['is_underdog'] == 1] if 'is_underdog' in df_v2.columns else pd.DataFrame()
        favs = df_v2[df_v2['is_underdog'] == 0] if 'is_underdog' in df_v2.columns else pd.DataFrame()
        dog_str = f"{int(dogs['correct'].sum())}-{len(dogs)-int(dogs['correct'].sum())} ({dogs['correct'].mean():.1%})" if not dogs.empty else "0-0"
        fav_str = f"{int(favs['correct'].sum())}-{len(favs)-int(favs['correct'].sum())} ({favs['correct'].mean():.1%})" if not favs.empty else "0-0"

        lines.append(f"**Overall:** `{wins}-{losses}` (**{acc:.2%}**) | **60%+:** `{hi_w}-{hi_l}`{hi_pct} | **{slate_label}:** `{lw}-{ll_cnt}` | **7-Day:** `{w7}-{l7}` | **Streak:** {streak_str}")
        lines.append(f"**Brier:** `{brier:.5f}` (`{brier_skill:+.1%}` vs 50/50) | **🏠 Home:** `{hw}-{hl}` | **✈️ Road:** `{aw}-{al}` | **👑 Favs:** `{fav_str}` | **🐶 Dogs:** `{dog_str}`")
        lines.append("")
        lines.append("| Tier | Record | Actual % | Model Avg % | Calib |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for tier in ["50-55%", "55-60%", "60-65%", "65%+"]:
            label = TIER_BADGES[tier]
            sub = df_v2[df_v2['confidence_tier'] == tier]
            if len(sub) > 0:
                tw = int(sub['correct'].sum())
                tl = len(sub) - tw
                actual = tw / len(sub)
                exp_avg = float(sub['winner_prob'].mean())
                diff = actual - exp_avg
                lines.append(f"| {label} | {tw}-{tl} | {actual:.1%} | {exp_avg:.1%} | `{diff:+.1%}` |")
            else:
                lines.append(f"| {label} | 0-0 | - | - | - |")
    else:
        lines.append("*0-0 (v2 tracking starts cleanly with the next NHL slate; pre-upgrade v1 games are archived at the bottom).*")

    # SECTION 3: MODEL POWER INDEX & WATCHLIST (High priority for pre-game scouting)
    if power_rows:
        lines.extend(["", "## 🏆 Model Power Index (v2)", ""])
        lines.append("| Model | Team | Power % | Adj 5v5 | NHL |")
        lines.append("| :---: | :---: | :---: | :---: | :---: |")
        for r in power_rows[:5]:
            rc = f"#{r['model_rank']} {r['move_str']}" if r['move_str'] != "-" else f"#{r['model_rank']}"
            lines.append(f"| {rc} | **{r['team']}** | {r['power_pct']:.1%} | {r['xgf_pct']:.1%} | {r['nhl_rank']} |")
        lines.append("| ... | ... | ... | ... | ... |")
        for r in power_rows[-5:]:
            rc = f"#{r['model_rank']} {r['move_str']}" if r['move_str'] != "-" else f"#{r['model_rank']}"
            lines.append(f"| {rc} | {r['team']} | {r['power_pct']:.1%} | {r['xgf_pct']:.1%} | {r['nhl_rank']} |")

        ranked_with_nhl = [r for r in power_rows if r['nhl_rank_num'] > 0]
        if ranked_with_nhl:
            underrated = sorted([r for r in ranked_with_nhl if r['rank_diff'] > 0], key=lambda x: x['rank_diff'], reverse=True)[:3]
            overrated = sorted([r for r in ranked_with_nhl if r['rank_diff'] < 0], key=lambda x: x['rank_diff'])[:3]
            if underrated or overrated:
                lines.extend(["", "### 🔍 Standings Discrepancy Watchlist", ""])
                lines.append("| Signal | Team | Model vs NHL | Gap |")
                lines.append("| :--- | :---: | :---: | :---: |")
                for r in underrated:
                    lines.append(f"| 📈 Underrated | **{r['team']}** | #{r['model_rank']} vs {r['nhl_rank']} | `+{r['rank_diff']}` |")
                for r in overrated:
                    lines.append(f"| 📉 Overrated | {r['team']} | #{r['model_rank']} vs {r['nhl_rank']} | `{r['rank_diff']}` |")

        lines.extend([
            "",
            "<details>",
            "<summary>🔽 View All 32 Teams (Full Power Index)</summary>",
            "",
            "| Model | Team | Power % | Adj 5v5 | GSAx/G | NHL |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |"
        ])
        for r in power_rows:
            rc = f"#{r['model_rank']} {r['move_str']}" if r['move_str'] != "-" else f"#{r['model_rank']}"
            lines.append(f"| {rc} | **{r['team']}** | {r['power_pct']:.1%} | {r['xgf_pct']:.1%} | {r['gsax']:+.2f} | {r['nhl_rank']} |")
        lines.extend(["", "</details>"])

    # SECTION 4: RECENT RESULTS & COLLAPSIBLE SPLITS / ARCHIVES
    if not df_v2.empty:
        lines.extend(["", "## 📝 Recent Graded Results (Last 8)", ""])
        lines.append("| Date | Final | Pick | Result |")
        lines.append("| :--- | :--- | :---: | :---: |")
        for _, r in df_v2.tail(8).iloc[::-1].iterrows():
            res_tag = "✅ WIN" if int(r['correct']) == 1 else "❌ LOSS"
            dog_badge = " 🐶" if ('is_underdog' in r and pd.notna(r['is_underdog']) and int(r['is_underdog']) == 1) else ""
            lines.append(
                f"| {r['date']} | {r['away']} {int(r['away_score'])}-{r['home']} {int(r['home_score'])} | {r['predicted_winner']}{dog_badge} ({float(r['winner_prob']):.1%}) | {res_tag} |"
            )

        # Collapsible Monthly & Team Splits for v2
        df_v2['month'] = df_v2['date'].astype(str).str[:7]
        team_stats = []
        for tm, grp in df_v2.groupby('predicted_winner'):
            if len(grp) >= 3:
                tw = int(grp['correct'].sum())
                team_stats.append((tm, tw, len(grp) - tw, tw / len(grp)))

        lines.extend([
            "",
            "<details>",
            "<summary>📅 View v2 Monthly & Team Splits</summary>",
            "",
            "| Month | Record | Win % | Brier |",
            "| :--- | :---: | :---: | :---: |"
        ])
        for m, grp in df_v2.groupby('month'):
            mw = int(grp['correct'].sum())
            lines.append(f"| {m} | {mw}-{len(grp)-mw} | {mw/len(grp):.1%} | `{float(grp['brier'].mean()):.5f}` |")

        if team_stats:
            team_stats.sort(key=lambda x: (-x[3], -x[1], x[2]))
            best_t = [t for t in team_stats if t[3] >= 0.50][:3]
            best_names = {t[0] for t in best_t}
            worst_t = [t for t in sorted(team_stats, key=lambda x: (x[3], -x[2], x[1])) if t[0] not in best_names and t[3] < 0.50][:3]
            if best_t or worst_t:
                lines.extend(["", "| Group | Team | Record | Win % |", "| :--- | :---: | :---: | :---: |"])
                for tm, tw, tl, pct in best_t:
                    lines.append(f"| 🟢 Best | **{tm}** | {tw}-{tl} | {pct:.1%} |")
                for tm, tw, tl, pct in worst_t:
                    lines.append(f"| 🔴 Cold | {tm} | {tw}-{tl} | {pct:.1%} |")
        lines.extend(["", "</details>"])

        if len(df_v2) > 8:
            lines.extend([
                "",
                "<details>",
                f"<summary>📜 View Full v2 Season Log ({len(df_v2)} Games)</summary>",
                "",
                "| Date | Final | Pick | Result |",
                "| :--- | :--- | :---: | :---: |"
            ])
            for _, r in df_v2.iloc[::-1].iterrows():
                res_tag = "✅ WIN" if int(r['correct']) == 1 else "❌ LOSS"
                dog_badge = " 🐶" if ('is_underdog' in r and pd.notna(r['is_underdog']) and int(r['is_underdog']) == 1) else ""
                lines.append(
                    f"| {r['date']} | {r['away']} {int(r['away_score'])}-{r['home']} {int(r['home_score'])} | {r['predicted_winner']}{dog_badge} ({float(r['winner_prob']):.1%}) | {res_tag} |"
                )
            lines.extend(["", "</details>"])

    if not df_v1.empty:
        v1_w = int(df_v1['correct'].sum())
        v1_l = len(df_v1) - v1_w
        v1_acc = v1_w / len(df_v1)
        v1_brier = float(df_v1['brier'].mean())
        lines.extend([
            "",
            "<details>",
            f"<summary>📦 v1 Legacy Archive ({v1_w}-{v1_l}, {v1_acc:.1%}, Brier {v1_brier:.5f} · {len(df_v1)} Games)</summary>",
            "",
            "| Date | Final | Pick | Result |",
            "| :--- | :--- | :---: | :---: |"
        ])
        for _, r in df_v1.iloc[::-1].iterrows():
            res_tag = "✅ WIN" if int(r['correct']) == 1 else "❌ LOSS"
            dog_badge = " 🐶" if ('is_underdog' in r and pd.notna(r['is_underdog']) and int(r['is_underdog']) == 1) else ""
            lines.append(
                f"| {r['date']} | {r['away']} {int(r['away_score'])}-{r['home']} {int(r['home_score'])} | {r['predicted_winner']}{dog_badge} ({float(r['winner_prob']):.1%}) | {res_tag} |"
            )
        lines.extend(["", "</details>"])

    lines.extend([
        "",
        "---",
        "*v2 Holdout Benchmark (Seasons 2023–2026, n=4,550, Official NHL Targets): 58.24% Acc, 0.23850 Brier, 0.61416 AUC | Season 2026 (n=358): 59.50% Acc, 0.23412 Brier.*"
    ])

    with open("README.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

def run():
    os.makedirs("data", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    tz_et = pytz.timezone("US/Eastern")
    tz_ct = pytz.timezone("US/Central")
    now_et = datetime.now(tz_et)
    now_ct = datetime.now(tz_ct)

    today_str = now_et.strftime("%Y-%m-%d")
    now_ct_str = now_ct.strftime("%Y-%m-%d ") + now_ct.strftime("%I:%M %p").lstrip("0") + " CT"

    print(f"--- RUNNING V2 GITHUB-ONLY WINNER ENGINE FOR {today_str} ---")
    settled_cnt = settle_past_games(today_str)
    standings = fetch_standings(today_str)
    b2b_teams, b2b_api_ok = fetch_yesterday_b2b_teams(now_et.date())
    team_starters = fetch_team_starters(now_et.date())
    dfo_goalies = fetch_dailyfaceoff_goalies(team_starters)
    todays_preds, power_rows = predict_today(today_str, now_et.date(), standings, dfo_goalies, b2b_teams, b2b_api_ok)
    render_readme(today_str, now_et.date(), now_ct_str, todays_preds, power_rows)

    with open("docs/STATE.md", "w") as f:
        f.write(
            f"# STATE\nPhase: v2 Live (Optimized Mobile README + Fair Odds)\n"
            f"Last Run: {now_ct_str}\n"
            f"Status: Settled {settled_cnt} past games, predicted {len(todays_preds)} games today, README.md updated.\n"
        )
    print("--- V2 WINNER ENGINE COMPLETE ---")

if __name__ == "__main__":
    try:
        run()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
