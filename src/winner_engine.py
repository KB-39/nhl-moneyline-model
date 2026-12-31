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
# QOL LAYERS: ESPN Live Moneyline Odds + De-vigged Consensus + Star-Only Skater Injuries (On/Off Net xGD).
# REVAMP: Clean mobile README + collapsed Diagnostics drawer (System Health, Model vs ESPN Brier/ROI, Alert Impact).

NHL_TO_MP = {
    "ANA": "ANA", "BOS": "BOS", "BUF": "BUF", "CAR": "CAR", "CBJ": "CBJ", "CGY": "CGY",
    "CHI": "CHI", "COL": "COL", "DAL": "DAL", "DET": "DET", "EDM": "EDM", "FLA": "FLA",
    "LAK": "L.A", "MIN": "MIN", "MTL": "MTL", "NJD": "N.J", "NSH": "NSH", "NYI": "NYI",
    "NYR": "NYR", "OTT": "OTT", "PHI": "PHI", "PIT": "PIT", "SJS": "S.J", "SEA": "SEA",
    "STL": "STL", "TBL": "T.B", "TOR": "TOR", "UTA": "UTA", "UTM": "UTA", "VAN": "VAN",
    "VGK": "VGK", "WSH": "WSH", "WPG": "WPG"
}

MP_TO_CANON = {
    "NJD": "N.J", "NJ": "N.J",
    "TBL": "T.B", "TB": "T.B",
    "SJS": "S.J", "SJ": "S.J",
    "LAK": "L.A", "LA": "L.A"
}

ESPN_TO_MP = {
    "ANA": "ANA", "BOS": "BOS", "BUF": "BUF", "CAR": "CAR", "CBJ": "CBJ", "CGY": "CGY",
    "CHI": "CHI", "COL": "COL", "DAL": "DAL", "DET": "DET", "EDM": "EDM", "FLA": "FLA",
    "LA": "L.A", "LAK": "L.A", "MIN": "MIN", "MTL": "MTL", "MON": "MTL", "NJ": "N.J",
    "NJD": "N.J", "NSH": "NSH", "NAS": "NSH", "NYI": "NYI", "NYR": "NYR", "OTT": "OTT",
    "PHI": "PHI", "PIT": "PIT", "SJ": "S.J", "SJS": "S.J", "SEA": "SEA", "STL": "STL",
    "TB": "T.B", "TBL": "T.B", "TOR": "TOR", "UTA": "UTA", "UTAH": "UTA", "ARI": "UTA",
    "PHX": "UTA", "VAN": "VAN", "VGK": "VGK", "WSH": "WSH", "WAS": "WSH", "WPG": "WPG",
    "WIN": "WPG", "CAL": "CGY", "CLB": "CBJ"
}

DISPLAY_NAME_TO_MP = {
    "anaheim ducks": "ANA", "boston bruins": "BOS", "buffalo sabres": "BUF",
    "carolina hurricanes": "CAR", "columbus blue jackets": "CBJ", "calgary flames": "CGY",
    "chicago blackhawks": "CHI", "colorado avalanche": "COL", "dallas stars": "DAL",
    "detroit red wings": "DET", "edmonton oilers": "EDM", "florida panthers": "FLA",
    "los angeles kings": "L.A", "minnesota wild": "MIN", "montreal canadiens": "MTL",
    "new jersey devils": "N.J", "nashville predators": "NSH", "new york islanders": "NYI",
    "new york rangers": "NYR", "ottawa senators": "OTT", "philadelphia flyers": "PHI",
    "pittsburgh penguins": "PIT", "san jose sharks": "S.J", "seattle kraken": "SEA",
    "st. louis blues": "STL", "st louis blues": "STL", "tampa bay lightning": "T.B",
    "toronto maple leafs": "TOR", "utah hockey club": "UTA", "utah mammoth": "UTA",
    "vancouver canucks": "VAN", "vegas golden knights": "VGK", "washington capitals": "WSH",
    "winnipeg jets": "WPG"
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
    if prob is None or pd.isna(prob): return "-"
    if prob <= 0.01: return "+9999"
    if prob >= 0.99: return "-9999"
    if prob >= 0.50:
        return f"{int(round(-100.0 * prob / (1.0 - prob)))}"
    return f"+{int(round(100.0 * (1.0 - prob) / prob))}"

def american_to_implied(odds):
    if odds is None or (isinstance(odds, float) and pd.isna(odds)): return None
    o = float(odds)
    if o < 0: return abs(o) / (abs(o) + 100.0)
    if o > 0: return 100.0 / (o + 100.0)
    return None

def parse_espn_ml_cell(espn_cell):
    if espn_cell is None or pd.isna(espn_cell): return None
    s = str(espn_cell).strip()
    if s in ("", "-"): return None
    tok = s.split()[0]
    if re.match(r'^[+-]?\d+$', tok):
        val = float(tok)
        if abs(val) >= 100.0:
            return val
    return None

def unit_pnl(odds, won):
    if not won: return -1.0
    if odds > 0: return odds / 100.0
    return 100.0 / abs(odds)

def safe_json_len(val):
    if isinstance(val, list): return len(val)
    if isinstance(val, str) and val.startswith("["):
        try:
            return len(json.loads(val))
        except Exception:
            return 0
    return 0

def normalize_name(name):
    if not name: return ""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.strip().lower().split())

def format_sv_pct(sv_raw):
    if sv_raw is None or str(sv_raw).strip() in ["", "None", "nan", "null"]: return ""
    try:
        val = float(sv_raw)
        if val <= 0: return ""
        return f"{val:.3f}".lstrip("0")
    except Exception:
        return ""

def format_start_ct(raw_utc):
    if not raw_utc: return "-"
    try:
        dt_utc = datetime.strptime(raw_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=pytz.utc)
        dt_ct = dt_utc.astimezone(pytz.timezone("US/Central"))
        s = dt_ct.strftime("%I:%M%p").lstrip("0").lower()
        s = s.replace(":00", "")
        return s.replace("am", "a").replace("pm", "p")
    except Exception:
        return "-"

def _parse_american_odds(val):
    if val is None or (isinstance(val, float) and pd.isna(val)): return None
    s = str(val).strip().upper()
    if s in ("", "NAN", "NONE", "NULL"): return None
    if s in ("EVEN", "EV", "PK"): return 100.0
    try:
        num = float(s.replace("+", ""))
        return num if abs(num) >= 100.0 else None
    except Exception:
        return None

def _extract_side_ml(odd_dict, side):
    team_odds = odd_dict.get(f"{side}TeamOdds") or {}
    val = team_odds.get("moneyLine")
    if isinstance(val, dict):
        val = val.get("american")
    parsed = _parse_american_odds(val)
    if parsed is not None:
        return parsed
    ml_block = (odd_dict.get("moneyline") or {}).get(side) or {}
    for snap in ("close", "open"):
        v = (ml_block.get(snap) or {}).get("odds")
        parsed = _parse_american_odds(v)
        if parsed is not None:
            return parsed
    return None

def fetch_espn_odds(today_str):
    date_compact = today_str.replace("-", "")
    url = f"https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates={date_compact}"
    odds_map = {}
    try:
        r = requests.get(url, headers={"User-Agent": BROWSER_HEADERS["User-Agent"]}, timeout=15)
        if r.status_code == 200:
            for ev in r.json().get("events", []):
                comp = (ev.get("competitions") or [{}])[0]
                h_abbr = a_abbr = None
                for c in comp.get("competitors", []):
                    raw_a = c.get("team", {}).get("abbreviation", "")
                    mp_a = ESPN_TO_MP.get(raw_a, NHL_TO_MP.get(raw_a, raw_a))
                    if c.get("homeAway") == "home": h_abbr = mp_a
                    else: a_abbr = mp_a
                if not h_abbr or not a_abbr: continue

                away_probs, home_probs, away_mls, home_mls = [], [], [], []
                for odd in comp.get("odds", []):
                    ao = _extract_side_ml(odd, "away")
                    ho = _extract_side_ml(odd, "home")
                    pa, ph = american_to_implied(ao), american_to_implied(ho)
                    if pa is not None and ph is not None:
                        away_probs.append(pa); home_probs.append(ph)
                        away_mls.append(ao); home_mls.append(ho)

                if away_probs:
                    pa_med, ph_med = float(np.median(away_probs)), float(np.median(home_probs))
                    p_sum = pa_med + ph_med
                    odds_map[(a_abbr, h_abbr)] = {
                        "home_ml": f"{int(float(np.median(home_mls))):+d}",
                        "away_ml": f"{int(float(np.median(away_mls))):+d}",
                        "home_mkt_prob": round(ph_med / p_sum if p_sum > 0 else 0.5, 4),
                        "away_mkt_prob": round(pa_med / p_sum if p_sum > 0 else 0.5, 4)
                    }
    except Exception as e:
        print(f"WARNING: ESPN Odds fetch failed ({e}).")
    return odds_map

def fetch_star_skaters(today_date_obj):
    season_year = today_date_obj.year if today_date_obj.month >= 9 else today_date_obj.year - 1
    url = f"https://moneypuck.com/moneypuck/playerData/seasonSummary/{season_year}/regular/skaters.csv"
    stars = {}
    try:
        r = requests.get(url, headers={**BROWSER_HEADERS, "Referer": "https://moneypuck.com/data.htm"}, timeout=20)
        if r.status_code == 200:
            df_s = pd.read_csv(io.StringIO(r.text))
            df_s = df_s[df_s['situation'] == 'all'].copy()
            df_s['mins_pg'] = (df_s['icetime'] / 60.0) / df_s['games_played'].clip(lower=1)
            star_df = df_s[(df_s['mins_pg'] >= 17.5) & (df_s['games_played'] >= 3)].copy()
            for _, row in star_df.iterrows():
                tm_raw = str(row['team'])
                tm_mp = NHL_TO_MP.get(tm_raw, MP_TO_CANON.get(tm_raw, tm_raw))
                norm_n = normalize_name(row['name'])
                on_hrs = float(row['icetime']) / 3600.0
                off_hrs = max(0.1, float(row['games_played']) - on_hrs)
                on_diff = float(row['OnIce_F_xGoals']) - float(row['OnIce_A_xGoals'])
                off_diff = float(row['OffIce_F_xGoals']) - float(row['OffIce_A_xGoals'])
                on_off_xgd60 = (on_diff / max(on_hrs, 0.1)) - (off_diff / off_hrs)
                net_xgd = float(np.clip(on_off_xgd60 * (float(row['mins_pg']) / 60.0), -0.60, 0.60))
                stars.setdefault(tm_mp, {})[norm_n] = {
                    "display_name": row['name'], "pos": str(row['position']),
                    "toi_pg": round(row['mins_pg'], 1), "net_xgd": round(net_xgd, 2)
                }
    except Exception as e:
        print(f"WARNING: MoneyPuck skaters fetch failed ({e}).")
    return stars

def fetch_espn_injuries(star_skaters):
    url = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries"
    team_injuries = {}
    ok = False
    try:
        r = requests.get(url, headers={"User-Agent": BROWSER_HEADERS["User-Agent"]}, timeout=15)
        if r.status_code == 200:
            ok = True
            for t_item in r.json().get("injuries", []):
                t_norm = normalize_name(t_item.get("displayName", ""))
                matched_tm = DISPLAY_NAME_TO_MP.get(t_norm)
                if not matched_tm:
                    for full_k, mp_v in DISPLAY_NAME_TO_MP.items():
                        if full_k in t_norm:
                            matched_tm = mp_v; break
                if not matched_tm: continue
                tm_stars = star_skaters.get(matched_tm, {})
                seen_names = set()
                for inj in t_item.get("injuries", []):
                    st = str(inj.get("status", "")).lower()
                    if st in ["out", "injured reserve", "suspension"]:
                        ath = inj.get("athlete", {})
                        p_name = ath.get("displayName") or ath.get("shortName")
                        norm_p = normalize_name(p_name)
                        matched_star = tm_stars.get(norm_p)
                        if not matched_star:
                            parts = norm_p.split()
                            if parts:
                                for sn, sdata in tm_stars.items():
                                    if sn.endswith(parts[-1]):
                                        matched_star = sdata; break
                        if matched_star and matched_star['display_name'] not in seen_names:
                            seen_names.add(matched_star['display_name'])
                            team_injuries.setdefault(matched_tm, []).append({
                                "name": matched_star['display_name'],
                                "pos": matched_star['pos'], "net_xgd": matched_star['net_xgd']
                            })
    except Exception as e:
        print(f"WARNING: ESPN Injuries fetch failed ({e}).")
    return team_injuries, ok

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
                            if a_raw: teams.add(NHL_TO_MP.get(a_raw, a_raw))
                            if h_raw: teams.add(NHL_TO_MP.get(h_raw, h_raw))
                    break
            return teams, True
    except Exception as e:
        print(f"WARNING: Yesterday NHL schedule B2B fetch failed ({e}).")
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
            df_g['team'] = df_g['team'].replace(MP_TO_CANON)
            for team, grp in df_g.groupby('team'):
                sorted_g = grp.sort_values(by='icetime', ascending=False)
                ranks = {}
                for idx, (_, r) in enumerate(sorted_g.iterrows(), start=1):
                    full_name = normalize_name(r['name'])
                    if not full_name: continue
                    ranks.setdefault(full_name, idx)
                    parts = full_name.split()
                    if parts: ranks.setdefault(parts[-1], idx)
                team_starters[team] = {"starter_name": sorted_g.iloc[0]['name'], "ranks": ranks}
    except Exception as e:
        print(f"WARNING: Team starters fetch failed ({e}).")
    return team_starters, season_year

def format_goalie_badge(name, status, sv_raw, team_abbr, team_starters):
    if not name or str(name).strip() in ["", "None", "nan"]:
        return "TBD", False
    parts = str(name).strip().split()
    last_name = parts[-1] if parts else str(name)
    clean_full, clean_last = normalize_name(name), normalize_name(last_name)

    st = str(status).lower()
    if "confirm" in st: st_icon = "✅"
    elif any(k in st for k in ["project", "expect", "likely"]): st_icon = "⏳"
    elif "unconfirm" in st: st_icon = "❓"
    else: st_icon = ""

    is_backup = False
    t_info = team_starters.get(team_abbr)
    if t_info and t_info.get("ranks"):
        ranks = t_info["ranks"]
        if ranks.get(clean_full, ranks.get(clean_last, 99)) > 1:
            is_backup = True

    sv_str = format_sv_pct(sv_raw)
    stat_part = f"{'🚨' if is_backup else ''}{sv_str}{st_icon}"
    return (f"{last_name} {stat_part}" if stat_part else last_name), is_backup

def fetch_dailyfaceoff_goalies(team_starters):
    goalie_map = {}
    url = "https://www.dailyfaceoff.com/starting-goalies"
    try:
        resp = requests.get(url, headers=BROWSER_HEADERS, timeout=15)
        if resp.status_code == 200:
            m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', resp.text, re.DOTALL)
            if m:
                items = json.loads(m.group(1)).get("props", {}).get("pageProps", {}).get("data", [])
                for item in items:
                    home_mp = NHL_TO_MP.get(item.get("homeTeamAbbreviation"), item.get("homeTeamAbbreviation"))
                    away_mp = NHL_TO_MP.get(item.get("awayTeamAbbreviation"), item.get("awayTeamAbbreviation"))
                    if not home_mp or not away_mp: continue
                    h_d, h_bu = format_goalie_badge(item.get("homeGoalieName"), item.get("homeNewsStrengthName", ""), item.get("homeGoalieSavePercentage", ""), home_mp, team_starters)
                    a_d, a_bu = format_goalie_badge(item.get("awayGoalieName"), item.get("awayNewsStrengthName", ""), item.get("awayGoalieSavePercentage", ""), away_mp, team_starters)
                    goalie_map[(away_mp, home_mp)] = {
                        "away_display": a_d, "home_display": h_d,
                        "away_is_backup": int(a_bu), "home_is_backup": int(h_bu),
                        "display": f"{a_d} @ {h_d}"
                    }
    except Exception as e:
        print(f"WARNING: Daily Faceoff goalie fetch failed ({e}).")
    return goalie_map

def fetch_standings(today_str):
    url = f"https://api-web.nhle.com/v1/standings/{today_str}"
    standings = {}
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        if resp.status_code != 200: return standings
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
        print(f"WARNING: Standings fetch failed ({e}).")
    return standings

def format_inj_names(inj_list):
    if not inj_list: return ""
    return ", ".join(str(item.get("name", "")).strip().split()[-1] for item in inj_list if item.get("name"))

def build_compact_notes(p):
    pick = p['predicted_winner']
    pick_is_home = (pick == p['home'])
    opp = p['away'] if pick_is_home else p['home']

    pick_b2b = p['home_b2b'] if pick_is_home else p['away_b2b']
    opp_b2b = p['away_b2b'] if pick_is_home else p['home_b2b']
    pick_is_bu = p.get('home_is_backup', 0) if pick_is_home else p.get('away_is_backup', 0)
    opp_is_bu = p.get('away_is_backup', 0) if pick_is_home else p.get('home_is_backup', 0)

    parts = []
    in_net = p.get('in_net', 'TBD @ TBD')
    if in_net != 'TBD @ TBD':
        parts.append(f"🥅 `{in_net}`")

    p_inj, o_inj = format_inj_names(p.get('pick_injuries', [])), format_inj_names(p.get('opp_injuries', []))
    inj_bits = []
    if p_inj: inj_bits.append(f"{pick} Out: *{p_inj}*")
    if o_inj: inj_bits.append(f"{opp} Out: *{o_inj}*")
    if inj_bits: parts.append("🚑 " + " | ".join(inj_bits))

    if pick_is_bu == 1 and opp_is_bu == 1: parts.append("🚨 Both Backups")
    elif pick_is_bu == 1: parts.append(f"🚨 {pick} Backup")
    elif opp_is_bu == 1: parts.append(f"🎯 {opp} Backup")

    edge_val = p.get('edge_vs_mkt')
    if edge_val is not None and abs(edge_val) >= 0.10:
        parts.append(f"⚠️ Mkt Gap {edge_val:+.1%}")

    if opp_b2b == 1 and pick_b2b == 0: parts.append("🔋 Rest")
    elif pick_b2b == 1 and opp_b2b == 1: parts.append("😴 Both B2B")
    elif pick_b2b == 1: parts.append(f"⚠️ {pick} B2B")

    return " · ".join(parts) if parts else ("🏠 Home Ice" if pick_is_home else "⚖️ Even")

def settle_past_games(today_str):
    if not os.path.exists(PREDS_PATH): return 0
    df_preds = pd.read_csv(PREDS_PATH)
    if df_preds.empty: return 0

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
    if unsettled.empty: return 0

    new_rows = []
    for date_str, group in unsettled.groupby('date'):
        url = f"https://api-web.nhle.com/v1/score/{date_str}"
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        resp.raise_for_status()
        score_map = {
            int(g['id']): {'home_score': int(g['homeTeam']['score']), 'away_score': int(g['awayTeam']['score'])}
            for g in resp.json().get('games', []) if g.get('gameState') in ['FINAL', 'OFF']
        }
        for _, row in group.iterrows():
            gid = int(row['game_id'])
            if gid not in score_map: continue
            hs, aws = score_map[gid]['home_score'], score_map[gid]['away_score']
            home_win = 1 if hs > aws else 0
            actual_winner = row['home'] if home_win == 1 else row['away']
            correct = 1 if row['predicted_winner'] == actual_winner else 0
            brier = (float(row['home_win_prob']) - home_win) ** 2
            is_dog = int(row['is_underdog']) if ('is_underdog' in row and pd.notna(row['is_underdog'])) else np.nan
            m_ver = str(row['model_version']) if ('model_version' in row and pd.notna(row['model_version'])) else "v1"
            new_rows.append({
                "date": date_str, "game_id": gid, "away": row['away'], "home": row['home'],
                "away_score": aws, "home_score": hs, "home_win": home_win,
                "home_win_prob": float(row['home_win_prob']), "predicted_winner": row['predicted_winner'],
                "winner_prob": float(row['winner_prob']), "confidence_tier": row['confidence_tier'],
                "is_underdog": is_dog, "correct": correct, "brier": round(brier, 5), "model_version": m_ver
            })

    if new_rows:
        df_new = pd.DataFrame(new_rows)
        df_final = pd.concat([df_settle, df_new], ignore_index=True) if not df_settle.empty else df_new
        df_final.to_csv(SETTLE_PATH, index=False)
        return len(new_rows)
    return 0

def get_v2_features(today_date_obj, cfg, b2b_teams, b2b_api_ok):
    r = requests.get(
        "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv",
        headers=BROWSER_HEADERS, timeout=60
    )
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df['team'] = df['team'].replace(MP_TO_CANON)
    df = df.drop_duplicates(subset=['gameId', 'team', 'situation'])

    today_int = int(today_date_obj.strftime("%Y%m%d"))
    df = df[(df['season'] >= 2015) & (df['gameDate'] < today_int)].copy()

    df_5v5 = df[df['situation'] == '5on5'][[
        'gameId', 'team', 'xGoalsFor',
        'flurryScoreVenueAdjustedxGoalsFor', 'flurryScoreVenueAdjustedxGoalsAgainst', 'goalsFor'
    ]].rename(columns={
        'xGoalsFor': 'xgf_raw', 'flurryScoreVenueAdjustedxGoalsFor': 'xgf_adj',
        'flurryScoreVenueAdjustedxGoalsAgainst': 'xga_adj', 'goalsFor': 'gf_5v5'
    })
    df_all = df[df['situation'] == 'all'][['gameId', 'season', 'gameDate', 'team', 'xGoalsAgainst', 'goalsAgainst']].copy()
    df_all['gsax_raw'] = df_all['xGoalsAgainst'] - df_all['goalsAgainst']
    df_5v4 = df[df['situation'] == '5on4'][['gameId', 'team', 'xGoalsFor']].rename(columns={'xGoalsFor': 'pp_xgf'})
    df_4v5 = df[df['situation'] == '4on5'][['gameId', 'team', 'xGoalsAgainst']].rename(columns={'xGoalsAgainst': 'pk_xga'})

    tg = df_all.merge(df_5v5, on=['gameId', 'team'], how='inner').merge(df_5v4, on=['gameId', 'team'], how='left').merge(df_4v5, on=['gameId', 'team'], how='left')
    tg['pp_xgf'] = tg['pp_xgf'].fillna(0.0)
    tg['pk_xga'] = tg['pk_xga'].fillna(0.0)
    tg.sort_values(['team', 'gameDate', 'gameId'], inplace=True)

    decay = 0.5 ** (1.0 / cfg['halflife'])
    off_keep = cfg['offseason_keep']
    shrink_xg, shrink_gp, shrink_fin = cfg['shrink_xg'], cfg['shrink_gp'], cfg['shrink_fin']
    current_nhl_season = today_date_obj.year if today_date_obj.month >= 9 else today_date_obj.year - 1
    active_set = set(NHL_TO_MP.values())

    features = {}
    stale_teams = []
    max_mp_date = 0

    for team, grp in tg.groupby('team'):
        cur_season = None
        d_xgf_a = d_xga_a = d_gsax = d_pp = d_pk = d_fin = d_gp = 0.0
        last_gdate = None

        for _, row in grp.iterrows():
            ssn = int(row['season'])
            if cur_season is None: cur_season = ssn
            elif ssn != cur_season:
                cur_season = ssn
                d_xgf_a *= off_keep; d_xga_a *= off_keep; d_gsax *= off_keep
                d_pp *= off_keep; d_pk *= off_keep; d_fin *= off_keep; d_gp *= off_keep

            d_xgf_a = decay * d_xgf_a + float(row['xgf_adj'])
            d_xga_a = decay * d_xga_a + float(row['xga_adj'])
            d_gsax = decay * d_gsax + float(row['gsax_raw'])
            d_pp = decay * d_pp + float(row['pp_xgf'])
            d_pk = decay * d_pk + float(row['pk_xga'])
            d_fin = decay * d_fin + (float(row['gf_5v5']) - float(row['xgf_raw']))
            d_gp = decay * d_gp + 1.0
            last_gdate = int(row['gameDate'])

        if cur_season is not None and current_nhl_season != cur_season:
            d_xgf_a *= off_keep; d_xga_a *= off_keep; d_gsax *= off_keep
            d_pp *= off_keep; d_pk *= off_keep; d_fin *= off_keep; d_gp *= off_keep

        if team in active_set and last_gdate is not None:
            if last_gdate > max_mp_date: max_mp_date = last_gdate
            last_dt = datetime.strptime(str(last_gdate), "%Y%m%d").date()
            if (today_date_obj - last_dt).days > 25:
                stale_teams.append(f"{team}({last_gdate})")
                print(f"WARNING: STALE TEAM DATA -> {team} last_gdate={last_gdate}")

        if b2b_api_ok:
            is_b2b = 1 if team in b2b_teams else 0
        else:
            is_b2b = 1 if (last_gdate and (today_date_obj - datetime.strptime(str(last_gdate), "%Y%m%d").date()).days == 1) else 0

        features[team] = {
            'xgf_adj': float((d_xgf_a + shrink_xg) / (d_xgf_a + d_xga_a + 2.0 * shrink_xg)),
            'gsax': float(d_gsax / (d_gp + shrink_gp)),
            'pp': float((d_pp + 0.5 * shrink_gp) / (d_gp + shrink_gp)),
            'pk': float((d_pk + 0.5 * shrink_gp) / (d_gp + shrink_gp)),
            'fin': float(d_fin / (d_gp + shrink_fin)),
            'b2b': int(is_b2b)
        }

    mp_health = {
        "mp_active": sum(1 for t in active_set if t in features),
        "mp_max_date": max_mp_date,
        "stale_teams": stale_teams
    }
    return features, mp_health

def compute_power_rankings(today_str, model, feature_cols, feat_dict, standings):
    rows = []
    for team in sorted(set(NHL_TO_MP.values())):
        tf = feat_dict.get(team)
        if not tf: continue
        X_h = pd.DataFrame([{'home_xgf_adj': tf['xgf_adj'], 'away_xgf_adj': 0.5, 'home_gsax': tf['gsax'], 'away_gsax': 0.0, 'home_pp': tf['pp'], 'away_pp': 0.5, 'home_b2b': 0, 'away_b2b': 0, 'home_pk': tf['pk'], 'away_pk': 0.5, 'home_fin': tf['fin'], 'away_fin': 0.0}])[feature_cols]
        X_a = pd.DataFrame([{'home_xgf_adj': 0.5, 'away_xgf_adj': tf['xgf_adj'], 'home_gsax': 0.0, 'away_gsax': tf['gsax'], 'home_pp': 0.5, 'away_pp': tf['pp'], 'home_b2b': 0, 'away_b2b': 0, 'home_pk': 0.5, 'away_pk': tf['pk'], 'home_fin': 0.0, 'away_fin': tf['fin']}])[feature_cols]
        power_pct = 0.5 * (float(model.predict_proba(X_h)[0][1]) + (1.0 - float(model.predict_proba(X_a)[0][1])))
        nhl_num = int(standings.get(team, {}).get('rank', 0))
        rows.append({"team": team, "power_pct": power_pct, "xgf_pct": tf['xgf_adj'], "gsax": tf['gsax'], "nhl_rank_num": nhl_num, "nhl_rank": f"#{nhl_num}" if nhl_num > 0 else "-"})

    rows.sort(key=lambda x: x['power_pct'], reverse=True)
    for idx, r in enumerate(rows, start=1):
        r['model_rank'] = idx
        r['rank_diff'] = (r['nhl_rank_num'] - idx) if r['nhl_rank_num'] > 0 else 0

    current_ranks = {r['team']: r['model_rank'] for r in rows}
    prev_ranks = {}
    if os.path.exists(POWER_HIST_PATH):
        try:
            with open(POWER_HIST_PATH, "r") as f: hist = json.load(f)
            prev_ranks = hist.get("prev", {}) if hist.get("current_date") == today_str else hist.get("current", {})
        except Exception:
            pass
    with open(POWER_HIST_PATH, "w") as f:
        json.dump({"current_date": today_str, "current": current_ranks, "prev": prev_ranks}, f, indent=2)

    for r in rows:
        if r['team'] in prev_ranks:
            d = prev_ranks[r['team']] - r['model_rank']
            r['move_str'] = f"▲+{d}" if d > 0 else (f"▼{d}" if d < 0 else "•")
        else:
            r['move_str'] = "-"
    return rows

def predict_today(today_str, today_date_obj, standings, dfo_goalies, b2b_teams, b2b_api_ok, espn_odds, star_injuries):
    if not os.path.exists(MODEL_PATH) or not os.path.exists(CONFIG_PATH):
        print("CRITICAL FAILURE: v2_winner_model.pkl or config missing.")
        exit(1)

    model = joblib.load(MODEL_PATH)
    with open(CONFIG_PATH, "r") as f: cfg = json.load(f)
    feature_cols = cfg['features']
    feat_dict, mp_health = get_v2_features(today_date_obj, cfg, b2b_teams, b2b_api_ok)
    power_rows = compute_power_rankings(today_str, model, feature_cols, feat_dict, standings)

    resp = requests.get(f"https://api-web.nhle.com/v1/schedule/{today_str}", headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    resp.raise_for_status()
    todays_games = []
    for day in resp.json().get('gameWeek', []):
        if day.get('date') == today_str:
            todays_games = [g for g in day.get('games', []) if g.get('gameType') in [2, 3]]
            break

    if not todays_games:
        return [], power_rows, mp_health

    prev_odds_map = {}
    if os.path.exists(PREDS_PATH):
        try:
            df_prev = pd.read_csv(PREDS_PATH)
            for _, r in df_prev[df_prev['date'] == today_str].iterrows():
                if 'espn_cell' in r and pd.notna(r['espn_cell']) and str(r['espn_cell']) != "-":
                    prev_odds_map[int(r['game_id'])] = {
                        "espn_cell": str(r['espn_cell']),
                        "edge_cell": str(r.get('edge_cell', '-')),
                        "edge_vs_mkt": float(r['edge_vs_mkt']) if pd.notna(r.get('edge_vs_mkt')) else None
                    }
        except Exception:
            pass

    default_stats = {'xgf_adj': 0.5, 'gsax': 0.0, 'pp': 0.5, 'pk': 0.5, 'fin': 0.0, 'b2b': 0}
    new_preds = []

    for g in todays_games:
        gid = int(g['id'])
        away_mp = NHL_TO_MP.get(g['awayTeam']['abbrev'], g['awayTeam']['abbrev'])
        home_mp = NHL_TO_MP.get(g['homeTeam']['abbrev'], g['homeTeam']['abbrev'])
        hf, af = dict(feat_dict.get(home_mp, default_stats)), dict(feat_dict.get(away_mp, default_stats))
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
        pred_winner = home_mp if home_prob >= 0.5 else away_mp
        opp_team = away_mp if pred_winner == home_mp else home_mp
        winner_prob = max(home_prob, 1.0 - home_prob)

        pick_st, opp_st = standings.get(pred_winner), standings.get(opp_team)
        is_dog = 1 if (pick_st and opp_st and pick_st['pts_pct'] < opp_st['pts_pct']) else 0
        g_info = dfo_goalies.get((away_mp, home_mp), {})

        mkt_info = espn_odds.get((away_mp, home_mp), {})
        if mkt_info:
            is_h = (pred_winner == home_mp)
            mkt_p = mkt_info['home_mkt_prob'] if is_h else mkt_info['away_mkt_prob']
            ml_s = mkt_info['home_ml'] if is_h else mkt_info['away_ml']
            edge_v = round(winner_prob - mkt_p, 4)
            espn_cell, edge_cell = f"{ml_s} ({mkt_p:.0%})", f"{edge_v:+.1%}"
        elif gid in prev_odds_map:
            espn_cell, edge_cell, edge_v = prev_odds_map[gid]['espn_cell'], prev_odds_map[gid]['edge_cell'], prev_odds_map[gid]['edge_vs_mkt']
        else:
            espn_cell, edge_cell, edge_v = "-", "-", None

        new_preds.append({
            "date": today_str, "game_id": gid, "start_ct": format_start_ct(g.get("startTimeUTC")),
            "away": away_mp, "home": home_mp,
            "away_xg_ratio": round(af['xgf_adj'], 4), "home_xg_ratio": round(hf['xgf_adj'], 4),
            "away_gsax": round(af['gsax'], 4), "home_gsax": round(hf['gsax'], 4),
            "away_fin": round(af['fin'], 4), "home_fin": round(hf['fin'], 4),
            "away_b2b": af['b2b'], "home_b2b": hf['b2b'],
            "home_win_prob": round(home_prob, 4), "away_win_prob": round(1.0 - home_prob, 4),
            "predicted_winner": pred_winner, "winner_prob": round(winner_prob, 4),
            "confidence_tier": get_tier(winner_prob), "is_underdog": is_dog,
            "pick_rank": pick_st['rank'] if pick_st else 0, "opp_rank": opp_st['rank'] if opp_st else 0,
            "in_net": g_info.get("display", "TBD @ TBD"),
            "away_goalie": g_info.get("away_display", "TBD"), "home_goalie": g_info.get("home_display", "TBD"),
            "away_is_backup": g_info.get("away_is_backup", 0), "home_is_backup": g_info.get("home_is_backup", 0),
            "espn_cell": espn_cell, "edge_cell": edge_cell, "edge_vs_mkt": edge_v,
            "pick_injuries": star_injuries.get(pred_winner, []), "opp_injuries": star_injuries.get(opp_team, []),
            "model_version": "v2"
        })

    df_new = pd.DataFrame(new_preds)
    df_final = pd.concat([pd.read_csv(PREDS_PATH).pipe(lambda d: d[~d['game_id'].isin(df_new['game_id'])]), df_new], ignore_index=True) if os.path.exists(PREDS_PATH) else df_new
    df_export = df_final.copy()
    for col in ['pick_injuries', 'opp_injuries']:
        if col in df_export.columns:
            df_export[col] = df_export[col].map(lambda x: json.dumps(x) if isinstance(x, list) else x)
    df_export.to_csv(PREDS_PATH, index=False)
    return new_preds, power_rows, mp_health

def build_diagnostics_section(df_v2, health):
    out = [
        "",
        "<details>",
        "<summary>🛠️ Diagnostics, Market Audit & Splits</summary>",
        "",
        "**System Health**",
        f"- MoneyPuck: `{health['mp_active']}/32` live · max date `{health['mp_max_date']}` · stale: `{health['stale_teams'] if health['stale_teams'] else 'None'}`",
        f"- Goalie Season Key: `{health['season_year']}` · B2B Source: `{'NHL API' if health['b2b_api_ok'] else 'MP fallback'}` · ESPN Inj Feed: `{'OK' if health['inj_ok'] else 'FAIL'}` (`{health['inj_teams']}` teams w/ stars out)",
        f"- Today Matched: Goalies `{health['dfo_matched']}/{health['games_today']}` · ESPN Odds `{health['espn_matched']}/{health['games_today']}`"
    ]

    if os.path.exists(PREDS_PATH) and not df_v2.empty:
        df_p = pd.read_csv(PREDS_PATH)
        p_cols = [c for c in ['game_id', 'espn_cell', 'edge_vs_mkt', 'in_net', 'away_is_backup', 'home_is_backup', 'pick_injuries', 'opp_injuries'] if c in df_p.columns]
        merged = df_v2.copy()
        merged['game_id'] = merged['game_id'].astype(int)
        df_p_sub = df_p[p_cols].drop_duplicates(subset=['game_id'], keep='last').copy()
        df_p_sub['game_id'] = df_p_sub['game_id'].astype(int)
        merged = merged.merge(df_p_sub, on='game_id', how='left')

        # Model vs ESPN Market Audit
        if 'edge_vs_mkt' in merged.columns and 'espn_cell' in merged.columns:
            m_df = merged.dropna(subset=['edge_vs_mkt']).copy()
            if not m_df.empty:
                m_df['mkt_prob'] = (m_df['winner_prob'] - m_df['edge_vs_mkt']).clip(0.01, 0.99)
                m_df['mkt_brier'] = (m_df['mkt_prob'] - m_df['correct']) ** 2
                m_df['ml_num'] = m_df['espn_cell'].map(parse_espn_ml_cell)
                m_df['pnl_1u'] = m_df.apply(lambda r: unit_pnl(r['ml_num'], int(r['correct']) == 1) if pd.notna(r['ml_num']) else np.nan, axis=1)

                out.extend([
                    "",
                    f"**Model vs. ESPN Market** *(n={len(m_df)} matched · Model Brier `{m_df['brier'].mean():.5f}` vs ESPN `{m_df['mkt_brier'].mean():.5f}`)*",
                    "",
                    "| Bucket | Record | Win % | Flat 1u ROI |",
                    "| :--- | :---: | :---: | :---: |"
                ])
                for lbl, cond in [
                    ("All Matched", m_df['edge_vs_mkt'].notna()),
                    ("Edge >= 0%", m_df['edge_vs_mkt'] >= 0.0),
                    ("Edge >= +3%", m_df['edge_vs_mkt'] >= 0.03),
                    ("Edge >= +5%", m_df['edge_vs_mkt'] >= 0.05),
                    ("Edge < 0%", m_df['edge_vs_mkt'] < 0.0)
                ]:
                    sub = m_df[cond]
                    if not sub.empty:
                        sw = int(sub['correct'].sum())
                        psub = sub.dropna(subset=['pnl_1u'])
                        roi_s = f"{psub['pnl_1u'].mean():+.1%}" if not psub.empty else "-"
                        out.append(f"| {lbl} | {sw}-{len(sub)-sw} | {sw/len(sub):.1%} | `{roi_s}` |")

        # Alert Impact (Backup & Star Injury Tracking)
        alert_rows = []
        if 'in_net' in merged.columns:
            g_df = merged[merged['in_net'].notna() & (merged['in_net'].astype(str) != 'TBD @ TBD')].copy()
            if not g_df.empty and 'home_is_backup' in g_df.columns and 'away_is_backup' in g_df.columns:
                g_df['pick_bu'] = np.where(g_df['predicted_winner'] == g_df['home'], g_df['home_is_backup'].fillna(0), g_df['away_is_backup'].fillna(0))
                g_df['opp_bu'] = np.where(g_df['predicted_winner'] == g_df['home'], g_df['away_is_backup'].fillna(0), g_df['home_is_backup'].fillna(0))
                for lbl, sub in [
                    ("Both Starters", g_df[(g_df['pick_bu'] == 0) & (g_df['opp_bu'] == 0)]),
                    ("🚨 Pick Backup", g_df[g_df['pick_bu'] == 1]),
                    ("🎯 Opp Backup", g_df[g_df['opp_bu'] == 1])
                ]:
                    if not sub.empty:
                        sw = int(sub['correct'].sum())
                        alert_rows.append(f"| {lbl} | {sw}-{len(sub)-sw} | {sw/len(sub):.1%} |")

        if 'pick_injuries' in merged.columns and 'opp_injuries' in merged.columns:
            i_df = merged[merged['pick_injuries'].notna()].copy()
            if not i_df.empty:
                i_df['p_inj_n'] = i_df['pick_injuries'].map(safe_json_len)
                i_df['o_inj_n'] = i_df['opp_injuries'].map(safe_json_len)
                for lbl, sub in [
                    ("🚑 Pick Star Out", i_df[i_df['p_inj_n'] > 0]),
                    ("🎯 Opp Star Out", i_df[i_df['o_inj_n'] > 0])
                ]:
                    if not sub.empty:
                        sw = int(sub['correct'].sum())
                        alert_rows.append(f"| {lbl} | {sw}-{len(sub)-sw} | {sw/len(sub):.1%} |")

        if alert_rows:
            out.extend(["", "| Alert Tag | Record | Win % |", "| :--- | :---: | :---: |", *alert_rows])

    # Calibration Tiers
    if not df_v2.empty:
        out.extend(["", "| Tier | Record | Actual % | Model % | Diff |", "| :--- | :---: | :---: | :---: | :---: |"])
        for tier in ["50-55%", "55-60%", "60-65%", "65%+"]:
            sub = df_v2[df_v2['confidence_tier'] == tier]
            if not sub.empty:
                tw = int(sub['correct'].sum())
                actual, exp = tw / len(sub), float(sub['winner_prob'].mean())
                out.append(f"| {TIER_BADGES[tier]} | {tw}-{len(sub)-tw} | {actual:.1%} | {exp:.1%} | `{actual-exp:+.1%}` |")

        df_v2 = df_v2.copy()
        df_v2['month'] = df_v2['date'].astype(str).str[:7]
        out.extend(["", "| Month | Record | Win % | Brier |", "| :--- | :---: | :---: | :---: |"])
        for m, grp in df_v2.groupby('month'):
            mw = int(grp['correct'].sum())
            out.append(f"| {m} | {mw}-{len(grp)-mw} | {mw/len(grp):.1%} | `{float(grp['brier'].mean()):.5f}` |")

        t_stats = [(tm, int(g['correct'].sum()), len(g) - int(g['correct'].sum()), g['correct'].mean()) for tm, g in df_v2.groupby('predicted_winner') if len(g) >= 3]
        if t_stats:
            t_stats.sort(key=lambda x: (-x[3], -x[1], x[2]))
            best_t = [t for t in t_stats if t[3] >= 0.50][:3]
            best_n = {t[0] for t in best_t}
            worst_t = [t for t in sorted(t_stats, key=lambda x: (x[3], -x[2], x[1])) if t[0] not in best_n and t[3] < 0.50][:3]
            if best_t or worst_t:
                out.extend(["", "| Group | Team | Record | Win % |", "| :--- | :---: | :---: | :---: |"])
                for tm, tw, tl, pct in best_t: out.append(f"| 🟢 Best | **{tm}** | {tw}-{tl} | {pct:.1%} |")
                for tm, tw, tl, pct in worst_t: out.append(f"| 🔴 Cold | {tm} | {tw}-{tl} | {pct:.1%} |")

    out.extend(["", "</details>"])
    return out

def render_readme(today_str, today_date_obj, now_ct_str, todays_preds, power_rows, health):
    dot = "🟢" if (health['mp_active'] == 32 and not health['stale_teams'] and health['b2b_api_ok']) else "🔴"
    lines = [
        "# 🏒 NHL Predictor (v2)",
        "",
        f"**Updated:** {now_ct_str} · **Health:** {dot} `{health['mp_active']}/32` · Odds `{health['espn_matched']}/{health['games_today']}` · Goalies `{health['dfo_matched']}/{health['games_today']}`",
        "",
        f"## 🎯 Today's Slate ({today_str})",
        ""
    ]

    if todays_preds:
        sorted_preds = sorted(todays_preds, key=lambda x: x['winner_prob'], reverse=True)
        top_pick = sorted_preds[0]
        top_fair = prob_to_fair_odds(top_pick['winner_prob'])
        if top_pick.get('is_underdog') == 1:
            lines.append(f"⭐🐶 **Top Pick & Dog:** **{top_pick['predicted_winner']}** (`{top_pick['winner_prob']:.1%}` · Fair `{top_fair}`)")
        else:
            lines.append(f"⭐ **Top Pick:** **{top_pick['predicted_winner']}** (`{top_pick['winner_prob']:.1%}` · Fair `{top_fair}`)")
            dogs_today = [p for p in sorted_preds if p.get('is_underdog') == 1]
            if dogs_today:
                td = dogs_today[0]
                lines.append(f"🐶 **Top Dog:** **{td['predicted_winner']}** (`{td['winner_prob']:.1%}` · Fair `{prob_to_fair_odds(td['winner_prob'])}`)")

        lines.extend(["", "| Game | Pick | Model | ESPN | Edge |", "| :--- | :---: | :---: | :---: | :---: |"])
        for p in sorted_preds:
            icon = TIER_BADGES.get(p['confidence_tier'], "🪙").split()[0]
            road_t = " ✈️" if p['predicted_winner'] == p['away'] else ""
            dog_t = " 🐶" if p.get('is_underdog') == 1 else ""
            lines.append(f"| {p['away']}@{p['home']} {p.get('start_ct', '-')} | {icon} **{p['predicted_winner']}**{dog_t}{road_t} | {p['winner_prob']:.1%} (`{prob_to_fair_odds(p['winner_prob'])}`) | {p.get('espn_cell', '-')} | `{p.get('edge_cell', '-')}` |")

        lines.extend(["", "### 🥅 Goalies & Alerts"])
        for p in sorted_preds:
            lines.append(f"- **{p['predicted_winner']}** *({p['away']}@{p['home']})* — {build_compact_notes(p)}")
    else:
        lines.append(f"*No NHL games scheduled for {today_str}.*")

    df_s = pd.read_csv(SETTLE_PATH) if os.path.exists(SETTLE_PATH) else pd.DataFrame()
    if not df_s.empty:
        df_s['model_version'] = df_s['model_version'].fillna("v1") if 'model_version' in df_s.columns else "v1"
        df_v2 = df_s[df_s['model_version'] == "v2"].sort_values(['date', 'game_id']).reset_index(drop=True)
    else:
        df_v2 = pd.DataFrame()

    lines.extend(["", "## 📊 v2 Record", ""])
    if not df_v2.empty:
        total_g, wins = len(df_v2), int(df_v2['correct'].sum())
        brier = float(df_v2['brier'].mean())
        seq = df_v2['correct'].tolist()
        lv = seq[-1]
        sc = 0
        for val in reversed(seq):
            if val == lv: sc += 1
            else: break
        streak = f"{'🔥 W' if lv == 1 else '❄️ L'}{sc}"

        yest_str = (today_date_obj - timedelta(days=1)).strftime("%Y-%m-%d")
        last_date = str(df_v2['date'].iloc[-1])
        sub_last = df_v2[df_v2['date'].astype(str) == last_date]
        lw, ll_c = int(sub_last['correct'].sum()), len(sub_last) - int(sub_last['correct'].sum())
        s_lbl = "Yesterday" if last_date == yest_str else "Last Slate"

        sub_7d = df_v2[df_v2['date'] >= (today_date_obj - timedelta(days=7)).strftime("%Y-%m-%d")]
        w7, l7 = int(sub_7d['correct'].sum()), len(sub_7d) - int(sub_7d['correct'].sum())

        hi = df_v2[df_v2['winner_prob'] >= 0.60]
        hw_i, hl_i = int(hi['correct'].sum()), len(hi) - int(hi['correct'].sum())

        dogs = df_v2[df_v2['is_underdog'] == 1] if 'is_underdog' in df_v2.columns else pd.DataFrame()
        favs = df_v2[df_v2['is_underdog'] == 0] if 'is_underdog' in df_v2.columns else pd.DataFrame()
        hm = df_v2[df_v2['predicted_winner'] == df_v2['home']]
        aw = df_v2[df_v2['predicted_winner'] == df_v2['away']]

        lines.extend([
            "| Category | Record | Win % |",
            "| :--- | :---: | :---: |",
            f"| **Overall** | **{wins}-{total_g-wins}** | **{wins/total_g:.1%}** |",
            f"| {s_lbl} (`{last_date}`) | {lw}-{ll_c} | {lw/len(sub_last):.1%} |",
            f"| Last 7 Days | {w7}-{l7} | {w7/len(sub_7d):.1%} |" if len(sub_7d) > 0 else "| Last 7 Days | 0-0 | - |",
            f"| High Conf (`60%+`) | {hw_i}-{hl_i} | {hw_i/len(hi):.1%} |" if len(hi) > 0 else "| High Conf (`60%+`) | 0-0 | - |",
            f"| Better Rec (`👑`) | {int(favs['correct'].sum())}-{len(favs)-int(favs['correct'].sum())} | {favs['correct'].mean():.1%} |" if not favs.empty else "| Better Rec (`👑`) | 0-0 | - |",
            f"| Worse Rec (`🐶`) | {int(dogs['correct'].sum())}-{len(dogs)-int(dogs['correct'].sum())} | {dogs['correct'].mean():.1%} |" if not dogs.empty else "| Worse Rec (`🐶`) | 0-0 | - |",
            f"| Home (`🏠`) / Road (`✈️`) | {int(hm['correct'].sum())}-{len(hm)-int(hm['correct'].sum())} / {int(aw['correct'].sum())}-{len(aw)-int(aw['correct'].sum())} | {hm['correct'].mean():.0%} / {aw['correct'].mean():.0%} |",
            "",
            f"*Streak: {streak} · Brier: `{brier:.5f}` (`{(0.25-brier)/0.25:+.1%}` vs 50/50)*",
            "",
            "<details>",
            f"<summary>📝 {s_lbl} Results ({last_date} · {lw}-{ll_c})</summary>",
            "",
            "| Final | Pick | Prob | Result |",
            "| :--- | :---: | :---: | :---: |"
        ])
        for _, r in sub_last.iloc[::-1].iterrows():
            dog_b = " 🐶" if ('is_underdog' in r and pd.notna(r['is_underdog']) and int(r['is_underdog']) == 1) else ""
            lines.append(f"| {r['away']} {int(r['away_score'])}-{r['home']} {int(r['home_score'])} | **{r['predicted_winner']}**{dog_b} | {float(r['winner_prob']):.1%} | {'✅ WIN' if int(r['correct']) == 1 else '❌ LOSS'} |")
        lines.extend(["", "</details>"])
    else:
        lines.append("*0-0 (Pending first v2 graded slate).*")

    lines.extend(build_diagnostics_section(df_v2, health))

    if power_rows:
        lines.extend([
            "",
            "<details>",
            "<summary>🏆 Power Index & Watchlist (32 Teams)</summary>",
            "",
            "| Model | Team | Power % | 5v5 | GSAx | NHL |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |"
        ])
        for r in power_rows:
            rc = f"#{r['model_rank']} {r['move_str']}" if r['move_str'] != "-" else f"#{r['model_rank']}"
            lines.append(f"| {rc} | **{r['team']}** | {r['power_pct']:.1%} | {r['xgf_pct']:.1%} | {r['gsax']:+.2f} | {r['nhl_rank']} |")
        rw = [r for r in power_rows if r['nhl_rank_num'] > 0]
        und = sorted([r for r in rw if r['rank_diff'] > 0], key=lambda x: x['rank_diff'], reverse=True)[:3]
        ovr = sorted([r for r in rw if r['rank_diff'] < 0], key=lambda x: x['rank_diff'])[:3]
        if und or ovr:
            lines.extend(["", "| Signal | Team | Model vs NHL | Gap |", "| :--- | :---: | :---: | :---: |"])
            for r in und: lines.append(f"| 📈 Underrated | **{r['team']}** | #{r['model_rank']} vs {r['nhl_rank']} | `+{r['rank_diff']}` |")
            for r in ovr: lines.append(f"| 📉 Overrated | {r['team']} | #{r['model_rank']} vs {r['nhl_rank']} | `{r['rank_diff']}` |")
        lines.extend(["", "</details>"])

    lines.extend([
        "",
        "---",
        "*Full history: [winner_settlements.csv](data/winner_settlements.csv) · Holdout (2023–2026, n=4,550): 58.24% Acc, 0.23850 Brier.*"
    ])

    with open("README.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

def run():
    os.makedirs("data", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    tz_et, tz_ct = pytz.timezone("US/Eastern"), pytz.timezone("US/Central")
    now_et, now_ct = datetime.now(tz_et), datetime.now(tz_ct)
    today_str = now_et.strftime("%Y-%m-%d")
    now_ct_str = now_ct.strftime("%Y-%m-%d ") + now_ct.strftime("%I:%M %p").lstrip("0") + " CT"

    print(f"--- RUNNING V2 WINNER ENGINE FOR {today_str} ---")
    settled_cnt = settle_past_games(today_str)
    standings = fetch_standings(today_str)
    b2b_teams, b2b_api_ok = fetch_yesterday_b2b_teams(now_et.date())
    team_starters, season_year = fetch_team_starters(now_et.date())
    dfo_goalies = fetch_dailyfaceoff_goalies(team_starters)
    espn_odds = fetch_espn_odds(today_str)
    star_skaters = fetch_star_skaters(now_et.date())
    star_injuries, inj_ok = fetch_espn_injuries(star_skaters)

    todays_preds, power_rows, mp_health = predict_today(
        today_str, now_et.date(), standings, dfo_goalies,
        b2b_teams, b2b_api_ok, espn_odds, star_injuries
    )

    health = {
        **mp_health,
        "season_year": season_year,
        "b2b_api_ok": b2b_api_ok,
        "inj_ok": inj_ok,
        "inj_teams": len(star_injuries),
        "games_today": len(todays_preds),
        "dfo_matched": sum(1 for p in todays_preds if p.get("in_net", "TBD @ TBD") != "TBD @ TBD"),
        "espn_matched": sum(1 for p in todays_preds if p.get("espn_cell", "-") != "-")
    }

    render_readme(today_str, now_et.date(), now_ct_str, todays_preds, power_rows, health)

    with open("docs/STATE.md", "w") as f:
        f.write(
            f"# STATE\nPhase: v2 Live (Clean README + Diagnostics Drawer)\n"
            f"Last Run: {now_ct_str}\n"
            f"Status: Settled {settled_cnt} past games, predicted {len(todays_preds)} games, Health {health['mp_active']}/32.\n"
        )
    print("--- V2 WINNER ENGINE COMPLETE ---")

if __name__ == "__main__":
    try:
        run()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
