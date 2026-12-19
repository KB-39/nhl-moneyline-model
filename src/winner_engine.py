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
# PATCH: Canonicalizes MoneyPuck renamed team codes (NJD/TBL/SJS/LAK -> N.J/T.B/S.J/L.A) + staleness alarm.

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
            events = r.json().get("events", [])
            for ev in events:
                comp = (ev.get("competitions") or [{}])[0]
                comps = comp.get("competitors", [])
                h_abbr = a_abbr = None
                for c in comps:
                    raw_a = c.get("team", {}).get("abbreviation", "")
                    mp_a = ESPN_TO_MP.get(raw_a, NHL_TO_MP.get(raw_a, raw_a))
                    if c.get("homeAway") == "home":
                        h_abbr = mp_a
                    else:
                        a_abbr = mp_a

                if not h_abbr or not a_abbr:
                    continue

                odds_list = comp.get("odds", [])
                away_probs, home_probs = [], []
                away_mls, home_mls = [], []
                for odd in odds_list:
                    ao = _extract_side_ml(odd, "away")
                    ho = _extract_side_ml(odd, "home")
                    pa = american_to_implied(ao)
                    ph = american_to_implied(ho)
                    if pa is not None and ph is not None:
                        away_probs.append(pa)
                        home_probs.append(ph)
                        away_mls.append(ao)
                        home_mls.append(ho)

                if away_probs:
                    pa_med = float(np.median(away_probs))
                    ph_med = float(np.median(home_probs))
                    p_sum = pa_med + ph_med
                    h_fair = ph_med / p_sum if p_sum > 0 else 0.5
                    a_fair = pa_med / p_sum if p_sum > 0 else 0.5

                    ho_med = float(np.median(home_mls))
                    ao_med = float(np.median(away_mls))

                    odds_map[(a_abbr, h_abbr)] = {
                        "home_ml": f"{int(ho_med):+d}",
                        "away_ml": f"{int(ao_med):+d}",
                        "home_mkt_prob": round(h_fair, 4),
                        "away_mkt_prob": round(a_fair, 4)
                    }
    except Exception as e:
        print(f"WARNING: ESPN Odds fetch failed ({e}). Proceeding without live market odds.")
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
                off_hrs = max(0.1, (float(row['games_played']) * 1.0) - on_hrs)
                on_diff = float(row['OnIce_F_xGoals']) - float(row['OnIce_A_xGoals'])
                off_diff = float(row['OffIce_F_xGoals']) - float(row['OffIce_A_xGoals'])

                on_off_xgd60 = (on_diff / max(on_hrs, 0.1)) - (off_diff / off_hrs)
                imp_game = on_off_xgd60 * (float(row['mins_pg']) / 60.0)
                net_xgd = float(np.clip(imp_game, -0.60, 0.60))

                stars.setdefault(tm_mp, {})[norm_n] = {
                    "display_name": row['name'],
                    "pos": str(row['position']),
                    "toi_pg": round(row['mins_pg'], 1),
                    "net_xgd": round(net_xgd, 2)
                }
    except Exception as e:
        print(f"WARNING: MoneyPuck skaters fetch failed ({e}). Proceeding without skater metrics.")
    return stars

def fetch_espn_injuries(star_skaters):
    url = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries"
    team_injuries = {}
    try:
        r = requests.get(url, headers={"User-Agent": BROWSER_HEADERS["User-Agent"]}, timeout=15)
        if r.status_code == 200:
            for t_item in r.json().get("injuries", []):
                t_norm = normalize_name(t_item.get("displayName", ""))
                matched_tm = DISPLAY_NAME_TO_MP.get(t_norm)
                if not matched_tm:
                    for full_k, mp_v in DISPLAY_NAME_TO_MP.items():
                        if full_k in t_norm:
                            matched_tm = mp_v
                            break
                if not matched_tm:
                    continue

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
                                        matched_star = sdata
                                        break

                        if matched_star and matched_star['display_name'] not in seen_names:
                            seen_names.add(matched_star['display_name'])
                            team_injuries.setdefault(matched_tm, []).append({
                                "name": matched_star['display_name'],
                                "pos": matched_star['pos'],
                                "net_xgd": matched_star['net_xgd']
                            })
    except Exception as e:
        print(f"WARNING: ESPN Injuries fetch failed ({e}). Proceeding without injury tags.")
    return team_injuries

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
            # Fix: canonicalize NJD/TBL/SJS/LAK -> N.J/T.B/S.J/L.A so backup tags match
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
    if "confirm" in st: st_icon = "✅"
    elif any(k in st for k in ["project", "expect", "likely"]): st_icon = "⏳"
    elif "unconfirm" in st: st_icon = "❓"
    else: st_icon = ""

    is_backup = False
    t_info = team_starters.get(team_abbr)
    if t_info and t_info.get("ranks"):
        ranks = t_info["ranks"]
        rank = ranks.get(clean_full, ranks.get(clean_last, 99))
        if rank > 1: is_backup = True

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
                    if not home_mp or not away_mp: continue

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
        print(f"WARNING: Standings fetch failed ({e}). Continuing without underdog tags.")
    return standings

def format_inj_names(inj_list):
    if not inj_list:
        return ""
    lasts = []
    for item in inj_list:
        parts = str(item.get("name", "")).strip().split()
        lasts.append(parts[-1] if parts else str(item.get("name", "")))
    return ", ".join(lasts)

def build_compact_notes(p, include_goalies=True):
    pick = p['predicted_winner']
    pick_is_home = (pick == p['home'])
    opp = p['away'] if pick_is_home else p['home']

    pick_xg = p['home_xg_ratio'] if pick_is_home else p['away_xg_ratio']
    opp_xg = p['away_xg_ratio'] if pick_is_home else p['home_xg_ratio']
    pick_gs = p['home_gsax'] if pick_is_home else p['away_gsax']
    opp_gs = p['away_gsax'] if pick_is_home else p['home_gsax']
    pick_b2b = p['home_b2b'] if pick_is_home else p['away_b2b']
    opp_b2b = p['away_b2b'] if pick_is_home else p['home_b2b']
    pick_is_bu = p.get('home_is_backup', 0) if pick_is_home else p.get('away_is_backup', 0)
    opp_is_bu = p.get('away_is_backup', 0) if pick_is_home else p.get('home_is_backup', 0)

    parts = []
    if include_goalies:
        in_net = p.get('in_net', 'TBD @ TBD')
        if in_net != 'TBD @ TBD':
            parts.append(f"🥅 `{in_net}`")

    pick_inj_str = format_inj_names(p.get('pick_injuries', []))
    opp_inj_str = format_inj_names(p.get('opp_injuries', []))
    inj_bits = []
    if pick_inj_str:
        inj_bits.append(f"{pick} Out: *{pick_inj_str}*")
    if opp_inj_str:
        inj_bits.append(f"{opp} Out: *{opp_inj_str}*")
    if inj_bits:
        parts.append("🚑 " + " | ".join(inj_bits))

    if pick_is_bu == 1 and opp_is_bu == 1:
        parts.append("🚨 Both Backups")
    elif pick_is_bu == 1:
        parts.append(f"🚨 {pick} Backup")
    elif opp_is_bu == 1:
        parts.append(f"🎯 {opp} Backup")

    edge_val = p.get('edge_vs_mkt')
    if edge_val is not None and abs(edge_val) >= 0.10:
        parts.append(f"⚠️ Mkt Gap {edge_val:+.1%}")

    if opp_b2b == 1 and pick_b2b == 0:
        parts.append("🔋 Rest")
    elif pick_b2b == 1 and opp_b2b == 1:
        parts.append("😴 Both B2B")
    elif pick_b2b == 1:
        parts.append(f"⚠️ {pick} B2B")

    if (pick_xg - opp_xg) >= 0.025:
        parts.append(f"5v5 `+{(pick_xg - opp_xg):.1%}`")
    if (pick_gs - opp_gs) >= 0.25:
        parts.append(f"GSAx `+{(pick_gs - opp_gs):.2f}`")

    if not parts:
        parts.append("🏠 Home Ice" if pick_is_home else "⚖️ Even")
    return " · ".join(parts)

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
            if gid not in score_map: continue

            hs = score_map[gid]['home_score']
            aws = score_map[gid]['away_score']
            home_win = 1 if hs > aws else 0
            actual_winner = row['home'] if home_win == 1 else row['away']
            correct = 1 if row['predicted_winner'] == actual_winner else 0
            brier = (float(row['home_win_prob']) - home_win) ** 2
            is_dog = int(row['is_underdog']) if ('is_underdog' in row and pd.notna(row['is_underdog'])) else np.nan
            m_ver = str(row['model_version']) if ('model_version' in row and pd.notna(row['model_version'])) else "v1"

            new_rows.append({
                "date": date_str, "game_id": gid, "away": row['away'], "home": row['home'],
                "away_score": aws, "home_score": hs, "home_win": home_win,
                "home_win_prob": float(row['home_win_prob']),
                "predicted_winner": row['predicted_winner'],
                "winner_prob": float(row['winner_prob']),
                "confidence_tier": row['confidence_tier'],
                "is_underdog": is_dog, "correct": correct,
                "brier": round(brier, 5), "model_version": m_ver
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

    # Fix: stitch MoneyPuck renamed team codes (NJD/TBL/SJS/LAK) into canonical timeline (N.J/T.B/S.J/L.A)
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

        # Staleness alarm for active teams (R7)
        if team in set(NHL_TO_MP.values()) and last_gdate is not None:
            last_dt = datetime.strptime(str(last_gdate), "%Y%m%d").date()
            if (today_date_obj - last_dt).days > 25:
                print(f"WARNING: STALE TEAM DATA -> {team} last_gdate={last_gdate}")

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
        if not tf: continue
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
            "team": team, "power_pct": power_pct, "xgf_pct": tf['xgf_adj'],
            "gsax": tf['gsax'], "nhl_rank_num": nhl_rank_num, "nhl_rank": nhl_rank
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
            if delta > 0: r['move_str'] = f"▲+{delta}"
            elif delta < 0: r['move_str'] = f"▼{delta}"
            else: r['move_str'] = "•"
        else:
            r['move_str'] = "-"
    return rows

def predict_today(today_str, today_date_obj, standings, dfo_goalies, b2b_teams, b2b_api_ok, espn_odds, star_injuries):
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

        mkt_info = espn_odds.get((away_mp, home_mp), {})
        if mkt_info:
            pick_is_home = (pred_winner == home_mp)
            pick_mkt_prob = mkt_info['home_mkt_prob'] if pick_is_home else mkt_info['away_mkt_prob']
            pick_espn_ml = mkt_info['home_ml'] if pick_is_home else mkt_info['away_ml']
            edge_vs_mkt = round(winner_prob - pick_mkt_prob, 4)
            espn_cell = f"{pick_espn_ml} ({pick_mkt_prob:.0%})"
            edge_cell = f"{edge_vs_mkt:+.1%}"
        elif gid in prev_odds_map:
            espn_cell = prev_odds_map[gid]['espn_cell']
            edge_cell = prev_odds_map[gid]['edge_cell']
            edge_vs_mkt = prev_odds_map[gid]['edge_vs_mkt']
        else:
            edge_vs_mkt = None
            espn_cell = "-"
            edge_cell = "-"

        pick_inj = star_injuries.get(pred_winner, [])
        opp_inj = star_injuries.get(opp_team, [])

        new_preds.append({
            "date": today_str, "game_id": gid, "start_ct": start_ct,
            "away": away_mp, "home": home_mp,
            "away_xg_ratio": round(af['xgf_adj'], 4), "home_xg_ratio": round(hf['xgf_adj'], 4),
            "away_gsax": round(af['gsax'], 4), "home_gsax": round(hf['gsax'], 4),
            "away_fin": round(af['fin'], 4), "home_fin": round(hf['fin'], 4),
            "away_b2b": af['b2b'], "home_b2b": hf['b2b'],
            "home_win_prob": round(home_prob, 4), "away_win_prob": round(away_prob, 4),
            "predicted_winner": pred_winner, "winner_prob": round(winner_prob, 4),
            "confidence_tier": tier, "is_underdog": is_underdog,
            "pick_rank": pick_rank, "opp_rank": opp_rank,
            "in_net": in_net_display, "away_goalie": away_g_display, "home_goalie": home_g_display,
            "away_is_backup": away_is_bu, "home_is_backup": home_is_bu,
            "espn_cell": espn_cell, "edge_cell": edge_cell, "edge_vs_mkt": edge_vs_mkt,
            "pick_injuries": pick_inj, "opp_injuries": opp_inj,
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

    df_export = df_final.copy()
    for col in ['pick_injuries', 'opp_injuries']:
        if col in df_export.columns:
            df_export[col] = df_export[col].map(lambda x: json.dumps(x) if isinstance(x, list) else x)
    df_export.to_csv(PREDS_PATH, index=False)
    print(f"-> Saved {len(new_preds)} v2 predictions for {today_str}.")
    return new_preds, power_rows

def render_readme(today_str, today_date_obj, now_ct_str, todays_preds, power_rows):
    lines = [
        "# 🏒 NHL Predictor (v2)",
        "",
        f"**Updated:** {now_ct_str} · *HL=35 Decayed + Goalies, Injuries & ESPN Odds*",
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

        lines.append("")
        lines.append("| Game | Pick | Model | ESPN | Edge |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for p in sorted_preds:
            badge_icon = TIER_BADGES.get(p['confidence_tier'], "🪙").split()[0]
            road_tag = " ✈️" if p['predicted_winner'] == p['away'] else ""
            dog_tag = " 🐶" if p.get('is_underdog') == 1 else ""
            fair_line = prob_to_fair_odds(p['winner_prob'])
            espn_s = p.get('espn_cell', '-')
            edge_s = p.get('edge_cell', '-')
            lines.append(
                f"| {p['away']}@{p['home']} {p.get('start_ct', '-')} | {badge_icon} **{p['predicted_winner']}**{dog_tag}{road_tag} | {p['winner_prob']:.1%} (`{fair_line}`) | {espn_s} | `{edge_s}` |"
            )

        lines.extend(["", "### 🥅 Goalies & Alerts"])
        for p in sorted_preds:
            lines.append(f"- **{p['predicted_winner']}** *({p['away']}@{p['home']})* — {build_compact_notes(p)}")

        lines.extend(["", "*Legend: `🔥65%+` `🟢60-65%` `🟡55-60%` `🪙50-55%` · `🚨` Backup · `✅` Confirmed · `⏳` Projected · `🚑` Star Out · `🐶` Dog · `✈️` Road*"])
    else:
        lines.append(f"*No NHL games scheduled for {today_str}.*")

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

    lines.extend(["", "## 📊 v2 Live Record", ""])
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
            if val == last_val: streak_cnt += 1
            else: break
        streak_str = f"{'🔥' if last_val == 1 else '❄️'} {'W' if last_val == 1 else 'L'}{streak_cnt}"

        yesterday_str = (today_date_obj - timedelta(days=1)).strftime("%Y-%m-%d")
        last_slate_date = str(df_v2['date'].iloc[-1])
        sub_last = df_v2[df_v2['date'].astype(str) == last_slate_date]
        lw = int(sub_last['correct'].sum())
        ll_cnt = len(sub_last) - lw
        l_acc = f"{lw/len(sub_last):.1%}" if len(sub_last) > 0 else "-"
        slate_label = "Yesterday" if last_slate_date == yesterday_str else "Last Slate"

        cutoff_7d = (today_date_obj - timedelta(days=7)).strftime("%Y-%m-%d")
        sub_7d = df_v2[df_v2['date'] >= cutoff_7d]
        w7 = int(sub_7d['correct'].sum()) if not sub_7d.empty else 0
        l7 = len(sub_7d) - w7
        acc7 = f"{w7/len(sub_7d):.1%}" if not sub_7d.empty else "-"

        hi = df_v2[df_v2['winner_prob'] >= 0.60]
        hi_w = int(hi['correct'].sum()) if not hi.empty else 0
        hi_l = len(hi) - hi_w
        hi_acc = f"{hi_w/len(hi):.1%}" if not hi.empty else "-"

        home_picks = df_v2[df_v2['predicted_winner'] == df_v2['home']]
        away_picks = df_v2[df_v2['predicted_winner'] == df_v2['away']]
        hw = int(home_picks['correct'].sum()) if not home_picks.empty else 0
        hl = len(home_picks) - hw
        h_acc = f"{hw/len(home_picks):.1%}" if not home_picks.empty else "-"
        aw = int(away_picks['correct'].sum()) if not away_picks.empty else 0
        al = len(away_picks) - aw
        a_acc = f"{aw/len(away_picks):.1%}" if not away_picks.empty else "-"

        dogs = df_v2[df_v2['is_underdog'] == 1] if 'is_underdog' in df_v2.columns else pd.DataFrame()
        favs = df_v2[df_v2['is_underdog'] == 0] if 'is_underdog' in df_v2.columns else pd.DataFrame()
        dw = int(dogs['correct'].sum()) if not dogs.empty else 0
        dl = len(dogs) - dw
        d_acc = f"{dw/len(dogs):.1%}" if not dogs.empty else "-"
        fw = int(favs['correct'].sum()) if not favs.empty else 0
        fl = len(favs) - fw
        f_acc = f"{fw/len(favs):.1%}" if not favs.empty else "-"

        lines.append("| Category | Record | Win % |")
        lines.append("| :--- | :---: | :---: |")
        lines.append(f"| **Overall (`v2`)** | **{wins}-{losses}** | **{acc:.1%}** |")
        lines.append(f"| {slate_label} (`{last_slate_date}`) | {lw}-{ll_cnt} | {l_acc} |")
        lines.append(f"| Last 7 Days | {w7}-{l7} | {acc7} |")
        lines.append(f"| High Conf (`60%+`) | {hi_w}-{hi_l} | {hi_acc} |")
        lines.append(f"| Better Standings (`👑`) | {fw}-{fl} | {f_acc} |")
        lines.append(f"| Worse Standings (`🐶`) | {dw}-{dl} | {d_acc} |")
        lines.append(f"| Home Picks (`🏠`) | {hw}-{hl} | {h_acc} |")
        lines.append(f"| Road Picks (`✈️`) | {aw}-{al} | {a_acc} |")
        lines.extend(["", f"*Streak: {streak_str} · Brier: `{brier:.5f}` (`{brier_skill:+.1%}` vs 50/50)*"])

        lines.extend([
            "",
            "<details>",
            f"<summary>📝 {slate_label} Results ({last_slate_date} · {lw}-{ll_cnt})</summary>",
            "",
            "| Final | Pick | Prob | Result |",
            "| :--- | :---: | :---: | :---: |"
        ])
        for _, r in sub_last.iloc[::-1].iterrows():
            res_tag = "✅ WIN" if int(r['correct']) == 1 else "❌ LOSS"
            dog_badge = " 🐶" if ('is_underdog' in r and pd.notna(r['is_underdog']) and int(r['is_underdog']) == 1) else ""
            lines.append(
                f"| {r['away']} {int(r['away_score'])}-{r['home']} {int(r['home_score'])} | **{r['predicted_winner']}**{dog_badge} | {float(r['winner_prob']):.1%} | {res_tag} |"
            )
        lines.extend(["", "</details>"])

        df_v2['month'] = df_v2['date'].astype(str).str[:7]
        team_stats = []
        for tm, grp in df_v2.groupby('predicted_winner'):
            if len(grp) >= 3:
                tw = int(grp['correct'].sum())
                team_stats.append((tm, tw, len(grp) - tw, tw / len(grp)))

        lines.extend([
            "",
            "<details>",
            "<summary>📈 Calibration Tiers, Monthly & Team Splits</summary>",
            "",
            "| Tier | Record | Actual % | Model % | Diff |",
            "| :--- | :---: | :---: | :---: | :---: |"
        ])
        for tier in ["50-55%", "55-60%", "60-65%", "65%+"]:
            label = TIER_BADGES[tier]
            sub = df_v2[df_v2['confidence_tier'] == tier]
            if len(sub) > 0:
                tw = int(sub['correct'].sum())
                actual = tw / len(sub)
                exp_avg = float(sub['winner_prob'].mean())
                lines.append(f"| {label} | {tw}-{len(sub)-tw} | {actual:.1%} | {exp_avg:.1%} | `{actual-exp_avg:+.1%}` |")
            else:
                lines.append(f"| {label} | 0-0 | - | - | - |")

        lines.extend(["", "| Month | Record | Win % | Brier |", "| :--- | :---: | :---: | :---: |"])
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
    else:
        lines.append("*0-0 (v2 tracking starts cleanly with the next NHL slate).*")

    if power_rows:
        lines.extend([
            "",
            "<details>",
            "<summary>🏆 Power Index, Watchlist & All 32 Teams</summary>",
            "",
            "| Model | Team | Power % | Adj 5v5 | GSAx/G | NHL |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |"
        ])
        for r in power_rows:
            rc = f"#{r['model_rank']} {r['move_str']}" if r['move_str'] != "-" else f"#{r['model_rank']}"
            lines.append(f"| {rc} | **{r['team']}** | {r['power_pct']:.1%} | {r['xgf_pct']:.1%} | {r['gsax']:+.2f} | {r['nhl_rank']} |")

        ranked_with_nhl = [r for r in power_rows if r['nhl_rank_num'] > 0]
        if ranked_with_nhl:
            underrated = sorted([r for r in ranked_with_nhl if r['rank_diff'] > 0], key=lambda x: x['rank_diff'], reverse=True)[:3]
            overrated = sorted([r for r in ranked_with_nhl if r['rank_diff'] < 0], key=lambda x: x['rank_diff'])[:3]
            if underrated or overrated:
                lines.extend(["", "| Signal | Team | Model vs NHL | Gap |", "| :--- | :---: | :---: | :---: |"])
                for r in underrated:
                    lines.append(f"| 📈 Underrated | **{r['team']}** | #{r['model_rank']} vs {r['nhl_rank']} | `+{r['rank_diff']}` |")
                for r in overrated:
                    lines.append(f"| 📉 Overrated | {r['team']} | #{r['model_rank']} vs {r['nhl_rank']} | `{r['rank_diff']}` |")
        lines.extend(["", "</details>"])

    if not df_v2.empty and len(df_v2) > len(sub_last):
        lines.extend([
            "",
            "<details>",
            f"<summary>📜 Full v2 Season Log ({len(df_v2)} Games)</summary>",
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
        lines.extend([
            "",
            "<details>",
            f"<summary>📦 v1 Legacy Archive ({v1_w}-{v1_l}, {v1_acc:.1%} · {len(df_v1)} Games)</summary>",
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
        "*v2 Holdout Benchmark (2023–2026, n=4,550): 58.24% Acc, 0.23850 Brier, 0.61416 AUC.*"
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
    espn_odds = fetch_espn_odds(today_str)
    star_skaters = fetch_star_skaters(now_et.date())
    star_injuries = fetch_espn_injuries(star_skaters)

    todays_preds, power_rows = predict_today(
        today_str, now_et.date(), standings, dfo_goalies,
        b2b_teams, b2b_api_ok, espn_odds, star_injuries
    )
    render_readme(today_str, now_et.date(), now_ct_str, todays_preds, power_rows)

    with open("docs/STATE.md", "w") as f:
        f.write(
            f"# STATE\nPhase: v2 Live (MP Team Code Fix Active)\n"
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
