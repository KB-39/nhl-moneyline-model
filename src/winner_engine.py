# src/winner_engine.py
import os
import io
import re
import json
import time
import joblib
import requests
import unicodedata
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
import pytz

# V2 MODEL: HL=35, OffKeep=0.35, C=2.0, Platt=False (12 features, 2016-2025 NHL-API reconciled targets).
# V2.5 LAYERS: ESPN/DK + Kalshi KXNHLGAME + Polymarket US (gateway.polymarket.us) + Paper Quarter-Kelly.

NHL_TO_MP = {
    "ANA": "ANA", "BOS": "BOS", "BUF": "BUF", "CAR": "CAR", "CBJ": "CBJ", "CGY": "CGY",
    "CHI": "CHI", "COL": "COL", "DAL": "DAL", "DET": "DET", "EDM": "EDM", "FLA": "FLA",
    "LAK": "L.A", "MIN": "MIN", "MTL": "MTL", "NJD": "N.J", "NSH": "NSH", "NYI": "NYI",
    "NYR": "NYR", "OTT": "OTT", "PHI": "PHI", "PIT": "PIT", "SJS": "S.J", "SEA": "SEA",
    "STL": "STL", "TBL": "T.B", "TOR": "TOR", "UTA": "UTA", "UTM": "UTA", "VAN": "VAN",
    "VGK": "VGK", "WSH": "WSH", "WPG": "WPG"
}

MP_TO_CANON = {
    "NJD": "N.J", "NJ": "N.J", "TBL": "T.B", "TB": "T.B",
    "SJS": "S.J", "SJ": "S.J", "LAK": "L.A", "LA": "L.A"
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

NICKNAME_TO_MP = {
    "golden knights": "VGK", "maple leafs": "TOR", "blue jackets": "CBJ",
    "red wings": "DET", "hockey club": "UTA", "hurricanes": "CAR",
    "canadiens": "MTL", "avalanche": "COL", "lightning": "T.B",
    "islanders": "NYI", "blackhawks": "CHI", "predators": "NSH",
    "capitals": "WSH", "senators": "OTT", "penguins": "PIT",
    "panthers": "FLA", "canucks": "VAN", "rangers": "NYR",
    "mammoth": "UTA", "coyotes": "UTA", "devils": "N.J",
    "bruins": "BOS", "sabres": "BUF", "flames": "CGY",
    "oilers": "EDM", "sharks": "S.J", "kraken": "SEA",
    "flyers": "PHI", "ducks": "ANA", "blues": "STL",
    "stars": "DAL", "wild": "MIN", "jets": "WPG", "kings": "L.A"
}
SORTED_NICKS = sorted(NICKNAME_TO_MP.keys(), key=len, reverse=True)

TIER_BADGES = {"65%+": "🔥 65%+", "60-65%": "🟢 60-65%", "55-60%": "🟡 55-60%", "50-55%": "🪙 50-55%"}
MAX_PM_SPREAD = 0.08

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
BROWSER_HEADERS = {"User-Agent": UA, "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8", "Cache-Control": "no-cache"}

PREDS_PATH = "data/winner_predictions.csv"
SETTLE_PATH = "data/winner_settlements.csv"
KELLY_PATH = "data/paper_kelly.csv"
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
    if prob >= 0.50: return f"{int(round(-100.0 * prob / (1.0 - prob)))}"
    return f"+{int(round(100.0 * (1.0 - prob) / prob))}"

def american_to_implied(odds):
    if odds is None or (isinstance(odds, float) and pd.isna(odds)): return None
    o = float(odds)
    if o <= -100.0: return abs(o) / (abs(o) + 100.0)
    if o >= 100.0: return 100.0 / (o + 100.0)
    return None

def implied_to_american(prob):
    if prob is None or pd.isna(prob) or prob <= 0.0 or prob >= 1.0:
        return None
    if prob >= 0.50:
        return int(round(-100.0 * prob / (1.0 - prob)))
    return int(round(100.0 * (1.0 - prob) / prob))

def fmt_cents(cost):
    return f"{cost * 100.0:.1f}".rstrip("0").rstrip(".") + "¢"

def quarter_kelly(prob, cost, max_cap=0.03):
    if prob is None or cost is None or pd.isna(prob) or pd.isna(cost) or cost <= 0.01 or cost >= 0.99: return 0.0
    f_star = (prob - cost) / (1.0 - cost)
    if f_star <= 0: return 0.0
    return round(min(max_cap, 0.25 * f_star), 4)

def binary_pnl(units, cost, won):
    if not won: return round(-units, 5)
    return round(units * (1.0 - cost) / cost, 5)

def normalize_name(name):
    if not name: return ""
    return " ".join(unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii").strip().lower().split())

def match_nick(text):
    t = normalize_name(text)
    for nk in SORTED_NICKS:
        if nk in t:
            return NICKNAME_TO_MP[nk]
    return None

def format_sv_pct(sv_raw):
    if sv_raw is None or str(sv_raw).strip() in ["", "None", "nan", "null"]: return ""
    try:
        v = float(sv_raw)
        return f"{v:.3f}".lstrip("0") if v > 0 else ""
    except Exception:
        return ""

def format_start_ct(raw_utc):
    if not raw_utc: return "-"
    try:
        dt = datetime.strptime(raw_utc[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).astimezone(pytz.timezone("US/Central"))
        return dt.strftime("%I:%M%p").lstrip("0").lower().replace(":00", "").replace("am", "a").replace("pm", "p")
    except Exception:
        return "-"

def is_game_pregame(g, now_utc):
    state = str(g.get("gameState", "")).upper()
    if state and state not in ("FUT", "PRE"):
        return False
    raw_utc = g.get("startTimeUTC")
    if raw_utc:
        try:
            start_dt = datetime.strptime(raw_utc[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
            if now_utc >= start_dt:
                return False
        except Exception:
            pass
    return True

def safe_json_len(val):
    if isinstance(val, list): return len(val)
    if isinstance(val, str) and val.startswith("["):
        try: return len(json.loads(val))
        except Exception: return 0
    return 0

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
    if isinstance(val, dict): val = val.get("american")
    parsed = _parse_american_odds(val)
    if parsed is not None: return parsed
    ml_block = (odd_dict.get("moneyline") or {}).get(side) or {}
    for snap in ("close", "open"):
        parsed = _parse_american_odds((ml_block.get(snap) or {}).get("odds"))
        if parsed is not None: return parsed
    return None

def fetch_espn_odds(today_str):
    url = f"https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates={today_str.replace('-', '')}"
    odds_map = {}
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=15)
        if r.status_code == 200:
            for ev in r.json().get("events", []):
                comp = (ev.get("competitions") or [{}])[0]
                h_abbr = a_abbr = None
                for c in comp.get("competitors", []):
                    raw = c.get("team", {}).get("abbreviation", "")
                    mp = ESPN_TO_MP.get(raw, NHL_TO_MP.get(raw, raw))
                    if c.get("homeAway") == "home": h_abbr = mp
                    else: a_abbr = mp
                if not h_abbr or not a_abbr: continue
                ap, hp = [], []
                for odd in comp.get("odds", []):
                    ao, ho = _extract_side_ml(odd, "away"), _extract_side_ml(odd, "home")
                    pa, ph = american_to_implied(ao), american_to_implied(ho)
                    if pa is not None and ph is not None:
                        ap.append(pa); hp.append(ph)
                if ap:
                    pam, phm = float(np.median(ap)), float(np.median(hp))
                    hml_med, aml_med = implied_to_american(phm), implied_to_american(pam)
                    odds_map[(a_abbr, h_abbr)] = {
                        "home_ml": f"{hml_med:+d}" if hml_med is not None else "-",
                        "away_ml": f"{aml_med:+d}" if aml_med is not None else "-",
                        "home_raw_cost": round(phm, 4),
                        "away_raw_cost": round(pam, 4),
                        "home_mkt_prob": round(phm / (pam + phm), 4),
                        "away_mkt_prob": round(pam / (pam + phm), 4)
                    }
        else:
            print(f"WARNING: ESPN Odds HTTP {r.status_code}.")
    except Exception as e:
        print(f"WARNING: ESPN Odds fetch failed ({e}).")
    return odds_map

def fetch_kalshi_odds(today_date_obj):
    date_tag = today_date_obj.strftime("%y%b%d").upper()
    url = "https://api.elections.kalshi.com/trade-api/v2/events?series_ticker=KXNHLGAME&status=open&with_nested_markets=true&limit=200"
    kal_map, spread_rej = {}, 0
    try:
        r = requests.get(url, headers={"User-Agent": UA, "Accept": "application/json"}, timeout=15)
        if r.status_code != 200:
            print(f"WARNING: Kalshi HTTP {r.status_code}.")
            return kal_map
        for ev in r.json().get("events", []):
            etk = str(ev.get("event_ticker", ""))
            if date_tag not in etk:
                continue
            sides = {}
            for m in ev.get("markets", []):
                if m.get("status") not in ("active", "open", None):
                    continue
                raw_tm = str(m.get("ticker", "")).rsplit("-", 1)[-1].upper()
                mp_tm = NHL_TO_MP.get(raw_tm, ESPN_TO_MP.get(raw_tm, raw_tm))
                try:
                    bid = float(m.get("yes_bid_dollars") or 0.0)
                    ask = float(m.get("yes_ask_dollars") or 0.0)
                    vol = float(m.get("volume_fp") or 0.0)
                    if 0.01 <= bid <= ask <= 0.99:
                        if (ask - bid) > MAX_PM_SPREAD:
                            spread_rej += 1
                            continue
                        mid = 0.5 * (bid + ask)
                        t_cost = min(0.995, ask + 0.07 * ask * (1.0 - ask))
                        m_cost = min(0.995, bid + 0.0175 * bid * (1.0 - bid))
                        sides[mp_tm] = {
                            "bid": round(bid, 4), "ask": round(ask, 4), "mid": round(mid, 4),
                            "taker_cost": round(t_cost, 4), "maker_cost": round(m_cost, 4),
                            "vol": int(round(vol))
                        }
                except Exception:
                    continue
            if len(sides) == 2:
                tms = list(sides.keys())
                msum = sides[tms[0]]["mid"] + sides[tms[1]]["mid"]
                if msum > 0:
                    sides[tms[0]]["fair_prob"] = round(sides[tms[0]]["mid"] / msum, 4)
                    sides[tms[1]]["fair_prob"] = round(sides[tms[1]]["mid"] / msum, 4)
                kal_map[frozenset(tms)] = sides
        if not kal_map and spread_rej > 0:
            print(f"WARNING: Kalshi rejected {spread_rej} markets with spread > {MAX_PM_SPREAD:.2f}.")
    except Exception as e:
        print(f"WARNING: Kalshi fetch failed ({e}).")
    return kal_map

def fetch_polymarket_us_odds(today_date_obj):
    # CFTC-regulated Polymarket US: Maker = $0.00 fee; Tier 1 retail Taker = 0.11 * p * (1 - p)
    d_str = today_date_obj.strftime("%Y-%m-%d")
    url = "https://gateway.polymarket.us/v2/leagues/nhl/events"
    pmus_map, spread_rej, bbo_err = {}, 0, 0
    try:
        sess = requests.Session()
        r = sess.get(url, headers={"User-Agent": UA, "Accept": "application/json"}, timeout=15)
        if r.status_code != 200:
            print(f"WARNING: Polymarket US events HTTP {r.status_code} (geo-block/rate-limit if non-US runner).")
            return pmus_map
        for ev in r.json().get("events", []):
            slug_ev = str(ev.get("slug", ""))
            start_t = str(ev.get("startTime", ""))
            if d_str not in slug_ev:
                if start_t:
                    try:
                        dt_et = datetime.strptime(start_t[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).astimezone(pytz.timezone("US/Eastern"))
                        if dt_et.strftime("%Y-%m-%d") != d_str:
                            continue
                    except Exception:
                        continue
                else:
                    continue

            for m in ev.get("markets", []):
                if m.get("closed") or not m.get("active"):
                    continue
                if str(m.get("sportsMarketType", "")) != "hockey_team_full_game_winner" and str(m.get("marketType", "")) != "moneyline":
                    continue
                sides_raw = m.get("marketSides", [])
                if len(sides_raw) != 2:
                    continue

                long_mp = short_mp = None
                for sd in sides_raw:
                    tm_obj = sd.get("team") or {}
                    ab = str(tm_obj.get("abbreviation", "")).upper()
                    mp = ESPN_TO_MP.get(ab, NHL_TO_MP.get(ab, "")) or match_nick(tm_obj.get("name", "") or sd.get("description", ""))
                    if sd.get("long") is True:
                        long_mp = mp
                    else:
                        short_mp = mp

                if not long_mp or not short_mp or long_mp == short_mp:
                    continue

                mslug = m.get("slug")
                if not mslug:
                    continue
                rb = sess.get(f"https://gateway.polymarket.us/v1/markets/{mslug}/bbo", headers={"User-Agent": UA, "Accept": "application/json"}, timeout=10)
                if rb.status_code != 200:
                    bbo_err += 1
                    continue
                md = rb.json().get("marketData", {})
                try:
                    l_bid = float((md.get("bestBid") or {}).get("value") or 0.0)
                    l_ask = float((md.get("bestAsk") or {}).get("value") or 0.0)
                    if not (0.01 <= l_bid <= l_ask <= 0.99):
                        continue
                    if (l_ask - l_bid) > MAX_PM_SPREAD:
                        spread_rej += 1
                        continue
                    l_mid = 0.5 * (l_bid + l_ask)
                    s_bid = max(0.01, round(1.0 - l_ask, 4))
                    s_ask = min(0.99, round(1.0 - l_bid, 4))
                    s_mid = round(1.0 - l_mid, 4)

                    pmus_map[frozenset((long_mp, short_mp))] = {
                        long_mp: {
                            "bid": round(l_bid, 4), "ask": round(l_ask, 4), "mid": round(l_mid, 4),
                            "maker_cost": round(l_bid, 4),
                            "taker_cost": round(min(0.995, l_ask + 0.11 * l_ask * (1.0 - l_ask)), 4)
                        },
                        short_mp: {
                            "bid": round(s_bid, 4), "ask": round(s_ask, 4), "mid": round(s_mid, 4),
                            "maker_cost": round(s_bid, 4),
                            "taker_cost": round(min(0.995, s_ask + 0.11 * s_ask * (1.0 - s_ask)), 4)
                        }
                    }
                    break
                except Exception:
                    continue
        if not pmus_map and (spread_rej > 0 or bbo_err > 0):
            print(f"WARNING: Polymarket US 0 matched (bbo_http_err={bbo_err}, spread_rejected={spread_rej}).")
    except Exception as e:
        print(f"WARNING: Polymarket US fetch failed ({e}).")
    return pmus_map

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
            for _, row in df_s[(df_s['mins_pg'] >= 17.5) & (df_s['games_played'] >= 3)].iterrows():
                tm_raw = str(row['team'])
                tm_mp = NHL_TO_MP.get(tm_raw, MP_TO_CANON.get(tm_raw, tm_raw))
                on_hrs = float(row['icetime']) / 3600.0
                off_hrs = max(0.1, float(row['games_played']) - on_hrs)
                on_off = ((float(row['OnIce_F_xGoals']) - float(row['OnIce_A_xGoals'])) / max(on_hrs, 0.1)) - ((float(row['OffIce_F_xGoals']) - float(row['OffIce_A_xGoals'])) / off_hrs)
                stars.setdefault(tm_mp, {})[normalize_name(row['name'])] = {
                    "display_name": row['name'], "pos": str(row['position']),
                    "net_xgd": round(float(np.clip(on_off * (float(row['mins_pg']) / 60.0), -0.60, 0.60)), 2)
                }
    except Exception as e:
        print(f"WARNING: MoneyPuck skaters fetch failed ({e}).")
    return stars

def fetch_espn_injuries(star_skaters):
    team_injuries, ok = {}, False
    try:
        r = requests.get("https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries", headers={"User-Agent": UA}, timeout=15)
        if r.status_code == 200:
            ok = True
            for t_item in r.json().get("injuries", []):
                t_norm = normalize_name(t_item.get("displayName", ""))
                matched_tm = DISPLAY_NAME_TO_MP.get(t_norm) or next((v for k, v in DISPLAY_NAME_TO_MP.items() if k in t_norm), None)
                if not matched_tm: continue
                tm_stars, seen = star_skaters.get(matched_tm, {}), set()
                for inj in t_item.get("injuries", []):
                    if str(inj.get("status", "")).lower() in ("out", "injured reserve", "suspension"):
                        ath = inj.get("athlete", {})
                        norm_p = normalize_name(ath.get("displayName") or ath.get("shortName"))
                        ms = tm_stars.get(norm_p)
                        if not ms and norm_p:
                            last = norm_p.split()[-1]
                            matches = [sd for sn, sd in tm_stars.items() if sn.split() and sn.split()[-1] == last]
                            if len(matches) == 1:
                                ms = matches[0]
                        if ms and ms['display_name'] not in seen:
                            seen.add(ms['display_name'])
                            team_injuries.setdefault(matched_tm, []).append(ms)
    except Exception as e:
        print(f"WARNING: ESPN Injuries fetch failed ({e}).")
    return team_injuries, ok

def fetch_yesterday_b2b_teams(today_date_obj):
    yest_str = (today_date_obj - timedelta(days=1)).strftime("%Y-%m-%d")
    teams = set()
    try:
        r = requests.get(f"https://api-web.nhle.com/v1/schedule/{yest_str}", headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        if r.status_code == 200:
            for day in r.json().get("gameWeek", []):
                if day.get("date") == yest_str:
                    for g in day.get("games", []):
                        if g.get("gameType") in [2, 3]:
                            for side in ("awayTeam", "homeTeam"):
                                ab = g.get(side, {}).get("abbrev")
                                if ab: teams.add(NHL_TO_MP.get(ab, ab))
                    break
            return teams, True
    except Exception as e:
        print(f"WARNING: B2B NHL schedule fetch failed ({e}).")
    return teams, False

def fetch_team_starters(today_date_obj):
    team_starters = {}
    season_year = today_date_obj.year if today_date_obj.month >= 9 else today_date_obj.year - 1
    try:
        r = requests.get(f"https://moneypuck.com/moneypuck/playerData/seasonSummary/{season_year}/regular/goalies.csv", headers={**BROWSER_HEADERS, "Referer": "https://moneypuck.com/data.htm"}, timeout=15)
        if r.status_code == 200:
            df_g = pd.read_csv(io.StringIO(r.text))
            df_g = df_g[df_g['situation'] == 'all'].copy()
            df_g['team'] = df_g['team'].replace(MP_TO_CANON)
            for team, grp in df_g.groupby('team'):
                ranks = {}
                for idx, (_, row) in enumerate(grp.sort_values('icetime', ascending=False).iterrows(), start=1):
                    fn = normalize_name(row['name'])
                    if not fn: continue
                    ranks.setdefault(fn, idx)
                    ranks.setdefault(fn.split()[-1], idx)
                team_starters[team] = {"ranks": ranks}
    except Exception as e:
        print(f"WARNING: Team starters fetch failed ({e}).")
    return team_starters, season_year

def format_goalie_badge(name, status, sv_raw, team_abbr, team_starters):
    if not name or str(name).strip() in ["", "None", "nan"]: return "TBD", False
    last_name = str(name).strip().split()[-1]
    clean_full, clean_last = normalize_name(name), normalize_name(last_name)
    st = str(status).lower()
    st_icon = "✅" if "confirm" in st else ("⏳" if any(k in st for k in ("project", "expect", "likely")) else ("❓" if "unconfirm" in st else ""))
    is_backup = False
    ranks = (team_starters.get(team_abbr) or {}).get("ranks")
    if ranks and ranks.get(clean_full, ranks.get(clean_last, 99)) > 1:
        is_backup = True
    stat_part = f"{'🚨' if is_backup else ''}{format_sv_pct(sv_raw)}{st_icon}"
    return (f"{last_name} {stat_part}" if stat_part else last_name), is_backup

def fetch_dailyfaceoff_goalies(team_starters):
    goalie_map = {}
    for attempt in range(2):
        try:
            r = requests.get("https://www.dailyfaceoff.com/starting-goalies", headers={"User-Agent": UA, "Cache-Control": "no-cache"}, timeout=15)
            if r.status_code == 200:
                m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, re.DOTALL)
                if m:
                    items = json.loads(m.group(1)).get("props", {}).get("pageProps", {}).get("data", [])
                    for it in items:
                        h_mp = NHL_TO_MP.get(it.get("homeTeamAbbreviation"), it.get("homeTeamAbbreviation"))
                        a_mp = NHL_TO_MP.get(it.get("awayTeamAbbreviation"), it.get("awayTeamAbbreviation"))
                        if not h_mp or not a_mp: continue
                        hd, hbu = format_goalie_badge(it.get("homeGoalieName"), it.get("homeNewsStrengthName", ""), it.get("homeGoalieSavePercentage", ""), h_mp, team_starters)
                        ad, abu = format_goalie_badge(it.get("awayGoalieName"), it.get("awayNewsStrengthName", ""), it.get("awayGoalieSavePercentage", ""), a_mp, team_starters)
                        goalie_map[(a_mp, h_mp)] = {"away_display": ad, "home_display": hd, "away_is_backup": int(abu), "home_is_backup": int(hbu), "display": f"{ad} @ {hd}"}
                    if goalie_map:
                        return goalie_map
        except Exception as e:
            print(f"WARNING: DFO attempt {attempt+1} failed ({e}).")
        time.sleep(1.5)
    return goalie_map

def fetch_standings(today_str):
    standings = {}
    try:
        r = requests.get(f"https://api-web.nhle.com/v1/standings/{today_str}", headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        if r.status_code == 200:
            for row in r.json().get("standings", []):
                mp = NHL_TO_MP.get(row.get("teamAbbrev", {}).get("default", ""), row.get("teamAbbrev", {}).get("default", ""))
                if mp: standings[mp] = {"pts_pct": float(row.get("pointPctg", 0.5)), "rank": int(row.get("leagueSequence", 0))}
    except Exception as e:
        print(f"WARNING: Standings fetch failed ({e}).")
    return standings

def settle_past_games(today_str):
    score_cache = {}
    def get_scores(d_str):
        if d_str not in score_cache:
            r = requests.get(f"https://api-web.nhle.com/v1/score/{d_str}", headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
            r.raise_for_status()
            score_cache[d_str] = {int(g['id']): (int(g['homeTeam']['score']), int(g['awayTeam']['score'])) for g in r.json().get('games', []) if g.get('gameState') in ['FINAL', 'OFF']}
        return score_cache[d_str]

    settled_cnt = 0
    if os.path.exists(PREDS_PATH):
        df_p = pd.read_csv(PREDS_PATH)
        df_s = pd.read_csv(SETTLE_PATH) if os.path.exists(SETTLE_PATH) else pd.DataFrame()
        done_ids = set(pd.to_numeric(df_s['game_id'], errors='coerce').dropna().astype(int).tolist()) if (not df_s.empty and 'game_id' in df_s.columns) else set()
        df_p['gid_int'] = pd.to_numeric(df_p['game_id'], errors='coerce')
        todo = df_p[(df_p['date'].astype(str) < today_str) & (df_p['gid_int'].notna()) & (~df_p['gid_int'].fillna(-1).astype(int).isin(done_ids))]
        new_rows = []
        for d_str, grp in todo.groupby('date'):
            try:
                smap = get_scores(str(d_str))
            except Exception as e:
                print(f"WARNING: Score fetch failed for {d_str} ({e}).")
                continue
            for _, row in grp.iterrows():
                gid = int(row['gid_int'])
                if gid not in smap: continue
                hs, aws = smap[gid]
                hw = 1 if hs > aws else 0
                act = row['home'] if hw == 1 else row['away']
                new_rows.append({
                    "date": str(d_str), "game_id": gid, "away": row['away'], "home": row['home'],
                    "away_score": aws, "home_score": hs, "home_win": hw,
                    "home_win_prob": float(row['home_win_prob']), "predicted_winner": row['predicted_winner'],
                    "winner_prob": float(row['winner_prob']), "confidence_tier": row['confidence_tier'],
                    "is_underdog": int(row['is_underdog']) if ('is_underdog' in row and pd.notna(row['is_underdog'])) else np.nan,
                    "correct": 1 if row['predicted_winner'] == act else 0,
                    "brier": round((float(row['home_win_prob']) - hw) ** 2, 5),
                    "model_version": str(row['model_version']) if ('model_version' in row and pd.notna(row['model_version'])) else "v1"
                })
        if new_rows:
            df_final = pd.concat([df_s, pd.DataFrame(new_rows)], ignore_index=True) if not df_s.empty else pd.DataFrame(new_rows)
            df_final.to_csv(SETTLE_PATH, index=False)
            settled_cnt = len(new_rows)

    if os.path.exists(KELLY_PATH):
        df_k = pd.read_csv(KELLY_PATH)
        if not df_k.empty and 'settled' in df_k.columns:
            settled_num = pd.to_numeric(df_k['settled'], errors='coerce').fillna(0).astype(int)
            pend_idx = df_k[(settled_num == 0) & (df_k['date'].astype(str) < today_str)].index
            changed = False
            for idx in pend_idx:
                d_str = str(df_k.at[idx, 'date'])
                gid_raw = pd.to_numeric(df_k.at[idx, 'game_id'], errors='coerce')
                if pd.isna(gid_raw): continue
                gid = int(gid_raw)
                try:
                    smap = get_scores(d_str)
                except Exception:
                    continue
                if gid not in smap: continue
                hs, aws = smap[gid]
                act = df_k.at[idx, 'home'] if hs > aws else df_k.at[idx, 'away']
                won = (df_k.at[idx, 'pick'] == act)
                df_k.at[idx, 'won'] = int(won)
                df_k.at[idx, 'pnl'] = binary_pnl(float(df_k.at[idx, 'units']), float(df_k.at[idx, 'cost']), won)
                df_k.at[idx, 'settled'] = 1
                changed = True
            if changed:
                df_k.to_csv(KELLY_PATH, index=False)
    return settled_cnt

def get_v2_features(today_date_obj, cfg, b2b_teams, b2b_api_ok):
    r = requests.get("https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv", headers=BROWSER_HEADERS, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df['team'] = df['team'].replace(MP_TO_CANON)
    df = df.drop_duplicates(subset=['gameId', 'team', 'situation'])
    df = df[(df['season'] >= 2015) & (df['gameDate'] < int(today_date_obj.strftime("%Y%m%d")))].copy()

    df_5v5 = df[df['situation'] == '5on5'][['gameId', 'team', 'xGoalsFor', 'flurryScoreVenueAdjustedxGoalsFor', 'flurryScoreVenueAdjustedxGoalsAgainst', 'goalsFor']].rename(columns={'xGoalsFor': 'xgf_raw', 'flurryScoreVenueAdjustedxGoalsFor': 'xgf_adj', 'flurryScoreVenueAdjustedxGoalsAgainst': 'xga_adj', 'goalsFor': 'gf_5v5'})
    df_all = df[df['situation'] == 'all'][['gameId', 'season', 'gameDate', 'team', 'xGoalsAgainst', 'goalsAgainst']].copy()
    df_all['gsax_raw'] = df_all['xGoalsAgainst'] - df_all['goalsAgainst']
    df_5v4 = df[df['situation'] == '5on4'][['gameId', 'team', 'xGoalsFor']].rename(columns={'xGoalsFor': 'pp_xgf'})
    df_4v5 = df[df['situation'] == '4on5'][['gameId', 'team', 'xGoalsAgainst']].rename(columns={'xGoalsAgainst': 'pk_xga'})

    tg = df_all.merge(df_5v5, on=['gameId', 'team'], how='inner').merge(df_5v4, on=['gameId', 'team'], how='left').merge(df_4v5, on=['gameId', 'team'], how='left')
    tg['pp_xgf'] = tg['pp_xgf'].fillna(0.0); tg['pk_xga'] = tg['pk_xga'].fillna(0.0)
    tg.sort_values(['team', 'gameDate', 'gameId'], inplace=True)

    decay = 0.5 ** (1.0 / cfg['halflife'])
    off_k = cfg['offseason_keep']
    sxg, sgp, sfin = cfg['shrink_xg'], cfg['shrink_gp'], cfg['shrink_fin']
    cur_nhl_s = today_date_obj.year if today_date_obj.month >= 9 else today_date_obj.year - 1
    active_set = set(NHL_TO_MP.values())

    features, stale_teams, max_mp_date = {}, [], 0
    for team, grp in tg.groupby('team'):
        cs = None
        dxa = dxga = dgs = dpp = dpk = dfin = dgp = 0.0
        lgd = None
        for _, row in grp.iterrows():
            sn = int(row['season'])
            if cs is None: cs = sn
            elif sn != cs:
                cs = sn; dxa *= off_k; dxga *= off_k; dgs *= off_k; dpp *= off_k; dpk *= off_k; dfin *= off_k; dgp *= off_k
            dxa = decay * dxa + float(row['xgf_adj']); dxga = decay * dxga + float(row['xga_adj'])
            dgs = decay * dgs + float(row['gsax_raw']); dpp = decay * dpp + float(row['pp_xgf'])
            dpk = decay * dpk + float(row['pk_xga']); dfin = decay * dfin + (float(row['gf_5v5']) - float(row['xgf_raw']))
            dgp = decay * dgp + 1.0; lgd = int(row['gameDate'])
        if cs is not None and cur_nhl_s != cs:
            dxa *= off_k; dxga *= off_k; dgs *= off_k; dpp *= off_k; dpk *= off_k; dfin *= off_k; dgp *= off_k
        if team in active_set and lgd:
            if lgd > max_mp_date: max_mp_date = lgd
            if (today_date_obj - datetime.strptime(str(lgd), "%Y%m%d").date()).days > 25:
                stale_teams.append(f"{team}({lgd})")
        is_b2b = (1 if team in b2b_teams else 0) if b2b_api_ok else (1 if (lgd and (today_date_obj - datetime.strptime(str(lgd), "%Y%m%d").date()).days == 1) else 0)
        features[team] = {
            'xgf_adj': float((dxa + sxg) / (dxa + dxga + 2.0 * sxg)),
            'gsax': float(dgs / (dgp + sgp)), 'pp': float((dpp + 0.5 * sgp) / (dgp + sgp)),
            'pk': float((dpk + 0.5 * sgp) / (dgp + sgp)), 'fin': float(dfin / (dgp + sfin)), 'b2b': int(is_b2b)
        }
    return features, {"mp_active": sum(1 for t in active_set if t in features), "mp_max_date": max_mp_date, "stale_teams": stale_teams}

def compute_power_rankings(today_str, model, feature_cols, feat_dict, standings):
    rows = []
    for team in sorted(set(NHL_TO_MP.values())):
        tf = feat_dict.get(team)
        if not tf: continue
        X_h = pd.DataFrame([{'home_xgf_adj': tf['xgf_adj'], 'away_xgf_adj': 0.5, 'home_gsax': tf['gsax'], 'away_gsax': 0.0, 'home_pp': tf['pp'], 'away_pp': 0.5, 'home_b2b': 0, 'away_b2b': 0, 'home_pk': tf['pk'], 'away_pk': 0.5, 'home_fin': tf['fin'], 'away_fin': 0.0}])[feature_cols]
        X_a = pd.DataFrame([{'home_xgf_adj': 0.5, 'away_xgf_adj': tf['xgf_adj'], 'home_gsax': 0.0, 'away_gsax': tf['gsax'], 'home_pp': 0.5, 'away_pp': tf['pp'], 'home_b2b': 0, 'away_b2b': 0, 'home_pk': 0.5, 'away_pk': tf['pk'], 'home_fin': 0.0, 'away_fin': tf['fin']}])[feature_cols]
        pwr = 0.5 * (float(model.predict_proba(X_h)[0][1]) + (1.0 - float(model.predict_proba(X_a)[0][1])))
        nr = int(standings.get(team, {}).get('rank', 0))
        rows.append({"team": team, "power_pct": pwr, "xgf_pct": tf['xgf_adj'], "gsax": tf['gsax'], "nhl_rank_num": nr, "nhl_rank": f"#{nr}" if nr > 0 else "-"})
    rows.sort(key=lambda x: x['power_pct'], reverse=True)
    for idx, r in enumerate(rows, start=1):
        r['model_rank'] = idx; r['rank_diff'] = (r['nhl_rank_num'] - idx) if r['nhl_rank_num'] > 0 else 0
    cur_r = {r['team']: r['model_rank'] for r in rows}
    prev_r = {}
    if os.path.exists(POWER_HIST_PATH):
        try:
            with open(POWER_HIST_PATH, "r") as f: h = json.load(f)
            prev_r = h.get("prev", {}) if h.get("current_date") == today_str else h.get("current", {})
        except Exception: pass
    with open(POWER_HIST_PATH, "w") as f: json.dump({"current_date": today_str, "current": cur_r, "prev": prev_r}, f, indent=2)
    for r in rows:
        d = (prev_r[r['team']] - r['model_rank']) if r['team'] in prev_r else None
        r['move_str'] = "-" if d is None else (f"▲+{d}" if d > 0 else (f"▼{d}" if d < 0 else "•"))
    return rows

def _rehydrate_pred_row(row):
    d = row.to_dict()
    for k in ('edge_vs_mkt', 'kal_mid', 'kal_bid', 'kal_ask', 'pmus_mid', 'pmus_bid', 'pmus_ask',
              'mkt_consensus', 'best_cost', 'best_edge', 'best_taker_cost', 'best_taker_edge'):
        if k in d and pd.isna(d[k]): d[k] = None
    for k in ('best_venue', 'best_taker_venue'):
        if k in d and pd.isna(d[k]): d[k] = None
    for k in ('espn_cell', 'edge_cell', 'best_label', 'start_ct'):
        if k not in d or pd.isna(d[k]): d[k] = "-"
    for k in ('away_goalie', 'home_goalie'):
        if k not in d or pd.isna(d[k]): d[k] = "TBD"
    if 'in_net' not in d or pd.isna(d['in_net']): d['in_net'] = "TBD @ TBD"
    for k in ('is_underdog', 'pick_rank', 'opp_rank', 'away_is_backup', 'home_is_backup', 'n_venues', 'away_b2b', 'home_b2b'):
        d[k] = int(d[k]) if (k in d and pd.notna(d[k])) else 0
    d['paper_kelly_u'] = float(d['paper_kelly_u']) if ('paper_kelly_u' in d and pd.notna(d['paper_kelly_u'])) else 0.0
    for k in ('pick_injuries', 'opp_injuries'):
        val = d.get(k)
        if isinstance(val, str) and val.startswith("["):
            try: d[k] = json.loads(val)
            except Exception: d[k] = []
        elif not isinstance(val, list):
            d[k] = []
    d['game_id'] = int(d['game_id'])
    d['winner_prob'] = float(d['winner_prob'])
    d['home_win_prob'] = float(d['home_win_prob'])
    d['away_win_prob'] = float(d['away_win_prob'])
    return d

def log_paper_kelly(new_preds, today_str, unlocked_gids):
    if not unlocked_gids:
        return
    tickets = []
    for p in new_preds:
        gid = int(p['game_id'])
        if gid not in unlocked_gids:
            continue
        pick, home, away = p['predicted_winner'], p['home'], p['away']
        pick_bu = (p['home_is_backup'] if pick == home else p['away_is_backup']) == 1
        bcost, bvenue = p.get('best_cost'), p.get('best_venue')
        tcost, tvenue = p.get('best_taker_cost'), p.get('best_taker_venue')

        if bcost is not None and bvenue and not pick_bu and (p['winner_prob'] - bcost) >= 0.01:
            u = quarter_kelly(p['winner_prob'], bcost)
            if u > 0:
                tickets.append({
                    "ticket_id": f"{today_str}_{gid}_MODEL", "strategy": "MODEL_VS_BEST",
                    "date": today_str, "game_id": gid, "away": away, "home": home,
                    "pick": pick, "venue": bvenue, "cost": bcost, "est_prob": p['winner_prob'],
                    "edge": round(p['winner_prob'] - bcost, 4), "units": u, "settled": 0, "won": np.nan, "pnl": np.nan
                })

        if tcost is not None and tvenue and not pick_bu and (p['winner_prob'] - tcost) >= 0.01:
            ut = quarter_kelly(p['winner_prob'], tcost)
            if ut > 0:
                tickets.append({
                    "ticket_id": f"{today_str}_{gid}_TAKER", "strategy": "MODEL_TAKER",
                    "date": today_str, "game_id": gid, "away": away, "home": home,
                    "pick": pick, "venue": tvenue, "cost": tcost, "est_prob": p['winner_prob'],
                    "edge": round(p['winner_prob'] - tcost, 4), "units": ut, "settled": 0, "won": np.nan, "pnl": np.nan
                })

        cons_p = p.get('mkt_consensus')
        n_venues = p.get('n_venues', 0)
        if bcost is not None and bvenue and n_venues >= 2 and cons_p is not None and (cons_p - bcost) >= 0.015:
            u2 = quarter_kelly(cons_p, bcost)
            if u2 > 0:
                tickets.append({
                    "ticket_id": f"{today_str}_{gid}_XVEN", "strategy": "XVENUE_CONS",
                    "date": today_str, "game_id": gid, "away": away, "home": home,
                    "pick": pick, "venue": bvenue, "cost": bcost, "est_prob": cons_p,
                    "edge": round(cons_p - bcost, 4), "units": u2, "settled": 0, "won": np.nan, "pnl": np.nan
                })

    if os.path.exists(KELLY_PATH):
        df_old = pd.read_csv(KELLY_PATH)
        if not df_old.empty:
            s_num = pd.to_numeric(df_old['settled'], errors='coerce').fillna(0).astype(int)
            g_num = pd.to_numeric(df_old['game_id'], errors='coerce').fillna(-1).astype(int)
            keep = df_old[~((s_num == 0) & (df_old['date'].astype(str) == today_str) & (g_num.isin(unlocked_gids)))]
            df_out = pd.concat([keep, pd.DataFrame(tickets)], ignore_index=True) if tickets else keep
        else:
            df_out = pd.DataFrame(tickets)
    else:
        df_out = pd.DataFrame(tickets)

    if not df_out.empty:
        df_out.to_csv(KELLY_PATH, index=False)

def predict_today(today_str, today_date_obj, standings, dfo_goalies, b2b_teams, b2b_api_ok, espn_odds, kal_odds, pmus_odds, star_injuries):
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

    existing_today_map = {}
    prev_odds = {}
    df_existing_all = None
    if os.path.exists(PREDS_PATH):
        try:
            df_existing_all = pd.read_csv(PREDS_PATH)
            for _, r in df_existing_all[df_existing_all['date'].astype(str) == today_str].iterrows():
                gid_raw = pd.to_numeric(r.get('game_id'), errors='coerce')
                if pd.isna(gid_raw): continue
                gid_i = int(gid_raw)
                existing_today_map[gid_i] = _rehydrate_pred_row(r)
                if 'espn_cell' in r and pd.notna(r['espn_cell']) and str(r['espn_cell']) != "-":
                    prev_odds[gid_i] = {k: r.get(k) for k in ('predicted_winner', 'espn_cell', 'edge_cell', 'edge_vs_mkt')}
        except Exception:
            pass

    now_utc = datetime.now(timezone.utc)
    def_s = {'xgf_adj': 0.5, 'gsax': 0.0, 'pp': 0.5, 'pk': 0.5, 'fin': 0.0, 'b2b': 0}
    all_today_preds, to_write_preds, unlocked_gids = [], [], set()

    for g in todays_games:
        gid = int(g['id'])
        pregame = is_game_pregame(g, now_utc)
        if not pregame and gid in existing_today_map:
            all_today_preds.append(existing_today_map[gid])
            continue

        a_mp = NHL_TO_MP.get(g['awayTeam']['abbrev'], g['awayTeam']['abbrev'])
        h_mp = NHL_TO_MP.get(g['homeTeam']['abbrev'], g['homeTeam']['abbrev'])
        hf, af = dict(feat_dict.get(h_mp, def_s)), dict(feat_dict.get(a_mp, def_s))
        if b2b_api_ok:
            hf['b2b'] = 1 if h_mp in b2b_teams else 0
            af['b2b'] = 1 if a_mp in b2b_teams else 0

        X = pd.DataFrame([{'home_xgf_adj': hf['xgf_adj'], 'away_xgf_adj': af['xgf_adj'], 'home_gsax': hf['gsax'], 'away_gsax': af['gsax'], 'home_pp': hf['pp'], 'away_pp': af['pp'], 'home_b2b': hf['b2b'], 'away_b2b': af['b2b'], 'home_pk': hf['pk'], 'away_pk': af['pk'], 'home_fin': hf['fin'], 'away_fin': af['fin']}])[feature_cols]
        hp = float(model.predict_proba(X)[0][1])
        pick = h_mp if hp >= 0.5 else a_mp
        opp = a_mp if pick == h_mp else h_mp
        wp_round = round(max(hp, 1.0 - hp), 4)
        is_h = (pick == h_mp)

        pick_st, opp_st = standings.get(pick), standings.get(opp)
        is_dog = 1 if (pick_st and opp_st and pick_st['pts_pct'] < opp_st['pts_pct']) else 0
        gi = dfo_goalies.get((a_mp, h_mp), {}) if pregame else {}
        ex = existing_today_map.get(gid) if (pregame and gid in existing_today_map and existing_today_map[gid].get('predicted_winner') == pick) else None

        # Strict R2 guard: never query live market odds if game already started before first prediction
        dk = espn_odds.get((a_mp, h_mp), {}) if pregame else {}
        dk_fair = (dk['home_mkt_prob'] if is_h else dk['away_mkt_prob']) if dk else None
        dk_cost = (dk['home_raw_cost'] if is_h else dk['away_raw_cost']) if dk else None
        dk_ml = (dk['home_ml'] if is_h else dk['away_ml']) if dk else None

        if pregame and dk_cost is None and ex and ex.get('espn_cell', '-') != "-":
            dk_ml_ex = str(ex['espn_cell']).split()[0]
            parsed_ml = _parse_american_odds(dk_ml_ex)
            dk_cost = american_to_implied(parsed_ml)
            if dk_cost is not None:
                dk_cost = round(dk_cost, 4)
                dk_ml = dk_ml_ex
            if ex.get('edge_vs_mkt') is not None:
                dk_fair = round(max(0.01, min(0.99, wp_round - float(ex['edge_vs_mkt']))), 4)

        kal_ev = kal_odds.get(frozenset((a_mp, h_mp)), {}) if pregame else {}
        kal_s = kal_ev.get(pick) if kal_ev else None
        if pregame and not kal_odds and kal_s is None and ex and ex.get('kal_bid') is not None and ex.get('kal_ask') is not None:
            kb, ka = float(ex['kal_bid']), float(ex['kal_ask'])
            kal_s = {
                "bid": kb, "ask": ka, "fair_prob": ex.get('kal_mid'),
                "taker_cost": round(min(0.995, ka + 0.07 * ka * (1.0 - ka)), 4),
                "maker_cost": round(min(0.995, kb + 0.0175 * kb * (1.0 - kb)), 4)
            }
        kal_fair = kal_s.get('fair_prob') if kal_s else None

        pmus_ev = pmus_odds.get(frozenset((a_mp, h_mp)), {}) if pregame else {}
        pmus_s = pmus_ev.get(pick) if pmus_ev else None
        if pregame and not pmus_odds and pmus_s is None and ex and ex.get('pmus_bid') is not None and ex.get('pmus_ask') is not None:
            pb, pa = float(ex['pmus_bid']), float(ex['pmus_ask'])
            pmus_s = {
                "bid": pb, "ask": pa, "mid": ex.get('pmus_mid'),
                "maker_cost": round(pb, 4),
                "taker_cost": round(min(0.995, pa + 0.11 * pa * (1.0 - pa)), 4)
            }
        pmus_mid = pmus_s.get('mid') if pmus_s else None

        fair_list = [x for x in (dk_fair, kal_fair, pmus_mid) if x is not None]
        mkt_cons = round(float(np.mean(fair_list)), 4) if fair_list else None

        venue_cands, taker_cands = [], []
        if dk_cost is not None:
            cand = ("DK", dk_cost, f"DK {dk_ml}")
            venue_cands.append(cand); taker_cands.append(cand)
        if kal_s:
            tc = ("K-T", kal_s['taker_cost'], f"K-T {fmt_cents(kal_s['taker_cost'])}")
            mc = ("K-M", kal_s['maker_cost'], f"K-M {fmt_cents(kal_s['maker_cost'])}")
            venue_cands.extend([tc, mc]); taker_cands.append(tc)
        if pmus_s:
            tc = ("PU-T", pmus_s['taker_cost'], f"PU-T {fmt_cents(pmus_s['taker_cost'])}")
            mc = ("PU-M", pmus_s['maker_cost'], f"PU-M {fmt_cents(pmus_s['maker_cost'])}")
            venue_cands.extend([tc, mc]); taker_cands.append(tc)

        if venue_cands:
            best_venue, best_cost, best_label = min(venue_cands, key=lambda x: x[1])
            best_edge = round(wp_round - best_cost, 4)
        else:
            best_venue, best_cost, best_label, best_edge = None, None, "-", None

        if taker_cands:
            best_taker_venue, best_taker_cost, _ = min(taker_cands, key=lambda x: x[1])
            best_taker_edge = round(wp_round - best_taker_cost, 4)
        else:
            best_taker_venue, best_taker_cost, best_taker_edge = None, None, None

        if dk:
            espn_cell = f"{dk_ml} ({dk_fair:.0%})"
            edge_v = round(wp_round - dk_fair, 4)
            edge_cell = f"{edge_v:+.1%}"
        elif pregame and gid in prev_odds and prev_odds[gid].get('predicted_winner') == pick:
            espn_cell, edge_cell, edge_v = str(prev_odds[gid]['espn_cell']), str(prev_odds[gid]['edge_cell']), prev_odds[gid]['edge_vs_mkt']
        else:
            espn_cell, edge_cell, edge_v = "-", "-", None

        pick_bu = (gi.get('home_is_backup', 0) if is_h else gi.get('away_is_backup', 0)) == 1
        pk_units = quarter_kelly(wp_round, best_cost) if (pregame and not pick_bu and best_cost and (wp_round - best_cost) >= 0.01) else 0.0

        row_dict = {
            "date": today_str, "game_id": gid, "start_ct": format_start_ct(g.get("startTimeUTC")),
            "away": a_mp, "home": h_mp,
            "away_xg_ratio": round(af['xgf_adj'], 4), "home_xg_ratio": round(hf['xgf_adj'], 4),
            "away_gsax": round(af['gsax'], 4), "home_gsax": round(hf['gsax'], 4),
            "away_fin": round(af['fin'], 4), "home_fin": round(hf['fin'], 4),
            "away_b2b": af['b2b'], "home_b2b": hf['b2b'],
            "home_win_prob": round(hp, 4), "away_win_prob": round(1.0 - hp, 4),
            "predicted_winner": pick, "winner_prob": wp_round,
            "confidence_tier": get_tier(wp_round), "is_underdog": is_dog,
            "pick_rank": pick_st['rank'] if pick_st else 0, "opp_rank": opp_st['rank'] if opp_st else 0,
            "in_net": gi.get("display", "TBD @ TBD"),
            "away_goalie": gi.get("away_display", "TBD"), "home_goalie": gi.get("home_display", "TBD"),
            "away_is_backup": gi.get("away_is_backup", 0), "home_is_backup": gi.get("home_is_backup", 0),
            "espn_cell": espn_cell, "edge_cell": edge_cell, "edge_vs_mkt": edge_v,
            "kal_mid": kal_fair, "kal_bid": kal_s['bid'] if kal_s else None, "kal_ask": kal_s['ask'] if kal_s else None,
            "pmus_mid": pmus_mid, "pmus_bid": pmus_s['bid'] if pmus_s else None, "pmus_ask": pmus_s['ask'] if pmus_s else None,
            "mkt_consensus": mkt_cons, "n_venues": len(fair_list),
            "best_venue": best_venue, "best_cost": best_cost, "best_label": best_label, "best_edge": best_edge,
            "best_taker_venue": best_taker_venue, "best_taker_cost": best_taker_cost, "best_taker_edge": best_taker_edge,
            "paper_kelly_u": pk_units,
            "pick_injuries": star_injuries.get(pick, []), "opp_injuries": star_injuries.get(opp, []),
            "model_version": "v2"
        }
        all_today_preds.append(row_dict)
        to_write_preds.append(row_dict)
        if pregame:
            unlocked_gids.add(gid)

    if to_write_preds:
        df_new = pd.DataFrame(to_write_preds)
        if df_existing_all is not None and not df_existing_all.empty:
            ex_gids = pd.to_numeric(df_existing_all['game_id'], errors='coerce')
            keep_df = df_existing_all[~ex_gids.isin(df_new['game_id'])]
            df_final = pd.concat([keep_df, df_new], ignore_index=True)
        else:
            df_final = df_new
        df_exp = df_final.copy()
        for col in ('pick_injuries', 'opp_injuries'):
            if col in df_exp.columns:
                df_exp[col] = df_exp[col].map(lambda x: json.dumps(x) if isinstance(x, list) else x)
        df_exp.to_csv(PREDS_PATH, index=False)

    log_paper_kelly(to_write_preds, today_str, unlocked_gids)
    return all_today_preds, power_rows, mp_health

def build_compact_notes(p):
    pick, pick_is_home = p['predicted_winner'], (p['predicted_winner'] == p['home'])
    opp = p['away'] if pick_is_home else p['home']
    pick_b2b = p['home_b2b'] if pick_is_home else p['away_b2b']
    opp_b2b = p['away_b2b'] if pick_is_home else p['home_b2b']
    pick_bu = p.get('home_is_backup', 0) if pick_is_home else p.get('away_is_backup', 0)
    opp_bu = p.get('away_is_backup', 0) if pick_is_home else p.get('home_is_backup', 0)

    parts = []
    if p.get('in_net', 'TBD @ TBD') != 'TBD @ TBD': parts.append(f"🥅 `{p['in_net']}`")
    if p.get('pmus_bid') is not None and p.get('pmus_ask') is not None and pd.notna(p['pmus_bid']) and pd.notna(p['pmus_ask']):
        parts.append(f"PMUS `{int(round(p['pmus_bid']*100))}¢/{int(round(p['pmus_ask']*100))}¢`")
    if p.get('kal_bid') is not None and p.get('kal_ask') is not None and pd.notna(p['kal_bid']) and pd.notna(p['kal_ask']):
        parts.append(f"Kal `{int(round(p['kal_bid']*100))}¢/{int(round(p['kal_ask']*100))}¢`")
    if p.get('paper_kelly_u', 0) and pd.notna(p['paper_kelly_u']) and p['paper_kelly_u'] > 0:
        parts.append(f"📝 Paper `{p['paper_kelly_u']*100:.2f}%` {p['best_venue']}")

    p_inj = ", ".join(str(i.get('display_name') or i.get('name', '')).split()[-1] for i in p.get('pick_injuries', []) if (i.get('display_name') or i.get('name')))
    o_inj = ", ".join(str(i.get('display_name') or i.get('name', '')).split()[-1] for i in p.get('opp_injuries', []) if (i.get('display_name') or i.get('name')))
    ib = ([f"{pick} Out: *{p_inj}*"] if p_inj else []) + ([f"{opp} Out: *{o_inj}*"] if o_inj else [])
    if ib: parts.append("🚑 " + " | ".join(ib))

    if pick_bu == 1 and opp_bu == 1: parts.append("🚨 Both Backups")
    elif pick_bu == 1: parts.append(f"🚨 {pick} Backup")
    elif opp_bu == 1: parts.append(f"🎯 {opp} Backup")

    if p.get('edge_vs_mkt') is not None and pd.notna(p['edge_vs_mkt']) and abs(p['edge_vs_mkt']) >= 0.10:
        parts.append(f"⚠️ Mkt Gap {p['edge_vs_mkt']:+.1%}")
    if opp_b2b == 1 and pick_b2b == 0: parts.append("🔋 Rest")
    elif pick_b2b == 1 and opp_b2b == 1: parts.append("😴 Both B2B")
    elif pick_b2b == 1: parts.append(f"⚠️ {pick} B2B")

    return " · ".join(parts) if parts else ("🏠 Home Ice" if pick_is_home else "⚖️ Even")

def build_diagnostics_section(df_v2, health):
    out = [
        "", "<details>", "<summary>🛠️ Diagnostics, Markets & Paper Kelly</summary>", "",
        "**System Health**",
        f"- MoneyPuck: `{health['mp_active']}/32` live · max date `{health['mp_max_date']}` · stale: `{health['stale_teams'] if health['stale_teams'] else 'None'}`",
        f"- Goalie Key: `{health['season_year']}` · B2B: `{'NHL API' if health['b2b_api_ok'] else 'MP'}` · Inj Feed: `{'OK' if health['inj_ok'] else 'FAIL'}` (`{health['inj_teams']}` teams)",
        f"- Today Matched: DK `{health['espn_matched']}/{health['games_today']}` · Kalshi `{health['kal_matched']}/{health['games_today']}` · PMUS `{health['pmus_matched']}/{health['games_today']}` · Goalies `{health['dfo_matched']}/{health['games_today']}`"
    ]

    out.extend(["", "**Paper Quarter-Kelly Ledger (`MODE=PAPER`, Fee-Adjusted)**"])
    if os.path.exists(KELLY_PATH):
        df_k = pd.read_csv(KELLY_PATH)
        s_num = pd.to_numeric(df_k['settled'], errors='coerce').fillna(0).astype(int) if (not df_k.empty and 'settled' in df_k.columns) else pd.Series(dtype=int)
        df_ks = df_k[s_num == 1] if not df_k.empty else pd.DataFrame()
        if not df_ks.empty:
            out.extend(["", "| Strategy | W-L | Risked | PnL | ROI |", "| :--- | :---: | :---: | :---: | :---: |"])
            for strat, lbl in [("MODEL_VS_BEST", "Model vs Best"), ("MODEL_TAKER", "Model (Taker)"), ("XVENUE_CONS", "X-Venue Cons")]:
                sub = df_ks[df_ks['strategy'] == strat]
                if not sub.empty:
                    w = int(sub['won'].sum()); rsk = float(sub['units'].sum()); pnl = float(sub['pnl'].sum())
                    out.append(f"| {lbl} | {w}-{len(sub)-w} | {rsk:.3f} | `{pnl:+.3f}` | `{pnl/rsk:+.1%}` |")
        else:
            open_cnt = int((s_num == 0).sum()) if not df_k.empty else 0
            out.append(f"*Pending first settled paper tickets ({open_cnt} open today).*")
    else:
        out.append("*No paper tickets logged yet.*")

    if os.path.exists(PREDS_PATH) and not df_v2.empty:
        df_p = pd.read_csv(PREDS_PATH)
        df_p['gid_int'] = pd.to_numeric(df_p['game_id'], errors='coerce')
        df_p = df_p[df_p['gid_int'].notna()].copy()
        cols = [c for c in ['gid_int', 'espn_cell', 'edge_vs_mkt', 'in_net', 'away_is_backup', 'home_is_backup', 'pick_injuries', 'opp_injuries'] if c in df_p.columns]
        merged = df_v2.assign(gid_int=pd.to_numeric(df_v2['game_id'], errors='coerce').astype(int)).merge(
            df_p[cols].drop_duplicates('gid_int', keep='last').assign(gid_int=lambda d: d['gid_int'].astype(int)),
            on='gid_int', how='left'
        )

        if 'edge_vs_mkt' in merged.columns and 'espn_cell' in merged.columns:
            m_df = merged.dropna(subset=['edge_vs_mkt']).copy()
            if not m_df.empty:
                m_df['mkt_p'] = (m_df['winner_prob'] - m_df['edge_vs_mkt']).clip(0.01, 0.99)
                m_df['mkt_b'] = (m_df['mkt_p'] - m_df['correct']) ** 2
                def _pnl(r):
                    s = str(r.get('espn_cell', '')).split()[0]
                    if re.match(r'^[+-]?\d+$', s):
                        c = american_to_implied(float(s))
                        if c: return binary_pnl(1.0, c, int(r['correct']) == 1)
                    return np.nan
                m_df['pnl_1u'] = m_df.apply(_pnl, axis=1)
                out.extend(["", f"**Model vs. ESPN** *(n={len(m_df)} · Model `{m_df['brier'].mean():.5f}` vs ESPN `{m_df['mkt_b'].mean():.5f}`)*", "", "| Bucket | W-L | Win % | 1u ROI |", "| :--- | :---: | :---: | :---: |"])
                for lbl, cond in [("All", m_df['edge_vs_mkt'].notna()), ("Edge >= 0%", m_df['edge_vs_mkt'] >= 0), ("Edge >= +3%", m_df['edge_vs_mkt'] >= 0.03), ("Edge >= +5%", m_df['edge_vs_mkt'] >= 0.05), ("Edge < 0%", m_df['edge_vs_mkt'] < 0)]:
                    sub = m_df[cond]
                    if not sub.empty:
                        sw = int(sub['correct'].sum()); ps = sub.dropna(subset=['pnl_1u'])
                        roi_s = f"{ps['pnl_1u'].mean():+.1%}" if not ps.empty else "-"
                        out.append(f"| {lbl} | {sw}-{len(sub)-sw} | {sw/len(sub):.1%} | `{roi_s}` |")

        ar = []
        if 'in_net' in merged.columns and 'home_is_backup' in merged.columns:
            gd = merged[merged['in_net'].notna() & (merged['in_net'].astype(str) != 'TBD @ TBD')].copy()
            if not gd.empty:
                gd['pbu'] = np.where(gd['predicted_winner'] == gd['home'], gd['home_is_backup'].fillna(0), gd['away_is_backup'].fillna(0))
                gd['obu'] = np.where(gd['predicted_winner'] == gd['home'], gd['away_is_backup'].fillna(0), gd['home_is_backup'].fillna(0))
                for lbl, sub in [("Both Starters", gd[(gd['pbu']==0)&(gd['obu']==0)]), ("🚨 Pick Backup", gd[gd['pbu']==1]), ("🎯 Opp Backup", gd[gd['obu']==1])]:
                    if not sub.empty: ar.append(f"| {lbl} | {int(sub['correct'].sum())}-{len(sub)-int(sub['correct'].sum())} | {sub['correct'].mean():.1%} |")
        if 'pick_injuries' in merged.columns:
            id_ = merged[merged['pick_injuries'].notna()].copy()
            if not id_.empty:
                for lbl, col in [("🚑 Pick Star Out", 'pick_injuries'), ("🎯 Opp Star Out", 'opp_injuries')]:
                    sub = id_[id_[col].map(safe_json_len) > 0]
                    if not sub.empty: ar.append(f"| {lbl} | {int(sub['correct'].sum())}-{len(sub)-int(sub['correct'].sum())} | {sub['correct'].mean():.1%} |")
        if ar: out.extend(["", "| Alert Tag | W-L | Win % |", "| :--- | :---: | :---: |", *ar])

    if not df_v2.empty:
        out.extend(["", "| Tier | W-L | Act % | Mod % | Diff |", "| :--- | :---: | :---: | :---: | :---: |"])
        for t in ("50-55%", "55-60%", "60-65%", "65%+"):
            sub = df_v2[df_v2['confidence_tier'] == t]
            if not sub.empty:
                tw, exp = int(sub['correct'].sum()), float(sub['winner_prob'].mean())
                out.append(f"| {TIER_BADGES[t]} | {tw}-{len(sub)-tw} | {tw/len(sub):.1%} | {exp:.1%} | `{tw/len(sub)-exp:+.1%}` |")
        dm = df_v2.assign(m=df_v2['date'].astype(str).str[:7])
        out.extend(["", "| Month | W-L | Win % | Brier |", "| :--- | :---: | :---: | :---: |"])
        for m, grp in dm.groupby('m'):
            mw = int(grp['correct'].sum())
            out.append(f"| {m} | {mw}-{len(grp)-mw} | {mw/len(grp):.1%} | `{float(grp['brier'].mean()):.5f}` |")
    out.extend(["", "</details>"])
    return out

def render_readme(today_str, today_date_obj, now_ct_str, todays_preds, power_rows, health):
    dot = "🟢" if (health['mp_active'] == 32 and not health['stale_teams'] and health['b2b_api_ok']) else "🔴"
    lines = [
        "# 🏒 NHL Predictor (v2.5)",
        "",
        f"**Updated:** {now_ct_str} · {dot} `{health['mp_active']}/32` · DK `{health['espn_matched']}/{health['games_today']}` · Kal `{health['kal_matched']}/{health['games_today']}` · PMUS `{health['pmus_matched']}/{health['games_today']}` · G `{health['dfo_matched']}/{health['games_today']}`",
        "", f"## 🎯 Today's Slate ({today_str})", ""
    ]

    if todays_preds:
        sp = sorted(todays_preds, key=lambda x: x['winner_prob'], reverse=True)
        tp = sp[0]
        if tp.get('is_underdog') == 1:
            lines.append(f"⭐🐶 **Top Pick & Dog:** **{tp['predicted_winner']}** (`{tp['winner_prob']:.1%}` · Fair `{prob_to_fair_odds(tp['winner_prob'])}`)")
        else:
            lines.append(f"⭐ **Top Pick:** **{tp['predicted_winner']}** (`{tp['winner_prob']:.1%}` · Fair `{prob_to_fair_odds(tp['winner_prob'])}`)")
            dg = [p for p in sp if p.get('is_underdog') == 1]
            if dg: lines.append(f"🐶 **Top Dog:** **{dg[0]['predicted_winner']}** (`{dg[0]['winner_prob']:.1%}` · Fair `{prob_to_fair_odds(dg[0]['winner_prob'])}`)")

        lines.extend(["", "| Game | Pick | Model | Best (Fee-Adj) | Edge |", "| :--- | :---: | :---: | :---: | :---: |"])
        for p in sp:
            ic = TIER_BADGES.get(p['confidence_tier'], "🪙").split()[0]
            tags = (" 🐶" if p.get('is_underdog') == 1 else "") + (" ✈️" if p['predicted_winner'] == p['away'] else "")
            bl = p.get('best_label', '-')
            be = f"{p['best_edge']:+.1%}" if (p.get('best_edge') is not None and pd.notna(p['best_edge'])) else "-"
            lines.append(f"| {p['away']}@{p['home']} {p.get('start_ct', '-')} | {ic} **{p['predicted_winner']}**{tags} | {p['winner_prob']:.1%} (`{prob_to_fair_odds(p['winner_prob'])}`) | {bl} | `{be}` |")

        lines.extend(["", "### 🥅 Goalies, Markets & Alerts"])
        for p in sp:
            lines.append(f"- **{p['predicted_winner']}** *({p['away']}@{p['home']})* — {build_compact_notes(p)}")
    else:
        lines.append(f"*No NHL games scheduled for {today_str}.*")

    df_s = pd.read_csv(SETTLE_PATH) if os.path.exists(SETTLE_PATH) else pd.DataFrame()
    df_v2 = df_s[df_s['model_version'].fillna('v1') == 'v2'].sort_values(['date', 'game_id']).reset_index(drop=True) if (not df_s.empty and 'model_version' in df_s.columns) else pd.DataFrame()

    lines.extend(["", "## 📊 v2 Record", ""])
    if not df_v2.empty:
        tg_, w = len(df_v2), int(df_v2['correct'].sum())
        br = float(df_v2['brier'].mean())
        seq = df_v2['correct'].tolist(); lv = seq[-1]; sc = 0
        for v in reversed(seq):
            if v == lv: sc += 1
            else: break
        ld = str(df_v2['date'].iloc[-1]); sub_l = df_v2[df_v2['date'].astype(str) == ld]
        lw = int(sub_l['correct'].sum())
        slbl = "Yesterday" if ld == (today_date_obj - timedelta(days=1)).strftime("%Y-%m-%d") else "Last Slate"
        s7 = df_v2[df_v2['date'].astype(str) >= (today_date_obj - timedelta(days=7)).strftime("%Y-%m-%d")]
        hi = df_v2[df_v2['confidence_tier'].isin(['60-65%', '65%+'])] if 'confidence_tier' in df_v2.columns else df_v2[df_v2['winner_prob'] >= 0.60]
        fv = df_v2[df_v2['is_underdog'] == 0] if 'is_underdog' in df_v2.columns else pd.DataFrame()
        dg = df_v2[df_v2['is_underdog'] == 1] if 'is_underdog' in df_v2.columns else pd.DataFrame()
        hm, aw = df_v2[df_v2['predicted_winner'] == df_v2['home']], df_v2[df_v2['predicted_winner'] == df_v2['away']]
        lines.extend([
            "| Category | Record | Win % |", "| :--- | :---: | :---: |",
            f"| **Overall** | **{w}-{tg_-w}** | **{w/tg_:.1%}** |",
            f"| {slbl} (`{ld}`) | {lw}-{len(sub_l)-lw} | {lw/len(sub_l):.1%} |",
            f"| Last 7 Days | {int(s7['correct'].sum())}-{len(s7)-int(s7['correct'].sum())} | {s7['correct'].mean():.1%} |" if not s7.empty else "| Last 7 Days | 0-0 | - |",
            f"| High Conf (`60%+`) | {int(hi['correct'].sum())}-{len(hi)-int(hi['correct'].sum())} | {hi['correct'].mean():.1%} |" if not hi.empty else "| High Conf (`60%+`) | 0-0 | - |",
            f"| Better Rec (`👑`) | {int(fv['correct'].sum())}-{len(fv)-int(fv['correct'].sum())} | {fv['correct'].mean():.1%} |" if not fv.empty else "| Better Rec (`👑`) | 0-0 | - |",
            f"| Worse Rec (`🐶`) | {int(dg['correct'].sum())}-{len(dg)-int(dg['correct'].sum())} | {dg['correct'].mean():.1%} |" if not dg.empty else "| Worse Rec (`🐶`) | 0-0 | - |",
            f"| Home / Road | {int(hm['correct'].sum())}-{len(hm)-int(hm['correct'].sum())} / {int(aw['correct'].sum())}-{len(aw)-int(aw['correct'].sum())} | {hm['correct'].mean():.0%} / {aw['correct'].mean():.0%} |",
            "", f"*Streak: {'🔥 W' if lv == 1 else '❄️ L'}{sc} · Brier: `{br:.5f}` (`{(0.25-br)/0.25:+.1%}` vs 50/50)*", "",
            "<details>", f"<summary>📝 {slbl} Results ({ld} · {lw}-{len(sub_l)-lw})</summary>", "",
            "| Final | Pick | Prob | Result |", "| :--- | :---: | :---: | :---: |"
        ])
        for _, r in sub_l.iloc[::-1].iterrows():
            db = " 🐶" if ('is_underdog' in r and pd.notna(r['is_underdog']) and int(r['is_underdog']) == 1) else ""
            lines.append(f"| {r['away']} {int(r['away_score'])}-{r['home']} {int(r['home_score'])} | **{r['predicted_winner']}**{db} | {float(r['winner_prob']):.1%} | {'✅ WIN' if int(r['correct']) == 1 else '❌ LOSS'} |")
        lines.extend(["", "</details>"])

    lines.extend(build_diagnostics_section(df_v2, health))

    if power_rows:
        lines.extend(["", "<details>", "<summary>🏆 Power Index & Watchlist (32 Teams)</summary>", "", "| Model | Team | Power % | 5v5 | GSAx | NHL |", "| :---: | :---: | :---: | :---: | :---: | :---: |"])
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

    lines.extend(["", "---", "*`K-T`/`K-M` = Kalshi Taker/Maker · `PU-T`/`PU-M` = Polymarket US (0% maker fee) · Full log: [winner_settlements.csv](data/winner_settlements.csv)*"])
    with open("README.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

def run():
    os.makedirs("data", exist_ok=True); os.makedirs("docs", exist_ok=True)
    now_et, now_ct = datetime.now(pytz.timezone("US/Eastern")), datetime.now(pytz.timezone("US/Central"))
    today_str = now_et.strftime("%Y-%m-%d")
    now_ct_str = now_ct.strftime("%Y-%m-%d ") + now_ct.strftime("%I:%M %p").lstrip("0") + " CT"

    settled_cnt = settle_past_games(today_str)
    standings = fetch_standings(today_str)
    b2b_teams, b2b_api_ok = fetch_yesterday_b2b_teams(now_et.date())
    team_starters, season_year = fetch_team_starters(now_et.date())
    dfo_goalies = fetch_dailyfaceoff_goalies(team_starters)
    espn_odds = fetch_espn_odds(today_str)
    kal_odds = fetch_kalshi_odds(now_et.date())
    pmus_odds = fetch_polymarket_us_odds(now_et.date())
    star_skaters = fetch_star_skaters(now_et.date())
    star_injuries, inj_ok = fetch_espn_injuries(star_skaters)

    todays_preds, power_rows, mp_health = predict_today(
        today_str, now_et.date(), standings, dfo_goalies, b2b_teams, b2b_api_ok,
        espn_odds, kal_odds, pmus_odds, star_injuries
    )
    health = {
        **mp_health, "season_year": season_year, "b2b_api_ok": b2b_api_ok,
        "inj_ok": inj_ok, "inj_teams": len(star_injuries), "games_today": len(todays_preds),
        "dfo_matched": sum(1 for p in todays_preds if p.get("in_net", "TBD @ TBD") != "TBD @ TBD"),
        "espn_matched": sum(1 for p in todays_preds if p.get("espn_cell", "-") != "-"),
        "kal_matched": sum(1 for p in todays_preds if p.get("kal_mid") is not None and pd.notna(p.get("kal_mid"))),
        "pmus_matched": sum(1 for p in todays_preds if p.get("pmus_mid") is not None and pd.notna(p.get("pmus_mid")))
    }
    render_readme(today_str, now_et.date(), now_ct_str, todays_preds, power_rows, health)
    with open("docs/STATE.md", "w") as f:
        f.write(f"# STATE\nPhase: v2.5 Live (DK + Kalshi + Polymarket US + Paper Kelly)\nLast Run: {now_ct_str}\nStatus: Settled {settled_cnt}, Predicted {len(todays_preds)}, Kal {health['kal_matched']}/{health['games_today']}, PMUS {health['pmus_matched']}/{health['games_today']}.\n")

if __name__ == "__main__":
    try: run()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}"); exit(1)
