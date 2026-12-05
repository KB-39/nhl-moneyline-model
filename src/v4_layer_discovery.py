import os
import io
import json
import requests
import pandas as pd
from datetime import datetime, timedelta
import pytz

# R1 DISCOVERY: Verifies live ESPN Odds, ESPN Injuries, MoneyPuck skaters/goalies schemas,
# and NHL boxscore skater fields before building any v3/v4 backtests or live integration.

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Referer": "https://moneypuck.com/data.htm"
}

def probe_espn_scoreboard():
    tz = pytz.timezone("US/Eastern")
    today_dt = datetime.now(tz).date()
    dates = [today_dt.strftime("%Y%m%d"), (today_dt + timedelta(days=1)).strftime("%Y%m%d")]
    out = ["1. ESPN NHL SCOREBOARD & ODDS PROBE:"]

    for d in dates:
        url = f"https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates={d}"
        try:
            r = requests.get(url, headers={"User-Agent": HEADERS["User-Agent"]}, timeout=15)
            out.append(f"  Date {d} -> HTTP {r.status_code}")
            if r.status_code == 200:
                events = r.json().get("events", [])
                out.append(f"  Events count: {len(events)}")
                if events:
                    # Pick first pregame event if available, else first event
                    ev = next((e for e in events if e.get("status", {}).get("type", {}).get("state", "").lower() == "pre"), events[0])
                    comp = (ev.get("competitions") or [{}])[0]
                    comps = comp.get("competitors", [])
                    teams_info = [
                        {
                            "homeAway": c.get("homeAway"),
                            "abbrev": c.get("team", {}).get("abbreviation"),
                            "displayName": c.get("team", {}).get("displayName")
                        } for c in comps
                    ]
                    odds = comp.get("odds", [])
                    out.append(f"  Sample State: {ev.get('status', {}).get('type', {}).get('state')} | Teams: {json.dumps(teams_info)}")
                    out.append(f"  Odds count: {len(odds)}")
                    if odds:
                        out.append(f"  Sample Odds[0]: {json.dumps(odds[0], default=str)[:1500]}")
                    # Collect all team abbreviations seen across all events
                    seen_abbrs = sorted({
                        c.get("team", {}).get("abbreviation", "")
                        for e in events
                        for c in (e.get("competitions") or [{}])[0].get("competitors", [])
                    })
                    out.append(f"  ESPN Abbrevs on {d}: {seen_abbrs}")
        except Exception as e:
            out.append(f"  Date {d} ERROR: {e}")
    return "\n".join(out)

def probe_espn_injuries():
    out = ["\n2. ESPN NHL INJURIES PROBE:"]
    url = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries"
    try:
        r = requests.get(url, headers={"User-Agent": HEADERS["User-Agent"]}, timeout=15)
        out.append(f"  HTTP {r.status_code}")
        if r.status_code == 200:
            data = r.json()
            out.append(f"  Top keys: {list(data.keys())}")
            inj_teams = data.get("injuries", [])
            out.append(f"  Teams with injuries listed: {len(inj_teams)}")
            statuses = set()
            sample_item = None
            for t in inj_teams:
                for inj in t.get("injuries", []):
                    st = inj.get("status")
                    if st:
                        statuses.add(str(st))
                    if sample_item is None:
                        sample_item = {
                            "team_keys": list(t.keys()),
                            "displayName": t.get("displayName"),
                            "injury_sample": inj
                        }
            out.append(f"  Distinct injury statuses: {sorted(statuses)}")
            if sample_item:
                out.append(f"  Sample Injury Entry: {json.dumps(sample_item, default=str)[:1500]}")
    except Exception as e:
        out.append(f"  ERROR: {e}")
    return "\n".join(out)

def probe_moneypuck_skaters_goalies():
    out = ["\n3. MONEYPUCK SKATERS & GOALIES SCHEMA PROBE:"]
    for label, url in [
        ("2025 Skaters", "https://moneypuck.com/moneypuck/playerData/seasonSummary/2025/regular/skaters.csv"),
        ("2026 Skaters", "https://moneypuck.com/moneypuck/playerData/seasonSummary/2026/regular/skaters.csv"),
        ("2025 Goalies", "https://moneypuck.com/moneypuck/playerData/seasonSummary/2025/regular/goalies.csv")
    ]:
        try:
            r = requests.get(url, headers=HEADERS, timeout=25)
            out.append(f"  {label}: HTTP {r.status_code}")
            if r.status_code == 200:
                df = pd.read_csv(io.StringIO(r.text))
                out.append(f"  Shape: {df.shape}")
                out.append(f"  Columns ({len(df.columns)}): {list(df.columns)}")
                df_all = df[df['situation'] == 'all'] if 'situation' in df.columns else df
                if not df_all.empty:
                    top_row = df_all.sort_values('icetime', ascending=False).iloc[0].to_dict() if 'icetime' in df_all.columns else df_all.iloc[0].to_dict()
                    out.append(f"  Top Icetime ('all') Sample: {json.dumps(top_row, default=str)[:1500]}")
        except Exception as e:
            out.append(f"  {label} ERROR: {e}")
    return "\n".join(out)

def probe_nhl_boxscore_skaters():
    out = ["\n4. NHL API BOXSCORE SKATER SCHEMA PROBE:"]
    gid = "2026020326"
    if os.path.exists("data/winner_settlements.csv"):
        try:
            dfs = pd.read_csv("data/winner_settlements.csv")
            if not dfs.empty:
                gid = str(int(dfs['game_id'].iloc[-1]))
        except Exception:
            pass
    url = f"https://api-web.nhle.com/v1/gamecenter/{gid}/boxscore"
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        out.append(f"  Game {gid}: HTTP {r.status_code}")
        if r.status_code == 200:
            pstats = r.json().get("playerByGameStats", {})
            away_t = pstats.get("awayTeam", {})
            out.append(f"  awayTeam keys: {list(away_t.keys())}")
            fwds = away_t.get("forwards", [])
            defs = away_t.get("defense", [])
            out.append(f"  forwards count={len(fwds)} | defense count={len(defs)}")
            if fwds:
                out.append(f"  Sample forward: {json.dumps(fwds[0], default=str)}")
    except Exception as e:
        out.append(f"  ERROR: {e}")
    return "\n".join(out)

def run():
    report = "\n".join([
        "V4 MULTI-LAYER DISCOVERY REPORT (R1)",
        "====================================",
        probe_espn_scoreboard(),
        probe_espn_injuries(),
        probe_moneypuck_skaters_goalies(),
        probe_nhl_boxscore_skaters()
    ])
    print(report)
    os.makedirs("data/historical", exist_ok=True)
    with open("data/historical/v4_discovery.txt", "w", encoding="utf-8") as f:
        f.write(report)
    with open("docs/STATE.md", "w") as f:
        f.write("# STATE\nPhase: v4 Layer Discovery (Step 1)\nStatus: ESPN Odds, ESPN Injuries, and MoneyPuck Skaters/Goalies schemas probed.\n")

if __name__ == "__main__":
    try:
        run()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
