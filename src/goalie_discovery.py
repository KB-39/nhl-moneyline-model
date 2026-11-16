import os
import io
import re
import json
import requests
import pandas as pd

# R1 DISCOVERY SCRIPT: Read-only inspection of goalie endpoints & schemas. No fabricated keys.

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "Pragma": "no-cache"
}

def probe_moneypuck_goalies():
    out = ["1. MONEYPUCK all_goalies.csv PROBE:"]
    url = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_goalies.csv"
    headers = {**BROWSER_HEADERS, "Referer": "https://moneypuck.com/data.htm"}
    try:
        resp = requests.get(url, headers=headers, stream=True, timeout=30)
        out.append(f"  HTTP Status: {resp.status_code}")
        if resp.status_code == 200:
            lines = []
            for idx, line in enumerate(resp.iter_lines(decode_unicode=True)):
                if line:
                    lines.append(line)
                if idx >= 4:
                    break
            df = pd.read_csv(io.StringIO("\n".join(lines)))
            out.append(f"  Columns ({len(df.columns)}): {list(df.columns)}")
            out.append(f"  Sample Row: {json.dumps(df.iloc[0].to_dict(), default=str)}")
    except Exception as e:
        out.append(f"  ERROR: {e}")
    return "\n".join(out)

def probe_daily_faceoff():
    out = ["\n2. DAILY FACEOFF starting-goalies PROBE:"]
    url = "https://www.dailyfaceoff.com/starting-goalies"
    try:
        resp = requests.get(url, headers=BROWSER_HEADERS, timeout=30)
        out.append(f"  HTTP Status: {resp.status_code} | Bytes: {len(resp.text)}")
        if resp.status_code == 200:
            m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', resp.text, re.DOTALL)
            if m:
                data = json.loads(m.group(1))
                page_props = data.get("props", {}).get("pageProps", {})
                out.append(f"  __NEXT_DATA__ FOUND! pageProps keys: {list(page_props.keys())}")
                for k, v in page_props.items():
                    if isinstance(v, list) and len(v) > 0:
                        sample = json.dumps(v[0], default=str)[:1200]
                        out.append(f"  pageProps['{k}'] list len={len(v)} | first item: {sample}")
                    elif isinstance(v, dict):
                        out.append(f"  pageProps['{k}'] dict keys: {list(v.keys())}")
            else:
                out.append("  __NEXT_DATA__ NOT FOUND in HTML.")
                confirmed_hits = len(re.findall(r'Confirmed', resp.text, re.IGNORECASE))
                out.append(f"  'Confirmed' text occurrences: {confirmed_hits}")
    except Exception as e:
        out.append(f"  ERROR: {e}")
    return "\n".join(out)

def probe_nhl_boxscore():
    out = ["\n3. NHL API BOXSCORE GOALIE PROBE:"]
    gid = "2026020053"
    if os.path.exists("data/winner_predictions.csv"):
        try:
            dfp = pd.read_csv("data/winner_predictions.csv")
            if not dfp.empty:
                gid = str(int(dfp['game_id'].iloc[0]))
        except Exception:
            pass
    url = f"https://api-web.nhle.com/v1/gamecenter/{gid}/boxscore"
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        out.append(f"  Game {gid} HTTP Status: {resp.status_code}")
        if resp.status_code == 200:
            data = resp.json()
            pstats = data.get("playerByGameStats", {})
            out.append(f"  playerByGameStats keys: {list(pstats.keys())}")
            away_g = pstats.get("awayTeam", {}).get("goalies", [])
            out.append(f"  awayTeam goalies count: {len(away_g)}")
            if away_g:
                out.append(f"  Sample Goalie Entry: {json.dumps(away_g[0], default=str)}")
    except Exception as e:
        out.append(f"  ERROR: {e}")
    return "\n".join(out)

def run_discovery():
    report = "\n".join([
        "UPGRADE 4 — GOALIE ENDPOINT & SCHEMA DISCOVERY",
        "==============================================",
        probe_moneypuck_goalies(),
        probe_daily_faceoff(),
        probe_nhl_boxscore()
    ])
    print(report)
    os.makedirs("data/historical", exist_ok=True)
    with open("data/historical/goalie_discovery.txt", "w", encoding="utf-8") as f:
        f.write(report)

    with open("docs/STATE.md", "w") as f:
        f.write("# STATE\nPhase: Option A - Upgrade 4 Goalie Discovery\nStatus: Discovery report saved to data/historical/goalie_discovery.txt.\n")

if __name__ == "__main__":
    try:
        run_discovery()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
