import os
import io
import json
import requests
import pandas as pd

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Referer": "https://moneypuck.com/data.htm"
}

def probe_url(label, url):
    out = [f"{label}: {url}"]
    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        out.append(f"  HTTP Status: {resp.status_code}")
        if resp.status_code == 200:
            df = pd.read_csv(io.StringIO(resp.text))
            out.append(f"  Shape: {df.shape}")
            out.append(f"  Columns ({len(df.columns)}): {list(df.columns)}")
            if not df.empty:
                out.append(f"  Last Row: {json.dumps(df.iloc[-1].to_dict(), default=str)}")
    except Exception as e:
        out.append(f"  ERROR: {e}")
    return "\n".join(out)

def run_discovery():
    report = "\n\n".join([
        "UPGRADE 4 — GOALIE GAME-BY-GAME SCHEMA DISCOVERY (PASS 3)",
        "=========================================================",
        probe_url("1. REGULAR GOALIE GAME-BY-GAME (Shesterkin 8478048)",
                  "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/regular/goalies/8478048.csv"),
        probe_url("2. PLAYOFF GOALIE GAME-BY-GAME (Shesterkin 8478048)",
                  "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/playoffs/goalies/8478048.csv"),
        probe_url("3. ALL PLAYERS LOOKUP",
                  "https://moneypuck.com/moneypuck/playerData/playerBios/allPlayersLookup.csv")
    ])
    print(report)
    os.makedirs("data/historical", exist_ok=True)
    with open("data/historical/goalie_discovery.txt", "w", encoding="utf-8") as f:
        f.write(report)
    with open("docs/STATE.md", "w") as f:
        f.write("# STATE\nPhase: Option A - Upgrade 4 Goalie Discovery (Pass 3)\nStatus: Game-by-game goalie schema probe saved to data/historical/goalie_discovery.txt.\n")

if __name__ == "__main__":
    try:
        run_discovery()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
