import os
import json
import requests
from datetime import datetime
import pytz

def run_probe():
    tz = pytz.timezone("US/Eastern")
    today_str = datetime.now(tz).strftime("%Y-%m-%d")
    url = f"https://api-web.nhle.com/v1/standings/{today_str}"
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}

    resp = requests.get(url, headers=headers, timeout=20)
    out = [f"NHL STANDINGS PROBE ({url})", f"HTTP Status: {resp.status_code}"]

    if resp.status_code == 200:
        data = resp.json()
        rows = data.get("standings", [])
        out.append(f"Teams count: {len(rows)}")
        if rows:
            out.append(f"Keys: {list(rows[0].keys())}")
            out.append(f"Sample Row: {json.dumps(rows[0], indent=2, default=str)}")
    else:
        out.append(f"Body snippet: {resp.text[:300]}")

    report = "\n".join(out)
    print(report)
    os.makedirs("data/historical", exist_ok=True)
    with open("data/historical/standings_probe.txt", "w", encoding="utf-8") as f:
        f.write(report)

    with open("docs/STATE.md", "w") as f:
        f.write("# STATE\nPhase: Option A - Standings Probe (R1)\nStatus: Standings endpoint probed.\n")

if __name__ == "__main__":
    try:
        run_probe()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
