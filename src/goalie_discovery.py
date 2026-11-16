import os
import io
import re
import json
import requests
import pandas as pd

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "Pragma": "no-cache"
}

def probe_moneypuck_links():
    out = ["1. MONEYPUCK data.htm CSV LINKS:"]
    try:
        resp = requests.get("https://moneypuck.com/data.htm", headers=BROWSER_HEADERS, timeout=20)
        out.append(f"  HTTP Status: {resp.status_code}")
        csv_links = sorted(set(re.findall(r'href=["\']([^"\']*\.csv)["\']', resp.text, re.IGNORECASE)))
        out.append(f"  CSV links found ({len(csv_links)}):")
        for link in csv_links:
            out.append(f"    {link}")
    except Exception as e:
        out.append(f"  ERROR: {e}")

    out.append("\n2. MONEYPUCK 2026 seasonSummary/goalies.csv PROBE:")
    url = "https://moneypuck.com/moneypuck/playerData/seasonSummary/2026/regular/goalies.csv"
    try:
        resp = requests.get(url, headers={**BROWSER_HEADERS, "Referer": "https://moneypuck.com/data.htm"}, timeout=20)
        out.append(f"  HTTP Status: {resp.status_code}")
        if resp.status_code == 200:
            df = pd.read_csv(io.StringIO(resp.text))
            out.append(f"  Shape: {df.shape}")
            out.append(f"  Columns ({len(df.columns)}): {list(df.columns)}")
            if not df.empty:
                out.append(f"  Sample Row: {json.dumps(df.iloc[0].to_dict(), default=str)}")
    except Exception as e:
        out.append(f"  ERROR: {e}")
    return "\n".join(out)

def probe_daily_faceoff_full_item():
    out = ["\n3. DAILY FACEOFF FULL SCHEMA (pageProps['data'][0]):"]
    url = "https://www.dailyfaceoff.com/starting-goalies"
    try:
        resp = requests.get(url, headers=BROWSER_HEADERS, timeout=30)
        out.append(f"  HTTP Status: {resp.status_code}")
        m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', resp.text, re.DOTALL)
        if m:
            data = json.loads(m.group(1))
            items = data.get("props", {}).get("pageProps", {}).get("data", [])
            out.append(f"  Matchups count: {len(items)}")
            if items:
                cleaned = {k: v for k, v in items[0].items() if not (isinstance(v, str) and v.startswith("http"))}
                out.append(f"  Cleaned Keys & Values: {json.dumps(cleaned, indent=2, default=str)}")
    except Exception as e:
        out.append(f"  ERROR: {e}")
    return "\n".join(out)

def run_discovery():
    report = "\n".join([
        "UPGRADE 4 — GOALIE DISCOVERY PASS 2",
        "====================================",
        probe_moneypuck_links(),
        probe_daily_faceoff_full_item()
    ])
    print(report)
    os.makedirs("data/historical", exist_ok=True)
    with open("data/historical/goalie_discovery.txt", "w", encoding="utf-8") as f:
        f.write(report)
    with open("docs/STATE.md", "w") as f:
        f.write("# STATE\nPhase: Option A - Upgrade 4 Goalie Discovery (Pass 2)\nStatus: Discovery pass 2 saved to data/historical/goalie_discovery.txt.\n")

if __name__ == "__main__":
    try:
        run_discovery()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
