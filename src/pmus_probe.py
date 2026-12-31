import json
import requests

HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}

def run():
    url = "https://gateway.polymarket.us/v2/leagues/nhl/events"
    print(f"=== {url} ===", flush=True)
    r = requests.get(url, headers=HEADERS, timeout=15)
    print(f"HTTP {r.status_code}", flush=True)
    if r.status_code != 200:
        print(r.text[:400], flush=True)
        return

    data = r.json()
    print(f"Top keys: {list(data.keys()) if isinstance(data, dict) else type(data)}", flush=True)
    events = data.get("events", data if isinstance(data, list) else [])
    print(f"Events count: {len(events)}", flush=True)

    sample_ev = next((e for e in events if "2026-12-31" in json.dumps(e.get("slug", "")) or "2026-12-31" in str(e.get("startTime", ""))), events[0] if events else None)
    if not sample_ev:
        print("No sample event found.", flush=True)
        return

    print(f"Sample event keys: {list(sample_ev.keys())}", flush=True)
    print(f"slug={sample_ev.get('slug')} | title={sample_ev.get('title')} | startTime={sample_ev.get('startTime')}", flush=True)
    mkts = sample_ev.get("markets", [])
    print(f"markets count={len(mkts)}", flush=True)
    if mkts:
        m = mkts[0]
        mslug = m.get("slug")
        print(f"market[0] keys: {list(m.keys())}", flush=True)
        print(f"market[0] snippet: {json.dumps(m, default=str)[:1500]}", flush=True)
        if mslug:
            bbo_url = f"https://gateway.polymarket.us/v1/markets/{mslug}/bbo"
            print(f"\n=== BBO: {bbo_url} ===", flush=True)
            rb = requests.get(bbo_url, headers=HEADERS, timeout=15)
            print(f"HTTP {rb.status_code}", flush=True)
            print(json.dumps(rb.json(), indent=2, default=str)[:1500] if rb.status_code == 200 else rb.text[:300], flush=True)

if __name__ == "__main__":
    run()
