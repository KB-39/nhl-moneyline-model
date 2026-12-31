import json
import requests

HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}

def run():
    urls = [
        "https://gateway.polymarket.us/v1/markets?limit=20&active=true&closed=false",
        "https://gateway.polymarket.us/v1/events?limit=20&active=true&closed=false",
        "https://gateway.polymarket.us/v1/sports/teams?limit=5&filters.league=nhl"
    ]
    for u in urls:
        print(f"\n=== PROBE: {u} ===", flush=True)
        try:
            r = requests.get(u, headers=HEADERS, timeout=15)
            print(f"HTTP {r.status_code}", flush=True)
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, dict):
                    print(f"Top keys: {list(data.keys())}", flush=True)
                    for k, v in data.items():
                        if isinstance(v, list) and v:
                            nhl_hits = [x for x in v if "nhl" in json.dumps(x).lower() or "hockey" in json.dumps(x).lower()]
                            sample = nhl_hits[0] if nhl_hits else v[0]
                            print(f"Key '{k}' len={len(v)} | nhl_hits={len(nhl_hits)}", flush=True)
                            print(f"Sample: {json.dumps(sample, default=str)[:1200]}", flush=True)
                            break
                else:
                    print(f"Type: {type(data)} | Snippet: {str(data)[:600]}", flush=True)
            else:
                print(f"Body: {r.text[:300]}", flush=True)
        except Exception as e:
            print(f"ERROR: {e}", flush=True)

    # Also test direct NHL slug search on /v1/markets
    for q in [
        "https://gateway.polymarket.us/v1/markets?limit=10&query=nhl",
        "https://gateway.polymarket.us/v1/markets?limit=10&filters.league=nhl",
        "https://gateway.polymarket.us/v1/markets?limit=10&league=nhl"
    ]:
        print(f"\n=== FILTER TEST: {q} ===", flush=True)
        try:
            r = requests.get(q, headers=HEADERS, timeout=15)
            print(f"HTTP {r.status_code} | len={len(r.text)}", flush=True)
            if r.status_code == 200:
                d = r.json()
                mkts = d.get("markets", d if isinstance(d, list) else [])
                print(f"markets count={len(mkts)}", flush=True)
                if mkts:
                    print(f"first={json.dumps(mkts[0], default=str)[:800]}", flush=True)
        except Exception as e:
            print(f"ERROR: {e}", flush=True)

if __name__ == "__main__":
    run()
