import json
import requests

HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}

def check(label, url):
    print(f"\n=== {label} ===", flush=True)
    print(url, flush=True)
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        print(f"HTTP {r.status_code}", flush=True)
        if r.status_code == 200:
            print(json.dumps(r.json(), indent=2, default=str)[:2000], flush=True)
        else:
            print(f"Body: {r.text[:300]}", flush=True)
    except Exception as e:
        print(f"ERROR: {e}", flush=True)

def run():
    check("SPORTS LIST", "https://gateway.polymarket.us/v1/sports")
    check("CAR@DET SLUG", "https://gateway.polymarket.us/v1/markets/slug/aec-nhl-car-det-2026-12-31")
    check("CAR@DET BBO", "https://gateway.polymarket.us/v1/markets/slug/aec-nhl-car-det-2026-12-31/bbo")
    check("CAR@DET BOOK", "https://gateway.polymarket.us/v1/markets/slug/aec-nhl-car-det-2026-12-31/book")
    check("NYR@DAL SLUG", "https://gateway.polymarket.us/v1/markets/slug/aec-nhl-nyr-dal-2026-12-31")
    check("NYR@DAL BBO", "https://gateway.polymarket.us/v1/markets/slug/aec-nhl-nyr-dal-2026-12-31/bbo")

if __name__ == "__main__":
    run()
