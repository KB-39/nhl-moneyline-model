import re
import json
import requests

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Accept": "application/json"
}

def probe_kalshi():
    print("=== 1. KALSHI KXNHLGAME PROBE ===", flush=True)
    for base in [
        "https://api.elections.kalshi.com/trade-api/v2",
        "https://external-api.kalshi.com/trade-api/v2"
    ]:
        url = f"{base}/events?series_ticker=KXNHLGAME&status=open&with_nested_markets=true&limit=20"
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            print(f"URL: {base} -> HTTP {r.status_code}", flush=True)
            if r.status_code == 200:
                events = r.json().get("events", [])
                print(f"Open KXNHLGAME events: {len(events)}", flush=True)
                if events:
                    ev = events[0]
                    print(f"Sample event ticker={ev.get('event_ticker')} | title={ev.get('title')} | sub={ev.get('sub_title')}", flush=True)
                    mkts = ev.get("markets", [])
                    print(f"Nested markets count: {len(mkts)}", flush=True)
                    if mkts:
                        m = mkts[0]
                        keep = {k: m.get(k) for k in [
                            "ticker", "title", "yes_sub_title", "status",
                            "yes_bid", "yes_ask", "no_bid", "no_ask",
                            "yes_bid_dollars", "yes_ask_dollars", "last_price",
                            "last_price_dollars", "volume", "volume_fp", "liquidity"
                        ] if k in m}
                        print(f"Market keys ({len(m)}): {sorted(m.keys())[:25]}", flush=True)
                        print(f"Sample market prices: {json.dumps(keep)}", flush=True)
                return
        except Exception as e:
            print(f"ERROR on {base}: {e}", flush=True)

def probe_polymarket():
    print("\n=== 2. POLYMARKET GAMMA NHL PROBE ===", flush=True)
    for url in [
        "https://gamma-api.polymarket.com/events?tag_slug=nhl&active=true&closed=false&limit=20",
        "https://gamma-api.polymarket.com/events?tag=nhl&active=true&closed=false&limit=20"
    ]:
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            print(f"URL: {url} -> HTTP {r.status_code}", flush=True)
            if r.status_code == 200:
                events = r.json()
                print(f"Events count: {len(events) if isinstance(events, list) else type(events)}", flush=True)
                if isinstance(events, list) and events:
                    ev = events[0]
                    print(f"Sample title={ev.get('title')} | slug={ev.get('slug')} | endDate={ev.get('endDate')}", flush=True)
                    mkts = ev.get("markets", [])
                    if mkts:
                        m = mkts[0]
                        keep = {k: m.get(k) for k in [
                            "question", "outcomes", "outcomePrices", "bestBid", "bestAsk",
                            "lastTradePrice", "volume", "spread", "sportsMarketType"
                        ] if k in m}
                        print(f"Sample market: {json.dumps(keep, default=str)[:800]}", flush=True)
                if isinstance(events, list) and events:
                    return
        except Exception as e:
            print(f"ERROR on {url}: {e}", flush=True)

def probe_dfo():
    print("\n=== 3. DAILY FACEOFF 0/8 CHECK ===", flush=True)
    try:
        r = requests.get(
            "https://www.dailyfaceoff.com/starting-goalies",
            headers={"User-Agent": HEADERS["User-Agent"], "Cache-Control": "no-cache"},
            timeout=15
        )
        print(f"HTTP {r.status_code} | Bytes: {len(r.text)}", flush=True)
        m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, re.DOTALL)
        if m:
            props = json.loads(m.group(1)).get("props", {}).get("pageProps", {})
            items = props.get("data", [])
            print(f"date={props.get('date')} | items={len(items)}", flush=True)
            if items:
                it = items[0]
                print(f"Sample: {it.get('awayTeamAbbreviation')}@{it.get('homeTeamAbbreviation')} | {it.get('awayGoalieName')} ({it.get('awayNewsStrengthName')}) vs {it.get('homeGoalieName')} ({it.get('homeNewsStrengthName')})", flush=True)
        else:
            print("__NEXT_DATA__ NOT FOUND", flush=True)
    except Exception as e:
        print(f"ERROR: {e}", flush=True)

if __name__ == "__main__":
    probe_kalshi()
    probe_polymarket()
    probe_dfo()
