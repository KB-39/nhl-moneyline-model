import io
import requests
import pandas as pd

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Referer": "https://moneypuck.com/data.htm"
}

def run():
    print("=== all_teams.csv (season == 2026, situation == 'all') ===", flush=True)
    r = requests.get(
        "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv",
        headers=HEADERS, timeout=60
    )
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df26 = df[(df['season'] == 2026) & (df['situation'] == 'all')]

    summary = df26.groupby('team').agg(
        games=('gameId', 'nunique'),
        min_date=('gameDate', 'min'),
        max_date=('gameDate', 'max')
    ).sort_values(['max_date', 'games'])

    print(f"Unique teams in season 2026: {len(summary)}", flush=True)
    print(summary.to_string(), flush=True)

    print("\n=== all_teams.csv (season == 2025 teams) ===", flush=True)
    df25 = df[(df['season'] == 2025) & (df['situation'] == 'all')]
    print(sorted(df25['team'].unique().tolist()), flush=True)

    print("\n=== seasonSummary/2026/regular/teams.csv ===", flush=True)
    r2 = requests.get(
        "https://moneypuck.com/moneypuck/playerData/seasonSummary/2026/regular/teams.csv",
        headers=HEADERS, timeout=20
    )
    print(f"HTTP {r2.status_code}", flush=True)
    if r2.status_code == 200:
        df_sum = pd.read_csv(io.StringIO(r2.text))
        df_sall = df_sum[df_sum['situation'] == 'all'] if 'situation' in df_sum.columns else df_sum
        print(f"Unique teams: {df_sall['team'].nunique()} -> {sorted(df_sall['team'].unique().tolist())}", flush=True)
        cols = [c for c in ['team', 'games_played'] if c in df_sall.columns]
        if cols:
            print(df_sall[cols].sort_values('team').to_string(index=False), flush=True)

if __name__ == "__main__":
    run()
