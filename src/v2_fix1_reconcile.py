import os
import io
import time
import pytz
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

# R1/R2/R7: Reconciles official NHL API final winners (including OT & Shootouts)
# against MoneyPuck all_teams.csv for 2015-2026 without modifying live production files.

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}

def polite_get(url, timeout=20, max_retries=4):
    for attempt in range(max_retries):
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        if resp.status_code == 429:
            wait = 5 * (attempt + 1)
            print(f"  Rate limited (429), sleeping {wait}s...")
            time.sleep(wait)
            continue
        return resp
    return resp

def schedule_has_scores():
    try:
        r = polite_get("https://api-web.nhle.com/v1/schedule/2023-10-14", timeout=15)
        if r.status_code == 200:
            for day in r.json().get("gameWeek", []):
                for g in day.get("games", []):
                    if g.get("gameState") in ["FINAL", "OFF"]:
                        ht = g.get("homeTeam", {})
                        at = g.get("awayTeam", {})
                        if "score" in ht and "score" in at:
                            return True
    except Exception:
        pass
    return False

def fetch_schedule_anchor(anchor_str):
    time.sleep(0.08)
    url = f"https://api-web.nhle.com/v1/schedule/{anchor_str}"
    out = {}
    try:
        r = polite_get(url, timeout=20)
        if r.status_code == 200:
            for day in r.json().get("gameWeek", []):
                for g in day.get("games", []):
                    if g.get("gameState") in ["FINAL", "OFF"]:
                        ht = g.get("homeTeam", {})
                        at = g.get("awayTeam", {})
                        if "score" in ht and "score" in at:
                            out[int(g["id"])] = (
                                int(ht["score"]),
                                int(at["score"]),
                                g.get("gameOutcome", {}).get("lastPeriodType", "")
                            )
    except Exception:
        pass
    return out

def fetch_score_date(date_str):
    time.sleep(0.08)
    url = f"https://api-web.nhle.com/v1/score/{date_str}"
    out = {}
    try:
        r = polite_get(url, timeout=20)
        if r.status_code == 200:
            for g in r.json().get("games", []):
                if g.get("gameState") in ["FINAL", "OFF"]:
                    ht = g.get("homeTeam", {})
                    at = g.get("awayTeam", {})
                    if "score" in ht and "score" in at:
                        out[int(g["id"])] = (
                            int(ht["score"]),
                            int(at["score"]),
                            g.get("gameOutcome", {}).get("lastPeriodType", "")
                        )
    except Exception:
        pass
    return out

def run_reconcile():
    tz_et = pytz.timezone("US/Eastern")
    today_int = int(datetime.now(tz_et).strftime("%Y%m%d"))

    print("Downloading MoneyPuck all_teams.csv...")
    r_mp = polite_get("https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv", timeout=60)
    r_mp.raise_for_status()
    df = pd.read_csv(io.StringIO(r_mp.text))

    df_home = df[
        (df['season'] >= 2015) &
        (df['gameDate'] < today_int) &
        (df['situation'] == 'all') &
        (df['home_or_away'] == 'HOME')
    ][['gameId', 'season', 'gameDate', 'playoffGame', 'team', 'opposingTeam', 'goalsFor', 'goalsAgainst']].copy()

    df_home.drop_duplicates(subset=['gameId'], inplace=True)
    df_home.sort_values(['gameDate', 'gameId'], inplace=True)
    df_home['date_str'] = pd.to_datetime(df_home['gameDate'].astype(str), format='%Y%m%d').dt.strftime('%Y-%m-%d')

    unique_dates = sorted(df_home['date_str'].unique().tolist())
    print(f"Found {len(df_home)} games across {len(unique_dates)} dates (2015-2026).")

    nhl_results = {}
    use_weekly = schedule_has_scores()
    print(f"Weekly schedule endpoint includes final scores: {use_weekly}")

    if use_weekly:
        anchors = []
        covered = set()
        for d_str in unique_dates:
            if d_str not in covered:
                anchors.append(d_str)
                d_obj = datetime.strptime(d_str, "%Y-%m-%d").date()
                for k in range(7):
                    covered.add((d_obj + timedelta(days=k)).strftime("%Y-%m-%d"))

        print(f"Fetching {len(anchors)} weekly NHL schedule windows...")
        with ThreadPoolExecutor(max_workers=4) as ex:
            futures = [ex.submit(fetch_schedule_anchor, a) for a in anchors]
            done = 0
            for fut in as_completed(futures):
                done += 1
                nhl_results.update(fut.result())
                if done % 100 == 0 or done == len(anchors):
                    print(f"  Weekly progress: {done}/{len(anchors)}")

        # Fallback fetch via score/{date} for any dates still missing games
        missing_dates = sorted(df_home[~df_home['gameId'].isin(nhl_results.keys())]['date_str'].unique().tolist())
        if missing_dates:
            print(f"Reconciling {len(missing_dates)} remaining dates via /v1/score/...")
            with ThreadPoolExecutor(max_workers=4) as ex:
                for fut in as_completed([ex.submit(fetch_score_date, d) for d in missing_dates]):
                    nhl_results.update(fut.result())
    else:
        print(f"Fetching {len(unique_dates)} daily scoreboards via /v1/score/...")
        with ThreadPoolExecutor(max_workers=5) as ex:
            futures = [ex.submit(fetch_score_date, d) for d in unique_dates]
            done = 0
            for fut in as_completed(futures):
                done += 1
                nhl_results.update(fut.result())
                if done % 250 == 0 or done == len(unique_dates):
                    print(f"  Daily progress: {done}/{len(unique_dates)}")

    # Map official NHL results onto MoneyPuck games
    df_home['nhl_home_score'] = df_home['gameId'].map(lambda x: nhl_results[x][0] if x in nhl_results else np.nan)
    df_home['nhl_away_score'] = df_home['gameId'].map(lambda x: nhl_results[x][1] if x in nhl_results else np.nan)
    df_home['outcome_type'] = df_home['gameId'].map(lambda x: nhl_results[x][2] if x in nhl_results else "")

    matched = df_home.dropna(subset=['nhl_home_score', 'nhl_away_score']).copy()
    matched['nhl_home_score'] = matched['nhl_home_score'].astype(int)
    matched['nhl_away_score'] = matched['nhl_away_score'].astype(int)
    matched['home_win'] = (matched['nhl_home_score'] > matched['nhl_away_score']).astype(int)

    match_rate = len(matched) / len(df_home)
    if match_rate < 0.98:
        print(f"CRITICAL FAILURE: Only matched {len(matched)}/{len(df_home)} ({match_rate:.2%}) games with NHL API.")
        exit(1)

    # Audit comparison vs old buggy MoneyPuck target (goalsFor > goalsAgainst)
    matched['old_buggy_target'] = (matched['goalsFor'] > matched['goalsAgainst']).astype(int)
    matched['mp_tie'] = (matched['goalsFor'] == matched['goalsAgainst'])

    mp_ties = matched[matched['mp_tie']]
    home_so_fixed = int((mp_ties['home_win'] == 1).sum())
    away_so_confirmed = int((mp_ties['home_win'] == 0).sum())
    non_tie_mismatch = int((matched[~matched['mp_tie']]['old_buggy_target'] != matched[~matched['mp_tie']]['home_win']).sum())
    total_flipped = int((matched['old_buggy_target'] != matched['home_win']).sum())

    modern_pre = matched[(matched['season'] >= 2016) & (matched['season'] < 2023)]
    modern_ho = matched[matched['season'] >= 2023]

    hfa_old_ho = modern_ho['old_buggy_target'].mean()
    hfa_true_ho = modern_ho['home_win'].mean()
    hfa_true_pre = modern_pre['home_win'].mean()

    os.makedirs("data/historical", exist_ok=True)
    out_cols = ['gameId', 'season', 'gameDate', 'playoffGame', 'nhl_home_score', 'nhl_away_score', 'home_win']
    matched[out_cols].to_csv("data/historical/nhl_targets_2015_2026.csv.gz", index=False, compression="gzip")

    report = "\n".join([
        "V2 FIX 1 — NHL API TARGET RECONCILIATION AUDIT (2015-2026)",
        "==========================================================",
        f"Total MoneyPuck Games (2015-2026): {len(df_home)}",
        f"Reconciled with NHL API          : {len(matched)} ({match_rate:.2%})",
        "",
        "SHOOTOUT / TARGET BUG AUDIT:",
        f"  MoneyPuck Tie Rows (goalsFor == goalsAgainst): {len(mp_ties)} ({len(mp_ties)/len(matched):.2%})",
        f"    -> Home Shootout Wins Mislabeled as 0 (FIXED): {home_so_fixed}",
        f"    -> Away Shootout Wins (Confirmed 0)          : {away_so_confirmed}",
        f"  Non-Tie Target Discrepancies                   : {non_tie_mismatch}",
        f"  TOTAL CORRUPTED TARGET LABELS FIXED            : {total_flipped}",
        "",
        "HOME ICE ADVANTAGE REALITY CHECK:",
        f"  2016-2022 True Home Win %   : {hfa_true_pre:.2%}",
        f"  2023-2026 Old Buggy HFA     : {hfa_old_ho:.2%}",
        f"  2023-2026 True Official HFA : {hfa_true_ho:.2%}",
        "",
        "ARTIFACT SAVED: data/historical/nhl_targets_2015_2026.csv.gz"
    ])

    print(report)
    with open("data/historical/v2_fix1_report.txt", "w") as f:
        f.write(report)

    with open("docs/STATE.md", "w") as f:
        f.write(
            f"# STATE\nPhase: v2 Fix 1 - Target Reconciliation Complete\n"
            f"Status: Reconciled {len(matched)}/{len(df_home)} games ({match_rate:.2%}); fixed {total_flipped} mislabeled shootout winners.\n"
        )

if __name__ == "__main__":
    try:
        run_reconcile()
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
