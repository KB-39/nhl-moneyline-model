import os
from datetime import datetime
import pytz

HANDOFF_HEADER = """# NHL QUANT PREDICTOR (v2.5) — MASTER CODEBASE & SESSION BUNDLE

> **Note for the AI Model:** This is a complete, self-contained handoff bundle generated directly from the repository. It contains the operational guidelines, active architecture, live performance metrics, and the full source code for every active file.

---

## 1. USER CONTEXT & ENVIRONMENT
- Developed & managed exclusively from an iPhone (Safari on github.com and GitHub iOS app).
- Runs automatically via GitHub Actions (Python 3.11, ubuntu-latest).
- Repository architecture: Single private GitHub repo, zero local terminal, zero external database, zero paid API keys.

## 2. STRICT OPERATING RULES FOR THE AI
1. iPhone Compatibility: Provide complete files with the file path on line 1 of the code block. Never send code fragments or diffs.
2. Zero Fabrication (R1): Never invent APIs, endpoints, JSON keys, or statistics. All feeds must be verified.
3. Temporal Integrity (R2): Strictly enforce no-lookahead bias (gameDate < today_int, shift(1), pregame-only odds).
4. Parameters from Data (R4): Never guess weights or tuning parameters. All math must be derived from data via chronological validation and 1,000-iteration block bootstrapping.
5. Mode = Paper for Betting: Real-money bets are not placed by automated code; betting execution is strictly tracked via `MODE=PAPER` Quarter-Kelly ledgers.
6. Communication: Keep explanations short, tactical, and quant-driven. End every reply with the single next step.

## 3. ACTIVE ARCHITECTURE & PRODUCTION SUMMARY
- Active Engine: `src/winner_engine.py` (runs 3x daily: 8:00 AM, 12:30 PM, 4:30 PM CT via `.github/workflows/winner_daily.yml`).
- Mathematical Model (v2): Exponential Recency Decay (HL=35, OffseasonKeep=0.35, C=2.0, Platt=False) trained on 2016-2025 official NHL-API reconciled targets (14,866 games, shootout bug fixed).
- Feeds: NHL API (schedules/scores/standings), Daily Faceoff (goalies + [S]/🚨[BU] badges), MoneyPuck (decayed 5v5/GSAx/PP/PK/Finishing), ESPN Odds (DraftKings ML), Kalshi (KXNHLGAME fee-adjusted maker/taker), Polymarket US (gateway.polymarket.us 0% maker), ESPN Injuries + MoneyPuck star skaters.
- Live Record (v2): 164-119 (58.0% Win Rate) | Brier: 0.24141 (+3.4% skill vs 50/50). December: 123-83 (59.7%), Brier: 0.23656.

---

# ACTIVE REPOSITORY FILES
"""

ACTIVE_FILES = [
    "requirements.txt",
    ".github/workflows/winner_daily.yml",
    "data/historical/v2_winner_config.json",
    "docs/STATE.md",
    "src/winner_engine.py",
]

def build_bundle():
    tz = pytz.timezone("US/Central")
    now_str = datetime.now(tz).strftime("%Y-%m-%d %I:%M %p CT")
    
    bundle_parts = [
        HANDOFF_HEADER,
        f"\n**Bundle Generated:** {now_str}\n"
    ]
    
    for rel_path in ACTIVE_FILES:
        if os.path.exists(rel_path):
            with open(rel_path, "r", encoding="utf-8") as f:
                content = f.read()
            ext = rel_path.split(".")[-1]
            lang = "python" if ext == "py" else ("yaml" if ext in ("yml", "yaml") else ("json" if ext == "json" else "text"))
            bundle_parts.append(f"\n## File: `{rel_path}`\n\n```{lang}\n{content.strip()}\n```\n")
        else:
            bundle_parts.append(f"\n## File: `{rel_path}` (NOT FOUND)\n")
            
    os.makedirs("docs", exist_ok=True)
    out_path = "docs/CODEBASE_BUNDLE.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(bundle_parts) + "\n")
    print(f"-> Successfully created {out_path} ({len(''.join(bundle_parts))} chars).")

if __name__ == "__main__":
    build_bundle()
