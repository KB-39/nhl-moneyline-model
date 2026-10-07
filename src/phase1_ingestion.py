import os
import pandas as pd
import json

def run_ingestion():
    os.makedirs("data/historical", exist_ok=True)
    url = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv"
    print(f"Downloading MoneyPuck data from {url}...")
    
    # Load directly into memory to avoid committing a 70MB file to Git
    df = pd.read_csv(url)
    print(f"-> SUCCESS: Downloaded shape: {df.shape}")
    
    # Discover the schema (R1: No fabricated schema)
    schema = {col: str(dtype) for col, dtype in df.dtypes.items()}
    
    situations = df['situation'].unique().tolist() if 'situation' in df.columns else ["UNVERIFIED: no situation column"]
    
    discovery = {
        "row_count": len(df),
        "columns": schema,
        "situations": situations,
        "sample_row": df.iloc[-1].to_dict() if len(df) > 0 else {}
    }
    
    with open("data/historical/mp_discovery.json", "w") as f:
        json.dump(discovery, f, indent=2)
        
    print("-> SUCCESS: MoneyPuck schema and discovery artifact saved.")
    
    state_content = """# STATE
Phase: 1
Status: MoneyPuck data ingested and audited. Schema discovered.
"""
    with open("docs/STATE.md", "w") as f:
        f.write(state_content)

if __name__ == "__main__":
    print("--- RUNNING PHASE 1 HISTORICAL INGESTION ---")
    try:
        run_ingestion()
        print("--- PHASE 1 COMPLETE ---")
    except Exception as e:
        print(f"CRITICAL FAILURE: {e}")
        exit(1)
