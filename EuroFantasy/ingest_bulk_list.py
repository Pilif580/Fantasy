
import pandas as pd
from pathlib import Path

base_dir = Path(__file__).resolve().parent
data_dir = base_dir / "data"
data_dir.mkdir(exist_ok=True)

def make_id(name):
    return abs(hash(name)) % 10_000_000

bulk = pd.read_csv(base_dir / "bulk_from_list.csv")

players, stats, salaries = [], [], []
for _, r in bulk.iterrows():
    if pd.isna(r.get("name")): 
        continue
    pid = make_id(str(r["name"]).strip())
    players.append({"player_id": pid, "name": r["name"], "team": r["team"], "positions": r["pos"]})
    stats.append({
        "player_id": pid,
        "date": "2025-10-19",
        "gp": float(r.get("gp", 0) or 0),
        "minutes": float(r.get("min_tot", 0) or 0),
        "pts": float(r.get("pts", 0) or 0),
        "reb": float(r.get("reb", 0) or 0),
        "ast": float(r.get("ast", 0) or 0),
        "stl": float(r.get("stl", 0) or 0),
        "blk": float(r.get("blk", 0) or 0),
        "tov": float(r.get("tov", 0) or 0),
        "fpt_total": float(r.get("fpt_total", 0) or 0),
        "plus": str(r.get("plus", ""))
    })
    round_id = 1
    price = float(r.get("cr", 0) or 0)
    salaries.append({"player_id": pid, "round": round_id, "price": price})

pd.DataFrame(players).to_csv(data_dir / "players.csv", index=False)
pd.DataFrame(stats).to_csv(data_dir / "stats.csv", index=False)
pd.DataFrame(salaries).to_csv(data_dir / "salaries.csv", index=False)

print("Updated players.csv, stats.csv, salaries.csv from bulk_from_list.csv")
