import os
import sys
import pandas as pd
import numpy as np
import yaml
from collections import defaultdict
import unicodedata
import re



# ILP optimizer
try:
    from pulp import LpMaximize, LpProblem, LpVariable, lpSum, LpBinary, PULP_CBC_CMD, LpStatus
except ImportError:
    raise SystemExit("Please install PuLP first: pip install pulp")

# ----------------------
# Load data & config
# ----------------------
PLAYERS_CSV = "data/players.csv"
STATS_CSV = "data/stats.csv"
SALARIES_CSV = "data/salaries.csv"
COACHES_CSV = "data/coaches.csv"
MATCHUPS_CSV = "data/matchups.csv"
PLAYERS_NOTES_CSV = "data/players_notes.csv"
TEAM_NOTES_CSV = "data/team_notes.csv"
INJURIES_CSV = "data/injuries.csv"
CONFIG_YAML = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"

players = pd.read_csv(PLAYERS_CSV)
stats = pd.read_csv(STATS_CSV, parse_dates=["date"])
salaries = pd.read_csv(SALARIES_CSV)

with open(CONFIG_YAML, "r") as f:
    cfg = yaml.safe_load(f)

round_id = cfg["round"]
salary_cap = cfg["salary_cap"]
team_limit = cfg["team_limit"]
slots = cfg["slots"]
scoring = cfg["scoring"]
alpha = cfg["minutes_ewma_alpha"]
min_games_for_ewma = cfg.get("min_games_for_ewma", 2)
use_fpt_as_projection = cfg.get("use_fpt_as_projection", True)

# Merge salaries into players for the current round
players = players.merge(
    salaries[salaries["round"] == round_id][["player_id","price"]],
    on="player_id",
    how="left"
)

# Drop players without price for this round
players = players.dropna(subset=["price"]).reset_index(drop=True)

# Optional files
matchups = pd.read_csv(MATCHUPS_CSV) if os.path.exists(MATCHUPS_CSV) else pd.DataFrame()
players_notes = pd.read_csv(PLAYERS_NOTES_CSV) if os.path.exists(PLAYERS_NOTES_CSV) else pd.DataFrame(columns=["player_id","notes"])
team_notes = pd.read_csv(TEAM_NOTES_CSV) if os.path.exists(TEAM_NOTES_CSV) else pd.DataFrame(columns=["team","notes"])
injuries = pd.read_csv(INJURIES_CSV) if os.path.exists(INJURIES_CSV) else pd.DataFrame()

# Quick maps
team_vs = {r.team: r.home_away for _, r in matchups.iterrows()}
team_opp = {r.team: r.opponent for _, r in matchups.iterrows()}
team_notes_map = team_notes.set_index("team")["notes"].to_dict()
note_map = players_notes.set_index("player_id")["notes"].to_dict() if not players_notes.empty else {}

# ----------------------
# Projections (minutes & rates)
# ----------------------
def ewma_minutes(player_id, df_stats, alpha=0.6, min_games=2):
    rows = df_stats[df_stats["player_id"] == player_id].sort_values("date")
    if rows.empty:
        return 0.0
    mins = rows["minutes"].values.astype(float)
    if len(mins) < min_games:
        return float(np.mean(mins))
    m = mins[0]
    for v in mins[1:]:
        m = alpha * v + (1 - alpha) * m
    return float(m)

def per_minute_rates(player_id, df_stats):
    rows = df_stats[df_stats["player_id"] == player_id]
    tot_min = rows["minutes"].sum()
    if tot_min <= 0:
        return dict(pts=0, reb=0, ast=0, stl=0, blk=0, tov=0)
    rates = {}
    for col in ["pts","reb","ast","stl","blk","tov"]:
        rates[col] = rows[col].sum() / tot_min
    return rates

def project_fp(minutes, rates, scoring):
    return (
        rates["pts"] * minutes * scoring["pts"] +
        rates["reb"] * minutes * scoring["reb"] +
        rates["ast"] * minutes * scoring["ast"] +
        rates["stl"] * minutes * scoring["stl"] +
        rates["blk"] * minutes * scoring["blk"] +
        rates["tov"] * minutes * scoring["tov"]
    )

def fpt_per_game(player_id, df_stats):
    rows = df_stats[df_stats["player_id"] == player_id]
    if "fpt_total" in rows.columns and "gp" in rows.columns:
        gp = rows["gp"].max()
        fpt = rows["fpt_total"].sum()
        if gp and gp > 0:
            return float(fpt) / float(gp)
    return None

def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii")
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]", "", s)  # keep letters/numbers/spaces
    s = re.sub(r"\s+", " ", s)
    return s

def normalize_team_name(name):
    name = str(name).lower()
    mapping = {
        "anadolu efes": "EFS", "anadolu efes istanbul": "EFS", "efes": "EFS",
        "as monaco": "ASM", "monaco": "ASM",
        "baskonia vitoria-gasteiz": "BKN", "baskonia": "BKN",
        "crvena zvezda meridianbet belgrade": "CZV", "crvena zvezda": "CZV",
        "dubai basketball": "DUB", "dubai": "DUB",
        "ea7 emporio armani milan": "EA7", "ea7": "EA7",
        "fc barcelona": "BAR", "barcelona": "BAR",
        "fc bayern munich": "BAY", "bayern": "BAY",
        "fenerbahce beko istanbul": "FBB", "fenerbahce": "FBB",
        "hapoel ibi tel aviv": "HTA",
        "ldlc asvel villeurbanne": "ASV",
        "maccabi rapyd tel aviv": "MTA", "maccabi": "MTA",
        "olympiacos piraeus": "OLY",
        "panathinaikos aktor athens": "PAO",
        "paris basketball": "PBB",
        "partizan mozzart bet belgrade": "PAR",
        "real madrid": "RMB",
        "valencia basket": "VBC",
        "virtus segafredo bologna": "VIR",
        "žalgiris kaunas": "ZAL", "zalgiris kaunas": "ZAL",
    }
    for k, v in mapping.items():
        if k in name:
            return v
    up = name.upper()
    return up[:3]

def norm_team_code(x: str) -> str:
    # “Anadolu Efes Istanbul” → “EFS”
    return normalize_team_name(x)


# ----------------------
# Injuries → effects (robust matching + surname/initial fallback)
# ----------------------
injuries_effects = {"missing_center": set(), "many_out": set()}
player_status_map = {}            # normalized full name -> status
player_team_status_map = {}       # (team_code, normalized full name) -> status
OUT_WORDS = ("out", "long-term", "indefinitely")

if not injuries.empty:
    cols = {c.lower().strip(): c for c in injuries.columns}
    team_col   = cols.get("team")     or cols.get("club")     or list(injuries.columns)[0]
    pos_col    = cols.get("pos")      or cols.get("position") or None
    player_col = cols.get("player")   or cols.get("name")     or None
    status_col = cols.get("status")   or cols.get("availability") or cols.get("note") or None

    for _, r in injuries.iterrows():
        t_raw  = r.get(team_col, "")
        pos    = str(r.get(pos_col, "")).upper() if pos_col else ""
        pname  = str(r.get(player_col, "")).strip() if player_col else ""
        status = str(r.get(status_col, "")).strip().lower() if status_col else ""

        if not (t_raw and pname):
            continue

        t = norm_team_code(t_raw)
        n = norm_text(pname)

        if status:
            player_status_map[n] = status
            player_team_status_map[(t, n)] = status

        # structural effects
        if "c" in pos and any(w in status for w in OUT_WORDS):
            injuries_effects["missing_center"].add(t)
        if any(w in status for w in OUT_WORDS):
            injuries_effects["many_out"].add(t)

# Build surname/initial lookup table (handles "E. Osmani" etc.)
inj_team_surname_to_status = {}
for (t_code, full_norm_name), st in player_team_status_map.items():
    parts = full_norm_name.split()
    if not parts:
        continue
    surname = parts[-1]
    first_initial = parts[0][0] if parts[0] else ""
    key = (t_code, surname)
    rec = inj_team_surname_to_status.get(key, {"status": None, "first_initials": set()})
    # prefer "out" if any
    if rec["status"] is None or ("out" in st):
        rec["status"] = st
    rec["first_initials"].add(first_initial)
    inj_team_surname_to_status[key] = rec

def lookup_injury_status(team_code, player_name):
    nk = norm_text(player_name)
    st = player_team_status_map.get((team_code, nk)) or player_status_map.get(nk, "")
    if st:
        return st
    parts = nk.split()
    if not parts:
        return ""
    surname = parts[-1]
    first_initial = parts[0][0] if parts[0] else ""
    key = (team_code, surname)
    rec = inj_team_surname_to_status.get(key)
    if rec and ((not rec["first_initials"]) or (first_initial in rec["first_initials"])):
        return rec["status"] or ""
    return ""

# ----------------------
# Player-only notes (per-player overrides)
# ----------------------
PLAYER_BUMPS = {
    # Player role / status
    "starting": {"ALL": 0.5},
    "minutes cap": {"ALL": -0.7},
    "minutes limit": {"ALL": -0.5},
    "restriction": {"ALL": -0.5},
    "first game back": {"ALL": -0.2},
    "usage bump": {"ALL": 0.4},
    "hot form": {"ALL": 0.2},
    "cold form": {"ALL": -0.2},

    # Environment
    "fast pace": {"ALL": 0.2},
    "pace up": {"ALL": 0.2},
    "slow pace": {"ALL": -0.2},
    "pace down": {"ALL": -0.2},
    "elite defense": {"ALL": -0.3},
    "strong defense": {"ALL": -0.3},
    "weak defense": {"ALL": 0.3},
    "poor defense": {"ALL": 0.3},
    "back-to-back": {"ALL": -0.3},
    "fatigue": {"ALL": -0.3},
    "heavy travel": {"ALL": -0.2},
    "home split strong": {"ALL": 0.2},
    "home advantage": {"ALL": 0.2},
    "away split weak": {"ALL": -0.2},
    "away fatigue": {"ALL": -0.2},

    # Position targeting
    "concedes most to guards": {"G": 0.6},
    "concedes most to bigs": {"C": 0.6, "F": 0.4},
    "concedes rebounds": {"C": 0.5, "F": 0.3},
    "lack size": {"C": 0.7, "F": 0.3},
    "allow threes": {"G": 0.3, "F": 0.2},
    "weak perimeter defense": {"G": 0.4},
    "poor perimeter defense": {"G": 0.4},
    "weak rim protection": {"C": 0.5},
    "poor defensive rebounding": {"C": 0.4, "F": 0.2},

    # Scheme heuristics
    "drop coverage": {"G": 0.2},
    "switch-heavy": {"G": 0.1, "F": -0.1, "C": -0.2},
    "switches a lot": {"G": 0.1, "F": -0.1, "C": -0.2},
    "blitz pnr": {"G": -0.2, "F": 0.1, "C": 0.2},
    "blitz pick-and-roll": {"G": -0.2, "F": 0.1, "C": 0.2},
    "zone defense": {"ALL": -0.1},
    "turnover prone": {"ALL": -0.2},
    "dominant rebounding": {"C": 0.4, "F": 0.3},
    "three-point heavy": {"G": 0.3},
    "transition team": {"ALL": 0.2},
}

def bump_for_positions(note_text, positions):
    txt = str(note_text).lower()
    bump = 0.0
    pos_list = [p.strip() for p in str(positions).split(",")]
    for k, eff in PLAYER_BUMPS.items():
        if k in txt:
            if "ALL" in eff:
                bump += eff["ALL"]
            else:
                bump += max(eff.get(p, 0.0) for p in pos_list)
    return bump

# ----------------------
# Context-aware team notes
# ----------------------
def contextual_bump_from_notes(note_text, positions, is_opponent=False):
    """
    Team notes (team_notes.csv):
      - is_opponent=False  → own team context (fatigue, travel, splits, identity).
      - is_opponent=True   → interpret notes as how the opponent affects OUR players.
    """
    txt = str(note_text).lower()
    bump = 0.0
    pos_list = [p.strip() for p in str(positions).split(",")]

    # PACE
    if "fast pace" in txt or "pace up" in txt:
        bump += 0.2
    if "slow pace" in txt or "pace down" in txt:
        bump -= 0.2

    if is_opponent:
        if "concedes most to guards" in txt and "G" in pos_list:
            bump += 0.6
        if "concedes most to bigs" in txt:
            if "C" in pos_list: bump += 0.6
            if "F" in pos_list: bump += 0.4
        if "concedes rebounds" in txt or "poor defensive rebounding" in txt:
            if "C" in pos_list: bump += 0.5
            if "F" in pos_list: bump += 0.3
        if "lack size" in txt or "weak rim protection" in txt:
            if "C" in pos_list: bump += 0.7
            if "F" in pos_list: bump += 0.3
        if "allow threes" in txt or "weak perimeter defense" in txt or "poor perimeter defense" in txt:
            if "G" in pos_list: bump += 0.3
            if "F" in pos_list: bump += 0.2
        if "weak defense" in txt or "poor defense" in txt:
            bump += 0.3
        if "elite defense" in txt or "strong defense" in txt:
            bump -= 0.3
        if "drop coverage" in txt and "G" in pos_list:
            bump += 0.2
        if "switch-heavy" in txt or "switches a lot" in txt:
            bump += (0.1 if "G" in pos_list else 0.0)
            bump += (-0.1 if "F" in pos_list else 0.0)
            bump += (-0.2 if "C" in pos_list else 0.0)
        if "blitz pnr" in txt or "blitz pick-and-roll" in txt:
            bump += (-0.2 if "G" in pos_list else 0.0)
            bump += (0.1 if "F" in pos_list else 0.0)
            bump += (0.2 if "C" in pos_list else 0.0)
    else:
        if "fatigue" in txt or "back-to-back" in txt:
            bump -= 0.3
        if "heavy travel" in txt:
            bump -= 0.2
        if "rested" in txt:
            bump += 0.2
        if "home split strong" in txt or "home advantage" in txt:
            bump += 0.2
        if "away split weak" in txt or "away fatigue" in txt:
            bump -= 0.2
        if "structured offense" in txt:
            bump += 0.2
        if "run-and-gun" in txt or "transition team" in txt:
            bump += 0.2
        if "turnover prone" in txt:
            bump -= 0.2

    return bump

# ----------------------
# Build projections (players)
# ----------------------
projections_rows = []
for _, row in players.iterrows():
    pid = row["player_id"]
    minutes = ewma_minutes(pid, stats, alpha=alpha, min_games=min_games_for_ewma)
    rates = per_minute_rates(pid, stats)

    # base fp: prefer FPT/G if available
    fp = None
    if use_fpt_as_projection:
        fp = fpt_per_game(pid, stats)
    if fp is None:
        fp = project_fp(minutes, rates, scoring)

    # player-specific injuries (robust: normalized name + team + surname/initial fallback)
    injury_factor = 1.0
    team_key = norm_team_code(row["team"])
    status = lookup_injury_status(team_key, row["name"])

    if status:
        if any(w in status for w in OUT_WORDS):
            fp = -1e6  # hard exclude
        elif ("uncertain" in status) or ("doubt" in status):
            injury_factor = 0.85
        elif ("expected" in status) or ("probable" in status):
            injury_factor = 1.05

    # opponent structural bump (automatic injuries: opp missing center)
    t = row["team"]
    opp = team_opp.get(t, None)
    auto_bump = 0.0
    if opp in injuries_effects["missing_center"]:
        if "C" in str(row["positions"]):
            auto_bump += 0.7
        if "F" in str(row["positions"]):
            auto_bump += 0.3

    # notes: player + team (own) + opponent (context-aware)
    p_note = note_map.get(pid, "")
    t_note = team_notes_map.get(row["team"], "")
    opp_note = team_notes_map.get(opp, "") if opp else ""

    own_bump = contextual_bump_from_notes(t_note, row["positions"], is_opponent=False)
    opp_bump = contextual_bump_from_notes(opp_note, row["positions"], is_opponent=True)
    player_note_bump = bump_for_positions(p_note, row["positions"])  # per-player override

    total_bump = auto_bump + own_bump + opp_bump + player_note_bump
    proj_fp_final = fp * injury_factor + total_bump

    projections_rows.append({
        "player_id": pid,
        "name": row["name"],
        "team": row["team"],
        "positions": row["positions"],
        "price": row["price"],
        "proj_minutes": minutes,
        "proj_fp": proj_fp_final,
        # debug columns
        "fp_base": fp,
        "injury_factor": injury_factor,
        "auto_bump": auto_bump,
        "own_bump": own_bump,
        "opp_bump": opp_bump,
        "player_note_bump": player_note_bump,
        "total_bump": total_bump
    })

# now OUTSIDE the loop:
projections = pd.DataFrame(projections_rows)


# ----------------------
# Coaches (notes & R1–R5)
# ----------------------
def parse_result_str(s):
    try:
        if pd.isna(s) or not str(s).strip():
            return None
        text = str(s).lower()
        import re
        m = re.search(r'(\d+)\s*-\s*(\d+)', text)
        margin = 0
        if m:
            a = int(m.group(1)); b = int(m.group(2))
            margin = a - b
        ha = "VS" if "vs" in text else "@"
        res = "W" if "w" in text[-3:] else ("L" if "l" in text[-3:] else "")
        return {"margin": margin, "home_away": ha, "result": res}
    except:
        return None

def avg_margin_from_rounds(row):
    vals = []
    for c in ["R1","R2","R3","R4","R5"]:
        if c in row and str(row[c]).strip():
            st = parse_result_str(row[c])
            if st and "margin" in st:
                vals.append(st["margin"])
    return float(pd.Series(vals).mean()) if len(vals) > 0 else 0.0

cdf = None
if os.path.exists(COACHES_CSV):
    # Be forgiving when parsing (extra spaces/quotes/commas)
    cdf_raw = pd.read_csv(
        COACHES_CSV,
        engine="python",           # more tolerant parser
        skipinitialspace=True      # trims spaces after commas
    )

    # Expected columns; create if missing
    for col in ["coach_id","name","team","price","afp","home_away","opponent","pick_rate_pct","notes","R1","R2","R3","R4","R5"]:
        if col not in cdf_raw.columns:
            cdf_raw[col] = ""

    # Strip stray quotes/whitespace everywhere
    for c in cdf_raw.columns:
        if cdf_raw[c].dtype == object:
            cdf_raw[c] = cdf_raw[c].astype(str).str.strip().str.strip('"').str.strip()

    # Coerce numeric fields safely (dot decimals!)
    for num_col in ["price","afp","pick_rate_pct"]:
        cdf_raw[num_col] = pd.to_numeric(cdf_raw[num_col].astype(str).str.replace(",", "."), errors="coerce")

    # Quick diagnostics so you see rows that still failed numeric coercion
    bad = cdf_raw[cdf_raw["afp"].isna() | cdf_raw["price"].isna()]
    if len(bad) > 0:
        print("\n[WARN] Some coach rows have non-numeric price/afp after cleaning. Please fix these:")
        print(bad[["coach_id","name","team","price","afp","notes","R1","R2","R3","R4","R5"]].to_string(index=False))
        # Fill with zeros to keep running; you can fix CSV later
        cdf_raw["price"] = cdf_raw["price"].fillna(0.0)
        cdf_raw["afp"] = cdf_raw["afp"].fillna(0.0)


    def project_coach(row):
        base = float(row.get("afp", 0.0) or 0.0)
        bump = 0.0
        ha = str(row.get("home_away","")).strip().upper()
        bump += 0.5 if ha == "VS" else -0.5 if ha == "@" else 0.0
        m = avg_margin_from_rounds(row)
        if m >= 10: bump += 2.0
        elif m >= 1: bump += 1.0
        elif m <= -11: bump -= 2.0
        elif m <= -1: bump -= 1.0

        # Team & opponent contextual notes for coach
        t_note = team_notes_map.get(row["team"], "")
        opp = team_opp.get(row["team"], row.get("opponent",""))
        opp_note = team_notes_map.get(opp, "")

        bump += contextual_bump_from_notes(t_note, "COACH", is_opponent=False)
        bump += contextual_bump_from_notes(opp_note, "COACH", is_opponent=True)

        # injuries: if opponent has structural issues → small coach bump; if our team many_out → small negative
        my_team = row.get("team","")
        if opp in injuries_effects["missing_center"]: bump += 0.5
        if opp in injuries_effects["many_out"]:       bump += 0.3
        if my_team in injuries_effects["many_out"]:   bump -= 0.3

        return base + bump

    cdf_raw["proj_fp"] = cdf_raw.apply(project_coach, axis=1)
    cdf = cdf_raw.assign(
        player_id = cdf_raw["coach_id"],
        name = cdf_raw["name"],
        team = cdf_raw["team"],
        positions = "COACH",
        price = cdf_raw["price"],
        proj_minutes = 0.0
    )[["player_id","name","team","positions","price","proj_minutes","proj_fp"]]

# ----------------------
# ILP lineup optimizer
# ----------------------
def position_match(player_positions, target_pos):
    return target_pos in [p.strip() for p in str(player_positions).split(",")]

def optimize_lineup(df, slots, cap, team_limit=3):
    prob = LpProblem("euroleague_fantasy", LpMaximize)
    x = {int(r.player_id): LpVariable(f"x_{int(r.player_id)}", 0, 1, LpBinary) for _, r in df.iterrows()}

    # Objective
    prob += lpSum(df.set_index("player_id").loc[i, "proj_fp"] * var for i, var in x.items())

    # Salary cap
    prob += lpSum(df.set_index("player_id").loc[i, "price"] * var for i, var in x.items()) <= cap

    # Total roster size
    roster_size = sum(slots.values())
    prob += lpSum(var for var in x.values()) == roster_size

    # Position minimums
    for pos, k in slots.items():
        if pos == "FLEX":  # FLEX increases roster size but no min constraint
            continue
        prob += lpSum(var for i, var in x.items()
                      if position_match(df.set_index("player_id").loc[i, "positions"], pos)) >= k

    # Team limit (exclude coaches from team cap)
    teams = defaultdict(list)
    for _, r in df.iterrows():
        if str(r["positions"]).strip().upper() == "COACH":
            continue
        teams[r["team"]].append(int(r["player_id"]))
    for t, ids in teams.items():
        prob += lpSum(x[i] for i in ids) <= team_limit

    # Solve
    solver = PULP_CBC_CMD(msg=False)
    prob.solve(solver)

    status = LpStatus[prob.status]
    if status != "Optimal":
        raise RuntimeError(f"Solver status: {status}")

    selected_ids = [i for i, var in x.items() if var.value() == 1]
    sel = df[df["player_id"].isin(selected_ids)].copy()
    sel["selected"] = 1
    return sel

# Append coaches
if cdf is not None and len(cdf) > 0:
    projections = pd.concat([projections, cdf], ignore_index=True)

selected = optimize_lineup(projections, slots, salary_cap, team_limit=team_limit)

# ----------------------
# BENCH RULE: top 6 players + top 1 coach = 100%, everyone else = 50%
# ----------------------
selected = selected.copy()
selected["bench_factor"] = 0.5  # default bench scoring

is_coach = selected["positions"].astype(str).str.upper() == "COACH"
# give 100% to best coach (if any)
if is_coach.any():
    top_coach_idx = selected[is_coach]["proj_fp"].idxmax()
    selected.loc[is_coach, "bench_factor"] = 0.5
    selected.loc[top_coach_idx, "bench_factor"] = 1.0

# give 100% to best 6 non-coaches
non_coach = ~is_coach
if non_coach.any():
    top6_idx = selected[non_coach].nlargest(6, "proj_fp").index
    selected.loc[non_coach, "bench_factor"] = 0.5
    selected.loc[top6_idx, "bench_factor"] = 1.0

# Final scored FP under bench rule
selected["proj_fp_scored"] = selected["proj_fp"] * selected["bench_factor"]

# Export results
os.makedirs("outputs", exist_ok=True)
projections.to_csv("outputs/projections_round.csv", index=False)
selected.to_csv("outputs/optimal_lineup_round.csv", index=False)

total_price = selected["price"].sum()
total_proj_raw = selected["proj_fp"].sum()
total_proj_scored = selected["proj_fp_scored"].sum()

print("=== Optimal Lineup (Round {}) ===".format(round_id))
print(selected[["name","team","positions","price","proj_minutes","proj_fp","bench_factor","proj_fp_scored"]])
print(f"\nTotal price: {total_price:.2f} (cap {salary_cap})")
print(f"Projected points (raw): {total_proj_raw:.2f}")
print(f"Projected points (bench rule applied): {total_proj_scored:.2f}")
print("\nSaved to outputs/optimal_lineup_round.csv")
