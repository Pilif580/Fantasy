import streamlit as st
import pandas as pd
import subprocess
import os
import yaml
from pathlib import Path

st.set_page_config(page_title="EuroFantasy UI", layout="wide")
BASE = Path(__file__).resolve().parents[1]
OUTPUTS = BASE / "outputs"
CONFIG_PATH = BASE / "config.yaml"
TEMP_CONFIG = BASE / "config_ui.yaml"


def read_config(path):
    try:
        with open(path, "r") as f:
            return yaml.safe_load(f)
    except Exception:
        return {}


cfg = read_config(CONFIG_PATH)

st.title("EuroFantasy — Optimizer UI")
st.write("A lightweight interface to run the optimizer and view results.")

left, right = st.columns([1, 3])

with left:
    st.header("Run settings")
    salary_cap = st.number_input("Salary cap", value=float(cfg.get("salary_cap", 110.0)), step=1.0)
    team_limit = st.number_input("Team limit", value=int(cfg.get("team_limit", 3)), min_value=1)
    persist = st.checkbox("Save these settings to config.yaml", value=False)

    st.markdown("---")
    st.write("Run controls")
    if st.button("Run optimizer"):
        # update temporary config
        new_cfg = cfg.copy() if cfg else {}
        new_cfg["salary_cap"] = float(salary_cap)
        new_cfg["team_limit"] = int(team_limit)

        # write temp config used by the script
        with open(TEMP_CONFIG, "w") as f:
            yaml.safe_dump(new_cfg, f)

        # optionally persist to the real config (make backup)
        if persist:
            bak = CONFIG_PATH.with_suffix('.yaml.bak')
            try:
                if CONFIG_PATH.exists():
                    CONFIG_PATH.rename(bak)
                with open(CONFIG_PATH, "w") as f:
                    yaml.safe_dump(new_cfg, f)
                st.success(f"Saved config to {CONFIG_PATH} (backup -> {bak})")
            except Exception as e:
                st.error(f"Failed to persist config: {e}")

        # run the main script with the temporary config
        cmd = ["python", str(BASE / "euroleague_fantasy_mvp.py"), str(TEMP_CONFIG)]
        with st.spinner("Running optimizer..."):
            proc = subprocess.run(cmd, cwd=str(BASE), capture_output=True, text=True)
            if proc.returncode == 0:
                st.success("Optimizer finished")
                st.code(proc.stdout)
            else:
                st.error("Optimizer failed — see logs below")
                st.code(proc.stdout + "\n" + proc.stderr)

    st.markdown("---")
    st.write("Outputs directory:")
    for f in sorted(OUTPUTS.glob("*.csv")):
        st.write(f.name)

with right:
    st.header("Results")
    proj_file = OUTPUTS / "projections_round.csv"
    lineup_file = OUTPUTS / "optimal_lineup_round.csv"

    if lineup_file.exists():
        st.subheader("Optimal lineup")
        df = pd.read_csv(lineup_file)
        st.dataframe(df)
        st.download_button("Download lineup CSV", df.to_csv(index=False), file_name="optimal_lineup_round.csv")
    else:
        st.info("No lineup file found. Run the optimizer first.")

    if proj_file.exists():
        st.subheader("Projections")
        dfp = pd.read_csv(proj_file)
        st.dataframe(dfp)
        st.download_button("Download projections CSV", dfp.to_csv(index=False), file_name="projections_round.csv")

    st.markdown("---")
    st.write("Tip: edit `config.yaml` or `data/` CSVs (or use the controls at left) and click Run to refresh outputs.")
