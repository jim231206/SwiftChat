from pathlib import Path
import json
import re

import pandas as pd
import ollama


# ============================================================
# LOAD DATA
# ============================================================

project_dir = Path(__file__).resolve().parent.parent
data_file = project_dir / "data" / "taylor_songs.csv"

df = pd.read_csv(data_file)