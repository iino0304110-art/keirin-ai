import io
import sys

import pandas as pd
import requests

venue, d = sys.argv[1], sys.argv[2]
url = f"https://www.chariloto.com/keirin/results/{venue}/{d}"
r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (personal research)"}, timeout=30)
print("status", r.status_code, "len", len(r.text))
tables = pd.read_html(io.StringIO(r.text))
print("tables:", len(tables))
race = 0
for i, t in enumerate(tables):
    if "着" in t.columns and "車番" in t.columns:
        race += 1
        if race <= 2:
            print(f"=== race {race} result table {i}")
            print(t[["着", "車番", "選手名", "府県"]].to_string())
        continue
    if race in (1, 2) or i == 0:
        print(f"--- table {i} (race {race}) shape {t.shape}")
        print(t.to_string()[:700])
