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
shown = 0
for i, t in enumerate(tables):
    is_result = "着" in t.columns and "車番" in t.columns
    print(f"--- table {i} shape {t.shape} result_table={is_result}")
    print("columns:", [str(c) for c in t.columns][:12])
    if not is_result and shown < 8:
        print(t.head(6).to_string()[:900])
        shown += 1
for kw in ["払戻", "3連単", "三連単", "3連複", "ワイド"]:
    print(kw, kw in r.text)
