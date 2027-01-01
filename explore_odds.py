import io
import re
import sys
import urllib.request

import pandas as pd

ROOT = "https://www.chariloto.com"


def get(url):
    h = {"User-Agent": "Mozilla/5.0 (keirin-ai personal research)"}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30) as f:
            return f.read().decode("utf-8", "replace")
    except Exception as e:
        print("error", e)
        return None


date_s, venue, race = sys.argv[1], sys.argv[2], sys.argv[3]
for bt in ["nirentan", "nirenfuku", "sanrentan", "sanrenfuku", "wide"]:
    url = f"{ROOT}/keirin/athletes/{date_s}/{venue}/{race}?bet_type={bt}&odds=1"
    html = get(url)
    print("=====", bt, url, len(html or ""))
    if not html:
        continue
    m = re.search(r"発売票数[：:]\s*([\d,]+)", html)
    print("votes", m.group(1) if m else None)
    print("has 3連単 marker", "3連単" in html, "script tags", html.count("<script"))
    try:
        tables = pd.read_html(io.StringIO(html), header=None)
    except Exception as e:
        print("no tables", e)
        continue
    for i, t in enumerate(tables):
        if t.shape[0] < 3 or t.shape[1] < 3:
            continue
        print("--- table", i, t.shape)
        print(t.head(8).to_string()[:1200])
