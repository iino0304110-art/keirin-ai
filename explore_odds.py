import io
import json
import os
import re
import sys
import urllib.request

import pandas as pd

ROOT = "https://www.chariloto.com"
ALL_VENUES = [11, 12, 13, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 34, 35, 36, 37, 38,
              42, 43, 44, 45, 46, 47, 48, 51, 53, 54, 55, 56, 61, 62, 63,
              71, 73, 74, 75, 81, 83, 84, 85, 86, 87]


def get(url):
    h = {"User-Agent": "Mozilla/5.0 (keirin-ai personal research)"}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30) as f:
            return f.read().decode("utf-8", "replace")
    except Exception as e:
        print("error", e)
        return None


def pick(date_s, venue, race):
    if venue and race:
        return int(venue), int(race)
    p = f"docs/data/{date_s}.json"
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fp:
            races = json.load(fp)["races"]
        if races:
            places = sorted({r["place"] for r in races})
            v = int(venue) if venue else places[0]
            rs = sorted(r["rno"] for r in races if r["place"] == v)
            return v, (int(race) if race else (3 if 3 in rs else rs[0]))
    for v in ALL_VENUES:
        html = get(f"{ROOT}/keirin/athletes/{date_s}/{v}/3?odds=1")
        if html and "オッズ表詳細" in html:
            return v, 3
    return None, None


date_s = sys.argv[1]
venue = sys.argv[2] if len(sys.argv) > 2 else ""
race = sys.argv[3] if len(sys.argv) > 3 else ""
venue, race = pick(date_s, venue.strip(), race.strip())
print("target", date_s, venue, race)
if venue is None:
    sys.exit(0)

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
