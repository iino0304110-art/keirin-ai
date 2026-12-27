import glob
import io
import os
import re
import sys
import time
from datetime import date, timedelta

import pandas as pd
import requests

COLS = [
    "予想", "枠番", "車番", "選手名", "年齢", "府県", "期別", "級班", "脚質",
    "ギア倍数", "競走得点", "1着", "2着", "3着", "着外", "勝率", "2連対率",
    "3連対率", "逃", "捲", "差", "マ", "S", "B",
    "今回場", "今回初日", "今回成績", "前回場", "前回初日", "前回成績",
    "前々回場", "前々回初日", "前々回成績", "コメント",
]
HEADERS = {"User-Agent": "Mozilla/5.0 (personal research)"}
S = requests.Session()
S.headers.update(HEADERS)


def parse_line(html):
    i = html.find("周回予想")
    if i < 0:
        return ""
    m = re.search(r"<table.*?</table>", html[i:], re.S)
    if not m:
        return ""
    cells = re.findall(r"<td[^>]*>(.*?)</td>", m.group(0), re.S)
    groups, cur = [], []
    for c in cells:
        c = re.sub(r"<[^>]+>", "", c).strip()
        if c.isdigit():
            cur.append(c)
        elif cur:
            groups.append("".join(cur))
            cur = []
    if cur:
        groups.append("".join(cur))
    return "|".join(groups)


def fetch_card(venue, d, race):
    url = f"https://www.chariloto.com/keirin/athletes/{d}/{venue}/{race}"
    r = S.get(url, timeout=30)
    if r.status_code != 200:
        return None
    try:
        tables = pd.read_html(io.StringIO(r.text), header=None)
    except ValueError:
        return None
    rows = []
    for t in tables:
        if t.shape[1] != len(COLS):
            continue
        for _, row in t.iterrows():
            v = row.tolist()
            car = pd.to_numeric(v[2], errors="coerce")
            if pd.notna(car) and isinstance(v[3], str):
                rows.append(v)
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=COLS).drop_duplicates(subset=["車番"])
    df.insert(0, "line_pred", parse_line(r.text))
    df.insert(0, "レース", race)
    df.insert(0, "日付", d)
    df.insert(0, "場コード", venue)
    return df


def main():
    start = date.fromisoformat(sys.argv[1])
    end = date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else start
    os.makedirs("cards", exist_ok=True)
    saved = 0
    for f in sorted(glob.glob("data/results_*.csv")):
        m = re.match(r"results_(\d+)_(\d{4}-\d{2}-\d{2})\.csv", os.path.basename(f))
        if not m:
            continue
        venue, d = int(m.group(1)), m.group(2)
        if not (start <= date.fromisoformat(d) <= end):
            continue
        out = f"cards/cards_{venue}_{d}.csv"
        if os.path.exists(out):
            continue
        n_races = int(pd.read_csv(f, encoding="utf-8-sig")["レース"].max())
        parts = []
        for race in range(1, n_races + 1):
            try:
                df = fetch_card(venue, d, race)
            except Exception as e:
                print("error", venue, d, race, e)
                df = None
            if df is not None:
                parts.append(df)
            time.sleep(1.0)
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(
                out, index=False, encoding="utf-8-sig"
            )
            saved += 1
            print("saved", out, len(parts), "races")
        else:
            print("no card", venue, d)
    print("done. files saved:", saved)


if __name__ == "__main__":
    main()
