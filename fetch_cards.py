import glob
import io
import os
import re
import sys
import time
from datetime import date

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
DEBUG_DONE = [False]


def debug(url, r, tables):
    if DEBUG_DONE[0]:
        return
    DEBUG_DONE[0] = True
    print("DEBUG url:", url, "status:", r.status_code, "len:", len(r.text))
    print("DEBUG tables:", [t.shape for t in tables])
    print("DEBUG has 選手名:", "選手名" in r.text, "/ has 周回予想:", "周回予想" in r.text)
    print("DEBUG head:", r.text[:200].replace("\n", " "))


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


def extract_rows(tables):
    rows = []
    for t in tables:
        vals = t.astype(object).values.tolist()
        name_idx = None
        for v in vals:
            for j, c in enumerate(v):
                if str(c).strip() == "選手名":
                    name_idx = j
                    break
            if name_idx is not None:
                break
        if name_idx is None or name_idx < 1:
            continue
        off = name_idx - 3
        if off < 0:
            continue
        for v in vals:
            if len(v) <= name_idx:
                continue
            car = pd.to_numeric(v[name_idx - 1], errors="coerce")
            name = v[name_idx]
            if pd.notna(car) and isinstance(name, str) and name.strip() != "選手名":
                row = v[off:off + len(COLS)]
                row = row + [None] * (len(COLS) - len(row))
                rows.append(row)
    return rows


def fetch_card(venue, d, race):
    url = f"https://www.chariloto.com/keirin/athletes/{d}/{venue}/{race}"
    r = S.get(url, timeout=30)
    if r.status_code != 200:
        debug(url, r, [])
        return None
    try:
        tables = pd.read_html(io.StringIO(r.text), header=None)
    except ValueError:
        debug(url, r, [])
        return None
    rows = extract_rows(tables)
    if not rows:
        debug(url, r, tables)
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
            time.sleep(1.0)
            if df is None:
                if race == 1:
                    break
                continue
            parts.append(df)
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
