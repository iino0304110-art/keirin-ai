import io
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests

VENUES = [
    11, 12, 13,
    21, 22, 23, 24, 25, 26, 27, 28,
    31, 32, 33, 34, 35, 36, 38,
    42, 43, 44, 45, 46, 47, 48,
    51, 53, 54, 55, 56,
    61, 62, 63,
    71, 73, 74, 75,
    81, 83, 84, 85, 86, 87,
]
HEADERS = {"User-Agent": "Mozilla/5.0 (personal research)"}


def fetch(venue_id, d):
    url = f"https://www.chariloto.com/keirin/results/{venue_id}/{d}"
    r = requests.get(url, headers=HEADERS, timeout=30)
    if r.status_code != 200:
        return pd.DataFrame()
    try:
        tables = pd.read_html(io.StringIO(r.text))
    except ValueError:
        return pd.DataFrame()
    rows = []
    race_no = 0
    for t in tables:
        if "着" in t.columns and "車番" in t.columns:
            race_no += 1
            t = t.copy()
            t.insert(0, "レース", race_no)
            t.insert(0, "日付", d)
            t.insert(0, "場コード", venue_id)
            rows.append(t)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def daterange(start, end):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def old_rows(path):
    try:
        return len(pd.read_csv(path))
    except Exception:
        return 0


if __name__ == "__main__":
    jst = timezone(timedelta(hours=9))
    today = datetime.now(jst).date()
    yesterday = today - timedelta(days=1)
    start_s = sys.argv[1] if len(sys.argv) > 1 else ""
    end_s = sys.argv[2] if len(sys.argv) > 2 else ""
    start = date.fromisoformat(start_s) if start_s else yesterday
    end = date.fromisoformat(end_s) if end_s else start

    os.makedirs("data", exist_ok=True)
    saved = 0
    for d in daterange(start, end):
        ds = d.isoformat()
        recent = d >= yesterday
        for v in VENUES:
            path = f"data/results_{v}_{ds}.csv"
            exists = os.path.exists(path)
            if exists and not recent:
                continue
            try:
                df = fetch(v, ds)
            except Exception as e:
                print("error", v, ds, e)
                time.sleep(2)
                continue
            if not df.empty:
                if exists and len(df) <= old_rows(path):
                    time.sleep(1.0)
                    continue
                df.to_csv(path, index=False, encoding="utf-8-sig")
                saved += 1
                print("saved", path, len(df))
            time.sleep(1.5)
    print("done. files saved:", saved)
