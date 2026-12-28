import csv
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

ROOT = "https://www.chariloto.com"
VENUES = [11, 12, 13, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 34, 35, 36, 37, 38,
          42, 43, 44, 45, 46, 47, 48, 51, 53, 54, 55, 56, 61, 62, 63,
          71, 73, 74, 75, 81, 83, 84, 85, 86, 87]
FIELDS = ["場コード", "日付", "レース", "2枠複", "2枠単", "2車複", "2車単", "三連複", "三連単", "ワイド"]
SLEEP = 1.0


def get(url):
    h = {"User-Agent": "Mozilla/5.0 (keirin-ai personal research)"}
    for _ in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30) as f:
                return f.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code in (400, 403, 404, 410, 422):
                return None
            time.sleep(3)
        except Exception:
            time.sleep(3)
    return None


def s(x):
    return "" if pd.isna(x) else str(x).strip()


def parse_page(html, vel, date):
    try:
        tables = pd.read_html(io.StringIO(html))
    except Exception:
        return []
    rows, cur, race = [], None, 0
    for t in tables:
        cols = [str(c) for c in t.columns]
        if "着" in cols and "車番" in cols:
            race += 1
            cur = {k: "" for k in FIELDS}
            cur.update({"場コード": vel, "日付": date, "レース": race})
            rows.append(cur)
            continue
        if cur is None or not cols:
            continue
        head = cols[0]
        pairs = {"2枠連": ("2枠複", "2枠単"), "2車連": ("2車複", "2車単"), "3連勝": ("三連複", "三連単")}
        for key, (kf, kt) in pairs.items():
            if head.startswith(key) and t.shape[1] >= 2:
                for _, r in t.iterrows():
                    mark = s(r.iloc[0])
                    if mark == "複":
                        cur[kf] = s(r.iloc[1])
                    elif mark == "単":
                        cur[kt] = s(r.iloc[1])
        if head.startswith("ワイド") and t.shape[0] >= 1:
            cur["ワイド"] = s(t.iloc[0, 0])
    return [r for r in rows if r["三連単"] or r["三連複"]]


def venues_of(date):
    p = f"docs/data/{date}.json"
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fp:
            places = sorted({r["place"] for r in json.load(fp)["races"]})
        if places:
            return places
    return VENUES


def main(date):
    os.makedirs("payouts", exist_ok=True)
    saved = 0
    for v in venues_of(date):
        html = get(f"{ROOT}/keirin/results/{v}/{date}")
        time.sleep(SLEEP)
        if not html:
            continue
        rows = parse_page(html, v, date)
        if not rows:
            continue
        with open(f"payouts/payouts_{v}_{date}.csv", "w", encoding="utf-8-sig", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        saved += 1
        print("saved payouts", v, date, len(rows), "races", flush=True)
    print("done. files saved:", saved)


main(sys.argv[1])
