import glob
import io
import os
import sys
import time

import pandas as pd
import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (personal research)"}
PAY_NAMES = {"2枠連": "枠連", "2車連": "車", "3連勝": "三連"}


def to_int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def parse_lines(t):
    if t.shape[0] != 1 or t.shape[1] < 9:
        return None
    groups, cur, n = [], [], 0
    for v in t.iloc[0]:
        if pd.isna(v):
            if cur:
                groups.append(cur)
                cur = []
            continue
        c = to_int(v)
        if c is None:
            return None
        cur.append(c)
        n += 1
    if cur:
        groups.append(cur)
    return groups if n >= 5 else None


def parse_pay(t):
    name = str(t.columns[0])
    if name == "ワイド":
        return {"ワイド": str(t.iloc[0, 0])}
    if name in PAY_NAMES and t.shape[1] >= 2:
        out = {}
        for _, row in t.iterrows():
            out[PAY_NAMES[name] + str(row.iloc[0])] = str(row.iloc[1])
        return out
    return None


def fetch(v, d):
    url = f"https://www.chariloto.com/keirin/results/{v}/{d}"
    r = requests.get(url, headers=HEADERS, timeout=30)
    if r.status_code in (403, 429):
        print("blocked", r.status_code, v, d)
        sys.exit(1)
    if r.status_code != 200:
        return None, None
    try:
        tables = pd.read_html(io.StringIO(r.text))
    except ValueError:
        return None, None
    race = 0
    line_rows = []
    pays = {}
    for t in tables:
        if "着" in t.columns and "車番" in t.columns:
            race += 1
            pays[race] = {}
            continue
        if race == 0:
            continue
        g = parse_lines(t)
        if g is not None:
            pos = 0
            for li, grp in enumerate(g, 1):
                for k, car in enumerate(grp, 1):
                    pos += 1
                    line_rows.append({
                        "場コード": v, "日付": d, "レース": race, "車番": car,
                        "ライン番号": li, "ライン内順": k, "ライン人数": len(grp), "周回順": pos,
                    })
            continue
        p = parse_pay(t)
        if p:
            pays[race].update(p)
    pay_rows = [{"場コード": v, "日付": d, "レース": k, **val} for k, val in pays.items()]
    return pd.DataFrame(line_rows), pd.DataFrame(pay_rows)


if __name__ == "__main__":
    start = sys.argv[1] if len(sys.argv) > 1 else ""
    end = sys.argv[2] if len(sys.argv) > 2 else ""
    os.makedirs("lines", exist_ok=True)
    os.makedirs("payouts", exist_ok=True)
    targets = []
    for f in sorted(glob.glob("data/results_*_*.csv")):
        parts = os.path.basename(f)[:-4].split("_")
        if len(parts) != 3:
            continue
        v, d = parts[1], parts[2]
        if start and d < start:
            continue
        if end and d > end:
            continue
        targets.append((v, d))
    print("targets", len(targets))
    saved = 0
    for v, d in targets:
        lp = f"lines/lines_{v}_{d}.csv"
        pp = f"payouts/pay_{v}_{d}.csv"
        if os.path.exists(lp):
            continue
        try:
            ld, pdf = fetch(v, d)
        except Exception as e:
            print("error", v, d, e)
            time.sleep(2)
            continue
        if ld is not None and not ld.empty:
            ld.to_csv(lp, index=False, encoding="utf-8-sig")
            saved += 1
            print("saved", lp, len(ld))
        if pdf is not None and not pdf.empty:
            pdf.to_csv(pp, index=False, encoding="utf-8-sig")
        time.sleep(1.5)
    print("done. files saved:", saved)
