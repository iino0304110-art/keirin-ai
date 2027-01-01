import glob
import json
import os
import sys

TYPES = ["f", "t", "e3", "e4", "e5"]
THS = [0, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.7, 2.0, 2.5, 3.0]
NS = [1, 2, 3]
CAPS = [0, 100, 50, 30, 20, 10]
BANDS = [0, 5, 10, 20, 50, 100, 300]
OKEY = {"f": "fuku", "t": "tan", "e": "exa"}


def bets(r, t):
    if t == "f":
        return r.get("fuku") or []
    if t == "t":
        return r.get("tan") or []
    return (r.get("exa") or [])[:int(t[1:])]


def actual(r, t):
    od = r["result"]["order"]
    if t == "f":
        return "-".join(map(str, sorted(od)))
    if t == "t":
        return "-".join(map(str, od))
    return "-".join(map(str, od[:2]))


def yen_of(r, t):
    res = r["result"]
    if t == "f":
        return res.get("fuku_yen")
    if t == "t":
        return res.get("tan_yen")
    return res.get("exa_yen")


def band_of(od):
    k = 0
    for i, lo in enumerate(BANDS):
        if od >= lo:
            k = i
    return k


def build_day(date_s):
    dp = f"docs/data/{date_s}.json"
    op = f"docs/data/odds/{date_s}.json"
    if not (os.path.exists(dp) and os.path.exists(op)):
        return None
    with open(dp, encoding="utf-8") as fp:
        races = json.load(fp)["races"]
    with open(op, encoding="utf-8") as fp:
        odds = json.load(fp)
    cells = {t: [[[[0, 0, 0, 0] for _ in NS] for _ in THS] for _ in CAPS] for t in TYPES}
    bands = {t: [[0, 0, 0, 0.0] for _ in BANDS] for t in TYPES}
    for r in races:
        if not r.get("result"):
            continue
        o = odds.get(f"{r['place']}_{r['rno']}")
        if not o:
            continue
        for t in TYPES:
            m = o.get(OKEY[t[0]]) or {}
            items = []
            for b in bets(r, t):
                k = "-".join(map(str, b["c"]))
                od = m.get(k)
                if od is None:
                    continue
                items.append((b["p"], float(od), k))
            if not items:
                continue
            act = actual(r, t)
            y = yen_of(r, t)
            for p, od, k in items:
                hit = (k == act)
                if hit and y is None:
                    continue
                row = bands[t][band_of(od)]
                row[0] += 1
                row[3] += p
                if hit:
                    row[1] += 1
                    row[2] += y
            for ci, cap in enumerate(CAPS):
                pool = [(p * od, k) for p, od, k in items if cap == 0 or od <= cap]
                if not pool:
                    continue
                for i, th in enumerate(THS):
                    sel = [k for ev, k in pool if ev >= th]
                    for j, n in enumerate(NS):
                        if len(sel) < n:
                            continue
                        hit = act in sel
                        if hit and y is None:
                            continue
                        c = cells[t][ci][i][j]
                        c[0] += 1
                        c[1] += len(sel)
                        if hit:
                            c[2] += 1
                            c[3] += y
    for t in TYPES:
        for row in bands[t]:
            row[3] = round(row[3], 4)
    return cells, bands


def main(dates):
    os.makedirs("docs/data/ev", exist_ok=True)
    if not dates:
        dates = [os.path.basename(p)[:-5] for p in sorted(glob.glob("docs/data/odds/????-??-??.json"))]
    n = 0
    for d in dates:
        res = build_day(d)
        if res is None:
            continue
        cells, bands = res
        with open(f"docs/data/ev/{d}.json", "w", encoding="utf-8") as fp:
            json.dump({"d": d, "c": cells, "b": bands}, fp, separators=(",", ":"))
        n += 1
    print("ev report days:", n)


if __name__ == "__main__":
    main(sys.argv[1:])
