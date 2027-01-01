import glob
import json
import math
import os
import sys

import numpy as np

TYPES = ["f", "t", "e3", "e4", "e5"]
THS = [0, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.7, 2.0, 2.5, 3.0]
NS = [1, 2, 3]
CAPS = [0, 50, 20]
BANDS = [0, 5, 10, 20, 50, 100, 300]
FIT_END = "2026-11-30"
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


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def calp(p, ab):
    z = max(-30.0, min(30.0, ab[0] + ab[1] * logit(p)))
    return 1.0 / (1.0 + math.exp(-z))


def fit_platt(xs, ys):
    xs = np.array(xs, dtype=float)
    ys = np.array(ys, dtype=float)
    a, b = 0.0, 1.0
    for _ in range(50):
        z = np.clip(a + b * xs, -30, 30)
        q = 1.0 / (1.0 + np.exp(-z))
        w = q * (1 - q) + 1e-9
        g = np.array([np.sum(q - ys), np.sum((q - ys) * xs)])
        H = np.array([[np.sum(w), np.sum(w * xs)], [np.sum(w * xs), np.sum(w * xs * xs)]]) + np.eye(2) * 1e-6
        try:
            d = np.linalg.solve(H, g)
        except Exception:
            break
        a -= d[0]
        b -= d[1]
        if np.max(np.abs(d)) < 1e-8:
            break
    if not (math.isfinite(a) and math.isfinite(b)):
        return [0.0, 1.0]
    return [round(float(a), 5), round(float(b), 5)]


def load_day(date_s):
    dp = f"docs/data/{date_s}.json"
    op = f"docs/data/odds/{date_s}.json"
    if not (os.path.exists(dp) and os.path.exists(op)):
        return None
    with open(dp, encoding="utf-8") as fp:
        races = json.load(fp)["races"]
    with open(op, encoding="utf-8") as fp:
        odds = json.load(fp)
    out = []
    for r in races:
        if not r.get("result"):
            continue
        o = odds.get(f"{r['place']}_{r['rno']}")
        if not o:
            continue
        out.append((r, o))
    return out


def items_of(r, o, t):
    m = o.get(OKEY[t[0]]) or {}
    out = []
    for b in bets(r, t):
        k = "-".join(map(str, b["c"]))
        od = m.get(k)
        if od is None:
            continue
        out.append((b["p"], float(od), k))
    return out


def fit_all(all_dates):
    xs = {t: [] for t in TYPES}
    ys = {t: [] for t in TYPES}
    for d in all_dates:
        if d > FIT_END:
            continue
        rr = load_day(d)
        if not rr:
            continue
        for r, o in rr:
            for t in TYPES:
                items = items_of(r, o, t)
                if not items:
                    continue
                act = actual(r, t)
                y = yen_of(r, t)
                for p, od, k in items:
                    hit = (k == act)
                    if hit and y is None:
                        continue
                    xs[t].append(logit(p))
                    ys[t].append(1.0 if hit else 0.0)
    params = {}
    counts = {}
    for t in TYPES:
        counts[t] = len(xs[t])
        params[t] = fit_platt(xs[t], ys[t]) if len(xs[t]) >= 200 else [0.0, 1.0]
    return params, counts


def add_cells(cells_t, items_ev, act, y):
    for ci, cap in enumerate(CAPS):
        pool = [(ev, k) for ev, od, k in items_ev if cap == 0 or od <= cap]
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
                c = cells_t[ci][i][j]
                c[0] += 1
                c[1] += len(sel)
                if hit:
                    c[2] += 1
                    c[3] += y


def build_day(date_s, params):
    rr = load_day(date_s)
    if rr is None:
        return None
    mk = lambda: {t: [[[[0, 0, 0, 0] for _ in NS] for _ in THS] for _ in CAPS] for t in TYPES}
    raw = mk()
    cal = mk()
    bands = {t: [[0, 0, 0, 0.0, 0.0] for _ in BANDS] for t in TYPES}
    for r, o in rr:
        for t in TYPES:
            items = items_of(r, o, t)
            if not items:
                continue
            act = actual(r, t)
            y = yen_of(r, t)
            ab = params[t]
            for p, od, k in items:
                hit = (k == act)
                if hit and y is None:
                    continue
                row = bands[t][band_of(od)]
                row[0] += 1
                row[3] += p
                row[4] += calp(p, ab)
                if hit:
                    row[1] += 1
                    row[2] += y
            add_cells(raw[t], [(p * od, od, k) for p, od, k in items], act, y)
            add_cells(cal[t], [(calp(p, ab) * od, od, k) for p, od, k in items], act, y)
    for t in TYPES:
        for row in bands[t]:
            row[3] = round(row[3], 4)
            row[4] = round(row[4], 4)
    return raw, cal, bands


def main(dates):
    os.makedirs("docs/data/ev", exist_ok=True)
    all_dates = [os.path.basename(p)[:-5] for p in sorted(glob.glob("docs/data/odds/????-??-??.json"))]
    params, counts = fit_all(all_dates)
    with open("docs/data/ev_cal.json", "w", encoding="utf-8") as fp:
        json.dump({"fit_end": FIT_END, "p": params, "n": counts}, fp, ensure_ascii=False, separators=(",", ":"))
    print("calibration", params, counts)
    if not dates:
        dates = all_dates
    n = 0
    for d in dates:
        res = build_day(d, params)
        if res is None:
            continue
        raw, cal, bands = res
        with open(f"docs/data/ev/{d}.json", "w", encoding="utf-8") as fp:
            json.dump({"d": d, "c": raw, "k": cal, "b": bands}, fp, separators=(",", ":"))
        n += 1
    print("ev report days:", n)


if __name__ == "__main__":
    main(sys.argv[1:])
