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
RRS = [0, 70, 80, 90, 100, 110, 120, 150]
SOS = [0, 3, 5, 7, 10, 15, 20]
FIT_START = "2026-07-01"
FIT_END = "2026-09-30"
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


def sig(z):
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def pred_both(p, od, b):
    return sig(b[0] + b[1] * logit(p) + b[2] * math.log(od))


def fit_logit(X, y):
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)
    k = X.shape[1]
    beta = np.zeros(k)
    for _ in range(60):
        z = np.clip(X @ beta, -30, 30)
        q = 1.0 / (1.0 + np.exp(-z))
        w = q * (1 - q) + 1e-9
        g = X.T @ (q - y)
        H = (X * w[:, None]).T @ X + np.eye(k) * 1e-6
        try:
            d = np.linalg.solve(H, g)
        except Exception:
            break
        beta -= d
        if np.max(np.abs(d)) < 1e-8:
            break
    if not np.all(np.isfinite(beta)):
        return None
    return [round(float(v), 5) for v in beta]


def mean_ll(q, y):
    q = np.clip(np.array(q, dtype=float), 1e-9, 1 - 1e-9)
    y = np.array(y, dtype=float)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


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
        try:
            odf = float(od)
        except Exception:
            continue
        if odf <= 0:
            continue
        out.append((b["p"], odf, k))
    return out


def collect_bets(dates):
    lp = {t: [] for t in TYPES}
    lo = {t: [] for t in TYPES}
    ys = {t: [] for t in TYPES}
    for d in dates:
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
                    lp[t].append(logit(p))
                    lo[t].append(math.log(od))
                    ys[t].append(1.0 if hit else 0.0)
    return lp, lo, ys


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


def add_grid(grid_t, items, probs, act, y):
    inv = sum(1.0 / od for p, od, k in items)
    syn = 1.0 / inv
    rr = sum(probs) * syn * 100
    hit_od = None
    for p, od, k in items:
        if k == act:
            hit_od = od
    hit = hit_od is not None
    if hit and y is None:
        return
    stake = len(items) * 100
    pay = y if hit else 0
    payw = (1000.0 * (1.0 / hit_od) / inv / 100.0) * y if hit else 0.0
    for ri, rt in enumerate(RRS):
        if rr < rt:
            continue
        for si, st in enumerate(SOS):
            if syn < st:
                continue
            c = grid_t[ri][si]
            c[0] += 1
            c[1] += 1 if hit else 0
            c[2] += stake
            c[3] += pay
            c[4] += payw


def build_day(date_s, params):
    rr = load_day(date_s)
    if rr is None:
        return None
    mk = lambda: {t: [[[[0, 0, 0, 0] for _ in NS] for _ in THS] for _ in CAPS] for t in TYPES}
    mg = lambda: {t: [[[0, 0, 0, 0, 0.0] for _ in SOS] for _ in RRS] for t in TYPES}
    raw = mk()
    cal = mk()
    gr = mg()
    gh = mg()
    bands = {t: [[0, 0, 0, 0.0, 0.0] for _ in BANDS] for t in TYPES}
    for r, o in rr:
        for t in TYPES:
            items = items_of(r, o, t)
            if not items:
                continue
            act = actual(r, t)
            y = yen_of(r, t)
            b = params[t]
            qs = [pred_both(p, od, b) for p, od, k in items]
            for (p, od, k), q in zip(items, qs):
                hit = (k == act)
                if hit and y is None:
                    continue
                row = bands[t][band_of(od)]
                row[0] += 1
                row[3] += p
                row[4] += q
                if hit:
                    row[1] += 1
                    row[2] += y
            add_cells(raw[t], [(p * od, od, k) for p, od, k in items], act, y)
            add_cells(cal[t], [(q * od, od, k) for (p, od, k), q in zip(items, qs)], act, y)
            if len(items) == len(bets(r, t)):
                add_grid(gr[t], items, [p for p, od, k in items], act, y)
                add_grid(gh[t], items, qs, act, y)
    for t in TYPES:
        for row in bands[t]:
            row[3] = round(row[3], 4)
            row[4] = round(row[4], 4)
        for g in (gr, gh):
            for rw in g[t]:
                for c in rw:
                    c[4] = round(c[4], 1)
    return raw, cal, bands, gr, gh


def main(dates):
    os.makedirs("docs/data/ev", exist_ok=True)
    all_dates = [os.path.basename(p)[:-5] for p in sorted(glob.glob("docs/data/odds/????-??-??.json"))]
    fit_days = [d for d in all_dates if FIT_START <= d <= FIT_END]
    test_days = [d for d in all_dates if d > FIT_END]
    lp, lo, ys = collect_bets(fit_days)
    params = {}
    params_o = {}
    counts = {}
    for t in TYPES:
        n = len(ys[t])
        counts[t] = n
        params[t] = [0.0, 1.0, 0.0]
        params_o[t] = None
        if n >= 200:
            pb = fit_logit(np.column_stack([np.ones(n), lp[t], lo[t]]), ys[t])
            po = fit_logit(np.column_stack([np.ones(n), lo[t]]), ys[t])
            if pb and po:
                params[t] = pb
                params_o[t] = po
    lpt, lot, yt = collect_bets(test_days)
    test = {}
    for t in TYPES:
        n = len(yt[t])
        po = params_o[t]
        if n == 0 or po is None:
            test[t] = None
            continue
        a = np.array(lpt[t])
        b = np.array(lot[t])
        y = np.array(yt[t])
        q_model = 1.0 / (1.0 + np.exp(-np.clip(a, -30, 30)))
        q_odds = 1.0 / (1.0 + np.exp(-np.clip(po[0] + po[1] * b, -30, 30)))
        pb = params[t]
        q_both = 1.0 / (1.0 + np.exp(-np.clip(pb[0] + pb[1] * a + pb[2] * b, -30, 30)))
        test[t] = {
            "n": n,
            "model": round(mean_ll(q_model, y), 5),
            "odds": round(mean_ll(q_odds, y), 5),
            "both": round(mean_ll(q_both, y), 5),
        }
    with open("docs/data/ev_cal.json", "w", encoding="utf-8") as fp:
        json.dump({"fit_start": FIT_START, "fit_end": FIT_END, "p": params, "po": params_o, "n": counts, "test": test},
                  fp, ensure_ascii=False, separators=(",", ":"))
    print("calibration", params, counts)
    print("test", test)
    if not dates:
        dates = all_dates
    n = 0
    for d in dates:
        res = build_day(d, params)
        if res is None:
            continue
        raw, cal, bands, gr, gh = res
        with open(f"docs/data/ev/{d}.json", "w", encoding="utf-8") as fp:
            json.dump({"d": d, "c": raw, "k": cal, "b": bands, "g": gr, "h": gh}, fp, separators=(",", ":"))
        n += 1
    print("ev report days:", n)


if __name__ == "__main__":
    main(sys.argv[1:])
    try:
        import build_bank_data
        build_bank_data.main(sys.argv[1:])
    except Exception as ex:
        print("bank data error", ex)
