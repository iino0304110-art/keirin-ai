import glob
import json
import os
import sys

from build_ev_report import OKEY, actual, bets, load_day, yen_of


def one(r, o, t):
    m = o.get(OKEY[t[0]]) or {}
    act = actual(r, t)
    lst = []
    hit = -1
    for i, b in enumerate(bets(r, t)):
        k = "-".join(map(str, b["c"]))
        v = m.get(k)
        try:
            od = float(v) if v is not None else None
        except Exception:
            od = None
        if od is not None and od <= 0:
            od = None
        lst.append([od, round(b["p"], 5)])
        if k == act:
            hit = i
    return lst, hit, yen_of(r, t)


def main(dates):
    os.makedirs("docs/data/bank", exist_ok=True)
    if not dates:
        dates = [os.path.basename(p)[:-5] for p in sorted(glob.glob("docs/data/odds/????-??-??.json"))]
    n = 0
    for d in dates:
        rr = load_day(d)
        if rr is None:
            continue
        out = []
        for r, o in rr:
            f, hf, yf = one(r, o, "f")
            tn, ht, yt = one(r, o, "t")
            e, he, ye = one(r, o, "e5")
            tm = str(r.get("time") or r.get("start") or r.get("start_time") or "")
            out.append([r["place"], r["rno"], tm, f, tn, e, hf, ht, he, yf, yt, ye])
        with open(f"docs/data/bank/{d}.json", "w", encoding="utf-8") as fp:
            json.dump({"d": d, "r": out}, fp, ensure_ascii=False, separators=(",", ":"))
        n += 1
    ds = [os.path.basename(p)[:-5] for p in sorted(glob.glob("docs/data/bank/????-??-??.json"))]
    with open("docs/data/bank/index.json", "w", encoding="utf-8") as fp:
        json.dump(ds, fp)
    print("bank days:", n)


if __name__ == "__main__":
    main(sys.argv[1:])
