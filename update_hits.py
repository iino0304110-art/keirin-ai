import glob
import json
import os
import re
import sys

import pandas as pd

PAT = re.compile(r"(\d+(?:[-=]\d+)+)\s*([\d,]+)円")


def read(p):
    for enc in ("utf-8-sig", "cp932"):
        try:
            return pd.read_csv(p, encoding=enc, dtype=str)
        except UnicodeDecodeError:
            continue
    return None


def read_files(folder, today, need):
    files = glob.glob(f"{folder}/**/*{today}*.csv", recursive=True)
    if not files:
        files = glob.glob(f"{folder}/**/*.csv", recursive=True)
    parts = [d for d in (read(f) for f in files) if d is not None and need in d.columns]
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts, ignore_index=True)
    return d[d["日付"] == today]


def parse_pay(s, ordered):
    res = {}
    if isinstance(s, str):
        for combo, yen in PAT.findall(s):
            t = tuple(int(x) for x in re.split("[-=]", combo))
            res[t if ordered else tuple(sorted(t))] = int(yen.replace(",", ""))
    return res


def main(today):
    path = f"docs/data/{today}.json"
    if not os.path.exists(path):
        print("no site data for", today)
        return
    with open(path, encoding="utf-8") as fp:
        day = json.load(fp)

    res = read_files("data", today, "選手名")
    fins = {}
    for r in res.to_dict("records"):
        try:
            k = (int(float(r["場コード"])), int(float(r["レース"])))
            fins.setdefault(k, {})[int(float(r["車番"]))] = float(r["着"])
        except Exception:
            continue

    pay = read_files("payouts", today, "三連単")
    pt, pf = {}, {}
    for r in pay.to_dict("records"):
        try:
            k = (int(float(r["場コード"])), int(float(r["レース"])))
        except Exception:
            continue
        pt[k] = parse_pay(r.get("三連単"), True)
        pf[k] = parse_pay(r.get("三連複"), False)

    changed = 0
    for race in day["races"]:
        k = (race["place"], race["rno"])
        f = fins.get(k)
        if not f:
            continue
        top = sorted([(v, c) for c, v in f.items() if v in (1.0, 2.0, 3.0)])
        if [t[0] for t in top] != [1.0, 2.0, 3.0]:
            continue
        o = tuple(c for _, c in top)
        tan = {tuple(x["c"]) for x in race["tan"]}
        fuku = {tuple(sorted(x["c"])) for x in race["fuku"]}
        hh = race.get("hh")
        new = {"order": list(o),
               "tan_yen": (pt.get(k) or {}).get(o),
               "fuku_yen": (pf.get(k) or {}).get(tuple(sorted(o))),
               "hit_tan": o in tan, "hit_fuku": tuple(sorted(o)) in fuku,
               "hit_hh": bool(hh and o in {tuple(z["c"]) for z in hh["t"]})}
        if race.get("result") != new:
            race["result"] = new
            race["live"] = False
            changed += 1

    if not changed:
        print("no change")
        return
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(day, fp, ensure_ascii=False, separators=(",", ":"))

    ip = "docs/data/index.json"
    if os.path.exists(ip):
        with open(ip, encoding="utf-8") as fp:
            index = json.load(fp)
        done = [r for r in day["races"] if r.get("result")]
        for e in index:
            if e["date"] == today:
                e["n_done"] = len(done)
                e["hit_tan"] = sum(1 for r in done if r["result"].get("hit_tan"))
                e["hit_fuku"] = sum(1 for r in done if r["result"].get("hit_fuku"))
                e["n_live"] = sum(1 for r in day["races"] if r.get("live"))
        with open(ip, "w", encoding="utf-8") as fp:
            json.dump(index, fp, ensure_ascii=False)
    print("updated races:", changed)


main(sys.argv[1])
