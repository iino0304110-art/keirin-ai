import glob
import json
import os

import pandas as pd

from fetch_odds import site_combos


def build(date_s):
    dp = f"docs/data/{date_s}.json"
    cp = f"odds/odds_{date_s}.csv.gz"
    if not (os.path.exists(dp) and os.path.exists(cp)):
        return 0
    with open(dp, encoding="utf-8") as fp:
        races = json.load(fp)["races"]
    od = pd.read_csv(cp, encoding="utf-8-sig", dtype={"組番": str})
    od = od.dropna(subset=["オッズ"])
    look = {}
    for v, r, b, c, o, t in zip(od["場コード"].astype(int), od["レース"].astype(int), od["式別"],
                                od["組番"], od["オッズ"], od["取得時刻"]):
        d = look.setdefault((v, r), {"t": t})
        d[(b, c)] = float(o)
    out = {}
    for r in races:
        d = look.get((int(r["place"]), int(r["rno"])))
        if not d:
            continue
        tan, fuku, exa = site_combos(r)

        def pick(label, combos):
            res = {}
            for c in combos:
                k = "-".join(str(i) for i in c)
                if (label, k) in d:
                    res[k] = d[(label, k)]
            return res

        out[f"{r['place']}_{r['rno']}"] = {"t": d["t"], "tan": pick("3連単", tan),
                                          "fuku": pick("3連複", fuku), "exa": pick("2車単", exa)}
    os.makedirs("docs/data/odds", exist_ok=True)
    with open(f"docs/data/odds/{date_s}.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, separators=(",", ":"))
    return len(out)


if __name__ == "__main__":
    total = 0
    for p in sorted(glob.glob("odds/odds_*.csv.gz")):
        d = os.path.basename(p)[5:15]
        n = build(d)
        total += n
        print("site odds", d, n, "races")
    print("done", total)
