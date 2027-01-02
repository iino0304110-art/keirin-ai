#!/usr/bin/env python3
"""A/B/C検証データを docs/data/abc_verify.json に生成する。

履歴入力(競走得点付き出走表サンプル big_sample_cards.json とポアロ掲載記録
poirot_picks.json)はこのrepoに無いため、環境変数 ABC_REVIEW_DIR
(既定 ~/workspace/keirin-ai-review) から読む。無ければ既存JSONを残して終了する。
係数は abc_config.json の固定係数そのままで検証する(月次再学習の数字ではない)。
賭け方は本番仕様どおり: 各枠1日+10,000円で終了、A均等2,000円/点、B追い上げ
(上限30,000円/日損切り-30,000円)、C均等500円/点。
"""
import collections
import csv
import glob
import gzip
import json
import math
import os
import sys
from itertools import combinations, permutations

ROOT = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(ROOT, "abc_config.json"), encoding="utf-8"))
REVIEW = os.environ.get("ABC_REVIEW_DIR", os.path.expanduser("~/workspace/keirin-ai-review"))
TARGET = CFG["target_yen"]


def softmax(s):
    m = max(s)
    e = [math.exp(x - m) for x in s]
    t = sum(e)
    return [x / t for x in e]


def load_races():
    cards = json.load(open(os.path.join(REVIEW, "big_sample_cards.json"), encoding="utf-8"))
    races = []
    day_cache = {}
    for key, card in cards.items():
        d, v, rno = key.rsplit("_", 2)[0], int(key.rsplit("_", 2)[1]), int(key.rsplit("_", 2)[2])
        if d not in day_cache:
            day_path = os.path.join(ROOT, "docs", "data", f"{d}.json")
            if not os.path.exists(day_path):
                day_cache[d] = {}
            else:
                day = json.load(open(day_path, encoding="utf-8"))
                day_cache[d] = {(x["place"], x["rno"]): x for x in day["races"]}
        r = day_cache[d].get((v, rno))
        if not r or not r.get("result"):
            continue
        score = {x["car"]: x["score"] for x in card["riders"]}
        style = {x["car"]: x["style"] for x in card["riders"]}
        gear = {x["car"]: x["gear"] for x in card["riders"]}
        riders = r["riders"]
        if any(score.get(x["car"]) is None for x in riders):
            continue
        p = [max(float(x["p"]), 0.05) for x in riders]
        p = [x / sum(p) for x in p]
        races.append(dict(date=d, cars=[x["car"] for x in riders], p=p,
                          score=[float(score[x["car"]]) for x in riders],
                          style=[style[x["car"]] for x in riders],
                          gear=[float(gear[x["car"]] or 0) for x in riders],
                          line=[x["line"] for x in riders], pos=[x["pos"] for x in riders],
                          size=[x["size"] for x in riders], order=r["result"]["order"],
                          yen=r["result"].get("fuku_yen"), tan_yen=r["result"].get("tan_yen"),
                          place=v, rno=rno, grade=card.get("grade")))
    return races


def load_odds(kind, dates):
    odds = {}
    for d in sorted(set(dates)):
        path = os.path.join(ROOT, "odds", f"odds_{d}.csv.gz")
        if not os.path.exists(path):
            continue
        with gzip.open(path, "rt", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["式別"] != kind:
                    continue
                odds[(d, int(row["場コード"]), int(row["レース"]),
                      tuple(int(x) for x in row["組番"].split("-")))] = float(row["オッズ"])
    return odds


def blend_p(r):
    b = CFG["blend"]
    smean = sum(r["score"]) / len(r["score"])
    gmean = sum(r["gear"]) / len(r["gear"])
    s = []
    for i in range(len(r["cars"])):
        style = b["style_nige"] if r["style"][i] == "逃" else b["style_oi"] if r["style"][i] == "追" else 0.0
        s.append(b["logp"] * math.log(max(r["p"][i], 1e-9)) + b["score"] * (r["score"][i] - smean)
                 + style + b["gear"] * (r["gear"][i] - gmean))
    return softmax(s)


def fuku_rows(r, p):
    rows = []
    for idx in combinations(range(len(r["cars"])), 3):
        pl = 0.0
        for a in idx:
            for bb in idx:
                if bb == a:
                    continue
                c = [x for x in idx if x != a and x != bb][0]
                pl += p[a] * (p[bb] / (1 - p[a])) * (p[c] / (1 - p[a] - p[bb]))
        lines = [r["line"][i] for i in idx]
        same = sum(1 for x, y in combinations(lines, 2) if x is not None and x == y)
        hs = 1.0 if any(r["line"][a] is not None and r["line"][a] == r["line"][bb]
                        and {r["pos"][a], r["pos"][bb]} == {1, 2}
                        for a, bb in combinations(idx, 2)) else 0.0
        feat = [math.log(max(pl, 1e-12)), 1.0 if same == 1 else 0, 1.0 if same == 3 else 0,
                sum(1 for i in idx if r["pos"][i] == 1), sum(1 for i in idx if r["pos"][i] == 2),
                sum(1 for i in idx if r["size"][i] == 1), hs]
        rows.append((tuple(sorted(r["cars"][i] for i in idx)), feat))
    th = CFG["theta_fuku"]
    q = softmax([sum(f * t for f, t in zip(feat, th)) for _, feat in rows])
    return [(rows[i][0], q[i]) for i in range(len(rows))]


def tan_rows(r, p):
    rows = []
    for i, j, k in permutations(range(len(r["cars"])), 3):
        pl = p[i] * p[j] / (1 - p[i]) * p[k] / (1 - p[i] - p[j])
        li, lj, lk = r["line"][i], r["line"][j], r["line"][k]
        sij = 1.0 if (li is not None and li == lj) else 0.0
        bante = 1.0 if (sij and r["pos"][i] == 1 and r["pos"][j] == 2) else 0.0
        sik = 1.0 if (li is not None and li == lk) else 0.0
        sjk = 1.0 if (lj is not None and lj == lk) else 0.0
        feat = [math.log(max(pl, 1e-12)), sij, bante, sik, sjk,
                sum(1 for x in (i, j, k) if r["pos"][x] == 1),
                sum(1 for x in (i, j, k) if r["size"][x] == 1)]
        rows.append(((r["cars"][i], r["cars"][j], r["cars"][k]), feat, bool(sij and sik)))
    th = CFG["theta_tan"]
    q = softmax([sum(f * t for f, t in zip(feat, th)) for _, feat, _ in rows])
    return [(rows[i][0], q[i], rows[i][2]) for i in range(len(rows))]


def stats(events):
    stake = sum(e[1] for e in events)
    pay = sum(e[2] for e in events)
    days = collections.defaultdict(float)
    for d, s, p, n, h in events:
        days[d] += p - s
    cum = peak = dd = 0.0
    for d, s, p, n, h in events:
        cum += p - s
        peak = max(peak, cum)
        dd = max(dd, peak - cum)
    return {"races": len(events), "picks": sum(e[3] for e in events),
            "hits": sum(e[4] for e in events),
            "hit_rate": round(sum(e[4] for e in events) / len(events) * 100, 1) if events else 0,
            "roi": round(pay / stake * 100, 1) if stake else 0,
            "stake": int(stake), "pay": int(pay), "pnl": int(pay - stake),
            "days": len(days), "plus_days": sum(1 for v in days.values() if v > 0),
            "minus_days": sum(1 for v in days.values() if v < 0),
            "target_days": sum(1 for v in days.values() if v >= TARGET),
            "worst_day": int(min(days.values())) if days else 0,
            "best_day": int(max(days.values())) if days else 0,
            "max_stake": int(max((e[1] for e in events), default=0)),
            "max_drawdown": int(dd)}


def a_walk_forward(races, fuku_odds):
    """A枠: 月次walk-forward再fit(対象月の前月まででfit)で買い目イベントを返す。
    係数の月次再fitが前提で、固定係数の数字ではない。numpy/scipy が必要(オフライン生成用)。"""
    import numpy as np
    from scipy.optimize import minimize

    def sm(s):
        e = np.exp(s - s.max())
        return e / e.sum()

    prep = []
    for r in races:
        n = len(r["cars"])
        score = np.array(r["score"], float)
        gear = np.array(r["gear"], float)
        p = np.array(r["p"], float)
        xb = np.column_stack([np.log(np.maximum(p, 1e-9)), score - score.mean(),
                              [1.0 if s == "逃" else 0 for s in r["style"]],
                              [1.0 if s == "追" else 0 for s in r["style"]],
                              gear - gear.mean()])
        combos, feats = [], []
        for idx in combinations(range(n), 3):
            pairs = [(idx[0], idx[1]), (idx[0], idx[2]), (idx[1], idx[2])]
            sp = sum(1 for a, b in pairs if r["line"][a] is not None and r["line"][a] == r["line"][b])
            hs = 1.0 if any(r["line"][a] is not None and r["line"][a] == r["line"][b]
                            and {r["pos"][a], r["pos"][b]} == {1, 2} for a, b in pairs) else 0.0
            combos.append(tuple(sorted(r["cars"][t] for t in idx)))
            feats.append([1.0 if sp == 1 else 0, 1.0 if sp == 3 else 0,
                          sum(1 for t in idx if r["pos"][t] == 1),
                          sum(1 for t in idx if r["pos"][t] == 2),
                          sum(1 for t in idx if r["size"][t] == 1), hs])
        act = combos.index(tuple(sorted(r["order"][:3])))
        cidx = {c: t for t, c in enumerate(combos)}
        perm = list(permutations(range(n), 3))
        perm2fuku = [cidx[tuple(sorted(r["cars"][t] for t in idx))] for idx in perm]
        prep.append(dict(r=r, xb=xb, combos=combos, feat=np.array(feats, float),
                         act=act, win=r["cars"].index(r["order"][0]),
                         perm=perm, perm2fuku=perm2fuku))

    def logpl_fuku_fast(pr, pw):
        perm = pr["perm"]
        i = [x[0] for x in perm]; j = [x[1] for x in perm]; k = [x[2] for x in perm]
        import numpy as np
        i = np.array(i); j = np.array(j); k = np.array(k)
        pt = pw[i] * pw[j] / np.maximum(1e-9, 1 - pw[i]) * pw[k] / np.maximum(1e-9, 1 - pw[i] - pw[j])
        out = np.zeros(len(pr["combos"]))
        np.add.at(out, np.array(pr["perm2fuku"]), pt)
        return np.log(np.maximum(out, 1e-12))

    def fit_softmax(rows_x, rows_y, reg=0.005, x0=None):
        X = np.vstack(rows_x).astype(np.float64)
        seg = np.concatenate([np.full(len(x), t) for t, x in enumerate(rows_x)])
        actpos = np.cumsum([0] + [len(x) for x in rows_x])[:-1] + np.array(rows_y)
        ng = len(rows_x)

        def fg(th):
            s = X @ th
            mx = np.full(ng, -1e18)
            np.maximum.at(mx, seg, s)
            e = np.exp(s - mx[seg])
            den = np.zeros(ng)
            np.add.at(den, seg, e)
            q = e / den[seg]
            nll = -np.log(np.maximum(q[actpos], 1e-12)).mean() + reg * np.sum(th[1:] ** 2)
            g = q.copy()
            g[actpos] -= 1
            grad = X.T @ g / ng + 2 * reg * np.concatenate([[0], th[1:]])
            return nll, grad

        return minimize(fg, x0 if x0 is not None else np.zeros(X.shape[1]),
                        jac=True, method="L-BFGS-B").x

    events, flat = [], []
    dp = collections.defaultdict(float)
    months = sorted({pr["r"]["date"][:7] for pr in prep if pr["r"]["date"] >= "2026-08-01"})
    for mo in months:
        train = [pr for pr in prep if pr["r"]["date"][:7] < mo]
        test = [pr for pr in prep if pr["r"]["date"][:7] == mo and pr["r"].get("grade") == "Ｌ級"]
        if not train or not test:
            continue
        beta = fit_softmax([pr["xb"] for pr in train], [pr["win"] for pr in train],
                           reg=1e-4, x0=np.array([1.0, 0, 0, 0, 0.0]))
        theta = fit_softmax(
            [np.column_stack([logpl_fuku_fast(pr, sm(pr["xb"] @ beta)), pr["feat"]]) for pr in train],
            [pr["act"] for pr in train], x0=np.array([1.0] + [0] * 6))
        print(f"A WF {mo}: train={len(train)} beta={np.round(beta, 3)}", flush=True)
        for pr in test:
            r = pr["r"]
            q = sm(theta[0] * logpl_fuku_fast(pr, sm(pr["xb"] @ beta)) + pr["feat"] @ theta[1:])
            sel = []
            for i, combo in enumerate(pr["combos"]):
                od = fuku_odds.get((r["date"], r["place"], r["rno"], combo))
                if od and od <= CFG["A"]["odds_cap"] and CFG["A"]["ev_lo"] <= q[i] * od < CFG["A"]["ev_hi"]:
                    sel.append(combo)
            if not sel:
                continue
            hit = tuple(sorted(r["order"][:3])) in sel
            if hit and not r["yen"]:
                continue
            flat.append((r["date"], 100 * len(sel), r["yen"] if hit else 0, len(sel), int(hit)))
            if dp[r["date"]] >= TARGET:
                continue
            stake = CFG["A"]["stake_per_pick"] * len(sel)
            pay = r["yen"] / 100 * CFG["A"]["stake_per_pick"] if hit else 0
            events.append((r["date"], stake, pay, len(sel), int(hit)))
            dp[r["date"]] += pay - stake
    return events, flat


def main():
    if not os.path.exists(os.path.join(REVIEW, "big_sample_cards.json")):
        print(f"review inputs not found in {REVIEW}; keeping existing abc_verify.json")
        return
    races = load_races()
    fuku_odds = load_odds("3連複", [r["date"] for r in races if r["date"] >= "2026-08-01"])
    tan_odds = load_odds("3連単", [r["date"] for r in races if r["date"] >= "2026-10-01"])

    # A (月次walk-forward再fit)
    a_ev, a_flat = a_walk_forward(races, fuku_odds)

    # B
    race_sets = []
    for r in races:
        if r["date"] < "2026-10-01":
            continue
        picks = []
        for combo, q, same3 in tan_rows(r, r["p"]):
            if not same3:
                continue
            od = tan_odds.get((r["date"], r["place"], r["rno"], combo))
            if od and od <= CFG["B"]["odds_cap"] and CFG["B"]["ev_lo"] <= q * od < CFG["B"]["ev_hi"]:
                picks.append((combo, od))
        if not picks:
            continue
        syn = 1 / sum(1 / o for _, o in picks)
        if not (CFG["B"]["syn_lo"] <= syn < CFG["B"]["syn_hi"]):
            continue
        hit_od = next((o for c, o in picks if c == tuple(r["order"])), None)
        race_sets.append((r["date"], syn, len(picks), hit_od))
    b_ev, cur, day_pnl = [], None, 0.0
    for d, syn, n, hit_od in race_sets:
        if d != cur:
            cur, day_pnl = d, 0.0
        if day_pnl >= TARGET or day_pnl <= CFG["B"]["stop_loss_day"]:
            continue
        need = (max(0.0, -day_pnl) + TARGET) / max(syn - 1, 0.1)
        stake = min(CFG["B"]["cap_per_race"], max(100 * n, math.ceil(need / 100) * 100))
        per = math.ceil(stake / n / 100) * 100
        if per * n > CFG["B"]["cap_per_race"]:
            per = max(100, (CFG["B"]["cap_per_race"] // n // 100) * 100)
        stake = per * n
        pay = per * hit_od if hit_od else 0  # 払戻はオッズ近似
        b_ev.append((d, stake, pay, n, int(bool(hit_od))))
        day_pnl += pay - stake

    # C
    picks = json.load(open(os.path.join(REVIEW, "poirot_picks.json"), encoding="utf-8"))
    name2code = {}
    for f in glob.glob(os.path.join(ROOT, "docs", "data", "2026-12-*.json")):
        for r in json.load(open(f, encoding="utf-8"))["races"]:
            name2code[r["place_name"]] = r["place"]
    poirot = {}
    for ds, items in picks.items():
        d = f"{ds[:4]}-{ds[4:6]}-{ds[6:]}"
        for it in items:
            if it["venue"] in name2code:
                poirot[(d, name2code[it["venue"]], it["raceNumber"])] = it["featuredNumber"]

    def bante(r, car):
        i = r["cars"].index(car)
        for j in range(len(r["cars"])):
            if r["line"][j] == r["line"][i] and r["pos"][j] == 2:
                return r["cars"][j]
        return None

    c_sets = []
    for r in races:
        if not ("2026-11-29" <= r["date"] <= "2027-01-01"):
            continue
        axis = poirot.get((r["date"], r["place"], r["rno"]))
        if axis is None or axis not in r["cars"]:
            continue
        ai = r["cars"].index(axis)
        heads = [r["cars"][i] for i in range(len(r["cars"]))
                 if r["pos"][i] == 1 and r["line"][i] != r["line"][ai]]
        if not heads:
            continue
        head = max(heads, key=lambda h: r["p"][r["cars"].index(h)])
        thirds = {bante(r, axis), bante(r, head)} - {None, axis, head}
        combos = sorted({c for t in thirds for c in [(axis, head, t), (head, axis, t)]})
        if not combos:
            continue
        ods = [tan_odds.get((r["date"], r["place"], r["rno"], c)) for c in combos]
        syn = 1 / sum(1 / o for o in ods) if all(ods) else None
        c_sets.append((r["date"], syn, len(combos), tuple(r["order"]) in combos, r.get("tan_yen")))

    def c_run(filt):
        ev, flat, dp2 = [], [], collections.defaultdict(float)
        for d, syn, n, hit, yen in c_sets:
            if not filt(syn) or (hit and not yen):
                continue
            flat.append((d, 100 * n, yen if hit else 0, n, int(hit)))
            if dp2[d] >= TARGET:
                continue
            stake = CFG["C"]["stake_per_pick"] * n
            pay = yen / 100 * CFG["C"]["stake_per_pick"] if hit else 0
            ev.append((d, stake, pay, n, int(hit)))
            dp2[d] += pay - stake
        return stats(ev), stats(flat)

    c_syn, c_syn_flat = c_run(lambda s: s is not None and s <= CFG["C"]["syn_max_buy"])
    c_all, c_all_flat = c_run(lambda s: True)

    out = {
        "config_version": CFG["version"],
        "target_yen": TARGET,
        "note": "A枠はEV1.0-1.2(2027-01-02変更、到達日を増やす方向)。係数は2026-04-01〜2027-01-01全期間fit版で、毎日expanding再fitが前提(固定のままだと陳腐化)。"
                "点数拡張検証(毎日expanding): EV1.0-1.2は3.11点/日、均等回収率2026-05〜2027-01で109.2%、直近2026-08〜2027-01で101.9%、本番賭け方で114.0%/104.8%、目標到達48日(旧EV1.0-1.1は31日)。"
                "13条件比較の最良を選んだ数字で多重比較の割り引きが必要。114%を額面で資金計画に使わないこと。下表A枠は固定係数・本番賭け方での集計。"
                "一般レースのEVは額面過大(EV1.05≒実質0.84)で、A枠L級が例外。C枠の合成10倍以下とB枠の合成2-8倍絞りは後付け・小サンプル。B枠の払戻はオッズ近似。期間は枠ごとに違う。"
                "過去の集計で今後を保証しない。",
        "frames": {
            "A": {"label": "A枠 L級3連複 EV1.0-1.2 オッズ20倍以下 1点2,000円均等・追い上げ無し",
                  "period": "2026-08-01〜2027-01-01", "spec": stats(a_ev), "flat100": stats(a_flat)},
            "B": {"label": "B枠 同一ライン3連単 EV0.9-1.1 合成2-8倍 追い上げ(上限30,000円・損切り-30,000円)",
                  "period": "2026-10-01〜2027-01-01", "spec": stats(b_ev)},
            "C": {"label": "C枠 ポアロ折り返し4点 1点500円均等・追い上げ無し 合成10倍以下のみ買う",
                  "period": "2026-11-29〜2027-01-01", "spec": c_syn, "flat100": c_syn_flat,
                  "all_syn_spec": c_all, "all_syn_flat100": c_all_flat},
        },
    }
    dest = os.path.join(ROOT, "docs", "data", "abc_verify.json")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
