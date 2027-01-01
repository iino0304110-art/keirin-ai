import glob
import heapq
import json
import os
import re
from itertools import combinations, permutations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from keirin_features import FULL4, LINE, df, norm, read_dir

WF_START = "2026-04-01"
SITE_START = WF_START
MARKER = "docs/data/wf_done.json"
ALPHA = 0.7
CLOSE_MIN = 5
HEAD_SOLO = True
EXA_N = 3
VENUE_NAMES = {
    11: "函館", 12: "青森", 13: "いわき平",
    21: "弥彦", 22: "前橋", 23: "取手", 24: "宇都宮", 25: "大宮",
    26: "西武園", 27: "京王閣", 28: "立川",
    31: "松戸", 32: "千葉", 34: "川崎", 35: "平塚", 36: "小田原",
    37: "伊東", 38: "静岡",
    42: "名古屋", 43: "岐阜", 44: "大垣", 45: "豊橋", 46: "富山",
    47: "松阪", 48: "四日市",
    51: "福井", 53: "奈良", 54: "向日町", 55: "和歌山", 56: "岸和田",
    61: "玉野", 62: "広島", 63: "防府",
    71: "高松", 73: "小松島", 74: "高知", 75: "松山",
    81: "小倉", 83: "久留米", 84: "武雄", 85: "佐世保", 86: "別府", 87: "熊本",
}
LABELS = {
    "age": "年齢", "kibetsu": "期別", "grade": "級班", "num": "車番", "場": "競輪場", "nr": "出走数",
    "n": "経験レース数", "rec5": "直近5走の平均着順", "r_top3": "3連対率", "rec10_top3": "直近10走の3連対率",
    "r_win": "勝率", "r_isB": "先行(B)率", "r_isS": "スタート(S)率", "r_isNige": "逃げ率",
    "r_isMakuri": "捲り率", "r_isSashi": "差し率", "r_isMark": "マーク率", "elo": "強さ(Elo)",
    "mates": "同県の仲間の数", "lines": "府県数", "mate_elo": "同県の仲間の強さ", "is_front": "同県内の先行役",
    "race_B": "レースのB率合計", "pref_code": "府県", "agari3": "上り(直近3走)", "agari10": "上り(直近10走)",
    "rest": "休養日数", "rec10_B": "直近10走のB率", "v_n": "この場の出走数", "v_top3": "この場の3連対率",
    "elo_f": "直近重視の強さ", "elo_gap": "最強との強さ差", "elo_std": "強さのばらつき", "mate_top3": "同県の仲間の3連対率",
    "line_no": "ライン番号", "pos": "ライン内の順番", "line_size": "ライン人数", "lap_pos": "周回順",
    "is_head": "ライン先頭", "is_solo": "単騎", "n_lines": "ライン数", "r_isHead": "先頭になる率",
    "line_elo_mean": "ラインの平均の強さ", "line_top3_mean": "ラインの平均3連対率", "head_elo": "先頭の強さ",
    "head_B": "先頭のB率", "gap_head": "先頭との強さ差", "line_rank": "ラインの強さ順位",
    "df_line_elo": "ラインの強さ(平均との差)", "line_gap_best": "最強の他ラインとの差",
    "line_B_sum": "ラインのB率合計", "line_nige_sum": "ラインの逃げ率合計", "line_elo_max": "ライン最強者の強さ",
    "line_pref_same": "ライン内の同県の仲間", "is_second": "2番手", "is_third": "3番手",
}


def label_of(f):
    if f.startswith("rk_"):
        return LABELS.get(f[3:], f[3:]) + "(順位)"
    if f.startswith("df_") and f != "df_line_elo":
        return LABELS.get(f[3:], f[3:]) + "(平均差)"
    return LABELS.get(f, f)


PAT = re.compile(r"(\d+(?:[-=]\d+)+)\s*([\d,]+)円")


def parse_pay(s, ordered):
    res = {}
    if isinstance(s, str):
        for combo, yen in PAT.findall(s):
            t = tuple(int(x) for x in re.split("[-=]", combo))
            res[t if ordered else tuple(sorted(t))] = int(yen.replace(",", ""))
    return res


def sv(x):
    return None if x is None or pd.isna(x) else x


def fv(row, k, nd=2):
    v = row.get(k)
    if v is None or pd.isna(v):
        return None
    return round(float(v), nd)


def close_of(start):
    if not start:
        return None
    h, mi = map(int, start.split(":"))
    t = h * 60 + mi - CLOSE_MIN
    return f"{t // 60:02d}:{t % 60:02d}"


start_map = {}
cdall = read_dir("cards/*.csv", "選手名")
if not cdall.empty and "発走" in cdall.columns:
    for rec in cdall[["日付", "場コード", "レース", "発走"]].drop_duplicates().to_dict("records"):
        mt = re.search(r"(\d{1,2}):(\d{2})", str(rec["発走"]))
        if mt:
            k = (rec["日付"], int(float(rec["場コード"])), int(float(rec["レース"])))
            start_map[k] = f"{int(mt.group(1)):02d}:{mt.group(2)}"

pay = read_dir("payouts/*.csv", "三連単")
pay_tan, pay_fuku, pay_exa = {}, {}, {}
for rec in pay.to_dict("records"):
    key = (int(float(rec["場コード"])), rec["日付"], int(float(rec["レース"])))
    pay_tan[key] = parse_pay(rec.get("三連単"), True)
    pay_fuku[key] = parse_pay(rec.get("三連複"), False)
    ex = rec.get("車単")
    pay_exa[key] = parse_pay(ex if isinstance(ex, str) else rec.get("2車単"), True)


def load_done():
    try:
        with open(MARKER, encoding="utf-8") as fp:
            d = json.load(fp)
        if d.get("start") == WF_START:
            return set(d.get("done", []))
    except Exception:
        pass
    return set()


def new_model():
    return HistGradientBoostingClassifier(
        max_iter=600, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=50,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=25, random_state=0,
    )


months = sorted({d[:7] for d in df["日付"].unique() if d >= WF_START})
last_month = months[-1] if months else ""
done = load_done()
parts = []
imp = None
for mo in months:
    if mo in done and mo != last_month:
        continue
    ms = mo + "-01"
    tr = df[(df["日付"] < ms) & (df["live"] == 0)]
    part = df[df["日付"].str.startswith(mo)].copy()
    if len(tr) < 5000 or tr["win"].nunique() < 2 or part.empty:
        print("skip month", mo, "train rows", len(tr))
        continue
    m = new_model()
    m.fit(tr[FULL4], tr["win"])
    part["pw"] = m.predict_proba(part[FULL4])[:, 1]
    parts.append(part)
    played = part[part["live"] == 0]
    auc_txt = ""
    if len(played) > 0 and played["win"].nunique() > 1:
        auc_txt = " AUC " + str(round(float(roc_auc_score(played["win"], played["pw"])), 4))
    if len(played) >= 1000 and played["win"].nunique() > 1:
        imp = (m, played)
    if mo != last_month:
        done.add(mo)
    print("month", mo, "train rows", len(tr), "predicted rows", len(part), auc_txt, flush=True)
ev = pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0].assign(pw=0.0)

os.makedirs("docs/data", exist_ok=True)
if imp is not None:
    m, base_ev = imp
    samp = base_ev.sample(min(15000, len(base_ev)), random_state=0)
    pi = permutation_importance(m, samp[FULL4], samp["win"], scoring="roc_auc", n_repeats=2, random_state=0)
    vals = np.clip(pi.importances_mean, 0, None)
    tot = float(vals.sum()) or 1.0
    items = [{"f": f, "label": label_of(f), "line": f in LINE, "imp": round(float(v) / tot * 100, 2)}
             for f, v in zip(FULL4, vals)]
    items.sort(key=lambda x: -x["imp"])
    share = round(sum(x["imp"] for x in items if x["line"]), 1)
    with open("docs/data/importance.json", "w", encoding="utf-8") as fp:
        json.dump({"line_share": share, "items": items[:30]}, fp, ensure_ascii=False)
    print("importance written, line share", share)


def adj(pw, a):
    v = pw ** a
    return v / v.sum()


def exacta(cars, p, k=10):
    out = []
    for i, j in permutations(range(len(cars)), 2):
        out.append((p[i] * p[j] / max(1e-6, 1 - p[i]), (cars[i], cars[j])))
    return heapq.nlargest(k, out)


def candidates(cars, p, k_tan=10, k_fuku=10):
    tan = []
    fuku = {}
    for i, j, l in permutations(range(len(cars)), 3):
        d1 = max(1e-6, 1 - p[i])
        d2 = max(1e-6, 1 - p[i] - p[j])
        pr = p[i] * p[j] / d1 * p[l] / d2
        tan.append((pr, (cars[i], cars[j], cars[l])))
        k = tuple(sorted((cars[i], cars[j], cars[l])))
        fuku[k] = fuku.get(k, 0.0) + pr
    return heapq.nlargest(k_tan, tan), heapq.nlargest(k_fuku, [(v, k) for k, v in fuku.items()])


def head_pair(cars, p, riders):
    heads = [k for k, r in enumerate(riders)
             if r["pos"] == 1 and r["size"] is not None and (r["size"] >= 2 or HEAD_SOLO)]
    if len(heads) < 2:
        return None
    second = {}
    for k, r in enumerate(riders):
        if r["pos"] == 2 and r["line"] is not None:
            second[r["line"]] = k

    def tri(i, j, x):
        d2 = max(1e-6, 1 - p[i] - p[j])
        return p[i] * p[j] / max(1e-6, 1 - p[i]) * p[x] / d2

    best = None
    for i, j in combinations(heads, 2):
        S = []
        for h in (i, j):
            ln = riders[h]["line"]
            if ln in second and second[ln] not in (i, j) and second[ln] not in S:
                S.append(second[ln])
        if not S:
            continue
        p2 = sum(tri(i, j, x) + tri(j, i, x) for x in S)
        if best is None or p2 > best[0]:
            best = (p2, i, j, S)
    if best is None:
        return None
    p2, i, j, S = best
    ci, cj = cars[i], cars[j]
    t, f = [], []
    for x in S:
        p1, p2x = tri(i, j, x), tri(j, i, x)
        t.append({"c": [ci, cj, cars[x]], "p": round(float(p1), 4)})
        t.append({"c": [cj, ci, cars[x]], "p": round(float(p2x), 4)})
        f.append({"c": sorted([ci, cj, cars[x]]), "p": round(float(p1 + p2x), 4)})
    t.sort(key=lambda z: -z["p"])
    f.sort(key=lambda z: -z["p"])
    ta = []
    for x in range(len(cars)):
        if x in (i, j):
            continue
        ta.append({"c": [ci, cj, cars[x]], "p": round(float(tri(i, j, x)), 4)})
        ta.append({"c": [cj, ci, cars[x]], "p": round(float(tri(j, i, x)), 4)})
    ta.sort(key=lambda z: -z["p"])
    return {"pair": [ci, cj], "p": round(float(p2), 4), "heads": [cars[k] for k in heads],
            "seconds": [cars[x] for x in S], "t": t, "f": f,
            "pa": round(float(sum(z["p"] for z in ta)), 4), "ta": ta}


def iv(x):
    return None if pd.isna(x) else int(x)


def label(cov):
    if cov >= 0.49:
        return "非常に高い"
    if cov >= 0.39:
        return "高い"
    if cov >= 0.29:
        return "中程度"
    return "低い"


by_date = {}
for race, gg in ev.groupby("race", sort=False):
    if len(gg) < 5:
        continue
    f0 = gg.iloc[0]
    is_live = bool(gg["live"].max() == 1)
    cars = gg["num"].tolist()
    p = adj(np.array(gg["pw"].tolist()) / gg["pw"].sum(), ALPHA)
    tan, fk10 = candidates(cars, p)
    fk = fk10[:5]
    exa = exacta(cars, p)
    cov_tan = float(sum(t[0] for t in tan))
    cov_fuku = float(sum(t[0] for t in fk))
    elo_rank = gg["elo"].rank(ascending=False, method="min").tolist()

    riders = []
    for k, (_, row) in enumerate(gg.iterrows()):
        riders.append({
            "car": int(row["num"]), "name": " ".join(str(row["選手名"]).split()),
            "pref": row["pref"], "grade": norm(row["級班"]),
            "line": iv(row["line_no"]), "pos": iv(row["pos"]), "size": iv(row["line_size"]),
            "p": round(float(p[k]) * 100, 1), "elo_rank": int(elo_rank[k]),
            "style": sv(row.get("脚質")), "score": sv(row.get("競走得点")), "note": sv(row.get("コメント")),
            "f": {
                "elo": fv(row, "elo", 0), "rec5": fv(row, "rec5", 1), "top3": fv(row, "r_top3", 2),
                "B": fv(row, "r_isB", 2), "nige": fv(row, "r_isNige", 2), "makuri": fv(row, "r_isMakuri", 2),
                "win": fv(row, "r_win", 2), "n": fv(row, "n", 0), "mates": fv(row, "mates", 0),
                "lem": fv(row, "line_elo_mean", 0), "hel": fv(row, "head_elo", 0), "gh": fv(row, "gap_head", 0),
                "lr": fv(row, "line_rank", 0), "lgb": fv(row, "line_gap_best", 0),
                "lB": fv(row, "line_B_sum", 2), "lps": fv(row, "line_pref_same", 0),
            },
        })

    groups = {}
    for r in riders:
        if r["line"] is not None:
            groups.setdefault(r["line"], []).append(r)
    lines_text = " / ".join(
        "-".join(str(x["car"]) for x in sorted(v, key=lambda z: z["pos"] if z["pos"] is not None else 9))
        for _, v in sorted(groups.items())
    ) or "不明"
    linfo = []
    for ln_no, v in sorted(groups.items()):
        vv = sorted(v, key=lambda z: z["pos"] if z["pos"] is not None else 9)
        fr = vv[0]["f"]
        item = {"cars": [x["car"] for x in vv], "elo": fr["lem"], "head_elo": fr["hel"],
                "head_B": None, "rank": fr["lr"], "gap": fr["lgb"], "B": fr["lB"]}
        hd = gg[(gg["line_no"] == ln_no) & (gg["pos"] == 1)]
        if len(hd):
            item["head_B"] = fv(hd.iloc[0], "r_isB", 2)
        linfo.append(item)

    hh = head_pair(cars, p, riders)

    order = sorted(range(len(riders)), key=lambda i: -riders[i]["p"])
    a, b = riders[order[0]], riders[order[1]]

    def role(r):
        if r["line"] is None:
            return "ライン不明"
        if r["size"] == 1:
            return "単騎"
        return "ライン先頭" if r["pos"] == 1 else f"ライン{r['pos']}番手"

    comment = (
        f"本命は{a['car']}番 {a['name']}({a['pref']})。1着確率{a['p']}%、強さ評価はレース内{a['elo_rank']}位、{role(a)}。"
        f"対抗は{b['car']}番 {b['name']}({b['pref']})で1着確率{b['p']}%、{role(b)}。"
        f"並びは {lines_text}。"
        f"上位10点で3連単の{cov_tan * 100:.0f}%、上位5点で3連複の{cov_fuku * 100:.0f}%をカバーし、自信度は{label(cov_tan)}です。"
    )
    if hh:
        comment += (f"先頭同士は{hh['pair'][0]}-{hh['pair'][1]}の1・2着で、3着は番手"
                    f"{'・'.join(map(str, hh['seconds']))}となる確率が{hh['p'] * 100:.0f}%。")

    key = (int(f0["場"]), f0["日付"], int(f0["rno"]))
    result = None
    top = gg[gg["fin"] <= 3].sort_values("fin")
    pt, pf = pay_tan.get(key) or {}, pay_fuku.get(key) or {}
    pe = pay_exa.get(key) or {}
    if len(top) == 3 and top["fin"].tolist() == [1, 2, 3]:
        o = tuple(int(x) for x in top["num"].tolist())
        ht = o in {c for _, c in tan}
        hf = tuple(sorted(o)) in {c for _, c in fk}
        hhh = bool(hh and o in {tuple(z["c"]) for z in hh["t"]})
        result = {"order": list(o), "tan_yen": pt.get(o), "fuku_yen": pf.get(tuple(sorted(o))),
                  "hit_tan": ht, "hit_fuku": hf, "hit_hh": hhh,
                  "exa_yen": pe.get(o[:2]), "hit_exa": o[:2] in {c for _, c in exa[:EXA_N]}}

    start = start_map.get((f0["日付"], int(f0["場"]), int(f0["rno"])))
    by_date.setdefault(f0["日付"], []).append({
        "id": race, "place": int(f0["場"]), "place_name": VENUE_NAMES.get(int(f0["場"]), f"場{int(f0['場'])}"),
        "rno": int(f0["rno"]), "start": start, "close": close_of(start),
        "cov_tan": round(cov_tan, 4), "cov_fuku": round(cov_fuku, 4),
        "live": is_live,
        "riders": riders, "lines": lines_text, "linfo": linfo, "comment": comment,
        "tan": [{"c": list(c), "p": round(float(pr), 4)} for pr, c in tan],
        "fuku": [{"c": list(c), "p": round(float(pr), 4)} for pr, c in fk],
        "fuku10": [{"c": list(c), "p": round(float(pr), 4)} for pr, c in fk10],
        "exa": [{"c": list(c), "p": round(float(pr), 4)} for pr, c in exa],
        "hh": hh,
        "result": result,
    })

for d, races in sorted(by_date.items(), reverse=True):
    races.sort(key=lambda r: (r["place"], r["rno"]))
    with open(f"docs/data/{d}.json", "w", encoding="utf-8") as fp:
        json.dump({"date": d, "races": races}, fp, ensure_ascii=False, separators=(",", ":"))

index = []
for fpath in sorted(glob.glob("docs/data/????-??-??.json"), reverse=True):
    with open(fpath, encoding="utf-8") as fp:
        obj = json.load(fp)
    races = obj["races"]
    done_r = [r for r in races if r.get("result")]
    index.append({"date": obj["date"], "n": len(races),
                  "n_conf": sum(1 for r in races if r["cov_tan"] >= 0.39),
                  "n_live": sum(1 for r in races if r["live"]),
                  "n_done": len(done_r),
                  "hit_tan": sum(1 for r in done_r if r["result"].get("hit_tan")),
                  "hit_fuku": sum(1 for r in done_r if r["result"].get("hit_fuku"))})
with open("docs/data/index.json", "w", encoding="utf-8") as fp:
    json.dump(index, fp, ensure_ascii=False)
with open(MARKER, "w", encoding="utf-8") as fp:
    json.dump({"start": WF_START, "done": sorted(done)}, fp)
