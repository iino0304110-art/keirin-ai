import glob
import heapq
import os
import re
import unicodedata
from collections import defaultdict
from itertools import permutations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

SPLIT = "2026-10-13"


def read(p):
    for enc in ("utf-8-sig", "cp932"):
        try:
            return pd.read_csv(p, encoding=enc, dtype=str)
        except UnicodeDecodeError:
            continue
    return None


def read_dir(pattern, need):
    parts = [d for d in (read(f) for f in glob.glob(pattern, recursive=True)) if d is not None and need in d.columns]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def norm(s):
    return unicodedata.normalize("NFKC", s) if isinstance(s, str) else ""


files = [f for f in glob.glob("data/**/*.csv", recursive=True) if "cards" not in f]
parts = [d for d in (read(f) for f in files) if d is not None and "選手名" in d.columns]
df = pd.concat(parts, ignore_index=True)
df = df.dropna(subset=["選手名"])
df = df[~df["着"].isin(["欠", "欠場", "休"])].copy()
df = df.drop_duplicates(["場コード", "日付", "レース", "車番"])
df["場"] = pd.to_numeric(df["場コード"], errors="coerce")
df["rno"] = pd.to_numeric(df["レース"], errors="coerce")
df["num"] = pd.to_numeric(df["車番"], errors="coerce")
df = df.dropna(subset=["場", "rno", "num"]).copy()
for c in ["場", "rno", "num"]:
    df[c] = df[c].astype(int)

ln = read_dir("lines/*.csv", "ライン番号")
if ln.empty:
    raise SystemExit("lines folder is empty")
ln["場"] = pd.to_numeric(ln["場コード"], errors="coerce")
ln["rno"] = pd.to_numeric(ln["レース"], errors="coerce")
ln["num"] = pd.to_numeric(ln["車番"], errors="coerce")
ln["line_no"] = pd.to_numeric(ln["ライン番号"], errors="coerce")
ln["pos"] = pd.to_numeric(ln["ライン内順"], errors="coerce")
ln["line_size"] = pd.to_numeric(ln["ライン人数"], errors="coerce")
ln["lap_pos"] = pd.to_numeric(ln["周回順"], errors="coerce")
ln = ln.dropna(subset=["場", "rno", "num"]).copy()
for c in ["場", "rno", "num"]:
    ln[c] = ln[c].astype(int)
ln = ln[["日付", "場", "rno", "num", "line_no", "pos", "line_size", "lap_pos"]].drop_duplicates(["日付", "場", "rno", "num"])

df = df.sort_values(["日付", "場", "rno"], kind="stable").reset_index(drop=True)
df = df.merge(ln, on=["日付", "場", "rno", "num"], how="left")
df["race"] = df["日付"] + "_" + df["場"].astype(str) + "_" + df["rno"].astype(str)

df["name"] = df["選手名"].map(lambda s: "".join(norm(s).split()))
df["rid"] = df["name"] + "_" + df["期別"].fillna("")
fin_raw = pd.to_numeric(df["着"], errors="coerce")
df["fin"] = fin_raw.fillna(8)
df["top3"] = (fin_raw <= 3).astype(int)
df["win"] = (fin_raw == 1).astype(int)
sb = df["S/B"].fillna("")
km = df["決まり手"].fillna("")
df["isB"] = sb.str.contains("B").astype(int)
df["isS"] = sb.str.contains("S").astype(int)
df["isNige"] = km.eq("逃げ").astype(int)
df["isMakuri"] = km.eq("捲くり").astype(int)
df["isSashi"] = km.eq("差し").astype(int)
df["isMark"] = km.eq("マーク").astype(int)
df["is_head"] = (df["pos"] == 1).astype(int)
df["agari"] = pd.to_numeric(df["上り"], errors="coerce")
df["agari_rel"] = df["agari"] - df.groupby("race")["agari"].transform("median")
df["dt"] = pd.to_datetime(df["日付"])

g = df.groupby("rid", sort=False)
df["n"] = g.cumcount()
nn = df["n"].where(df["n"] > 0)
for c in ["top3", "win", "isB", "isS", "isNige", "isMakuri", "isSashi", "isMark", "is_head"]:
    df["r_" + c] = (g[c].cumsum() - df[c]) / nn
df["r_isHead"] = df["r_is_head"]


def roll(col, w):
    return g[col].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())


df["rec5"] = roll("fin", 5)
df["rec10_top3"] = roll("top3", 10)
df["rec10_B"] = roll("isB", 10)
df["agari3"] = roll("agari_rel", 3)
df["agari10"] = roll("agari_rel", 10)
df["rest"] = g["dt"].diff().dt.days

gv = df.groupby(["rid", "場"], sort=False)
df["v_n"] = gv.cumcount()
df["v_top3"] = (gv["top3"].cumsum() - df["top3"]) / df["v_n"].where(df["v_n"] > 0)

rating = defaultdict(lambda: 1500.0)
rating_f = defaultdict(lambda: 1500.0)
elo = np.zeros(len(df))
elo_f = np.zeros(len(df))
rid = df["rid"].values
fin = df["fin"].values
groups = sorted(df.groupby("race", sort=False).indices.values(), key=lambda a: a[0])
for pos_ in groups:
    ids = rid[pos_]
    f = fin[pos_]
    r = [rating[i] for i in ids]
    rf = [rating_f[i] for i in ids]
    elo[pos_] = r
    elo_f[pos_] = rf
    d1 = [0.0] * len(pos_)
    d2 = [0.0] * len(pos_)
    for a in range(len(pos_)):
        for b in range(a + 1, len(pos_)):
            if f[a] == f[b]:
                continue
            s = 1.0 if f[a] < f[b] else 0.0
            e1 = 1.0 / (1.0 + 10 ** ((r[b] - r[a]) / 400))
            e2 = 1.0 / (1.0 + 10 ** ((rf[b] - rf[a]) / 400))
            d1[a] += 8.0 * (s - e1)
            d1[b] -= 8.0 * (s - e1)
            d2[a] += 24.0 * (s - e2)
            d2[b] -= 24.0 * (s - e2)
    for k, i in enumerate(ids):
        rating[i] += d1[k]
        rating_f[i] += d2[k]
df["elo"] = elo
df["elo_f"] = elo_f

rg = df.groupby("race")
REL2 = ["elo", "r_isB", "rec5", "r_top3", "r_isNige", "r_isMakuri"]
REL3 = ["agari10", "elo_f", "rec10_B", "rec10_top3"]
for c in REL2 + REL3:
    df["rk_" + c] = rg[c].rank(ascending=(c in ("rec5", "agari10")), method="min")
    df["df_" + c] = df[c] - rg[c].transform("mean")

df["pref"] = df["府県"].fillna("")
pg = df.groupby(["race", "pref"])
df["nr"] = rg["rid"].transform("size")
df["mates"] = pg["rid"].transform("size") - 1
mm = df["mates"].where(df["mates"] > 0)
df["lines"] = rg["pref"].transform("nunique")
df["mate_elo"] = (pg["elo"].transform("sum") - df["elo"]) / mm
df["mate_top3"] = (pg["r_top3"].transform("sum") - df["r_top3"].fillna(0)) / mm
df["is_front"] = ((df["r_isB"] >= pg["r_isB"].transform("max")) & (df["mates"] > 0)).astype(int)
df["race_B"] = rg["r_isB"].transform("sum")
df["elo_gap"] = df["elo"] - rg["elo"].transform("max")
df["elo_std"] = rg["elo"].transform("std")

lg = df.groupby(["race", "line_no"])
df["line_elo_mean"] = lg["elo"].transform("mean")
df["line_top3_mean"] = lg["r_top3"].transform("mean")
key2 = [df["race"], df["line_no"]]
df["head_elo"] = df["elo"].where(df["is_head"] == 1).groupby(key2).transform("max")
df["head_B"] = df["r_isB"].where(df["is_head"] == 1).groupby(key2).transform("max")
df["gap_head"] = df["elo"] - df["head_elo"]
df["n_lines"] = rg["line_no"].transform("max")
df["line_rank"] = rg["line_elo_mean"].rank(ascending=False, method="dense")
df["df_line_elo"] = df["line_elo_mean"] - rg["line_elo_mean"].transform("mean")
df["is_solo"] = (df["line_size"] == 1).astype(int)

df["age"] = pd.to_numeric(df["年齢"], errors="coerce")
df["kibetsu"] = pd.to_numeric(df["期別"], errors="coerce")
df["grade"] = df["級班"].map(norm).astype("category").cat.codes
df["pref_code"] = df["pref"].astype("category").cat.codes

BASE = ["age", "kibetsu", "grade", "num", "場", "nr", "n", "rec5", "r_top3"]
EXTRA2 = [
    "rec10_top3", "r_win", "r_isB", "r_isS", "r_isNige", "r_isMakuri", "r_isSashi", "r_isMark",
    "elo", "mates", "lines", "mate_elo", "is_front", "race_B", "pref_code",
] + [p + c for c in REL2 for p in ("rk_", "df_")]
EXTRA3 = [
    "agari3", "agari10", "rest", "rec10_B", "v_n", "v_top3", "elo_f", "elo_gap", "elo_std", "mate_top3",
] + [p + c for c in REL3 for p in ("rk_", "df_")]
FULL3 = BASE + EXTRA2 + [c for c in EXTRA3 if c not in EXTRA2]
LINE = [
    "line_no", "pos", "line_size", "lap_pos", "is_head", "is_solo", "n_lines", "r_isHead",
    "line_elo_mean", "line_top3_mean", "head_elo", "head_B", "gap_head", "line_rank", "df_line_elo",
]
FULL4 = FULL3 + LINE

train_all = df[df["日付"] < SPLIT]
cal_date = train_all["日付"].sort_values().iloc[int(len(train_all) * 0.85)]
fit_df = df[df["日付"] < cal_date]
eval_df = df[df["日付"] >= cal_date].copy()
m = HistGradientBoostingClassifier(
    max_iter=600, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=50,
    l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
    n_iter_no_change=25, random_state=0,
)
m.fit(fit_df[FULL4], fit_df["win"])
eval_df["pw"] = m.predict_proba(eval_df[FULL4])[:, 1]
tst = eval_df[eval_df["日付"] >= SPLIT]
out = [f"fit rows {len(fit_df)} / cal start {cal_date} / test start {SPLIT}"]
out.append(f"win AUC on test {roc_auc_score(tst['win'], tst['pw']):.4f}")

PAT = re.compile(r"(\d+(?:[-=]\d+)+)\s*([\d,]+)円")


def parse_pay(s, ordered):
    res = {}
    if isinstance(s, str):
        for combo, yen in PAT.findall(s):
            t = tuple(int(x) for x in re.split("[-=]", combo))
            res[t if ordered else tuple(sorted(t))] = int(yen.replace(",", ""))
    return res


pay = read_dir("payouts/*.csv", "三連単")
pay_tan, pay_fuku = {}, {}
for rec in pay.to_dict("records"):
    key = (int(float(rec["場コード"])), rec["日付"], int(float(rec["レース"])))
    pay_tan[key] = parse_pay(rec.get("三連単"), True)
    pay_fuku[key] = parse_pay(rec.get("三連複"), False)

items = []
for race, gg in eval_df.groupby("race", sort=False):
    if len(gg) < 5:
        continue
    f0 = gg.iloc[0]
    key = (int(f0["場"]), f0["日付"], int(f0["rno"]))
    pt = pay_tan.get(key)
    pf = pay_fuku.get(key)
    if not pt or not pf or len(pt) != 1 or len(pf) != 1:
        continue
    pw = np.array(gg["pw"].tolist())
    cars = gg["num"].tolist()
    ct, yt = next(iter(pt.items()))
    cf, yf = next(iter(pf.items()))
    if any(c not in cars for c in ct):
        continue
    items.append({
        "race": race, "date": f0["日付"], "cars": cars, "pw": pw / pw.sum(),
        "ct": ct, "yt": yt, "cf": cf, "yf": yf, "pt": pt, "pf": pf,
    })
out.append(f"usable races {len(items)}")


def adj(pw, a):
    v = pw ** a
    return v / v.sum()


def tan_p(pm, cars, c):
    ix = {car: i for i, car in enumerate(cars)}
    a, b, d = (pm[ix[x]] for x in c)
    return a * b / max(1e-6, 1 - a) * d / max(1e-6, 1 - a - b)


def fuku_p(pm, cars, c):
    return sum(tan_p(pm, cars, perm) for perm in permutations(c))


cal_items = [x for x in items if x["date"] < SPLIT]
test_items = [x for x in items if x["date"] >= SPLIT]
best_a, best_s = 1.0, -1e9
for a in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]:
    s = np.mean([np.log(max(tan_p(adj(x["pw"], a), x["cars"], x["ct"]), 1e-12)) for x in cal_items])
    out.append(f"alpha {a}: cal mean log p(actual trifecta) {s:.4f}")
    if s > best_s:
        best_a, best_s = a, s
out.append(f"best alpha {best_a} (cal races {len(cal_items)}, test races {len(test_items)})")


def compare(label, its, a):
    lm_t = np.array([np.log(max(tan_p(adj(x["pw"], a), x["cars"], x["ct"]), 1e-12)) for x in its])
    lq_t = np.array([np.log(75.0 / x["yt"]) for x in its])
    lm_f = np.array([np.log(max(fuku_p(adj(x["pw"], a), x["cars"], x["cf"]), 1e-12)) for x in its])
    lq_f = np.array([np.log(75.0 / x["yf"]) for x in its])
    for nm, lm, lq in [("3連単", lm_t, lq_t), ("3連複", lm_f, lq_f)]:
        d = lm - lq
        out.append(
            f"{label} {nm}: model {lm.mean():.4f} market {lq.mean():.4f} diff {d.mean():+.4f} "
            f"(se {d.std() / np.sqrt(len(d)):.4f}) model>market {(d > 0).mean():.3f} n {len(d)}"
        )


compare("test alpha=1", test_items, 1.0)
compare(f"test alpha={best_a}", test_items, best_a)


def candidates(cars, p, k_tan=10, k_fuku=5):
    n = len(cars)
    tan = []
    fuku = {}
    for i, j, l in permutations(range(n), 3):
        d1 = max(1e-6, 1 - p[i])
        d2 = max(1e-6, 1 - p[i] - p[j])
        pr = p[i] * p[j] / d1 * p[l] / d2
        tan.append((pr, (cars[i], cars[j], cars[l])))
        k = tuple(sorted((cars[i], cars[j], cars[l])))
        fuku[k] = fuku.get(k, 0.0) + pr
    return heapq.nlargest(k_tan, tan), heapq.nlargest(k_fuku, [(v, k) for k, v in fuku.items()])


rows = []
for x in test_items:
    p = adj(x["pw"], best_a)
    tan, fk = candidates(x["cars"], p)
    rows.append({
        "cov_tan": sum(t[0] for t in tan), "cov_fuku": sum(t[0] for t in fk),
        "ret_tan": sum(x["pt"].get(c, 0) for _, c in tan), "cost_tan": 1000,
        "ret_fuku": sum(x["pf"].get(c, 0) for _, c in fk), "cost_fuku": 500,
    })
res = pd.DataFrame(rows)


def summarize(label, cov, ret, cost):
    out.append(label)
    for q in [0, 0.5, 0.75, 0.9]:
        thr = res[cov].quantile(q)
        s = res[res[cov] >= thr]
        out.append(
            f"  coverage>={thr:.3f} (top {int(round((1 - q) * 100))}%): races {len(s)} ROI {s[ret].sum() / s[cost].sum():.3f} "
            f"hit {(s[ret] > 0).mean():.3f} expected {s[cov].mean():.3f}"
        )


if len(res):
    summarize(f"3連単 top10 alpha={best_a}", "cov_tan", "ret_tan", "cost_tan")
    summarize(f"3連複 top5 alpha={best_a}", "cov_fuku", "ret_fuku", "cost_fuku")

os.makedirs("output", exist_ok=True)
open("output/report_v5.txt", "w", encoding="utf-8").write("\n".join(out))
print("\n".join(out))
