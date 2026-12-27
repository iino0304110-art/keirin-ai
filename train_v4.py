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
from sklearn.metrics import log_loss, roc_auc_score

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
df["has_line"] = df["pos"].notna().astype(int)
print("rows", len(df), "with line", int(df["has_line"].sum()))

df["name"] = df["選手名"].map(lambda s: "".join(norm(s).split()))
df["rid"] = df["name"] + "_" + df["期別"].fillna("")
fin_raw = pd.to_numeric(df["着"], errors="coerce")
df["fin_raw"] = fin_raw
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

train = df[df["日付"] < SPLIT]
test = df[df["日付"] >= SPLIT].copy()


def fit(cols, target):
    m = HistGradientBoostingClassifier(
        max_iter=600, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=50,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=25, random_state=0,
    )
    m.fit(train[cols], train[target])
    return m.predict_proba(test[cols])[:, 1]


def hit(t, p):
    t = t.assign(p=p)
    t["rk"] = t.groupby("race")["p"].rank(ascending=False, method="first")
    return t[t["rk"] <= 3]["top3"].mean()


out = [f"train rows {len(train)} / test rows {len(test)} / rows with line {int(df['has_line'].sum())}"]
p3_old = fit(FULL3, "top3")
out.append(f"v3 features top3: AUC {roc_auc_score(test['top3'], p3_old):.4f} logloss {log_loss(test['top3'], p3_old):.4f} hit {hit(test, p3_old):.4f}")
p3 = fit(FULL4, "top3")
out.append(f"v4 +line top3: AUC {roc_auc_score(test['top3'], p3):.4f} logloss {log_loss(test['top3'], p3):.4f} hit {hit(test, p3):.4f}")
pw = fit(FULL4, "win")
test["pw"] = pw
test["pw_n"] = test["pw"] / test.groupby("race")["pw"].transform("sum")
idx = test.groupby("race")["pw_n"].idxmax()
out.append(f"win model: AUC {roc_auc_score(test['win'], pw):.4f} favorite win rate {test.loc[idx, 'win'].mean():.4f}")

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
out.append(f"payout races loaded {len(pay_tan)}")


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
for race, gg in test.groupby("race", sort=False):
    if len(gg) < 5:
        continue
    first = gg.iloc[0]
    key = (int(first["場"]), first["日付"], int(first["rno"]))
    pt = pay_tan.get(key)
    pf = pay_fuku.get(key)
    if not pt or not pf:
        continue
    cars = gg["num"].tolist()
    p = gg["pw_n"].tolist()
    tan, fk = candidates(cars, p)
    rows.append({
        "race": race, "日付": first["日付"],
        "cov_tan": sum(x[0] for x in tan), "cov_fuku": sum(x[0] for x in fk),
        "ret_tan": sum(pt.get(c, 0) for _, c in tan), "cost_tan": 100 * len(tan),
        "ret_fuku": sum(pf.get(c, 0) for _, c in fk), "cost_fuku": 100 * len(fk),
    })
res = pd.DataFrame(rows)
out.append(f"backtest races {len(res)}")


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
    summarize("3連単 top10 (100yen each)", "cov_tan", "ret_tan", "cost_tan")
    summarize("3連複 top5 (100yen each)", "cov_fuku", "ret_fuku", "cost_fuku")
    os.makedirs("output", exist_ok=True)
    res.to_csv("output/backtest_v4.csv", index=False)

os.makedirs("output", exist_ok=True)
open("output/report_v4.txt", "w", encoding="utf-8").write("\n".join(out))
print("\n".join(out))
