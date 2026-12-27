import glob
import os
import unicodedata
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss, roc_auc_score

SPLIT = "2026-10-13"


def read(p):
    for enc in ("utf-8-sig", "cp932"):
        try:
            return pd.read_csv(p, encoding=enc, dtype=str)
        except UnicodeDecodeError:
            continue
    return None


def norm(s):
    return unicodedata.normalize("NFKC", s) if isinstance(s, str) else ""


files = [f for f in glob.glob("data/**/*.csv", recursive=True) if "cards" not in f]
parts = [d for d in (read(f) for f in files) if d is not None and "選手名" in d.columns]
df = pd.concat(parts, ignore_index=True)
df = df[~df["着"].isin(["欠", "欠場", "休"])].copy()
df = df.drop_duplicates(["場コード", "日付", "レース", "車番"])
df["場"] = pd.to_numeric(df["場コード"], errors="coerce")
df["rno"] = pd.to_numeric(df["レース"], errors="coerce")
df = df.sort_values(["日付", "場", "rno"], kind="stable").reset_index(drop=True)
df["race"] = df["日付"] + "_" + df["場"].astype(str) + "_" + df["rno"].astype(str)
df["dt"] = pd.to_datetime(df["日付"])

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
df["agari"] = pd.to_numeric(df["上り"], errors="coerce")
df["agari_rel"] = df["agari"] - df.groupby("race")["agari"].transform("median")

g = df.groupby("rid", sort=False)
df["n"] = g.cumcount()
nn = df["n"].where(df["n"] > 0)
for c in ["top3", "win", "isB", "isS", "isNige", "isMakuri", "isSashi", "isMark"]:
    df["r_" + c] = (g[c].cumsum() - df[c]) / nn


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
for pos in groups:
    ids = rid[pos]
    f = fin[pos]
    r = [rating[i] for i in ids]
    rf = [rating_f[i] for i in ids]
    elo[pos] = r
    elo_f[pos] = rf
    d1 = [0.0] * len(pos)
    d2 = [0.0] * len(pos)
    for a in range(len(pos)):
        for b in range(a + 1, len(pos)):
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

df["age"] = pd.to_numeric(df["年齢"], errors="coerce")
df["kibetsu"] = pd.to_numeric(df["期別"], errors="coerce")
df["num"] = pd.to_numeric(df["車番"], errors="coerce")
df["grade"] = df["級班"].map(norm).astype("category").cat.codes
df["pref_code"] = df["pref"].astype("category").cat.codes

BASE = ["age", "kibetsu", "grade", "num", "場", "nr", "n", "rec5", "r_top3"]
EXTRA2 = [
    "rec10_top3", "r_win", "r_isB", "r_isS", "r_isNige", "r_isMakuri", "r_isSashi", "r_isMark",
    "elo", "mates", "lines", "mate_elo", "is_front", "race_B", "pref_code",
] + [p + c for c in REL2 for p in ("rk_", "df_")]
FULL2 = BASE + EXTRA2
EXTRA3 = [
    "agari3", "agari10", "rest", "rec10_B", "v_n", "v_top3", "elo_f", "elo_gap", "elo_std", "mate_top3",
] + [p + c for c in REL3 for p in ("rk_", "df_")]
FULL3 = FULL2 + [c for c in EXTRA3 if c not in FULL2]

train = df[df["日付"] < SPLIT]
test = df[df["日付"] >= SPLIT].copy()


def hit(t, p):
    t = t.assign(p=p)
    t["rk"] = t.groupby("race")["p"].rank(ascending=False, method="first")
    return t[t["rk"] <= 3]["top3"].mean()


def fit_pred(cols, seeds):
    ps = []
    m = None
    for s in seeds:
        m = HistGradientBoostingClassifier(
            max_iter=600, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=50,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=25, random_state=s,
        )
        m.fit(train[cols], train["top3"])
        ps.append(m.predict_proba(test[cols])[:, 1])
    return np.mean(ps, axis=0), m


out = [f"train rows {len(train)} / test rows {len(test)} / races {df['race'].nunique()}"]
for name, cols, seeds in [("v2_full", FULL2, [0]), ("v3_full", FULL3, [0, 1, 2])]:
    p, m = fit_pred(cols, seeds)
    out.append(
        f"{name}: AUC {roc_auc_score(test['top3'], p):.4f} logloss {log_loss(test['top3'], p):.4f} top3 hit {hit(test, p):.4f}"
    )
    if name == "v3_full":
        sub = test.sample(8000, random_state=0)
        pi = permutation_importance(m, sub[cols], sub["top3"], scoring="roc_auc", n_repeats=2, random_state=0)
        order = np.argsort(-pi.importances_mean)[:20]
        out.append("importance (AUC drop):")
        for i in order:
            out.append(f"  {cols[i]}: {pi.importances_mean[i]:.4f}")
test["pred"] = p
test[["日付", "場", "rno", "num", "name", "fin", "top3", "pred"]].to_csv("output/pred_v3.csv", index=False) if os.path.isdir("output") else None

os.makedirs("output", exist_ok=True)
open("output/report_v3.txt", "w", encoding="utf-8").write("\n".join(out))
print("\n".join(out))
