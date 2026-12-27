import glob
import unicodedata
from collections import defaultdict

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

g = df.groupby("rid", sort=False)
df["n"] = g.cumcount()
nn = df["n"].where(df["n"] > 0)
for c in ["top3", "win", "isB", "isS", "isNige", "isMakuri", "isSashi", "isMark"]:
    df["r_" + c] = (g[c].cumsum() - df[c]) / nn
df["rec5"] = g["fin"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
df["rec10_top3"] = g["top3"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())

rating = defaultdict(lambda: 1500.0)
elo = np.zeros(len(df))
rid = df["rid"].values
fin = df["fin"].values
groups = sorted(df.groupby("race", sort=False).indices.values(), key=lambda a: a[0])
for pos in groups:
    ids = rid[pos]
    f = fin[pos]
    r = [rating[i] for i in ids]
    elo[pos] = r
    delta = [0.0] * len(pos)
    for a in range(len(pos)):
        for b in range(a + 1, len(pos)):
            if f[a] == f[b]:
                continue
            score = 1.0 if f[a] < f[b] else 0.0
            exp = 1.0 / (1.0 + 10 ** ((r[b] - r[a]) / 400))
            d = 8.0 * (score - exp)
            delta[a] += d
            delta[b] -= d
    for k, i in enumerate(ids):
        rating[i] += delta[k]
df["elo"] = elo

rg = df.groupby("race")
for c in ["elo", "r_isB", "rec5", "r_top3", "r_isNige", "r_isMakuri"]:
    df["rk_" + c] = rg[c].rank(ascending=(c == "rec5"), method="min")
    df["df_" + c] = df[c] - rg[c].transform("mean")

df["pref"] = df["府県"].fillna("")
pg = df.groupby(["race", "pref"])
df["nr"] = rg["rid"].transform("size")
df["mates"] = pg["rid"].transform("size") - 1
df["lines"] = rg["pref"].transform("nunique")
df["mate_elo"] = (pg["elo"].transform("sum") - df["elo"]) / df["mates"].where(df["mates"] > 0)
df["is_front"] = ((df["r_isB"] >= pg["r_isB"].transform("max")) & (df["mates"] > 0)).astype(int)
df["race_B"] = rg["r_isB"].transform("sum")

df["age"] = pd.to_numeric(df["年齢"], errors="coerce")
df["kibetsu"] = pd.to_numeric(df["期別"], errors="coerce")
df["num"] = pd.to_numeric(df["車番"], errors="coerce")
df["grade"] = df["級班"].map(norm).astype("category").cat.codes
df["pref_code"] = df["pref"].astype("category").cat.codes

BASE = ["age", "kibetsu", "grade", "num", "場", "nr", "n", "rec5", "r_top3"]
EXTRA = [
    "rec10_top3", "r_win", "r_isB", "r_isS", "r_isNige", "r_isMakuri", "r_isSashi", "r_isMark",
    "elo", "mates", "lines", "mate_elo", "is_front", "race_B", "pref_code",
] + [p + c for c in ["elo", "r_isB", "rec5", "r_top3", "r_isNige", "r_isMakuri"] for p in ("rk_", "df_")]
FULL = BASE + EXTRA

train = df[df["日付"] < SPLIT]
test = df[df["日付"] >= SPLIT].copy()


def hit(t, p):
    t = t.assign(p=p)
    t["rk"] = t.groupby("race")["p"].rank(ascending=False, method="first")
    return t[t["rk"] <= 3]["top3"].mean()


lines = [f"train rows {len(train)} / test rows {len(test)} / races {df['race'].nunique()}"]
lines.append(f"recent5 only top3 hit: {hit(test, -test['rec5'].fillna(8)):.4f}")
lines.append(f"elo only top3 hit: {hit(test, test['elo']):.4f}")
for name, cols in [("base", BASE), ("full", FULL)]:
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, l2_regularization=1.0, random_state=0)
    m.fit(train[cols], train["top3"])
    p = m.predict_proba(test[cols])[:, 1]
    lines.append(
        f"{name}: AUC {roc_auc_score(test['top3'], p):.4f} logloss {log_loss(test['top3'], p):.4f} top3 hit {hit(test, p):.4f}"
    )

import os

os.makedirs("output", exist_ok=True)
open("output/report_v2.txt", "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))
