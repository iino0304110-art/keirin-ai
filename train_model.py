import glob
import os

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

files = sorted(glob.glob("data/*.csv"))
df = pd.concat(
    (pd.read_csv(f, encoding="utf-8-sig") for f in files), ignore_index=True
)
df = df.drop_duplicates(subset=["場コード", "日付", "レース", "車番"])

df["rank"] = pd.to_numeric(df["着"], errors="coerce")
df["y"] = (df["rank"] <= 3).astype(int)
df["age"] = pd.to_numeric(df["年齢"], errors="coerce")
df["kibetsu"] = pd.to_numeric(df["期別"], errors="coerce")
df["agari"] = pd.to_numeric(df["上り"], errors="coerce")
df["car"] = pd.to_numeric(df["車番"], errors="coerce")
df["cls"] = df["級班"].astype(str).astype("category")
df["pref"] = df["府県"].astype(str).astype("category")

keys = ["場コード", "日付", "レース"]
df["field"] = df.groupby(keys)["car"].transform("count")
df = df.sort_values(["日付", "場コード", "レース"]).reset_index(drop=True)

g = df.groupby("選手名")


def roll(col, w):
    return g[col].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())


df["avg_rank10"] = roll("rank", 10)
df["top3_10"] = roll("y", 10)
df["top3_30"] = roll("y", 30)
df["agari10"] = roll("agari", 10)
df["n_past"] = g.cumcount()

feats = [
    "car", "field", "age", "kibetsu", "cls", "pref",
    "avg_rank10", "top3_10", "top3_30", "agari10", "n_past",
]

dates = sorted(df["日付"].unique())
cut = dates[int(len(dates) * 0.8)]
train = df[df["日付"] < cut].copy()
test = df[df["日付"] >= cut].copy()

model = lgb.LGBMClassifier(
    n_estimators=300, learning_rate=0.05, num_leaves=31,
    min_child_samples=50, verbose=-1,
)
model.fit(train[feats], train["y"])
test["p"] = model.predict_proba(test[feats])[:, 1]


def top3_precision(frame, score_col, ascending):
    r = frame.groupby(keys)[score_col].rank(ascending=ascending, method="first")
    return frame[r <= 3]["y"].mean()


test["neg_avg"] = test["avg_rank10"].fillna(9)
lines = [
    f"files: {len(files)}  rows: {len(df)}  races: {df.groupby(keys).ngroups}",
    f"train: ~{cut} 未満 ({len(train)} rows)  test: {cut} 以降 ({len(test)} rows)",
    f"AUC: {roc_auc_score(test['y'], test['p']):.4f}",
    f"logloss: {log_loss(test['y'], test['p']):.4f}",
    f"base rate (3着以内の割合): {test['y'].mean():.4f}",
    f"AI上位3人の的中率: {top3_precision(test, 'p', False):.4f}",
    f"直近平均着順だけで上位3人の的中率: {top3_precision(test, 'neg_avg', True):.4f}",
    "",
    "feature importance:",
]
imp = sorted(zip(feats, model.feature_importances_), key=lambda x: -x[1])
lines += [f"  {n}: {v}" for n, v in imp]

os.makedirs("output", exist_ok=True)
with open("output/report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("\n".join(lines))
