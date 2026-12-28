import glob
import unicodedata
from collections import defaultdict

import numpy as np
import pandas as pd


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


def g_norm(s):
    s = norm(s).upper().replace(" ", "")
    if "SS" in s:
        return "SS"
    for ch in "SAL":
        if ch in s:
            d = [c for c in s if c.isdigit()]
            return ch + (d[0] if d else "")
    return s


def num(s):
    return pd.to_numeric(s, errors="coerce")


files = [f for f in glob.glob("data/**/*.csv", recursive=True) if "cards" not in f]
parts = [d for d in (read(f) for f in files) if d is not None and "選手名" in d.columns]
df = pd.concat(parts, ignore_index=True)
df = df.dropna(subset=["選手名"])
df = df[~df["着"].isin(["欠", "欠場", "休"])].copy()
df = df.drop_duplicates(["場コード", "日付", "レース", "車番"])
df["場"] = num(df["場コード"])
df["rno"] = num(df["レース"])
df["num"] = num(df["車番"])
df = df.dropna(subset=["場", "rno", "num"]).copy()
for c in ["場", "rno", "num"]:
    df[c] = df[c].astype(int)
df["live"] = 0

cd = read_dir("cards/*.csv", "選手名")
if not cd.empty:
    cd["場"] = num(cd["場コード"])
    cd["rno"] = num(cd["レース"])
    cd["num"] = num(cd["車番"])
    cd = cd.dropna(subset=["場", "rno", "num"]).copy()
    for c in ["場", "rno", "num"]:
        cd[c] = cd[c].astype(int)
    cd = cd.drop_duplicates(["日付", "場", "rno", "num"])
    done = set(zip(df["日付"], df["場"], df["rno"]))
    last = df["日付"].max()
    keep = [((d, v, r) not in done) and (d >= last) for d, v, r in zip(cd["日付"], cd["場"], cd["rno"])]
    cd = cd[keep].copy()
    if len(cd):
        cd["live"] = 1
        for src, dst in [("ライン番号", "c_line_no"), ("ライン内順", "c_pos"),
                         ("ライン人数", "c_line_size"), ("周回順", "c_lap_pos")]:
            cd[dst] = num(cd[src]) if src in cd.columns else np.nan
        for c in ["脚質", "競走得点", "コメント"]:
            if c not in cd.columns:
                cd[c] = np.nan
        keepcols = ["日付", "場", "rno", "num", "選手名", "期別", "級班", "府県", "年齢", "live",
                    "脚質", "競走得点", "コメント", "c_line_no", "c_pos", "c_line_size", "c_lap_pos"]
        df = pd.concat([df, cd[keepcols]], ignore_index=True)
        print("live races rows added:", len(cd))
df["live"] = df["live"].fillna(0).astype(int)

ln = read_dir("lines/*.csv", "ライン番号")
if ln.empty:
    raise SystemExit("lines folder is empty")
ln["場"] = num(ln["場コード"])
ln["rno"] = num(ln["レース"])
ln["num"] = num(ln["車番"])
ln["line_no"] = num(ln["ライン番号"])
ln["pos"] = num(ln["ライン内順"])
ln["line_size"] = num(ln["ライン人数"])
ln["lap_pos"] = num(ln["周回順"])
ln = ln.dropna(subset=["場", "rno", "num"]).copy()
for c in ["場", "rno", "num"]:
    ln[c] = ln[c].astype(int)
ln = ln[["日付", "場", "rno", "num", "line_no", "pos", "line_size", "lap_pos"]].drop_duplicates(["日付", "場", "rno", "num"])

df = df.sort_values(["日付", "場", "rno"], kind="stable").reset_index(drop=True)
df = df.merge(ln, on=["日付", "場", "rno", "num"], how="left")
for c, s in [("line_no", "c_line_no"), ("pos", "c_pos"), ("line_size", "c_line_size"), ("lap_pos", "c_lap_pos")]:
    if s in df.columns:
        df[c] = df[c].fillna(df[s])
df["race"] = df["日付"] + "_" + df["場"].astype(str) + "_" + df["rno"].astype(str)

df["級班"] = df["級班"].map(g_norm)
df["府県"] = df["府県"].fillna("").map(lambda s: norm(s).replace(" ", "")[:2])
kib_s = num(df["期別"]).map(lambda x: "" if pd.isna(x) else str(int(x)))
df["name"] = df["選手名"].map(lambda s: "".join(norm(s).split()))
df["rid"] = df["name"] + "_" + kib_s
fin_raw = num(df["着"])
df["fin"] = fin_raw.fillna(8)
df.loc[df["live"] == 1, "fin"] = np.nan
df["top3"] = (fin_raw <= 3).astype(int)
df["win"] = (fin_raw == 1).astype(int)
sb = df["S/B"].fillna("") if "S/B" in df.columns else pd.Series("", index=df.index)
km = df["決まり手"].fillna("") if "決まり手" in df.columns else pd.Series("", index=df.index)
df["isB"] = sb.str.contains("B").astype(int)
df["isS"] = sb.str.contains("S").astype(int)
df["isNige"] = km.eq("逃げ").astype(int)
df["isMakuri"] = km.eq("捲くり").astype(int)
df["isSashi"] = km.eq("差し").astype(int)
df["isMark"] = km.eq("マーク").astype(int)
df["is_head"] = (df["pos"] == 1).astype(int)
df["is_second"] = (df["pos"] == 2).astype(int)
df["is_third"] = (df["pos"] == 3).astype(int)
df["agari"] = num(df["上り"]) if "上り" in df.columns else np.nan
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
lv = df["live"].values
groups = sorted(df.groupby("race", sort=False).indices.values(), key=lambda a: a[0])
for pos_ in groups:
    ids = rid[pos_]
    f = fin[pos_]
    r = [rating[i] for i in ids]
    rf = [rating_f[i] for i in ids]
    elo[pos_] = r
    elo_f[pos_] = rf
    if lv[pos_[0]] == 1:
        continue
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

df["line_B_sum"] = lg["r_isB"].transform("sum")
df["line_nige_sum"] = lg["r_isNige"].transform("sum")
df["line_elo_max"] = lg["elo"].transform("max")
df["line_pref_same"] = df.groupby(["race", "line_no", "pref"])["rid"].transform("size") - 1
_r1 = rg["line_elo_mean"].transform("max")
_r2 = rg["line_elo_mean"].transform(
    lambda s: np.sort(s.dropna().unique())[-2] if s.dropna().nunique() > 1 else np.nan)
df["line_gap_best"] = np.where(df["line_elo_mean"] >= _r1 - 1e-9,
                               df["line_elo_mean"] - _r2, df["line_elo_mean"] - _r1)

df["age"] = num(df["年齢"])
df["kibetsu"] = num(df["期別"])
df["grade"] = df["級班"].astype("category").cat.codes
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
    "line_gap_best", "line_B_sum", "line_nige_sum", "line_elo_max", "line_pref_same",
    "is_second", "is_third",
]
FULL4 = FULL3 + LINE
