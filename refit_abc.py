#!/usr/bin/env python3
"""Daily expanding-window refit of A-frame coefficients (blend beta + theta_fuku).

Reads repo archives only:
  docs/data/YYYY-MM-DD.json   races (model p, lines, results)
  cards/cards_<place>_YYYY-MM-DD.csv  score/style/gear
  abc_config.json             current coefficients (warm start, other settings kept)
Writes updated abc_config.json (blend, theta_fuku, version, note).

Fail-soft: if archives are incomplete (too few usable races, or cards coverage
gap), keeps existing coefficients, prints a warning, exits 0.
B-frame coefficients are never touched (fixed THETA_TAN is best OOS).

Env overrides (for local testing): REPO_ROOT, ABC_CONFIG_OUT, REFIT_MIN_RACES.
"""
import csv, glob, gzip, itertools, json, os, sys, collections
from datetime import date

import numpy as np
from scipy.optimize import minimize

ROOT = os.environ.get("REPO_ROOT", os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "abc_config.json")
CONFIG_OUT = os.environ.get("ABC_CONFIG_OUT", CONFIG)
MIN_RACES = int(os.environ.get("REFIT_MIN_RACES", "3000"))


def warn(msg):
    print(f"::warning::refit_abc: {msg}; keeping existing coefficients")
    sys.exit(0)


def load_cards():
    cards = {}
    for f in glob.glob(os.path.join(ROOT, "cards", "cards_*.csv")):
        with open(f, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    key = f"{row['日付']}_{int(row['場コード'])}_{int(row['レース'])}"
                    cards.setdefault(key, {})[int(row["車番"])] = (
                        float(row["競走得点"]), row["脚質"], float(row["ギア倍数"] or 0))
                except Exception:
                    continue
    return cards



COMB = {n: list(itertools.combinations(range(n), 3)) for n in range(5, 10)}
PERM = {n: np.array(list(itertools.permutations(range(n), 3))) for n in range(5, 10)}
P2F = {}
for n in range(5, 10):
    ci = {c: i for i, c in enumerate(COMB[n])}
    P2F[n] = np.array([ci[tuple(sorted(p))] for p in PERM[n]])


def build_races(cards):
    races, card_days, race_days = [], set(), set()
    for f in sorted(glob.glob(os.path.join(ROOT, "docs", "data", "20*.json"))):
        day = os.path.basename(f)[:10]
        try:
            data = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        for r in data.get("races", []):
            if not r.get("result"):
                continue
            race_days.add(day)
            key = f"{day}_{r['place']}_{r['rno']}"
            cmap = cards.get(key)
            if not cmap:
                continue
            riders = r["riders"]; n = len(riders)
            if n < 5 or any(x["car"] not in cmap or not cmap[x["car"]][0] for x in riders):
                continue
            card_days.add(day)
            cars = [x["car"] for x in riders]
            p = np.array([max(x["p"], 0.05) for x in riders], float); p /= p.sum()
            score = np.array([cmap[x["car"]][0] for x in riders])
            gear = np.array([cmap[x["car"]][2] for x in riders])
            style = [cmap[x["car"]][1] for x in riders]
            Xb = np.column_stack([np.log(p), score - score.mean(),
                                  [1.0 if s == "逃" else 0 for s in style],
                                  [1.0 if s == "追" else 0 for s in style],
                                  gear - gear.mean()])
            line = [x["line"] for x in riders]; pos = [x["pos"] for x in riders]
            size = [x["size"] for x in riders]
            order = r["result"]["order"]
            if len(order) < 3 or order[0] not in cars:
                continue
            fuku_combo, fuku_feat = [], []
            for idx in COMB[n]:
                pairs = [(idx[0], idx[1]), (idx[0], idx[2]), (idx[1], idx[2])]
                sp = sum(1 for a, b in pairs if line[a] is not None and line[a] == line[b])
                hs = 1.0 if any(line[a] is not None and line[a] == line[b]
                                and {pos[a], pos[b]} == {1, 2} for a, b in pairs) else 0.0
                fuku_combo.append(tuple(sorted(cars[t] for t in idx)))
                fuku_feat.append([1.0 if sp == 1 else 0, 1.0 if sp == 3 else 0,
                                  sum(1 for t in idx if pos[t] == 1),
                                  sum(1 for t in idx if pos[t] == 2),
                                  sum(1 for t in idx if size[t] == 1), hs])
            fidx = {c: t for t, c in enumerate(fuku_combo)}
            act = tuple(sorted(order[:3]))
            if act not in fidx:
                continue
            races.append(dict(date=day, n=n, Xb=Xb, win=cars.index(order[0]),
                              fuku_feat=np.array(fuku_feat, np.float32),
                              act_fuku=fidx[act]))
    return races, card_days, race_days


def pw_all(rs, beta):
    out = []
    for r in rs:
        s = r["Xb"] @ beta; e = np.exp(s - s.max()); out.append(e / e.sum())
    return out


def logpl_fuku_list(rs, pws):
    out = [None] * len(rs)
    groups = collections.defaultdict(list)
    for i, r in enumerate(rs):
        groups[r["n"]].append(i)
    for n, idxs in groups.items():
        PW = np.array([pws[i] for i in idxs])
        P = PERM[n]; i, j, k = P[:, 0], P[:, 1], P[:, 2]
        pt = (PW[:, i] * PW[:, j] / np.maximum(1e-9, 1 - PW[:, i])
              * PW[:, k] / np.maximum(1e-9, 1 - PW[:, i] - PW[:, j]))
        pf = np.zeros((len(idxs), len(COMB[n])))
        for c in range(len(COMB[n])):
            pf[:, c] = pt[:, P2F[n] == c].sum(axis=1)
        lp = np.log(np.maximum(pf, 1e-12))
        for t, i2 in enumerate(idxs):
            out[i2] = lp[t]
    return out


def fit_softmax_stack(X, seg, actpos, ng, reg, x0):
    def fg(th):
        s = X @ th
        mx = np.full(ng, -1e18); np.maximum.at(mx, seg, s)
        e = np.exp(s - mx[seg]); den = np.zeros(ng); np.add.at(den, seg, e)
        q = e / den[seg]
        nll = -np.log(np.maximum(q[actpos], 1e-12)).mean() + reg * np.sum(th[1:] ** 2)
        g = q.copy(); g[actpos] -= 1
        grad = X.T @ g / ng + 2 * reg * np.concatenate([[0], th[1:]])
        return nll, grad
    return minimize(fg, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=100)).x


def main():
    try:
        cfg = json.load(open(CONFIG, encoding="utf-8"))
        beta0 = np.array([cfg["blend"]["logp"], cfg["blend"]["score"],
                          cfg["blend"]["style_nige"], cfg["blend"]["style_oi"],
                          cfg["blend"]["gear"]], float)
        th0 = np.array(cfg["theta_fuku"], float)
    except Exception as e:
        warn(f"cannot read abc_config.json ({e})")

    cards = load_cards()
    if not cards:
        warn("no cards archive")
    races, card_days, race_days = build_races(cards)
    if len(races) < MIN_RACES:
        warn(f"only {len(races)} usable races (< {MIN_RACES}); cards backfill incomplete")
    # coverage: cards should cover most race days in archive span
    if race_days and len(card_days) < 0.8 * len(race_days):
        warn(f"cards cover {len(card_days)}/{len(race_days)} race days; backfill incomplete")

    races.sort(key=lambda r: r["date"])
    X = np.vstack([r["Xb"] for r in races])
    seg = np.concatenate([np.full(r["n"], t) for t, r in enumerate(races)])
    actpos = np.cumsum([0] + [r["n"] for r in races])[:-1] + np.array([r["win"] for r in races])
    beta = fit_softmax_stack(X, seg, actpos, len(races), 1e-4, beta0)
    lps = logpl_fuku_list(races, pw_all(races, beta))
    Xf = np.vstack([np.column_stack([lps[t], races[t]["fuku_feat"]])
                    for t in range(len(races))]).astype(np.float64)
    segf = np.concatenate([np.full(len(lps[t]), t) for t in range(len(races))])
    actf = np.cumsum([0] + [len(x) for x in lps])[:-1] + np.array([r["act_fuku"] for r in races])
    th = fit_softmax_stack(Xf, segf, actf, len(races), 0.005, th0)

    if not (np.all(np.isfinite(beta)) and np.all(np.isfinite(th))):
        warn("non-finite coefficients")
    today = date.today().isoformat()
    cfg["blend"] = {"logp": round(float(beta[0]), 4), "score": round(float(beta[1]), 4),
                    "style_nige": round(float(beta[2]), 4), "style_oi": round(float(beta[3]), 4),
                    "gear": round(float(beta[4]), 4)}
    cfg["theta_fuku"] = [round(float(x), 4) for x in th]
    cfg["version"] = f"{today}-daily-refit"
    cfg["note"] = (f"A枠係数はdaily workflowで毎日expanding再fit（{races[0]['date']}〜"
                   f"{races[-1]['date']}、{len(races)}レース、{today}更新）。"
                   "B枠は旧固定THETA_TAN維持（ブレンド/再fitはOOS悪化）。")
    with open(CONFIG_OUT, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, sort_keys=True)
        fh.write("\n")
    print(f"refit_abc: {len(races)} races {races[0]['date']}..{races[-1]['date']} "
          f"beta={cfg['blend']} theta_fuku={cfg['theta_fuku']}")


if __name__ == "__main__":
    main()
