#!/usr/bin/env python3
"""A/B/C 勝負レースの買い目を docs/data/abc/<date>.json に生成する。

仕様 (各枠独立・1日目標 +10,000円・届いたらその枠は終了):
  A: L級 3連複、ブレンド確率+ライン補正 EV1.0-1.2、オッズ20倍以下、1点2,000円均等(追い上げ無し)
  B: 同一ライン3人 3連単 EV0.9-1.1、オッズ50倍以下、合成オッズ2-8倍のみ。
     追い上げ: 賭け金=(その日の枠の負け+10,000)/(合成オッズ-1) を100円切上げ、各点均等、
     1レース上限30,000円、1日損切り-30,000円。表示の賭け金は「その日最初のレース」想定。
  C: ポアロ注目選手×最強の別ライン先頭の折り返し4点、1点500円均等(追い上げ無し)、
     合成オッズ10倍超は見送り表示。
係数・パラメータは abc_config.json の1か所で管理する(再計算後に差し替え可能)。
入力が欠けたレースはスキップする(fail-soft)。ポアロ取得失敗時はC枠を空にする。
"""
import copy
import csv
import gzip
import json
import math
import os
import sys
import urllib.request
from datetime import datetime, timezone, timedelta
from itertools import combinations, permutations

ROOT = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(ROOT, "abc_config.json"), encoding="utf-8"))
JST = timezone(timedelta(hours=9))


def softmax(s):
    m = max(s)
    e = [math.exp(x - m) for x in s]
    t = sum(e)
    return [x / t for x in e]


def load_odds(date):
    """{(place, rno, kind, combo_tuple): odds}"""
    path = os.path.join(ROOT, "odds", f"odds_{date}.csv.gz")
    out = {}
    if not os.path.exists(path):
        return out
    with gzip.open(path, "rt", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["式別"] not in ("3連複", "3連単"):
                continue
            try:
                combo = tuple(int(x) for x in row["組番"].split("-"))
                out[(int(row["場コード"]), int(row["レース"]), row["式別"], combo)] = float(row["オッズ"])
            except (ValueError, KeyError):
                continue
    return out


def load_gear(date):
    """{(place, rno, car): gear} from cards/*.csv (無ければ空)"""
    out = {}
    cards_dir = os.path.join(ROOT, "cards")
    if not os.path.isdir(cards_dir):
        return out
    for name in os.listdir(cards_dir):
        if not name.endswith(f"_{date}.csv"):
            continue
        try:
            with open(os.path.join(cards_dir, name), encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    try:
                        out[(int(row["場コード"]), int(row["レース"]), int(row["車番"]))] = float(row["ギア倍数"])
                    except (ValueError, KeyError):
                        continue
        except OSError:
            continue
    return out


def blend_p(race, gear):
    riders = race["riders"]
    p = [max(float(x["p"]), 0.05) for x in riders]
    tot = sum(p)
    p = [x / tot for x in p]
    scores = []
    for x in riders:
        try:
            scores.append(float(x.get("score")))
        except (TypeError, ValueError):
            return p
    gears = [gear.get((race["place"], race["rno"], x["car"])) for x in riders]
    known = [g for g in gears if g is not None]
    gmean = sum(known) / len(known) if known else 0.0
    gears = [g if g is not None else gmean for g in gears]
    smean = sum(scores) / len(scores)
    b = CFG["blend"]
    s = []
    for i, x in enumerate(riders):
        style = b["style_nige"] if x.get("style") == "逃" else b["style_oi"] if x.get("style") == "追" else 0.0
        s.append(b["logp"] * math.log(max(p[i], 1e-9)) + b["score"] * (scores[i] - smean)
                 + style + b["gear"] * (gears[i] - gmean))
    return softmax(s)


def fuku_q(race, p):
    riders = race["riders"]
    rows = []
    for idx in combinations(range(len(riders)), 3):
        pl = 0.0
        for a in idx:
            for bb in idx:
                if bb == a:
                    continue
                c = [x for x in idx if x != a and x != bb][0]
                pl += p[a] * (p[bb] / (1 - p[a])) * (p[c] / (1 - p[a] - p[bb]))
        lines = [riders[i].get("line") for i in idx]
        same = sum(1 for x, y in combinations(lines, 2) if x is not None and x == y)
        hs = 1.0 if any(riders[a].get("line") is not None and riders[a]["line"] == riders[bb]["line"]
                        and {riders[a].get("pos"), riders[bb].get("pos")} == {1, 2}
                        for a, bb in combinations(idx, 2)) else 0.0
        feat = [math.log(max(pl, 1e-12)), 1.0 if same == 1 else 0, 1.0 if same == 3 else 0,
                sum(1 for i in idx if riders[i].get("pos") == 1),
                sum(1 for i in idx if riders[i].get("pos") == 2),
                sum(1 for i in idx if riders[i].get("size") == 1), hs]
        rows.append((tuple(sorted(riders[i]["car"] for i in idx)), feat))
    th = CFG["theta_fuku"]
    q = softmax([sum(f * t for f, t in zip(feat, th)) for _, feat in rows])
    return [(rows[i][0], q[i]) for i in range(len(rows))]


def tan_q(race, p):
    riders = race["riders"]
    rows = []
    for i, j, k in permutations(range(len(riders)), 3):
        pl = p[i] * p[j] / (1 - p[i]) * p[k] / (1 - p[i] - p[j])
        li, lj, lk = riders[i].get("line"), riders[j].get("line"), riders[k].get("line")
        sij = 1.0 if (li is not None and li == lj) else 0.0
        bante = 1.0 if (sij and riders[i].get("pos") == 1 and riders[j].get("pos") == 2) else 0.0
        sik = 1.0 if (li is not None and li == lk) else 0.0
        sjk = 1.0 if (lj is not None and lj == lk) else 0.0
        feat = [math.log(max(pl, 1e-12)), sij, bante, sik, sjk,
                sum(1 for x in (i, j, k) if riders[x].get("pos") == 1),
                sum(1 for x in (i, j, k) if riders[x].get("size") == 1)]
        rows.append(((riders[i]["car"], riders[j]["car"], riders[k]["car"]), feat, bool(sij and sik)))
    th = CFG["theta_tan"]
    q = softmax([sum(f * t for f, t in zip(feat, th)) for _, feat, _ in rows])
    return [(rows[i][0], q[i], rows[i][2]) for i in range(len(rows))]


def fetch_poirot(date):
    """{(place_name, rno): featured_car}。失敗時は {}。"""
    url = f"https://keirin-poirot.com/api/results?date={date.replace('-', '')}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "keirin-ai personal research"})
        with urllib.request.urlopen(req, timeout=20) as res:
            data = json.loads(res.read().decode("utf-8"))
    except Exception as e:
        print(f"poirot fetch failed {date}: {e}", file=sys.stderr)
        return {}
    items = data if isinstance(data, list) else data.get("items") or data.get("results") or data.get("picks") or []
    out = {}
    for it in items:
        try:
            out[(it["venue"], int(it["raceNumber"]))] = int(it["featuredNumber"])
        except (KeyError, TypeError, ValueError):
            continue
    return out


def syn_odds(picks):
    ods = [p["odds"] for p in picks if p.get("odds")]
    if not ods or len(ods) != len(picks):
        return None
    return round(1 / sum(1 / o for o in ods), 2)


def race_base(race):
    return {"place": race["place"], "place_name": race.get("place_name"),
            "rno": race["rno"], "close": race.get("close"), "start": race.get("start")}


def with_result(entry, race, kind):
    res = race.get("result")
    if not res:
        return entry
    order = res.get("order") or []
    act = tuple(sorted(order)) if kind == "fuku" else tuple(order)
    hit = any(tuple(p["c"]) == act for p in entry["picks"] if p.get("stake"))
    yen = res.get("fuku_yen") if kind == "fuku" else res.get("tan_yen")
    per = next((p["stake"] for p in entry["picks"] if tuple(p["c"]) == act), 0)
    entry["result"] = {"order": order, "hit": bool(hit),
                       "pay": int(yen / 100 * per) if (hit and yen and per) else 0}
    return entry



def _snapshot(entry, seen_at):
    return {"picks": copy.deepcopy(entry.get("picks") or []),
            "stake_total": entry.get("stake_total"),
            "syn": entry.get("syn"),
            "first_seen_at": seen_at}


def _pick_sig(entry):
    return ([(tuple(p.get("c") or []), p.get("stake")) for p in entry.get("picks") or []],
            entry.get("stake_total"))


def merge_original(frames, dest_path, generated_at, day_races=None):
    """前回生成分と比べて、最初に出た買い目(original)を残す。

    - 既存レース: original は最古のものを引き継ぎ、買い目/金額が変われば changed=True
    - 新規レース: original = 今回の買い目 (first_seen_at=今回)
    - 消えた未確定レース: removed=True で残す (original付き)
    既存ファイルが無い/壊れている場合はそのまま (fail-soft)。
    """
    try:
        old = json.load(open(dest_path, encoding="utf-8"))
        old_frames = old.get("frames") or {}
        old_gen = old.get("generated_at") or generated_at
    except Exception:
        old_frames, old_gen = {}, generated_at
    for k, races in frames.items():
        old_map = {(e.get("place"), e.get("rno")): e for e in old_frames.get(k) or []}
        seen = set()
        for e in races:
            key = (e.get("place"), e.get("rno"))
            seen.add(key)
            prev = old_map.get(key)
            if prev is None:
                e["original"] = _snapshot(e, generated_at)
                e["changed"] = False
            else:
                orig = prev.get("original") or _snapshot(prev, old_gen)
                e["original"] = orig
                orig_entry = {"picks": orig.get("picks") or [],
                              "stake_total": orig.get("stake_total")}
                e["changed"] = _pick_sig(e) != _pick_sig(orig_entry)
        day_map = {(r.get("place"), r.get("rno")): r for r in day_races or []}
        for key, prev in old_map.items():
            if key in seen or prev.get("result"):
                continue
            kept = copy.deepcopy(prev)
            race = day_map.get(key)
            if race is not None and race.get("result"):
                # 結果が出ていれば確定として残す (元の買い目で判定)
                with_result(kept, race, "fuku" if k == "A" else "tan")
                kept.pop("removed", None)
            else:
                kept["removed"] = True
            if not kept.get("original"):
                kept["original"] = _snapshot(prev, old_gen)
            races.append(kept)
        races.sort(key=lambda e: (e.get("close") or "99:99", e["place"], e["rno"]))
    return frames


def build(date):
    site_path = os.path.join(ROOT, "docs", "data", f"{date}.json")
    if not os.path.exists(site_path):
        print(f"no site data {date}", file=sys.stderr)
        return None
    day = json.load(open(site_path, encoding="utf-8"))
    odds = load_odds(date)
    gear = load_gear(date)
    poirot = fetch_poirot(date)
    a_cfg, b_cfg, c_cfg = CFG["A"], CFG["B"], CFG["C"]
    frames = {"A": [], "B": [], "C": []}
    for race in day["races"]:
        riders = race.get("riders") or []
        if len(riders) < 3:
            continue
        p_raw = [max(float(x["p"]), 0.05) for x in riders]
        p_raw = [x / sum(p_raw) for x in p_raw]
        # A枠
        if any(str(x.get("grade") or "").startswith("L") for x in riders):
            try:
                picks = []
                for combo, q in fuku_q(race, blend_p(race, gear)):
                    od = odds.get((race["place"], race["rno"], "3連複", combo))
                    if od and od <= a_cfg["odds_cap"] and a_cfg["ev_lo"] <= q * od < a_cfg["ev_hi"]:
                        picks.append({"c": list(combo), "odds": od, "ev": round(q * od, 3),
                                      "stake": a_cfg["stake_per_pick"]})
                if picks:
                    e = race_base(race)
                    e.update(picks=picks, syn=syn_odds(picks),
                             stake_total=sum(p["stake"] for p in picks))
                    frames["A"].append(with_result(e, race, "fuku"))
            except Exception as ex:
                print(f"A skip {race.get('id')}: {ex}", file=sys.stderr)
        # B枠
        try:
            picks = []
            for combo, q, same3 in tan_q(race, p_raw):
                if not same3:
                    continue
                od = odds.get((race["place"], race["rno"], "3連単", combo))
                if od and od <= b_cfg["odds_cap"] and b_cfg["ev_lo"] <= q * od < b_cfg["ev_hi"]:
                    picks.append({"c": list(combo), "odds": od, "ev": round(q * od, 3)})
            syn = syn_odds(picks) if picks else None
            if picks and syn is not None and b_cfg["syn_lo"] <= syn < b_cfg["syn_hi"]:
                need = CFG["target_yen"] / max(syn - 1, 0.1)
                stake = min(b_cfg["cap_per_race"], max(100 * len(picks), math.ceil(need / 100) * 100))
                per = math.ceil(stake / len(picks) / 100) * 100
                if per * len(picks) > b_cfg["cap_per_race"]:
                    per = max(100, (b_cfg["cap_per_race"] // len(picks) // 100) * 100)
                for p in picks:
                    p["stake"] = per
                e = race_base(race)
                e.update(picks=picks, syn=syn, stake_total=per * len(picks),
                         stake_note="その日最初のレース想定。以降は (負け+10000)/(合成-1) で再計算")
                frames["B"].append(with_result(e, race, "tan"))
        except Exception as ex:
            print(f"B skip {race.get('id')}: {ex}", file=sys.stderr)
        # C枠
        axis = poirot.get((race.get("place_name"), race["rno"]))
        if axis is not None:
            try:
                by_car = {x["car"]: x for x in riders}
                if axis in by_car:
                    ai = by_car[axis]
                    heads = [x for x in riders if x.get("pos") == 1 and x.get("line") != ai.get("line")]
                    if heads:
                        head = max(heads, key=lambda x: float(x["p"]))
                        def bante(car):
                            line = by_car[car].get("line")
                            cand = [x["car"] for x in riders if x.get("line") == line and x.get("pos") == 2]
                            return cand[0] if cand else None
                        thirds = {bante(axis), bante(head["car"])} - {None, axis, head["car"]}
                        combos = sorted({c for t in thirds
                                         for c in [(axis, head["car"], t), (head["car"], axis, t)]})
                        picks = [{"c": list(c),
                                  "odds": odds.get((race["place"], race["rno"], "3連単", c))}
                                 for c in combos]
                        syn = syn_odds(picks)
                        buy = syn is not None and syn <= c_cfg["syn_max_buy"]
                        for p in picks:
                            p["stake"] = c_cfg["stake_per_pick"] if buy else 0
                        e = race_base(race)
                        e.update(picks=picks, syn=syn, featured=axis, buy=bool(buy),
                                 stake_total=sum(p["stake"] for p in picks))
                        frames["C"].append(with_result(e, race, "tan"))
            except Exception as ex:
                print(f"C skip {race.get('id')}: {ex}", file=sys.stderr)
    for k in frames:
        frames[k].sort(key=lambda e: (e.get("close") or "99:99", e["place"], e["rno"]))
    out = {"date": date, "generated_at": datetime.now(JST).isoformat(timespec="seconds"),
           "config_version": CFG["version"], "target_yen": CFG["target_yen"],
           "rules": {
               "A": "L級3連複 EV1.0-1.2 オッズ20倍以下 1点2,000円均等・追い上げ無し・+10,000円で終了",
               "B": "同一ライン3人3連単 EV0.9-1.1 オッズ50倍以下 合成2-8倍 追い上げ(上限30,000円/日損切り-30,000円)・+10,000円で終了",
               "C": "ポアロ折り返し4点 1点500円均等・追い上げ無し・合成10倍超は見送り・+10,000円で終了"},
           "frames": frames}
    dest_dir = os.path.join(ROOT, "docs", "data", "abc")
    os.makedirs(dest_dir, exist_ok=True)
    merge_original(frames, os.path.join(dest_dir, f"{date}.json"), out["generated_at"], day.get("races"))
    with open(os.path.join(dest_dir, f"{date}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    dates = sorted(fn[:-5] for fn in os.listdir(dest_dir)
                   if fn.endswith(".json") and fn != "index.json")
    with open(os.path.join(dest_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump({"dates": dates}, f, ensure_ascii=False)
    print(f"abc {date}: A={len(frames['A'])}R B={len(frames['B'])}R C={len(frames['C'])}R "
          f"(poirot {len(poirot)})")
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        args = [datetime.now(JST).strftime("%Y-%m-%d")]
    for d in args:
        build(d)
