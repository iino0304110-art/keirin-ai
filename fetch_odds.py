import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd

ROOT = "https://www.chariloto.com"
JST = timezone(timedelta(hours=9))
BEFORE_MIN = 12
AFTER_MIN = 1
SLEEP = 1.0
BET_TYPES = ["nirentan", "sanrentan", "sanrenfuku"]
BET_LABEL = {"nirentan": "2車単", "sanrentan": "3連単", "sanrenfuku": "3連複"}
FIELDS = ["日付", "場コード", "レース", "式別", "組番", "オッズ", "取得時刻", "その他"]
_printed = set()


def get_json(url, referer):
    h = {
        "User-Agent": "Mozilla/5.0 (keirin-ai personal research)",
        "Accept": "application/json, text/javascript, */*; q=0.01",
        "X-Requested-With": "XMLHttpRequest",
        "Referer": referer,
    }
    for _ in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30) as f:
                return json.loads(f.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            print("  http", e.code, url)
            if e.code in (400, 403, 404, 410, 422):
                return None
            time.sleep(3)
        except Exception as e:
            print("  error", e)
            time.sleep(3)
    return None


def to_float(x):
    try:
        v = float(str(x).replace(",", "").strip())
        return v if v > 0 else None
    except Exception:
        return None


def odds_of(rec):
    for k in ["odds", "odds_value", "odd", "rate", "payout", "value"]:
        if k in rec and to_float(rec[k]) is not None:
            return to_float(rec[k]), k
    for k, v in rec.items():
        if "odds" in str(k).lower() and to_float(v) is not None:
            return to_float(v), k
    return None, None


def records(data):
    out = []
    for rec in (data or {}).get("odds") or []:
        if isinstance(rec, dict) and rec.get("bet_type") in BET_TYPES:
            out.append(rec)
    return out


def build_rows(date_s, v, rno, recs, now):
    rows = []
    for rec in recs:
        bt = rec.get("bet_type")
        key = (bt, tuple(sorted(rec.keys())))
        if key not in _printed:
            _printed.add(key)
            print("  sample", bt, json.dumps(rec, ensure_ascii=False)[:300], flush=True)
        o, k = odds_of(rec)
        if o is None:
            continue
        extra = ""
        rows.append({
            "日付": date_s, "場コード": v, "レース": rno, "式別": BET_LABEL.get(bt, bt),
            "組番": rec.get("deme"), "オッズ": o, "取得時刻": now.strftime("%H:%M"), "その他": extra,
        })
    return rows


def save(date_s, v, rno, rows):
    os.makedirs("odds", exist_ok=True)
    path = f"odds/odds_{date_s}.csv.gz"
    new = pd.DataFrame(rows, columns=FIELDS)
    if os.path.exists(path):
        old = pd.read_csv(path, encoding="utf-8-sig")
        keep = ~((old["場コード"] == v) & (old["レース"] == rno))
        new = pd.concat([old[keep], new], ignore_index=True)
    new.to_csv(path, index=False, encoding="utf-8-sig", compression="gzip")


def site_combos(r):
    tan = [z["c"] for z in (r.get("tan") or [])]
    fuku = [z["c"] for z in (r.get("fuku10") or r.get("fuku") or [])]
    exa = [z["c"] for z in (r.get("exa") or [])]
    return tan, fuku, exa


def save_site(date_s, v, rno, r, rows):
    look = {(x["式別"], str(x["組番"])): x["オッズ"] for x in rows}

    def pick(label, combos):
        out = {}
        for c in combos:
            k = "-".join(str(i) for i in c)
            o = look.get((label, k))
            if o is not None:
                out[k] = o
        return out

    tan, fuku, exa = site_combos(r)
    obj = {"t": rows[0]["取得時刻"], "tan": pick("3連単", tan), "fuku": pick("3連複", fuku), "exa": pick("2車単", exa)}
    os.makedirs("docs/data/odds", exist_ok=True)
    path = f"docs/data/odds/{date_s}.json"
    data = {}
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fp:
                data = json.load(fp)
        except Exception:
            data = {}
    data[f"{v}_{rno}"] = obj
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, separators=(",", ":"))


def load_races(date_s):
    p = f"docs/data/{date_s}.json"
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as fp:
        return json.load(fp)["races"]


def minutes(hm):
    m = re.match(r"(\d+):(\d+)", str(hm or ""))
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


def saved_keys(date_s):
    path = f"odds/odds_{date_s}.csv.gz"
    if not os.path.exists(path):
        return set()
    try:
        d = pd.read_csv(path, encoding="utf-8-sig", usecols=["場コード", "レース"]).drop_duplicates()
        return set(zip(d["場コード"].astype(int), d["レース"].astype(int)))
    except Exception:
        return set()


def run_day(date_s, force, today, deadline, refresh=False):
    now = datetime.now(JST)
    nowm = now.hour * 60 + now.minute
    past = date_s != today
    have = saved_keys(date_s) if past else set()
    saved = 0
    for r in load_races(date_s):
        if time.time() > deadline:
            print("time limit reached", date_s, flush=True)
            return saved, True
        v, rno = int(r["place"]), int(r["rno"])
        if past:
            if (v, rno) in have and not refresh:
                continue
        else:
            cm = minutes(r.get("close"))
            if cm is None:
                continue
            if not force and not (cm - BEFORE_MIN <= nowm <= cm + AFTER_MIN):
                continue
        q = urllib.parse.urlencode({"open_day": date_s, "vel_code": v, "race_num": rno})
        data = get_json(f"{ROOT}/api/keirin/odds_per_race?{q}",
                        f"{ROOT}/keirin/athletes/{date_s}/{v}/{rno}?odds=1")
        time.sleep(SLEEP)
        recs = records(data)
        if not recs:
            print("no odds", date_s, v, rno, (list(data.keys()) if isinstance(data, dict) else type(data)), flush=True)
            continue
        rows = build_rows(date_s, v, rno, recs, datetime.now(JST))
        if not rows:
            print("no odds", date_s, v, rno, flush=True)
            continue
        save(date_s, v, rno, rows)
        save_site(date_s, v, rno, r, rows)
        saved += 1
        n_ok = sum(1 for x in rows if x["オッズ"] is not None)
        print("saved odds", date_s, v, rno, len(rows), "rows,", n_ok, "with odds", flush=True)
    return saved, False


if __name__ == "__main__":
    args = sys.argv[1:]
    force = "force" in args
    refresh = "refresh" in args
    dates = [a for a in args if re.match(r"^\d{4}-\d{2}-\d{2}$", a)]
    today = datetime.now(JST).date().isoformat()
    start = datetime.fromisoformat(dates[0]).date() if dates else datetime.now(JST).date()
    end = datetime.fromisoformat(dates[1]).date() if len(dates) > 1 else start
    deadline = time.time() + 45 * 60
    total = 0
    d = start
    while d <= end:
        n, stop = run_day(d.isoformat(), force, today, deadline, refresh)
        total += n
        if stop:
            break
        d += timedelta(days=1)
    print("done. races saved:", total)
