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
        extra = ""
        if o is None:
            extra = json.dumps({a: b for a, b in rec.items() if a not in ("bet_type", "deme")}, ensure_ascii=False)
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


def load_races(date_s):
    p = f"docs/data/{date_s}.json"
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as fp:
        return json.load(fp)["races"]


def minutes(hm):
    m = re.match(r"(\d+):(\d+)", str(hm or ""))
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


def main(date_s=None, force=False):
    now = datetime.now(JST)
    date_s = date_s or now.date().isoformat()
    nowm = now.hour * 60 + now.minute
    saved = 0
    for r in load_races(date_s):
        cm = minutes(r.get("close"))
        if cm is None:
            continue
        if not force and not (cm - BEFORE_MIN <= nowm <= cm + AFTER_MIN):
            continue
        v, rno = int(r["place"]), int(r["rno"])
        q = urllib.parse.urlencode({"open_day": date_s, "vel_code": v, "race_num": rno})
        data = get_json(f"{ROOT}/api/keirin/odds_per_race?{q}",
                        f"{ROOT}/keirin/athletes/{date_s}/{v}/{rno}?odds=1")
        time.sleep(SLEEP)
        recs = records(data)
        if not recs:
            print("no odds", v, rno, (list(data.keys()) if isinstance(data, dict) else type(data)), flush=True)
            continue
        rows = build_rows(date_s, v, rno, recs, now)
        save(date_s, v, rno, rows)
        saved += 1
        n_ok = sum(1 for x in rows if x["オッズ"] is not None)
        print("saved odds", v, rno, len(rows), "rows,", n_ok, "with odds", flush=True)
    print("done. races saved:", saved)


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else ""
    force = len(sys.argv) > 2 and sys.argv[2] == "force"
    main(a or None, force)
