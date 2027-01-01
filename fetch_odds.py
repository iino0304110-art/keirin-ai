import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd

ROOT = "https://www.chariloto.com"
JST = timezone(timedelta(hours=9))
BEFORE_MIN = 12
AFTER_MIN = 1
SLEEP = 1.0
FIELDS = ["日付", "場コード", "レース", "式別", "組番", "オッズ", "発売票数", "取得時刻"]


def get(url):
    h = {"User-Agent": "Mozilla/5.0 (keirin-ai personal research)"}
    for _ in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30) as f:
                return f.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code in (400, 403, 404, 410, 422):
                return None
            time.sleep(3)
        except Exception:
            time.sleep(3)
    return None


def to_float(x):
    try:
        return float(str(x).replace(",", "").strip())
    except Exception:
        return None


def parse_exacta(html):
    m = re.search(r"発売票数[：:]\s*([\d,]+)", html)
    votes = int(m.group(1).replace(",", "")) if m else None
    try:
        tables = pd.read_html(io.StringIO(html), header=None)
    except Exception:
        return [], votes
    for t in tables:
        cols = ["" if str(c).startswith("Unnamed") else str(c).strip() for c in t.columns]
        rows = ([] if cols[0].isdigit() else [cols]) + t.fillna("").astype(str).values.tolist()
        if not any(r and r[0].strip() == "名前" for r in rows):
            continue
        head = None
        for r in rows:
            if r and r[0].strip() == "" and len(r) > 2 and r[1].strip().isdigit():
                head = [x.strip() for x in r]
                break
        if head is None:
            continue
        out = []
        for r in rows:
            c1 = r[0].strip()
            if not c1.isdigit():
                continue
            for j in range(1, len(r) - 1):
                c2 = head[j] if j < len(head) else ""
                if not c2.isdigit() or c2 == c1:
                    continue
                v = to_float(r[j])
                if v is not None and v > 0:
                    out.append((f"{c1}-{c2}", v))
        if out:
            return out, votes
    return [], votes


def load_races(date_s):
    p = f"docs/data/{date_s}.json"
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as fp:
        return json.load(fp)["races"]


def minutes(hm):
    m = re.match(r"(\d+):(\d+)", str(hm or ""))
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


def save(date_s, v, rno, bet, rows, votes, now):
    os.makedirs("odds", exist_ok=True)
    path = f"odds/odds_{date_s}.csv"
    new = pd.DataFrame([{
        "日付": date_s, "場コード": v, "レース": rno, "式別": bet, "組番": c, "オッズ": o,
        "発売票数": votes, "取得時刻": now.strftime("%H:%M"),
    } for c, o in rows], columns=FIELDS)
    if os.path.exists(path):
        old = pd.read_csv(path, encoding="utf-8-sig")
        keep = ~((old["場コード"] == v) & (old["レース"] == rno) & (old["式別"] == bet))
        new = pd.concat([old[keep], new], ignore_index=True)
    new.to_csv(path, index=False, encoding="utf-8-sig")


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
        html = get(f"{ROOT}/keirin/athletes/{date_s}/{v}/{rno}?bet_type=nirentan&odds=1")
        time.sleep(SLEEP)
        if not html:
            continue
        rows, votes = parse_exacta(html)
        if not rows:
            continue
        save(date_s, v, rno, "2車単", rows, votes, now)
        saved += 1
        print("saved odds", v, rno, "2車単", len(rows), "combos", flush=True)
    print("done. races saved:", saved)


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else ""
    force = len(sys.argv) > 2 and sys.argv[2] == "force"
    main(a or None, force)
