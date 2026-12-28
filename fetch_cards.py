import csv
import html
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta

ROOT = "https://www.chariloto.com"
VENUES = [11, 12, 13, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 34, 35, 36, 37, 38,
          42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 53, 54, 55, 56, 61, 62, 63, 64,
          71, 73, 74, 75, 81, 83, 84, 85, 86, 87]
HEAD = ["日付", "場コード", "レース", "枠番", "車番", "選手名", "年齢", "府県", "期別", "級班", "脚質",
        "ギア倍数", "競走得点", "1着", "2着", "3着", "着外", "勝率", "2連対率", "3連対率",
        "逃", "捲", "差", "マ", "S", "B", "コメント",
        "ライン番号", "ライン内順", "ライン人数", "周回順",
        "発走", "日目", "級", "競走", "距離", "ガールズ", "出走可"]
SLEEP = 0.8


def http(url, api=False):
    headers = {"User-Agent": "Mozilla/5.0 (keirin-ai personal research)"}
    if api:
        headers["X-Requested-With"] = "XMLHttpRequest"
        headers["Accept"] = "application/json"
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as f:
                return f.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code in (400, 404, 422, 500):
                return None
            print("http error", e.code, url, flush=True)
            if e.code == 403:
                return None
            time.sleep(3)
        except Exception:
            time.sleep(3)
    return None


def get_race(d, v, r):
    q = urllib.parse.urlencode({"open_day": d, "vel_code": str(v), "race_num": str(r)})
    raw = http(ROOT + "/api/keirin/race_info?" + q, api=True)
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except Exception:
        return None
    if not data.get("race_athletes"):
        return None
    return data


TAG = re.compile(r"<[^>]+>")


def parse_lines(h):
    i = h.find("周回予想")
    if i < 0:
        return {}
    seg = h[i:i + 5000]
    j = seg.find("</table>")
    if j > 0:
        seg = seg[:j]
    vals = re.findall(r"<td[^>]*>\s*(\d*)\s*</td>", seg)
    groups, cur = [], []
    for v in vals:
        if v == "":
            if cur:
                groups.append(cur)
                cur = []
        else:
            cur.append(int(v))
    if cur:
        groups.append(cur)
    info, order = {}, 0
    for gi, g in enumerate(groups, 1):
        for pi, car in enumerate(g, 1):
            order += 1
            info[car] = (gi, pi, len(g), order)
    return info


def norm(s):
    return unicodedata.normalize("NFKC", s or "")


def daterange(a, b):
    d = date.fromisoformat(a)
    e = date.fromisoformat(b)
    while d <= e:
        yield d.isoformat()
        d += timedelta(days=1)


def athletes_of(data):
    ath = data["race_athletes"]
    items = list(ath.values()) if isinstance(ath, dict) else list(ath)
    return sorted(items, key=lambda a: a.get("entry_num") or 0)


def main():
    a = sys.argv[1]
    b = sys.argv[2] if len(sys.argv) > 2 else a
    os.makedirs("cards", exist_ok=True)
    with open("cards/.gitkeep", "w") as fp:
        fp.write("")
    saved = 0
    for d in daterange(a, b):
        for v in VENUES:
            out = []
            for r in range(1, 13):
                data = get_race(d, v, r)
                time.sleep(SLEEP)
                if not data:
                    break
                page = http(f"{ROOT}/keirin/athletes/{d}/{v}/{r}")
                time.sleep(SLEEP)
                li = parse_lines(page) if page else {}
                box = data.get("box") or {}
                prog = data.get("race_program") or {}
                for x in athletes_of(data):
                    cn = x.get("entry_num")
                    l = li.get(cn, ("", "", "", ""))
                    name = " ".join(str(x.get("name", "")).split())
                    grade = norm((x.get("class_name") or "") + (x.get("group_name") or ""))
                    out.append([
                        d, v, r, x.get("waku_num"), cn, name, x.get("age"), x.get("pref_name"),
                        x.get("graduate_period"), grade, x.get("leg_quality"), x.get("gear_ratio"),
                        x.get("average_point_formatted"), x.get("first_count"), x.get("second_count"),
                        x.get("third_count"), x.get("out_rank_count"), x.get("average_win_formatted"),
                        x.get("average_rentai_formatted"), x.get("average_rentai3_formatted"),
                        x.get("nige_count"), x.get("makuri_count"), x.get("sashi_count"), x.get("mark_count"),
                        x.get("standing_count"), x.get("back_count"), x.get("comment"),
                        l[0], l[1], l[2], l[3],
                        box.get("race_start_at_string"), box.get("spent_days_string"), prog.get("name"),
                        prog.get("event_name"), prog.get("distance"), 1 if box.get("is_girls") else 0,
                        1 if x.get("on_sale") else 0,
                    ])
            if out:
                with open(f"cards/cards_{v}_{d}.csv", "w", encoding="utf-8-sig", newline="") as fp:
                    w = csv.writer(fp)
                    w.writerow(HEAD)
                    w.writerows(out)
                saved += 1
                print("saved", v, d, len(out), "rows", flush=True)
            else:
                print("no card", v, d, flush=True)
    print("done. files saved:", saved)


main()
