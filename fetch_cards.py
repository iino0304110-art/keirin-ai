import csv
import html
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from datetime import date, timedelta

VENUES = [11, 12, 13, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 34, 35, 36, 37, 38,
          42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 53, 54, 55, 56, 61, 62, 63, 64,
          71, 73, 74, 75, 81, 83, 84, 85, 86, 87]
BASE = "https://www.chariloto.com/keirin/athletes/{d}/{v}/{r}"
HEAD = ["日付", "場コード", "レース", "枠番", "車番", "選手名", "年齢", "府県", "期別", "級班", "脚質",
        "ギア倍数", "競走得点", "1着", "2着", "3着", "着外", "勝率", "2連対率", "3連対率",
        "逃", "捲", "差", "マ", "S", "B", "コメント",
        "ライン番号", "ライン内順", "ライン人数", "周回順"]
TAG = re.compile(r"<[^>]+>")


def fetch(url):
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (keirin-ai personal research)"})
            with urllib.request.urlopen(req, timeout=30) as f:
                return f.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            time.sleep(3)
        except Exception:
            time.sleep(3)
    return None


def cells_of(chunk):
    parts = re.split(r"<t[dh][^>]*>", chunk)[1:]
    out = []
    for p in parts:
        p = p.split("</td")[0].split("</th")[0]
        out.append(html.unescape(TAG.sub("", p)).replace("\xa0", " ").strip())
    return out


def parse_rows(h):
    rows = []
    for chunk in h.split("<tr")[1:]:
        c = cells_of(chunk)
        if len(c) >= 30 and c[1].isdigit() and c[2].isdigit() and c[3]:
            rows.append(c)
    return rows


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
    return unicodedata.normalize("NFKC", s)


def daterange(a, b):
    d = date.fromisoformat(a)
    e = date.fromisoformat(b)
    while d <= e:
        yield d.isoformat()
        d += timedelta(days=1)


def main():
    a = sys.argv[1]
    b = sys.argv[2] if len(sys.argv) > 2 else a
    os.makedirs("cards", exist_ok=True)
    saved = 0
    for d in daterange(a, b):
        for v in VENUES:
            out = []
            prev = None
            for r in range(1, 13):
                h = fetch(BASE.format(d=d, v=v, r=r))
                time.sleep(0.8)
                if not h:
                    break
                rows = parse_rows(h)
                if not rows:
                    break
                key = [x[3] for x in rows]
                if key == prev:
                    break
                prev = key
                li = parse_lines(h)
                for c in rows:
                    car = int(c[2])
                    l = li.get(car, ("", "", "", ""))
                    out.append([d, v, r, c[1], car, c[3], c[4], c[5], c[6], norm(c[7]), c[8], c[9],
                                c[10], c[11], c[12], c[13], c[14], c[15], c[16], c[17],
                                c[18], c[19], c[20], c[21], c[22], c[23], c[33] if len(c) > 33 else "",
                                l[0], l[1], l[2], l[3]])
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


def debug():
    url = BASE.format(d="2026-12-27", v=22, r=1)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (keirin-ai personal research)"})
    with urllib.request.urlopen(req, timeout=30) as f:
        h = f.read().decode("utf-8", "replace")
    print("DEBUG len", len(h))
    for w in ["\\u821f", "\\\\u821f", "&#33311;", "athletes", "racerId", "playerId", "rider"]:
        print("DEBUG count", repr(w), h.count(w))
    for k, m in enumerate(re.finditer(r"<script(?![^>]*src)[^>]*>(.*?)</script>", h, re.S)):
        s = m.group(1).strip()
        print("DEBUG inline", k, len(s), s[:300].replace("\n", " "))
    for m in re.findall(r'data-[a-zA-Z\-]+="[^"]{0,150}"', h)[:40]:
        print("DEBUG attr", m)
    for m in re.finditer(r'id="([^"]+)"', h):
        print("DEBUG id", m.group(1))
    i = h.find("周回予想")
    j = h.find("</table>", i)
    print("DEBUG after-lines", h[j:j + 1200].replace("\n", " "))


debug()
