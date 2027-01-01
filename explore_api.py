import json
import os
import re
import sys
import urllib.request

ROOT = "https://www.chariloto.com"
ALL_VENUES = [11, 12, 13, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 34, 35, 36, 37, 38,
              42, 43, 44, 45, 46, 47, 48, 51, 53, 54, 55, 56, 61, 62, 63,
              71, 73, 74, 75, 81, 83, 84, 85, 86, 87]
UA = {"User-Agent": "Mozilla/5.0 (keirin-ai personal research)"}


def get(url, limit=3_000_000):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as f:
            return f.read(limit).decode("utf-8", "replace")
    except Exception as e:
        print("  error", url, e)
        return None


def pick(date_s):
    p = f"docs/data/{date_s}.json"
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fp:
            races = json.load(fp)["races"]
        if races:
            v = sorted({r["place"] for r in races})[0]
            rs = sorted(r["rno"] for r in races if r["place"] == v)
            return v, (3 if 3 in rs else rs[0])
    return ALL_VENUES[0], 3


date_s = sys.argv[1]
v, r = pick(date_s)
url = f"{ROOT}/keirin/athletes/{date_s}/{v}/{r}?bet_type=sanrentan&odds=1"
print("target", url)
html = get(url)
if not html:
    sys.exit(0)

print("\n--- 'odds' in html:", len(re.findall("odds", html, re.I)))
for m in list(re.finditer(r"odds", html, re.I))[:12]:
    s = html[max(0, m.start() - 100): m.end() + 140].replace("\n", " ")
    print("  ..." + s)

print("\n--- /api/ strings in html")
for a in sorted(set(re.findall(r"[\"'`(](/api/[^\"'`)\s<>]*)", html)))[:60]:
    print("  ", a)

srcs = re.findall(r"<script[^>]+src=[\"']([^\"']+)[\"']", html)
print("\n--- script src", len(srcs))
for s in srcs:
    print("  ", s)

print("\n--- scan js files")
pat = re.compile(r"[\"'`]((?:https?://[^\"'`\s]+)?/[A-Za-z0-9_\-/.{}$:?=&%]*(?:api|odds|Odds)[A-Za-z0-9_\-/.{}$:?=&%]*)[\"'`]")
for s in srcs:
    full = s if s.startswith("http") else ROOT + (s if s.startswith("/") else "/" + s)
    if "chariloto" not in full:
        continue
    js = get(full)
    if not js:
        continue
    found = sorted(set(pat.findall(js)))
    found = [f for f in found if len(f) < 160][:40]
    print("  *", full, len(js), "chars,", len(found), "matches")
    for f in found:
        print("      ", f)
