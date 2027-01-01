import json
import os
import re
import sys
import urllib.request

ROOT = "https://www.chariloto.com"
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
    return 13, 3


date_s = sys.argv[1]
v, r = pick(date_s)
url = f"{ROOT}/keirin/athletes/{date_s}/{v}/{r}?bet_type=sanrentan&odds=1"
print("target", url)
html = get(url)
if not html:
    sys.exit(0)

print("\n--- hidden inputs / data attributes")
for m in re.finditer(r"<input[^>]+type=[\"']hidden[\"'][^>]*>", html):
    print("  ", re.sub(r"\s+", " ", m.group(0))[:220])
for m in re.finditer(r"<[a-z]+[^>]*\s(?:data-[a-z\-]+|:[a-z\-]+|v-bind:[a-z\-]+)=[^>]*>", html):
    s = re.sub(r"\s+", " ", m.group(0))
    if "odds" in s.lower() or "race" in s.lower() or "vel" in s.lower():
        print("  ", s[:300])

i = html.find('id="app-odds"')
print("\n--- app-odds section start")
print(re.sub(r"\s+", " ", html[i: i + 1800]))

js_url = None
for s in re.findall(r"<script[^>]+src=[\"']([^\"']+)[\"']", html):
    if "app_odds_table" in s:
        js_url = ROOT + s
print("\n--- js", js_url)
js = get(js_url) if js_url else None
if js:
    for key in ["odds_per_race", "race_info", "bet_type", "vel_menu"]:
        ms = list(re.finditer(key, js))
        print(f"\n=== {key} x{len(ms)}")
        for m in ms[:3]:
            print("  ..." + js[max(0, m.start() - 450): m.end() + 450].replace("\n", " "))
