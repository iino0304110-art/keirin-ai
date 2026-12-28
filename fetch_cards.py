import re
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (keirin-ai personal research)"}
ROOT = "https://www.chariloto.com"


def get(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as f:
        return f.read().decode("utf-8", "replace")


def show(js, kw, n=4, before=150, after=700):
    c = 0
    for m in re.finditer(re.escape(kw), js):
        print("DEBUG kw", kw, "|", js[max(0, m.start() - before):m.start() + after].replace("\n", " "))
        c += 1
        if c >= n:
            break
    if c == 0:
        print("DEBUG kw", kw, "| none")


def debug():
    h = get(ROOT + "/keirin/athletes/2026-12-27/22/1")
    srcs = [s for s in re.findall(r'<script[^>]*src="([^"]+)"', h) if "/dist/js/" in s and "vendor" not in s]
    print("DEBUG srcs", srcs)
    for s in srcs:
        url = ROOT + s if s.startswith("/") else s
        js = get(url)
        print("DEBUG ===", s, len(js))
        for kw in ["richdata", "raceInfo", "race_info", "getRace", "/api/", "athletesData", "athlete_data"]:
            show(js, kw)


debug()
