import re
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (keirin-ai personal research)"}
ROOT = "https://www.chariloto.com"


def get(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as f:
        return f.read().decode("utf-8", "replace")


def debug():
    h = get(ROOT + "/keirin/athletes/2026-12-27/22/1")
    srcs = [s for s in re.findall(r'<script[^>]*src="([^"]+)"', h) if "athletes_table" in s]
    print("DEBUG srcs", srcs)
    for s in srcs:
        url = ROOT + s if s.startswith("/") else s
        js = get(url)
        print("DEBUG js len", len(js))
        paths = sorted(set(re.findall(r'["\'`](/[A-Za-z0-9_\-/\.\{\}\$\?=&]{3,120})["\'`]', js)))
        for p in paths[:80]:
            print("DEBUG path", p)
        for kw in ["axios", "$.ajax", "fetch(", "XMLHttpRequest", "open_day", "vel_code", "race_num", "/api", ".json"]:
            n = 0
            for m in re.finditer(re.escape(kw), js):
                print("DEBUG kw", kw, "|", js[max(0, m.start() - 120):m.start() + 260].replace("\n", " "))
                n += 1
                if n >= 3:
                    break


debug()
