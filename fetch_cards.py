import re
import urllib.error
import urllib.parse
import urllib.request

ROOT = "https://www.chariloto.com"
TAG = re.compile(r"<[^>]+>")


def get(url, api=False):
    h = {"User-Agent": "Mozilla/5.0 (keirin-ai personal research)"}
    if api:
        h["X-Requested-With"] = "XMLHttpRequest"
        h["Accept"] = "application/json"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30) as f:
            return f.status, f.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        return 0, repr(e)


def lap(h):
    i = h.find("周回予想")
    if i < 0:
        return i, [], ""
    seg = h[i:i + 3000]
    nums = re.findall(r'square[^"]*bg-\d+">\s*(\d)\s*</span>', seg)
    text = re.sub(r"\s+", " ", TAG.sub("|", seg))[:200]
    return i, nums, text


def debug():
    for d, v, r in [("2026-12-28", 13, 1), ("2026-12-28", 13, 9), ("2026-12-27", 22, 1)]:
        st, h = get(f"{ROOT}/keirin/athletes/{d}/{v}/{r}")
        i, nums, text = lap(h)
        print("DEBUG page", d, v, r, st, len(h), "idx", i, "nums", nums, "|", text, flush=True)
    for d, v in [("2026-12-28", 13), ("2026-12-27", 22)]:
        st, h = get(f"{ROOT}/keirin/results/{v}/{d}")
        i, nums, text = lap(h)
        print("DEBUG results", d, v, st, len(h), "idx", i, "nums", nums[:12], "|", text, flush=True)
    for d, v, r in [("2026-12-28", 13, 1), ("2026-12-27", 22, 1)]:
        q = urllib.parse.urlencode({"open_day": d, "vel_code": str(v), "race_num": str(r)})
        st, t = get(ROOT + "/api/keirin/predictions/nanakake_narabi?" + q, api=True)
        print("DEBUG nanakake", d, v, r, st, t[:1200].replace("\n", " "), flush=True)


debug()
