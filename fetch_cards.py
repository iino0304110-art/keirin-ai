import json
import urllib.error
import urllib.parse
import urllib.request

ROOT = "https://www.chariloto.com"
UA = {
    "User-Agent": "Mozilla/5.0 (keirin-ai personal research)",
    "X-Requested-With": "XMLHttpRequest",
    "Accept": "application/json",
}


def debug():
    q = urllib.parse.urlencode({"open_day": "2026-12-27", "vel_code": "22", "race_num": "1"})
    req = urllib.request.Request(ROOT + "/api/keirin/race_info?" + q, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=30) as f:
            raw = f.read().decode("utf-8", "replace")
            print("DEBUG status", f.status, "len", len(raw))
    except urllib.error.HTTPError as e:
        print("DEBUG http error", e.code, e.read().decode("utf-8", "replace")[:300])
        return
    data = json.loads(raw)
    print("DEBUG keys", list(data.keys()))
    for k, v in data.items():
        if k != "race_athletes":
            print("DEBUG", k, json.dumps(v, ensure_ascii=False)[:700])
    ath = data.get("race_athletes")
    print("DEBUG race_athletes type", type(ath).__name__, len(ath) if ath else 0)
    if ath:
        first = ath[0] if isinstance(ath, list) else list(ath.values())[0]
        print("DEBUG athlete keys", list(first.keys()))
        print("DEBUG athlete", json.dumps(first, ensure_ascii=False)[:3000])


debug()
