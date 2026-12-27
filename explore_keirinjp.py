import sys
import time

import requests

BASE = "https://keirin.jp/pc/json"


def get(type_, **params):
    r = requests.get(
        BASE,
        params={"type": type_, **params},
        headers={
            "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "ja-JP,ja;q=0.9",
        },
        timeout=30,
    )
    print("==", type_, "status", r.status_code)
    print("final url:", r.url)
    print("content-type:", r.headers.get("Content-Type"))
    print("length:", len(r.text))
    print("body head:", r.text[:300].replace("\n", " "))
    time.sleep(1.5)
    if r.status_code != 200:
        return None
    try:
        return r.json()
    except ValueError:
        return None


def shape(o, depth=0, maxdepth=3):
    pad = "  " * depth
    if isinstance(o, dict):
        for k, v in list(o.items())[:40]:
            if isinstance(v, (dict, list)) and depth < maxdepth:
                print(f"{pad}{k}: {type(v).__name__}({len(v)})")
                shape(v, depth + 1, maxdepth)
            else:
                print(f"{pad}{k}: {str(v)[:60]}")
    elif isinstance(o, list) and o:
        print(f"{pad}[0]:")
        shape(o[0], depth + 1, maxdepth)


day = sys.argv[1]
d1 = get("JSJ057", kday=day)
if d1:
    shape(d1, maxdepth=2)
    enc = d1["kInfo"][0]["encPrm"]
    d2 = get("JSJ001", encp=enc)
    if d2:
        print("keys:", list(d2.keys()))
        races = d2.get("C0201race") or []
        shape(races[:1], maxdepth=2)
        if races:
            token = races[0].get("encParaR")
            d3 = get("JSJ002", encp=token)
            if d3:
                print("keys:", list(d3.keys()))
                shape(d3, maxdepth=4)
