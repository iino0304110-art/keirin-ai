import os
import sys
import time
import pandas as pd

def fetch(venue_id, date):
    url = f"https://www.chariloto.com/keirin/results/{venue_id}/{date}"
    tables = pd.read_html(url)
    rows = []
    race_no = 0
    for t in tables:
        if "着" in t.columns and "車番" in t.columns:
            race_no += 1
            t = t.copy()
            t.insert(0, "レース", race_no)
            t.insert(0, "日付", date)
            t.insert(0, "場コード", venue_id)
            rows.append(t)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

if __name__ == "__main__":
    venue_id, date = sys.argv[1], sys.argv[2]
    df = fetch(venue_id, date)
    os.makedirs("data", exist_ok=True)
    df.to_csv(f"data/results_{venue_id}_{date}.csv", index=False, encoding="utf-8-sig")
    print(len(df), "rows saved")
    time.sleep(2)
