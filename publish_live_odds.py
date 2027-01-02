import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd


def git(*args, cwd=None):
    return subprocess.run(['git', *args], cwd=cwd, check=True, text=True)


def main(day):
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', day):
        raise ValueError('Expected YYYY-MM-DD')
    root = Path.cwd()
    jp = Path(f'docs/data/odds/{day}.json')
    cp = Path(f'odds/odds_{day}.csv.gz')
    local_json = json.loads((root / jp).read_text()) if (root / jp).exists() else {}
    local_csv = pd.read_csv(root / cp, encoding='utf-8-sig') if (root / cp).exists() else None
    abc_path = Path(f'docs/data/abc/{day}.json')
    local_abc = (root / abc_path).read_text() if (root / abc_path).exists() else None
    if not local_json and local_csv is None and not local_abc:
        print('No local odds to publish', day, flush=True)
        return
    git('fetch', 'origin', 'main')
    with tempfile.TemporaryDirectory(prefix='odds-publish-') as td:
        work = Path(td) / 'work'
        git('worktree', 'add', '--detach', str(work), 'origin/main')
        try:
            git('config', 'user.name', 'github-actions', cwd=work)
            git('config', 'user.email', 'github-actions@users.noreply.github.com', cwd=work)
            for attempt in range(1, 6):
                git('fetch', 'origin', 'main')
                git('reset', '--hard', 'origin/main', cwd=work)
                paths = []
                if local_json:
                    dest = work / jp
                    remote = json.loads(dest.read_text()) if dest.exists() else {}
                    for key, value in local_json.items():
                        previous = remote.get(key)
                        if previous is None or str(value.get('t', '')) >= str(previous.get('t', '')):
                            remote[key] = value
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(json.dumps(remote, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
                    paths.append(str(jp))
                if local_csv is not None:
                    dest = work / cp
                    frames = [pd.read_csv(dest, encoding='utf-8-sig'), local_csv] if dest.exists() else [local_csv]
                    merged = pd.concat(frames, ignore_index=True)
                    keys = ['日付', '場コード', 'レース', '式別', '組番']
                    merged = merged.sort_values('取得時刻', kind='stable').drop_duplicates(keys, keep='last')
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    merged.to_csv(dest, index=False, encoding='utf-8-sig', compression={'method': 'gzip', 'mtime': 0})
                    paths.append(str(cp))
                if local_abc:
                    dest = work / abc_path
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(local_abc, encoding='utf-8')
                    paths.append(str(abc_path))
                git('add', '--', *paths, cwd=work)
                diff = subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=work)
                if diff.returncode == 0:
                    print('Odds already up to date', day, flush=True)
                    return
                if diff.returncode != 1:
                    raise RuntimeError('Could not inspect staged odds')
                git('commit', '-m', f'Publish live odds {day}', cwd=work)
                pushed = subprocess.run(['git', 'push', 'origin', 'HEAD:refs/heads/main'], cwd=work)
                if pushed.returncode == 0:
                    print('Odds publish succeeded', day, flush=True)
                    return
                print(f'::warning::Odds push attempt {attempt}/5 failed', flush=True)
                time.sleep(5)
            raise RuntimeError('Odds push failed after 5 attempts; local files retained for artifact upload')
        finally:
            git('worktree', 'remove', '--force', str(work))


if __name__ == '__main__':
    main(sys.argv[1])
