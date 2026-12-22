"""Download a seeded subset of WildfireSpreadTS fires via HTTP range reads.

Selection: fires with 6-30 daily files, first MAX_DAYS days of each, random order
(seed 42), until BUDGET_GB of compressed data is reached.
"""
import json
import random
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from remote_zip import HttpRangeFile, WSTS_URL

BUDGET_GB = 4.0
MAX_DAYS = 12
OUT = Path(__file__).parent / "raw" / "wsts"
SEED = 42

_local = threading.local()


def zf():
    if not hasattr(_local, "z"):
        _local.z = zipfile.ZipFile(HttpRangeFile(WSTS_URL))
    return _local.z


def main():
    z = zipfile.ZipFile(HttpRangeFile(WSTS_URL))
    by_fire = {}
    for i in z.infolist():
        if i.filename.endswith(".tif"):
            by_fire.setdefault(i.filename.rsplit("/", 1)[0], []).append(i)
    fires = sorted(k for k, v in by_fire.items() if 6 <= len(v) <= 30)
    random.Random(SEED).shuffle(fires)

    chosen, total = [], 0
    for f in fires:
        files = sorted(by_fire[f], key=lambda i: i.filename)[:MAX_DAYS]
        size = sum(i.compress_size for i in files)
        if total + size > BUDGET_GB * 1e9:
            continue
        chosen.append((f, files))
        total += size
    todo = [i for _, files in chosen for i in files]
    print(f"{len(chosen)} fires, {len(todo)} files, {total/1e9:.2f} GB")
    (OUT.parent).mkdir(parents=True, exist_ok=True)
    json.dump([f for f, _ in chosen], open(OUT.parent / "wsts_subset_fires.json", "w"), indent=1)

    done = [0]

    def fetch(info):
        dst = OUT / info.filename
        if dst.exists() and dst.stat().st_size == info.file_size:
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        data = zf().read(info.filename)
        tmp = dst.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(dst)
        done[0] += 1
        if done[0] % 50 == 0:
            print(f"  {done[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(fetch, todo))
    print("complete")


if __name__ == "__main__":
    main()
