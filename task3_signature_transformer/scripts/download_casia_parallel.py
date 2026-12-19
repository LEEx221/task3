"""分段并发下载 CASIA GNT（服务器单连接很慢，用 Range 多线程提速）。"""
from __future__ import annotations

import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://nlpr.ia.ac.cn/databases/Download/Offline/CharData/"
FILES = ["Gnt1.1TrainPart1.zip", "Gnt1.1Test.zip"]
CHUNK = 8 << 20
CONN = int(sys.argv[1]) if len(sys.argv) > 1 else 16
OUT = Path("data/external/casia_gnt")


def fetch(url: str, start: int, end: int, dst: Path) -> None:
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            if dst.stat().st_size == end - start + 1:
                return
        except Exception as e:
            time.sleep(2)
    raise RuntimeError(f"chunk failed {start}-{end}")


def download(name: str, conn: int) -> None:
    url = BASE + name
    dst = OUT / name
    if dst.exists() and dst.stat().st_size > 100_000_000:
        print("skip", name)
        return
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        total = int(r.headers["Content-Length"])
    n = (total + CHUNK - 1) // CHUNK
    tmp = OUT / (name + ".chunks")
    tmp.mkdir(parents=True, exist_ok=True)
    print(f"{name}: {total / 1e6:.0f} MB, {n} chunks", flush=True)
    done = [0]
    lock = threading.Lock()

    def task(i: int) -> None:
        s, e = i * CHUNK, min(total - 1, (i + 1) * CHUNK - 1)
        fetch(url, s, e, tmp / f"{i:05d}")
        with lock:
            done[0] += 1
            if done[0] % 10 == 0:
                print(f"  {name}: {done[0]}/{n} chunks", flush=True)

    with ThreadPoolExecutor(max_workers=conn) as ex:
        list(ex.map(task, range(n)))
    with open(OUT / name, "wb") as out:
        for i in range(n):
            p = tmp / f"{i:05d}"
            out.write(p.read_bytes())
            p.unlink()
    tmp.rmdir()
    print("done", name, dst.stat().st_size, flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download(name, CONN)
