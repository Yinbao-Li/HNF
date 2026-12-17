#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""List / extract members of a remote zip via HTTP range requests (no full download).

  python studies/medium_probes/remote_zip.py URL --list
  python studies/medium_probes/remote_zip.py URL --extract 'data/2025-01-09-13-59-54.h5' --out data/reassemble
"""

from __future__ import annotations

import argparse
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str, block: int = 1 << 20):
        self.url, self.block, self.pos = url, block, 0
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Range"].split("/")[-1])
        self._cache: dict[int, bytes] = {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _fetch(self, a, b):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b - 1}"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.read()

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n > 4 * self.block:
            out = self._fetch(self.pos, self.pos + n)
        else:
            out = bytearray()
            p = self.pos
            while len(out) < n:
                k = p // self.block
                if k not in self._cache:
                    if len(self._cache) > 64:
                        self._cache.clear()
                    self._cache[k] = self._fetch(k * self.block, min(self.size, (k + 1) * self.block))
                blk = self._cache[k]
                take = blk[p - k * self.block: p - k * self.block + n - len(out)]
                out += take
                p += len(take)
            out = bytes(out)
        self.pos += len(out)
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("url")
    p.add_argument("--list", action="store_true")
    p.add_argument("--extract", nargs="*", default=[])
    p.add_argument("--out", type=Path, default=Path("."))
    a = p.parse_args()
    zf = zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(a.url), buffer_size=1 << 20))
    if a.list:
        for i in zf.infolist():
            print(f"{i.file_size:>14d} {i.compress_type} {i.filename}")
    for name in a.extract:
        dst = a.out / Path(name).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(name) as src, open(dst, "wb") as f:
            shutil.copyfileobj(src, f, length=8 << 20)
        print(f"[extract] {name} → {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
