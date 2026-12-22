"""Read members of a remote zip via HTTP range requests (stdlib only)."""
import io
import time
import urllib.error
import urllib.request

WSTS_URL = "https://zenodo.org/records/8006177/files/WildfireSpreadTS.zip?download=1"


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url, block=1 << 20):
        self.url, self.pos, self.block = url, 0, block
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers["Content-Range"].split("/")[-1])
        self._cache_start, self._cache = -1, b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _fetch(self, start, end):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        for attempt in range(12):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if attempt == 11:
                    raise
                wait = int(e.headers.get("Retry-After") or 0) if e.code == 429 else 0
                time.sleep(max(wait, min(2 ** attempt, 60)))
            except Exception:
                if attempt == 11:
                    raise
                time.sleep(min(2 ** attempt, 60))

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        cs, c = self._cache_start, self._cache
        if cs <= self.pos and self.pos + n <= cs + len(c):
            out = c[self.pos - cs:self.pos - cs + n]
        elif n < self.block:
            self._cache_start = self.pos
            self._cache = self._fetch(self.pos, min(self.pos + self.block, self.size))
            out = self._cache[:n]
        else:
            out = self._fetch(self.pos, self.pos + n)
        self.pos += len(out)
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)
