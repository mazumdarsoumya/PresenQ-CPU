"""Read parts of a file over HTTP, so that single recordings can be taken from a large archive."""
from __future__ import annotations

import io
import urllib.request


class Remote(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        with self._get("bytes=0-0") as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def _get(self, span):
        return urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": span}), timeout=60)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else n
        if n == 0:
            return b""
        with self._get(f"bytes={self.pos}-{self.pos + n - 1}") as r:
            data = r.read()
        self.pos += len(data)
        return data
