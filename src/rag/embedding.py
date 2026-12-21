"""Loopback-only embedding client with versioned document/query representations."""
import base64
import hashlib
import http.client
import json
import math
import os
import stat
import struct
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

from .config import local_endpoint


_digests = {}


def _file_key(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _model_reader(path):
    if os.name != "nt":
        return open(path, "rb")
    # Ask Windows to allow concurrent readers but deny new/active writers and
    # delete access while verifying. This guard does not trust NTFS timestamps.
    import ctypes
    from ctypes import wintypes
    import msvcrt
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,
                       wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    handle = create(os.fsdecode(path), 0x80000000, 1, None, 3, 0x08000080, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
    except BaseException:
        kernel.CloseHandle(wintypes.HANDLE(handle))
        raise
    return os.fdopen(fd, "rb")


def model_digest(path):
    with _model_reader(path) as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("model path must refer to a regular file")
        key = _file_key(before)
        # Windows ctime can be the creation time. Rehash there instead of trusting it.
        cacheable = os.name == "posix" and before.st_ino and before.st_ctime_ns % 1_000_000_000
        result = _digests.get(key) if cacheable else None
        if result is None:
            result = hashlib.file_digest(stream, "sha256").hexdigest()
        if _file_key(os.fstat(stream.fileno())) != key:
            raise OSError("model file changed during verification")
        if os.name == "nt":
            # fstat(handle).ctime and stat(path).ctime do not always have the
            # same meaning on Windows/CPython. Reopen the name while the original
            # is pinned. Require the same device, file ID, size and write time.
            with open(path, "rb") as witness:
                named = os.fstat(witness.fileno())
            if not before.st_ino or _file_key(named)[:4] != key[:4]:
                raise OSError("model path has changed or its file ID is unavailable")
        elif _file_key(os.stat(path)) != key:
            raise OSError("model file changed during verification")
        if cacheable:
            if len(_digests) >= 8:
                _digests.clear()
            _digests[key] = result
        return result


def request(endpoint, route, data=None, timeout=30):
    address = urlsplit(local_endpoint(endpoint))
    connection = http.client.HTTPConnection(address.hostname, address.port, timeout=timeout)
    try:
        payload = None if data is None else json.dumps(data, ensure_ascii=False).encode("utf-8")
        connection.request("GET" if data is None else "POST", route, payload,
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        raw = response.read()
        if response.status != 200:
            raise RuntimeError(f"local embedding service returned HTTP {response.status}")
        return json.loads(raw)
    finally:
        connection.close()


def windows(text, byte_limit):
    if byte_limit <= 0:
        raise ValueError("embedding window byte limit must be positive")
    data = unicodedata.normalize("NFC", text).encode("utf-8")
    start = 0
    size = len(data)
    while start < size:
        end = min(size, start + byte_limit)
        while end < size and data[end] & 0xC0 == 0x80:
            end -= 1
        if end == start:
            raise ValueError("embedding window byte limit cannot fit the next UTF-8 character")
        yield data[start:end].decode("utf-8")
        start = end


class Embedder:
    def __init__(self, config):
        self.config = config
        self.endpoint = local_endpoint(config["endpoint"])
        self.dimensions = int(config.get("dimensions", 512))
        self.window = int(config.get("window_bytes", 2600))
        if not 1 <= self.dimensions <= 65536 or not 64 <= self.window <= 32768:
            raise ValueError("invalid embedding dimensions or window")
        self.prefixes = {key: config.get(key + "_prefix", "") for key in ("query", "document")}
        self.alias = "rag-" + model_digest(config["model"])
        recipe = ["byte-windows-mean-l2-v1", self.alias, self.dimensions, self.window, self.prefixes]
        self.fingerprint = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()

    def check(self, timeout=3):
        models = request(self.endpoint, "/v1/models", timeout=timeout)
        if self.alias not in [row["id"] for row in models.get("data", [])]:
            raise RuntimeError("local service model differs from configured GGUF")

    def embed(self, texts, purpose):
        if not texts:
            return []
        timeout = self.config.get("query_timeout", 4) if purpose == "query" else 60
        self.check(timeout=min(3,timeout))
        prefix = self.prefixes[purpose]
        jobs = [(i, part) for i, text in enumerate(texts)
                for part in (list(windows(text, self.window)) or [" "])]
        accum = [[0.0] * self.dimensions for _ in texts]
        for offset in range(0, len(jobs), 12):
            batch = jobs[offset:offset + 12]
            body = {"input": [prefix + part for _, part in batch], "model": self.alias,
                    "encoding_format": "base64"}
            response = request(self.endpoint, "/v1/embeddings", body, timeout=timeout)
            rows = sorted(response["data"], key=lambda row: row["index"])
            if [r["index"] for r in rows] != list(range(len(batch))):
                raise RuntimeError("incomplete embedding response")
            for (i, part), row in zip(batch, rows, strict=True):
                value = row["embedding"]
                if isinstance(value, str):
                    value = base64.b64decode(value, validate=True)
                    if len(value) % 4:
                        raise ValueError("incomplete float32 embedding response")
                    vec = struct.unpack("<" + str(len(value) // 4) + "f", value)
                else:
                    vec = value
                if len(vec) < self.dimensions:
                    raise ValueError("configured dimension exceeds model output")
                weight = max(1, len(part.encode("utf-8")))
                for d in range(self.dimensions):
                    accum[i][d] += weight * vec[d]
        for i, vec in enumerate(accum):
            norm = math.sqrt(sum(x*x for x in vec))
            if not norm or not math.isfinite(norm):
                raise RuntimeError("invalid embedding norm")
            accum[i] = [x/norm for x in vec]
        return accum
