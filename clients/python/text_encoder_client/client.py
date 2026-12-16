"""Python client for the text-encoder service.

Connects to a running encoder service regardless of its backend — NVIDIA
CUDA (RunPod/Vast), GCP TPU (PJRT), CPU, or mock. The client itself needs
no GPU or TPU and no third-party packages: stdlib HTTP, a stdlib Redis
RESP client, and numpy only if you want arrays back (it is used when
installed, otherwise embeddings come back as ``array('f')`` plus shape).

Lookup order mirrors the Rust client: local in-process LRU -> Redis
directly (the key is computable from the prompt, no tokenizer needed) ->
encoder service HTTP (shared-cache check, encode on miss, inline return).
"""

from __future__ import annotations

import asyncio
import hashlib
import http.client
import json
import socket
import struct
import threading
import time
from array import array
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional, Sequence
from urllib.parse import urlparse

try:
    import numpy as _np
except ImportError:  # pragma: no cover - exercised only without numpy
    _np = None

#: Canonical shared endpoint. Path selects the encoder model:
#: /umt5-xxl (Wan/FastWan/Strobe), /t5-xxl (LTX), /qwen3-vl-32b (H3).
DEFAULT_ENDPOINT = "https://text-encoding.media.gia.sh"

MAGIC = b"EMB1"
VERSION = 1
HEADER = struct.Struct(">4sBBII")
_DTYPES = {1: "bf16", 2: "fp16", 3: "fp32"}


class EncoderError(RuntimeError):
    pass


# Ids before the {model}/{recipe}@vN convention (encoder_core::naming).
LEGACY_IDS = {
    "umt5-xxl@v1": "umt5-xxl/wan@v1",
    "t5-xxl@v1": "t5-v1.1-xxl/default@v1",
    "t5-11b@v1": "t5-11b/cosmos@v1",
    "t5-base@v1": "t5-base/stable-audio@v1",
    "gemma-4@v1": "gemma-4-12b/ltx2.5@v1",
    "gemma-3-12b@v1": "gemma-3-12b/ltx2@v1",
    "gemma-2-2b-sana@v1": "gemma-2-2b/sana@v1",
    "qwen3-vl-32b@v1": "qwen3-vl-32b/h3@v1",
    "qwen3-vl-8b-h3@v1": "qwen3-vl-8b/h3-recovered@v1",
    "qwen3-vl-4b-lingbot@v1": "qwen3-vl-4b/lingbot@v1",
    "qwen2.5-vl-7b-hunyuan15@v1": "qwen2.5-vl-7b/hunyuan1.5@v1",
    "qwen2.5-vl-7b-kandinsky5@v1": "qwen2.5-vl-7b/kandinsky5@v1",
    "qwen3-4b-zimage@v1": "qwen3-4b/z-image@v1",
    "qwen3-4b-flux2@v1": "qwen3-4b/flux2-klein@v1",
    "qwen3-8b-flux2@v1": "qwen3-8b/flux2-klein@v1",
    "mistral3-24b-flux2@v1": "mistral-small-3.1-24b/flux2-dev@v1",
    "byt5-small@v1": "byt5-small/default@v1",
    "byt5-small-glyph@v1": "byt5-small/glyph@v1",
    "clip-l@v1": "clip-vit-l-14/default@v1",
    "clip-l-pooled@v1": "clip-vit-l-14/pooled@v1",
    "clip-l-sd3@v1": "clip-vit-l-14/sd3@v1",
    "clip-g-sd3@v1": "clip-vit-bigg-14/sd3@v1",
    "openclip-h14@v1": "clip-vit-h-14-dfn5b/mmaudio@v1",
}


def canonical(encoder_id: str) -> str:
    """The current id for ``encoder_id`` (legacy ids, with or without their
    ``@version``, map to the id that replaced them)."""
    if encoder_id in LEGACY_IDS:
        return LEGACY_IDS[encoder_id]
    for old, new in LEGACY_IDS.items():
        if encoder_id == old.split("@")[0]:
            return new
    return encoder_id


def route(encoder_id: str, action: str) -> str:
    """``/v1/{model}/{recipe}@vN/{action}``: the encoder id is the path."""
    return f"/v1/{canonical(encoder_id)}/{action}"


def cache_key(encoder_id: str, tenant: str, prompt: str) -> str:
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return f"emb:{tenant}:{canonical(encoder_id)}:{digest}"


@dataclass
class Embedding:
    """One prompt embedding: ``tokens`` rows of ``dim`` float32, trimmed to
    the real token count unless ``pad_to`` was requested."""

    tokens: int
    dim: int
    data: object  # numpy float32 array [tokens, dim], or array('f') flat
    source: str = ""  # local | redis | hit | miss | coalesced

    @property
    def shape(self):
        return (self.tokens, self.dim)

    def to_numpy(self):
        if _np is None:
            raise EncoderError("numpy is not installed")
        if isinstance(self.data, _np.ndarray):
            return self.data
        return _np.frombuffer(self.data, dtype=_np.float32).reshape(self.tokens, self.dim).copy()


def unpack_embedding(blob: bytes):
    """Decode a wire/cache blob -> (tokens, dim, flat float32 data)."""
    if len(blob) < HEADER.size:
        raise EncoderError("embedding blob too short")
    magic, version, dtype_code, tokens, dim = HEADER.unpack_from(blob)
    if magic != MAGIC:
        raise EncoderError("bad embedding magic")
    if version != VERSION:
        raise EncoderError(f"unsupported embedding version {version}")
    dtype = _DTYPES.get(dtype_code)
    if dtype is None:
        raise EncoderError(f"unknown embedding dtype code {dtype_code}")
    payload = blob[HEADER.size:]
    n = tokens * dim
    if _np is not None:
        if dtype == "bf16":
            raw = _np.frombuffer(payload, dtype="<u2", count=n).astype(_np.uint32) << 16
            data = raw.view(_np.float32).reshape(tokens, dim).copy()
        elif dtype == "fp16":
            data = _np.frombuffer(payload, dtype="<f2", count=n).astype(_np.float32).reshape(tokens, dim)
        else:
            data = _np.frombuffer(payload, dtype="<f4", count=n).reshape(tokens, dim).copy()
        return tokens, dim, data
    # stdlib fallback
    if dtype == "fp32":
        data = array("f")
        data.frombytes(payload[: n * 4])
        if struct.pack("=f", 1.0) != struct.pack("<f", 1.0):
            data.byteswap()
        return tokens, dim, data
    if dtype == "bf16":
        bits = struct.unpack(f"<{n}H", payload[: n * 2])
        return tokens, dim, array("f", (struct.unpack("<f", struct.pack("<I", b << 16))[0] for b in bits))
    # fp16
    halves = struct.unpack(f"<{n}e", payload[: n * 2])
    return tokens, dim, array("f", halves)


def pack_embedding(tokens: int, dim: int, data, dtype: str = "bf16") -> bytes:
    """Encode flat/2-D float data into a wire blob (for tests and tools)."""
    if _np is not None and isinstance(data, _np.ndarray):
        flat = data.astype(_np.float32).ravel()
        if dtype == "bf16":
            bits = (flat.view(_np.uint32) >> 16).astype("<u2")
            payload = bits.tobytes()
        elif dtype == "fp16":
            payload = flat.astype("<f2").tobytes()
        else:
            payload = flat.astype("<f4").tobytes()
    else:
        flat = list(data)
        if dtype == "bf16":
            payload = b"".join(
                struct.pack("<H", struct.unpack("<I", struct.pack("<f", x))[0] >> 16) for x in flat
            )
        elif dtype == "fp16":
            payload = struct.pack(f"<{len(flat)}e", *flat)
        else:
            payload = struct.pack(f"<{len(flat)}f", *flat)
    code = {"bf16": 1, "fp16": 2, "fp32": 3}[dtype]
    return HEADER.pack(MAGIC, VERSION, code, tokens, dim) + payload


class _Redis:
    """Minimal binary-safe RESP client (GET/SET/PING), pooled."""

    def __init__(self, host: str, port: int = 6379, timeout: float = 5.0, pool_size: int = 8):
        self.host, self.port, self.timeout, self.pool_size = host, port, timeout, pool_size
        self._pool: list[socket.socket] = []
        self._lock = threading.Lock()

    def _acquire(self) -> socket.socket:
        with self._lock:
            if self._pool:
                return self._pool.pop()
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        sock.settimeout(self.timeout)
        return sock

    def _release(self, sock: socket.socket):
        with self._lock:
            if len(self._pool) < self.pool_size:
                self._pool.append(sock)
                return
        sock.close()

    def _cmd(self, *args: bytes):
        sock = self._acquire()
        try:
            out = [f"*{len(args)}\r\n".encode()]
            for a in args:
                out.append(f"${len(a)}\r\n".encode())
                out.append(a)
                out.append(b"\r\n")
            sock.sendall(b"".join(out))
            reply = self._read_reply(sock.makefile("rb"))
        except Exception:
            sock.close()
            raise
        self._release(sock)
        return reply

    def _read_reply(self, f):
        line = f.readline()
        if not line:
            raise EncoderError("redis connection closed")
        prefix, rest = line[:1], line[1:].strip()
        if prefix == b"+":
            return rest.decode()
        if prefix == b"-":
            raise EncoderError(f"redis error: {rest.decode(errors='replace')}")
        if prefix == b":":
            return int(rest)
        if prefix == b"$":
            n = int(rest)
            if n < 0:
                return None
            data = f.read(n + 2)
            return data[:n]
        if prefix == b"*":
            n = int(rest)
            if n < 0:
                return None
            return [self._read_reply(f) for _ in range(n)]
        raise EncoderError(f"bad RESP prefix {prefix!r}")

    def get(self, key: str) -> Optional[bytes]:
        return self._cmd(b"GET", key.encode())

    def set(self, key: str, value: bytes, ttl_s: int = 3600):
        self._cmd(b"SET", key.encode(), value, b"EX", str(max(1, ttl_s)).encode())

    def ping(self) -> bool:
        return self._cmd(b"PING") == "PONG"


class EmbeddingClient:
    """Sync client. Thread-safe.

    >>> client = EmbeddingClient("http://encoder-box:8790",
    ...                          redis_host="redis-host", auth_token=token)
    >>> client.prefetch(prompt)                       # at submission time
    >>> emb = client.get(prompt, pad_to=512)          # [512, 4096] float32
    >>> emb.data, emb.source
    """

    def __init__(
        self,
        encoder_url="http://127.0.0.1:8790",
        *,
        redis_host: Optional[str] = None,
        redis_port: int = 6379,
        auth_token: Optional[str] = None,
        encoder_id: str = "umt5-xxl/wan@v1",
        tenant: str = "default",
        timeout: float = 120.0,
        local_cache_bytes: int = 256 * 1024 * 1024,
        local_encoder=None,
        local_fallback: str = "on_error",
    ):
        """``local_encoder`` is an optional in-process encoder (e.g.
        ``local_jax.LocalJaxEncoder`` on a TPU host), or a zero-arg
        factory returning one. Pass a factory: it is invoked lazily,
        only if the endpoint actually fails. RULE: after a successful
        ``check_in`` the endpoint is healthy and the local encoder is
        NEVER constructed, downloaded, copied, or loaded in this
        process — endpoint errors propagate instead of falling back.
        ``local_fallback``: "on_error" (service first, local when it is
        unreachable or 5xx; only before/without a successful check-in),
        "prefer_local" (local before HTTP; explicit opt-out of the
        endpoint-first rule), or "never"."""
        # One URL, a comma-separated list, or a list of URLs. Multiple
        # endpoints = client-side load balancing across encoder replicas
        # (round-robin start, failover on connection error / 5xx), so
        # autoscaling needs no load balancer in front.
        if isinstance(encoder_url, (list, tuple)):
            urls = list(encoder_url)
        else:
            urls = [u.strip() for u in str(encoder_url).split(",") if u.strip()]
        self.endpoints = []
        for url in urls:
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise EncoderError(f"encoder_url must be http(s)://host[:port][/path], got {url!r}")
            default_port = 443 if parsed.scheme == "https" else 8790
            # Path prefix selects the encoder model, e.g.
            # https://text-encoding.media.gia.sh/umt5-xxl
            self.endpoints.append((parsed.scheme, parsed.hostname,
                                   parsed.port or default_port,
                                   parsed.path.rstrip("/")))
        if not self.endpoints:
            raise EncoderError("at least one encoder_url is required")
        _, self.host, self.port, _ = self.endpoints[0]
        self._endpoint_rr = 0
        self.auth_token = auth_token
        self.encoder_id = encoder_id
        self.tenant = tenant
        self.timeout = timeout
        self.redis = _Redis(redis_host, redis_port) if redis_host else None
        if local_fallback not in ("on_error", "prefer_local", "never"):
            raise EncoderError(f"bad local_fallback {local_fallback!r}")
        self._local_encoder_arg = local_encoder
        self._local_encoder_obj = None
        self.local_fallback = local_fallback
        self.endpoint_healthy = False
        self._local: "OrderedDict[str, bytes]" = OrderedDict()
        self._local_bytes = 0
        self._local_max = local_cache_bytes
        self._lock = threading.Lock()

    # -- local LRU -------------------------------------------------------
    def _local_get(self, key: str) -> Optional[bytes]:
        with self._lock:
            blob = self._local.get(key)
            if blob is not None:
                self._local.move_to_end(key)
            return blob

    def _local_set(self, key: str, blob: bytes):
        with self._lock:
            old = self._local.pop(key, None)
            if old is not None:
                self._local_bytes -= len(old)
            self._local[key] = blob
            self._local_bytes += len(blob)
            while self._local_bytes > self._local_max and self._local:
                _, evicted = self._local.popitem(last=False)
                self._local_bytes -= len(evicted)

    # -- HTTP ------------------------------------------------------------
    def _http(self, method: str, path: str, body: Optional[dict] = None):
        headers = {"Content-Type": "application/json"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        payload = json.dumps(body).encode() if body is not None else None
        with self._lock:
            start = self._endpoint_rr
            self._endpoint_rr += 1
        last_error = None
        for i in range(len(self.endpoints)):
            scheme, host, port, prefix = self.endpoints[(start + i) % len(self.endpoints)]
            conn_cls = (http.client.HTTPSConnection if scheme == "https"
                        else http.client.HTTPConnection)
            conn = conn_cls(host, port, timeout=self.timeout)
            try:
                conn.request(method, prefix + path, body=payload, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
                result = (resp.status,
                          {k.lower(): v for k, v in resp.getheaders()}, data)
                if resp.status < 500 or i == len(self.endpoints) - 1:
                    return result
                last_error = EncoderError(f"encoder {host}:{port} -> {resp.status}")
            except OSError as e:
                last_error = e
                if i == len(self.endpoints) - 1:
                    raise
            finally:
                conn.close()
        raise last_error  # pragma: no cover

    def check_in(self, client: str, encoder_id: Optional[str] = None) -> dict:
        """Opt-in handshake: verify the endpoint serves this client's
        encoder. On success the endpoint is the default encoding source
        (``use_by_default: true``); on failure raise, and the caller
        falls back to local/precomputed embeddings."""
        encoder_id = encoder_id or self.encoder_id
        status, _, data = self._http("POST", route(encoder_id, "checkin"), {
            "client": client,
            "encoder_id": canonical(encoder_id),
        })
        if status != 200:
            raise EncoderError(
                f"check-in failed {status}: {data.decode(errors='replace')}")
        result = json.loads(data)
        if result.get("use_by_default"):
            # Healthy endpoint: local encoder must not be downloaded,
            # copied, or loaded from here on.
            self.endpoint_healthy = True
        return result

    def encoders(self) -> list:
        status, _, data = self._http("GET", "/v1/encoders")
        if status != 200:
            raise EncoderError(f"encoders failed: {status}")
        return json.loads(data)["encoders"]

    def health(self) -> dict:
        status, _, data = self._http("GET", "/health")
        if status != 200:
            raise EncoderError(f"health check failed: {status}")
        return json.loads(data)

    def metrics(self) -> dict:
        status, _, data = self._http("GET", "/metrics")
        if status != 200:
            raise EncoderError(f"metrics failed: {status}")
        return json.loads(data)

    def prefetch(self, prompt: str, encoder_id: Optional[str] = None,
                 tenant: Optional[str] = None) -> dict:
        """Warm the shared cache without blocking; call at submission time."""
        encoder_id = encoder_id or self.encoder_id
        status, _, data = self._http("POST", route(encoder_id, "prefetch"), {
            "prompt": prompt,
            "encoder_id": canonical(encoder_id),
            "tenant": tenant or self.tenant,
        })
        if status not in (200, 202):
            raise EncoderError(f"prefetch failed {status}: {data.decode(errors='replace')}")
        return json.loads(data)

    def get(self, prompt: str, encoder_id: Optional[str] = None,
            tenant: Optional[str] = None, pad_to: Optional[int] = None) -> Embedding:
        encoder_id = encoder_id or self.encoder_id
        tenant = tenant or self.tenant
        key = cache_key(encoder_id, tenant, prompt)
        source = "local"
        blob = self._local_get(key)
        if blob is None and self.redis is not None:
            blob = self.redis.get(key)
            source = "redis"
        if blob is None and self._local_encoder_arg is not None \
                and self.local_fallback == "prefer_local" \
                and not self.endpoint_healthy:
            blob, source = self._encode_local(key, prompt), "local-jax"
        if blob is None:
            try:
                status, headers, data = self._http("POST", route(encoder_id, "encode"), {
                    "prompt": prompt, "encoder_id": canonical(encoder_id), "tenant": tenant,
                })
            except OSError:
                if not self._local_available():
                    raise
                status, headers, data = 503, {}, b""
            if status != 200:
                if status >= 500 and self._local_available():
                    blob, source = self._encode_local(key, prompt), "local-jax"
                else:
                    raise EncoderError(
                        f"encoder service {status}: {data.decode(errors='replace')}")
            else:
                blob, source = data, headers.get("x-cache", "miss")
        self._local_set(key, blob)
        tokens, dim, data = unpack_embedding(blob)
        if pad_to is not None and tokens < pad_to:
            if _np is not None and isinstance(data, _np.ndarray):
                padded = _np.zeros((pad_to, dim), dtype=_np.float32)
                padded[:tokens] = data
                data = padded
            else:
                data = data + array("f", bytes(4 * (pad_to - tokens) * dim))
            tokens = pad_to
        return Embedding(tokens=tokens, dim=dim, data=data, source=source)

    @property
    def local_encoder_loaded(self) -> bool:
        return self._local_encoder_obj is not None

    def _get_local_encoder(self):
        """Construct the local encoder on first actual need. Never
        called after a successful check-in (see class docstring)."""
        if self._local_encoder_obj is None:
            arg = self._local_encoder_arg
            self._local_encoder_obj = arg() if callable(arg) else arg
        return self._local_encoder_obj

    def _local_available(self) -> bool:
        return (self._local_encoder_arg is not None
                and self.local_fallback != "never"
                and not self.endpoint_healthy)

    def _encode_local(self, key: str, prompt: str) -> bytes:
        blob = self._get_local_encoder().encode_to_blob(prompt)
        if self.redis is not None:
            try:
                self.redis.set(key, blob)
            except Exception:
                pass  # write-through is best-effort; Redis is disposable
        return blob

    def get_batch(self, prompts: Sequence[str], encoder_id: Optional[str] = None,
                  tenant: Optional[str] = None, pad_to: Optional[int] = None,
                  max_workers: int = 16) -> list:
        """Fetch many prompts concurrently; the service micro-batches misses."""
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(
                lambda p: self.get(p, encoder_id, tenant, pad_to), prompts))


class AsyncEmbeddingClient:
    """Asyncio facade over EmbeddingClient (thread-backed; the service is
    the bottleneck, not the client)."""

    def __init__(self, *args, **kwargs):
        self._client = EmbeddingClient(*args, **kwargs)

    async def get(self, prompt: str, **kwargs) -> Embedding:
        return await asyncio.to_thread(self._client.get, prompt, **kwargs)

    async def get_batch(self, prompts: Sequence[str], **kwargs) -> list:
        return await asyncio.to_thread(self._client.get_batch, prompts, **kwargs)

    async def prefetch(self, prompt: str, **kwargs) -> dict:
        return await asyncio.to_thread(self._client.prefetch, prompt, **kwargs)

    async def check_in(self, client: str, **kwargs) -> dict:
        return await asyncio.to_thread(self._client.check_in, client, **kwargs)

    async def health(self) -> dict:
        return await asyncio.to_thread(self._client.health)

    async def metrics(self) -> dict:
        return await asyncio.to_thread(self._client.metrics)
