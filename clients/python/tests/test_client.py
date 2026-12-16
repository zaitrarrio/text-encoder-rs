import asyncio
import hashlib
import json
import socket
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from text_encoder_client import (  # noqa: E402
    AsyncEmbeddingClient,
    EmbeddingClient,
    EncoderError,
    cache_key,
    pack_embedding,
    unpack_embedding,
)

try:
    import numpy as np
except ImportError:
    np = None


def blob_for(prompt: str, tokens: int = 5, dim: int = 8) -> bytes:
    seed = int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16)
    data = [((seed + i) % 97) / 50.0 - 1.0 for i in range(tokens * dim)]
    return pack_embedding(tokens, dim, data)


class FakeService:
    def __init__(self):
        self.cache = {}
        self.auth_seen = []
        self.paths = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = json.dumps(
                    {"status": "ok", "backend": "tpu", "encoders": ["umt5-xxl/wan@v1"]}
                    if self.path == "/health" else {"hits": 1}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                outer.auth_seen.append(self.headers.get("Authorization"))
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                key = cache_key(req.get("encoder_id", "umt5-xxl/wan@v1"),
                                req.get("tenant", "default"), req["prompt"])
                outer.paths.append(self.path)
                if self.path.endswith("/prefetch"):
                    outer.cache[key] = blob_for(req["prompt"])
                    body = json.dumps({"key": key, "status": "queued"}).encode()
                    self.send_response(202)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if key in outer.cache:
                    blob, source = outer.cache[key], "hit"
                else:
                    blob = blob_for(req["prompt"])
                    outer.cache[key] = blob
                    source = "miss"
                self.send_response(200)
                self.send_header("X-Cache", source)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"


class FakeRedis:
    def __init__(self):
        self.store = {}
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        f = conn.makefile("rb")
        while True:
            line = f.readline()
            if not line:
                return
            n = int(line[1:])
            parts = []
            for _ in range(n):
                ln = int(f.readline()[1:])
                parts.append(f.read(ln + 2)[:ln])
            name = parts[0].decode().upper()
            if name == "PING":
                conn.sendall(b"+PONG\r\n")
            elif name == "GET":
                v = self.store.get(parts[1])
                conn.sendall(b"$-1\r\n" if v is None else b"$%d\r\n%s\r\n" % (len(v), v))
            elif name == "SET":
                self.store[parts[1]] = parts[2]
                conn.sendall(b"+OK\r\n")


class FormatTest(unittest.TestCase):
    def test_roundtrip_and_key(self):
        blob = blob_for("hello", tokens=4, dim=16)
        tokens, dim, data = unpack_embedding(blob)
        self.assertEqual((tokens, dim), (4, 16))
        self.assertEqual(
            cache_key("umt5-xxl/wan@v1", "default", "hello"),
            "emb:default:umt5-xxl/wan@v1:" + hashlib.sha256(b"hello").hexdigest(),
        )
        with self.assertRaises(EncoderError):
            unpack_embedding(b"NOPE" + b"\x00" * 32)


class ClientTest(unittest.TestCase):
    def setUp(self):
        self.service = FakeService()

    def tearDown(self):
        self.service.server.shutdown()

    def test_miss_local_hit_and_pad(self):
        client = EmbeddingClient(self.service.url, auth_token="sekret")
        emb = client.get("a red fox", pad_to=512)
        self.assertEqual(emb.source, "miss")
        self.assertEqual(emb.shape, (512, 8))
        if np is not None:
            self.assertTrue(np.all(emb.data[5:] == 0))
        again = client.get("a red fox", pad_to=512)
        self.assertEqual(again.source, "local")
        self.assertIn("Bearer sekret", self.service.auth_seen)

    def test_shared_hit_and_prefetch(self):
        c1 = EmbeddingClient(self.service.url)
        out = c1.prefetch("warm me")
        self.assertEqual(out["status"], "queued")
        c2 = EmbeddingClient(self.service.url)
        self.assertEqual(c2.get("warm me").source, "hit")
        self.assertEqual(c2.health()["backend"], "tpu")

    def test_redis_direct(self):
        redis = FakeRedis()
        key = cache_key("umt5-xxl/wan@v1", "default", "from redis")
        redis.store[key.encode()] = blob_for("from redis")
        client = EmbeddingClient(self.service.url, redis_host="127.0.0.1",
                                 redis_port=redis.port)
        emb = client.get("from redis")
        self.assertEqual(emb.source, "redis")
        self.assertEqual(emb.shape, (5, 8))

    def test_batch_and_async(self):
        client = EmbeddingClient(self.service.url)
        embs = client.get_batch(["one prompt", "two prompt", "one prompt"])
        self.assertEqual(len(embs), 3)
        aclient = AsyncEmbeddingClient(self.service.url)
        emb = asyncio.run(aclient.get("async prompt"))
        self.assertEqual(emb.dim, 8)


if __name__ == "__main__":
    unittest.main()


class MultiEndpointTest(unittest.TestCase):
    def test_failover_and_round_robin(self):
        service = FakeService()
        try:
            client = EmbeddingClient(
                ["http://127.0.0.1:9", service.url])  # first endpoint dead
            emb = client.get("failover prompt")
            self.assertIn(emb.source, ("miss", "hit"))
            client2 = EmbeddingClient(f"http://127.0.0.1:9,{service.url}")
            self.assertEqual(client2.get("failover prompt").source, "hit")
        finally:
            service.server.shutdown()


class HealthyEndpointSkipsLocalTest(unittest.TestCase):
    def test_factory_never_called_after_check_in(self):
        calls = []

        def factory():
            calls.append(1)
            raise AssertionError("local encoder must not be constructed")

        client = EmbeddingClient("http://127.0.0.1:8790/umt5-xxl",
                                 local_encoder=factory)
        client._http = lambda *a, **k: (200, {}, b'{"use_by_default": true}')
        client.check_in("fastwan")
        self.assertTrue(client.endpoint_healthy)
        # Endpoint dies after check-in: error propagates, local stays unloaded.
        def dead(*a, **k):
            raise OSError("connection refused")
        client._http = dead
        with self.assertRaises(OSError):
            client.get("a red fox")
        self.assertEqual(calls, [])
        self.assertFalse(client.local_encoder_loaded)


def test_requests_go_to_the_encoder_path_and_legacy_ids_map_to_current_ones():
    from text_encoder_client.client import canonical, route
    svc = FakeService()
    client = EmbeddingClient(svc.url, encoder_id="umt5-xxl@v1")
    client.get("a fox in the snow")
    client.prefetch("a heron", encoder_id="clip-g-sd3")
    assert svc.paths == ["/v1/umt5-xxl/wan@v1/encode", "/v1/clip-vit-bigg-14/sd3@v1/prefetch"]
    assert canonical("umt5-xxl/wan@v1") == "umt5-xxl/wan@v1"
    assert route("gemma-4@v1", "encode") == "/v1/gemma-4-12b/ltx2.5@v1/encode"
    assert cache_key("umt5-xxl@v1", "t", "p") == cache_key("umt5-xxl/wan@v1", "t", "p")


def test_legacy_table_matches_the_rust_one():
    import os, re
    from text_encoder_client.client import LEGACY_IDS
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, "../../../crates/encoder-core/src/naming.rs")).read()
    src = src[src.index("pub const LEGACY"):src.index("];", src.index("pub const LEGACY"))]
    pairs = re.findall(r'\(\s*"([^"]+)",\s*"([^"]+)",?\s*\)', src)
    assert len(pairs) == 23
    assert LEGACY_IDS == {old: new for new, old in pairs}
