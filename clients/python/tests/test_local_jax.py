import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from text_encoder_client import EmbeddingClient, cache_key, pack_embedding  # noqa: E402
from test_client import FakeRedis, FakeService, blob_for  # noqa: E402

try:
    import jax  # noqa: F401
    import numpy as np

    HAS_JAX = True
except ImportError:
    HAS_JAX = False

TINY = {
    "vocab_size": 128,
    "d_model": 64,
    "d_kv": 16,
    "num_heads": 4,
    "d_ff": 128,
    "num_layers": 2,
    "relative_attention_num_buckets": 32,
    "relative_attention_max_distance": 128,
    "layer_norm_epsilon": 1e-6,
}


def tiny_encoder():
    from text_encoder_client.local_jax import LocalJaxEncoder, _weight_names

    rng = np.random.default_rng(7)
    cfg = TINY
    shapes = {}
    names = _weight_names(cfg)
    shapes[names[0]] = (cfg["vocab_size"], cfg["d_model"])
    for layer in range(cfg["num_layers"]):
        p = f"encoder.block.{layer}"
        inner = cfg["num_heads"] * cfg["d_kv"]
        shapes[f"{p}.layer.0.SelfAttention.q.weight"] = (inner, cfg["d_model"])
        shapes[f"{p}.layer.0.SelfAttention.k.weight"] = (inner, cfg["d_model"])
        shapes[f"{p}.layer.0.SelfAttention.v.weight"] = (inner, cfg["d_model"])
        shapes[f"{p}.layer.0.SelfAttention.o.weight"] = (cfg["d_model"], inner)
        shapes[f"{p}.layer.0.SelfAttention.relative_attention_bias.weight"] = (
            cfg["relative_attention_num_buckets"], cfg["num_heads"])
        shapes[f"{p}.layer.0.layer_norm.weight"] = (cfg["d_model"],)
        shapes[f"{p}.layer.1.DenseReluDense.wi_0.weight"] = (cfg["d_ff"], cfg["d_model"])
        shapes[f"{p}.layer.1.DenseReluDense.wi_1.weight"] = (cfg["d_ff"], cfg["d_model"])
        shapes[f"{p}.layer.1.DenseReluDense.wo.weight"] = (cfg["d_model"], cfg["d_ff"])
        shapes[f"{p}.layer.1.layer_norm.weight"] = (cfg["d_model"],)
    shapes["encoder.final_layer_norm.weight"] = (cfg["d_model"],)
    tensors = {
        n: (rng.standard_normal(shapes[n]) * 0.1).astype(np.float32) for n in names
    }
    tokenize = lambda prompt: [1 + (sum(prompt.encode()) + i) % 100  # noqa: E731
                               for i in range(1 + len(prompt.split()))] + [1]
    return LocalJaxEncoder.from_parts(cfg, tensors, tokenize)


@unittest.skipUnless(HAS_JAX, "jax not installed")
class LocalJaxTest(unittest.TestCase):
    def test_shapes_determinism_padding_invariance(self):
        enc = tiny_encoder()
        self.assertIn(enc.device_kind, ("cpu", "gpu", "tpu"))
        a = enc.encode("a red fox")
        self.assertEqual(a.shape, (5, 64))
        self.assertEqual(a.source, "local-jax")
        b = enc.encode("a red fox")
        self.assertTrue(np.array_equal(a.data, b.data))
        # Batched with a longer prompt: padding must not change real rows.
        pair = enc.encode_batch(["a red fox", "one two three four five six"])
        self.assertLess(np.abs(pair[0].data - a.data).max(), 1e-4)
        padded = enc.encode("a red fox", pad_to=512)
        self.assertEqual(padded.shape, (512, 64))
        self.assertTrue(np.all(padded.data[5:] == 0))


class FakeLocal:
    """Stand-in local encoder: no JAX needed to test fallback wiring."""

    def __init__(self):
        self.calls = 0

    def encode_to_blob(self, prompt):
        self.calls += 1
        return blob_for(prompt)


class FallbackTest(unittest.TestCase):
    def test_on_error_when_service_down(self):
        redis = FakeRedis()
        local = FakeLocal()
        client = EmbeddingClient("http://127.0.0.1:9", redis_host="127.0.0.1",
                                 redis_port=redis.port, local_encoder=local)
        emb = client.get("offline prompt")
        self.assertEqual(emb.source, "local-jax")
        self.assertEqual(local.calls, 1)
        # Written through to Redis under the shared key.
        key = cache_key("umt5-xxl/wan@v1", "default", "offline prompt").encode()
        self.assertEqual(redis.store[key], blob_for("offline prompt"))
        # Second fetch: local LRU, no re-encode.
        self.assertEqual(client.get("offline prompt").source, "local")
        self.assertEqual(local.calls, 1)

    def test_prefer_local_skips_service(self):
        service = FakeService()
        try:
            local = FakeLocal()
            client = EmbeddingClient(service.url, local_encoder=local,
                                     local_fallback="prefer_local")
            self.assertEqual(client.get("local first").source, "local-jax")
            self.assertEqual(service.auth_seen, [])  # service never called
        finally:
            service.server.shutdown()

    def test_never_raises(self):
        client = EmbeddingClient("http://127.0.0.1:9", local_encoder=FakeLocal(),
                                 local_fallback="never", timeout=2)
        with self.assertRaises(OSError):
            client.get("no fallback")


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAS_JAX, "jax not installed")
class CheckpointLoadTest(unittest.TestCase):
    def test_loads_safetensors_and_tokenizer_dir(self):
        import json
        import tempfile

        try:
            from safetensors.numpy import save_file
            from tokenizers import Tokenizer, models, pre_tokenizers
        except ImportError:
            self.skipTest("safetensors/tokenizers not installed")
        from text_encoder_client.local_jax import LocalJaxEncoder, _weight_names

        rng = np.random.default_rng(3)
        cfg = TINY
        enc = tiny_encoder()  # shapes reference via a second build is wasteful;
        del enc               # rebuild tensors directly below
        shapes = {}
        names = _weight_names(cfg)
        inner = cfg["num_heads"] * cfg["d_kv"]
        shapes[names[0]] = (cfg["vocab_size"], cfg["d_model"])
        for layer in range(cfg["num_layers"]):
            p = f"encoder.block.{layer}"
            shapes[f"{p}.layer.0.SelfAttention.q.weight"] = (inner, cfg["d_model"])
            shapes[f"{p}.layer.0.SelfAttention.k.weight"] = (inner, cfg["d_model"])
            shapes[f"{p}.layer.0.SelfAttention.v.weight"] = (inner, cfg["d_model"])
            shapes[f"{p}.layer.0.SelfAttention.o.weight"] = (cfg["d_model"], inner)
            shapes[f"{p}.layer.0.SelfAttention.relative_attention_bias.weight"] = (
                cfg["relative_attention_num_buckets"], cfg["num_heads"])
            shapes[f"{p}.layer.0.layer_norm.weight"] = (cfg["d_model"],)
            shapes[f"{p}.layer.1.DenseReluDense.wi_0.weight"] = (cfg["d_ff"], cfg["d_model"])
            shapes[f"{p}.layer.1.DenseReluDense.wi_1.weight"] = (cfg["d_ff"], cfg["d_model"])
            shapes[f"{p}.layer.1.DenseReluDense.wo.weight"] = (cfg["d_model"], cfg["d_ff"])
            shapes[f"{p}.layer.1.layer_norm.weight"] = (cfg["d_model"],)
        shapes["encoder.final_layer_norm.weight"] = (cfg["d_model"],)
        tensors = {n: (rng.standard_normal(shapes[n]) * 0.1).astype(np.float32)
                   for n in names}
        with tempfile.TemporaryDirectory() as d:
            save_file(tensors, f"{d}/model.safetensors")
            with open(f"{d}/config.json", "w") as f:
                json.dump(cfg, f)
            vocab = {"[UNK]": 0, "</s>": 1, "a": 2, "red": 3, "fox": 4}
            tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
            tok.pre_tokenizer = pre_tokenizers.Whitespace()
            tok.save(f"{d}/tokenizer.json")
            local = LocalJaxEncoder(d)
            emb = local.encode("a red fox", pad_to=16)
            self.assertEqual(emb.shape, (16, 64))
            self.assertEqual(emb.source, "local-jax")
