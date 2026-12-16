# text-encoder-client (Python)

Client for the [text-encoder service](../../README.md). Connects to a
running encoder regardless of its backend — NVIDIA CUDA on RunPod/Vast,
GCP TPU via PJRT, CPU, or mock. **The client needs no GPU or TPU locally**
and has zero required dependencies (stdlib HTTP + a stdlib Redis client);
numpy is used for arrays when installed.

```bash
pip install ./clients/python            # or: pip install "text-encoder-client[numpy]"
```

```python
from text_encoder_client import EmbeddingClient

client = EmbeddingClient(
    "http://encoder-box:8790",      # or ["http://enc-1:8790", "http://enc-2:8790"]
                                    # for replica round-robin + failover
    redis_host="redis-host",        # optional: direct shared-cache reads
    auth_token="...",               # if the service sets AUTH_TOKEN
)

client.prefetch(prompt)                     # at submission, hides latency
emb = client.get(prompt, pad_to=512)        # Embedding [512, 4096] float32
emb.data                                    # numpy array (or array('f'))
emb.source                                  # local | redis | hit | miss | coalesced

embs = client.get_batch(prompts, pad_to=512)  # concurrent; service micro-batches
client.health()                               # {'backend': 'tpu', ...}
```

Async variant with the same surface:

```python
from text_encoder_client import AsyncEmbeddingClient

client = AsyncEmbeddingClient("http://encoder-box:8790")
emb = await client.get(prompt, pad_to=512)
```

Lookup order mirrors the Rust client: local in-process LRU → Redis
directly (key is computable from the prompt, no tokenizer needed) →
encoder HTTP. Defaults: `encoder_id="umt5-xxl/wan@v1"`, `tenant="default"`,
both overridable per client or per call.

Without numpy, `emb.data` is a flat `array('f')` and `emb.shape` gives
`(tokens, dim)`; `emb.to_numpy()` converts when numpy is present.

## Local JAX/TPU fallback

On a TPU host (or any JAX host), the client can encode in-process —
same UMT5 math and cache keys as the service, so results write through
to the shared Redis cache:

```bash
pip install "text-encoder-client[tpu]"   # TPU VM; plain `jax` on CPU/GPU
```

```python
from text_encoder_client import EmbeddingClient
from text_encoder_client.local_jax import LocalJaxEncoder

local = LocalJaxEncoder("/models/umt5-xxl")  # HF dir: *.safetensors + tokenizer.json
client = EmbeddingClient("http://encoder-box:8790", redis_host="redis-host",
                         local_encoder=local)                    # fallback on error
client = EmbeddingClient(..., local_encoder=local,
                         local_fallback="prefer_local")          # local before HTTP
emb = local.encode(prompt, pad_to=512)       # standalone, source="local-jax"
```

`local_fallback="on_error"` (default) uses the service first and encodes
locally when it is unreachable or returns 5xx; `"never"` disables the
fallback. Seq/batch are bucketed (16…512 / 1…32) so JIT compilations
stay bounded. Forward verified on CPU JAX with a tiny config; real
UMT5-XXL on TPU still needs the parity gate vs the cudarc backend.

Tests: `python3 -m unittest discover -s clients/python/tests`
(JAX tests skip when jax is not installed)
