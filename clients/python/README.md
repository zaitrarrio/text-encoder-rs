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
    "http://encoder-box:8790",      # CUDA, TPU, CPU, or mock backend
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
encoder HTTP. Defaults: `encoder_id="umt5-xxl@v1"`, `tenant="default"`,
both overridable per client or per call.

Without numpy, `emb.data` is a flat `array('f')` and `emb.shape` gives
`(tokens, dim)`; `emb.to_numpy()` converts when numpy is present.

Tests: `python3 -m unittest discover -s clients/python/tests`
