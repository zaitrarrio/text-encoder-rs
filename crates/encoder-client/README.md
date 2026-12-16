# encoder-client (Rust)

DiT-worker client for the [text-encoder service](../../README.md).
Connects to a running encoder regardless of backend — NVIDIA CUDA on
RunPod/Vast, GCP TPU via PJRT, CPU, or mock. No accelerator needed locally,
no async runtime, std-only on top of `encoder-core`.

```toml
[dependencies]
encoder-client = { git = "https://github.com/zaitrarrio/text-encoder-rs" }
```

```rust
use encoder_client::{redis_cache, EmbeddingClient};

let client = EmbeddingClient::new("http://enc-1:8790,http://enc-2:8790")? // replicas: round-robin + failover
    .with_redis(redis_cache("redis-host", 6379))   // optional direct cache reads
    .with_auth_token(token);                       // if AUTH_TOKEN is set

client.prefetch(prompt, "umt5-xxl/wan@v1", "default")?;        // at submission
let (emb, source) = client.get(prompt, "umt5-xxl/wan@v1", "default", Some(512))?;
// emb: [512, 4096] f32, rows past the prompt zeroed; source: local|redis|hit|miss|coalesced
let batch = client.get_batch(&prompts, "umt5-xxl/wan@v1", "default", Some(512))?;
println!("{}", client.health()?);   // includes service backend, e.g. "tpu"
```

Lookup order: local in-process LRU → Redis directly (key computable from
the prompt, no tokenizer) → encoder HTTP. Example:
`cargo run --release -p encoder-client --example basic`.

Python equivalent: [`clients/python`](../../clients/python/README.md).
