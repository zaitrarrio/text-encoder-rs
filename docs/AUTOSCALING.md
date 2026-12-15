# Autoscaling the encoder service

The encoder is built to scale horizontally: replicas are stateless
(weights read-only, all shared state in Redis), requests are idempotent,
and a lost replica only costs a re-encode. Autoscaling is therefore
"run N replicas, route to any of them, grow/shrink N on queue depth."

## The scaling signal

Scale on **queue depth**, not CPU/GPU utilization. `/metrics` exposes:

- `queue_depth` — prompts waiting for the next micro-batch (the signal)
- `in_flight` — distinct prompts encoding/writing through
- `encoding` — 1 while a forward runs
- `avg_miss_ms`, `avg_batch_size`, `hit_rate` — capacity/latency context

One replica encodes one batch at a time. If `queue_depth` stays above
~1 batch (32) per replica, misses queue behind a full forward and
latency grows by one encode time per queued batch. Target:
`queue_depth / replicas <= 16` (half a batch), scale up fast, down slow.

Capacity math: `replicas ≈ unique_prompts_per_sec × encode_seconds /
batch_efficiency`. At 0.4 s/encode and batch ~8 effective, one replica
serves ~20 unique prompts/s; cache hits never touch the encoder, so
size for the *miss* rate (`requests × (1 - hit_rate)`), not total
traffic. Most fleets need 1–3 replicas; the second is for availability.

## Routing

No load balancer required: both clients accept multiple endpoints and
do round-robin + failover (connect error / 5xx → next replica).

```python
EmbeddingClient(["http://enc-1:8790", "http://enc-2:8790"], redis_host=...)
# or "http://enc-1:8790,http://enc-2:8790"
```
```rust
EmbeddingClient::new("http://enc-1:8790,http://enc-2:8790")?
```

Behind a real LB (k8s Service, RunPod proxy) a single URL works the
same. Single-flight is per-replica, so two replicas can encode the same
new prompt concurrently — harmless (deterministic, last write wins).

## Per platform

### Google Cloud Run (GPU) — simplest managed option

Cloud Run attaches one NVIDIA L4 (24 GB) or RTX PRO 6000 (96 GB) per
instance, autoscales on request concurrency, and can scale to zero —
no KEDA or node pool. Set `--concurrency 64` so an instance fills
micro-batches before Cloud Run adds another, `min-instances 1` to
avoid weight-load cold starts (~5 s instance start + 11 GB load),
`max-instances` to your GPU quota (default 3/region). Smallest L4
instance ≈ $1.05/hr without zonal redundancy; always-on loses to a
g2 VM, bursty wins. Deploy script + notes: `deploy/cloud-run/`.

### GKE Autopilot + Pod snapshots — deploy/gke/

The scale-to-zero target Cloud Run can't be: no snapshots there, so
cold instances reload 11 GB of weights. On GKE, snapshot one warm
L4 replica (CPU+GPU memory checkpointed to Cloud Storage under
gVisor), and KEDA-created replicas restore in seconds instead of
cold-starting. Idle base ≈ $0 (cluster fee covered by the free-tier
credit for one zonal Autopilot cluster; GPU nodes exist only while
replicas run). Workflow order matters: warm 1 replica → manual
snapshot trigger → confirm Ready → then scale. Re-snapshot after
image/weights/pod-spec changes. Full runbook: `deploy/gke/README.md`.

### Kubernetes (GPU nodes) — manifests in deploy/k8s/

`deployment.yaml` (1 GPU/replica, weights from a PVC or init-container
download via `MODEL_URL`), `service.yaml`, and `keda-scaledobject.yaml`
scaling 1→8 on average `queue_depth` scraped from `/metrics` via KEDA's
metrics-api scaler. Without KEDA, use an HPA on a custom metric from
prometheus-adapter with the same target. Scale-to-zero is possible with
KEDA but cold start = image pull + 11 GB weight load + CUDA init
(minutes); keep `minReplicaCount: 1` unless traffic is truly bursty
and prefetch covers the wake-up.

### RunPod

Pods don't autoscale; two options:
- **Fixed pool**: 2–3 pods behind the client endpoint list. Cheapest,
  simplest; encoder GPUs are small (24 GB) and one serves ~20 DiT
  workers, so a fixed pool is usually right.
- **Serverless**: RunPod Serverless scales workers on queue depth
  natively, but its request model is job-based, not a long-lived HTTP
  service with Redis write-through — adapting means a handler shim and
  accepting cold starts (weight load per worker). Only worth it for
  spiky, low-volume traffic.

### Vast.ai

No autoscaling primitive. Run a fixed pool via `deploy/vast/deploy.sh`
(one instance per replica, endpoint list in clients), or script
offer-search + create/destroy against `/metrics` queue depth from your
own controller. Treat instances as disposable: Redis holds the cache,
so churn is safe.

### GCP TPU

TPU VMs scale by adding VMs (queued resources / multiple v6e-1 nodes),
not by an autoscaler group with GPU-style metrics. Run one replica per
TPU VM behind the endpoint list; add VMs when sustained
`queue_depth / replicas > 16`. TPU capacity is quota-bound and
provisioning is slow, so keep headroom instead of reacting. The Python
local-JAX fallback also lets DiT workers on TPU hosts absorb overflow
locally (`local_fallback="on_error"`).

### Docker Compose (single host)

`docker compose up --scale encoder=3` with a port range, or one encoder
per GPU via `CUDA_VISIBLE_DEVICES`. Fine for dev/small fleets.

## Redis

One Redis serves a large fleet (hits are ~200 KB reads; 1k hits/s ≈
200 MB/s — watch bandwidth before CPU). Use `allkeys-lru`, no
persistence, generous `maxmemory` (10k trimmed embeddings ≈ 6 GB).
Cluster only when bandwidth-bound; the cache is disposable, so Redis
HA matters less than encoder replicas — a Redis outage degrades to
encode-on-every-request, not downtime (clients fall through to HTTP,
and the Python client can fall back to local JAX).

## Scale-down safety

Replicas hold no state: terminate any time. In-flight requests on a
killed replica fail over at the client (next endpoint) or re-encode.
Set a short drain (stop routing, wait one encode time) if you want
zero failed requests; not required for correctness.
