# Cloud Run (GPU) deployment

Cloud Run attaches one GPU per instance — NVIDIA L4 (24 GB, fits
UMT5-XXL bf16 with room to spare) or RTX PRO 6000 Blackwell (96 GB) —
scales instances on request concurrency, and can scale to zero. For
this service it is the simplest managed autoscaling target: no KEDA,
no node pool, per-second instance billing.

Facts that shape the deploy (verify current pricing/regions in Google
Cloud docs before committing):

- L4 needs ≥ 4 vCPU / 16 GiB and instance-based billing
  (`--no-cpu-throttling`); billed for the instance's whole life,
  including up to ~10 idle minutes before scale-down.
- Smallest L4 instance ≈ $1.05/hr all-in without zonal redundancy
  (us-central1 list); always-on ≈ $764/mo vs ~$568/mo for an equivalent
  g2-standard-4 VM — Cloud Run wins when utilization is bursty or
  below ~18 h/day, and at `MIN_INSTANCES=0` idle costs nothing.
- L4 regions: us-central1, us-east4, europe-west1, europe-west4,
  asia-southeast1. Default quota 3 GPUs/region, more on request.
- Cold start: instance starts in ~5 s, then weight load dominates
  (11 GB from MODEL_URL). Keep `MIN_INSTANCES=1` for latency-sensitive
  traffic; prefetch hides wake-up for queued DiT jobs.

## Deploy

```bash
# Build + push the CUDA image (Artifact Registry example)
gcloud builds submit --tag us-central1-docker.pkg.dev/$PROJECT/enc/encoder:cuda \
  --config - <<'EOF'
steps:
  - name: gcr.io/cloud-builders/docker
    args: [build, -f, Dockerfile.cuda, -t, us-central1-docker.pkg.dev/$PROJECT/enc/encoder:cuda, .]
images: [us-central1-docker.pkg.dev/$PROJECT/enc/encoder:cuda]
EOF

PROJECT=my-project \
IMAGE=us-central1-docker.pkg.dev/my-project/enc/encoder:cuda \
AUTH_TOKEN=... \
MODEL_URL=https://storage.googleapis.com/my-bucket/umt5-xxl.tar.gz \
REDIS_HOST=10.0.0.3 \
./deploy/cloud-run/deploy.sh
```

Weights: `MODEL_URL` tarball (downloaded by the entrypoint on cold
start), a GCS volume mount at `/models`, or baked into the image
(slowest cold start, simplest). Redis: Memorystore on the same VPC
(needs a VPC connector / Direct VPC egress) or Upstash over TLS —
note the built-in Redis client is plaintext RESP, so keep it on a
private network. Without Redis each instance uses its memory cache;
correct, but replicas don't share hits.

Clients use the service URL as a single endpoint; Cloud Run balances
across instances. See docs/AUTOSCALING.md for the general model.

No memory/GPU snapshots on Cloud Run: every cold instance re-runs
startup + weight load. Google's snapshot feature is GKE Pod snapshots
(CPU+GPU memory checkpoint/restore, GA Sep 2026) — if scale-from-zero
latency matters more than managed simplicity, run the k8s manifests
on GKE with Pod snapshots instead. On Cloud Run, mitigate with
MIN_INSTANCES=1, weights on a GCS volume mount in-region, and client
prefetch.

STATUS: script written from Google's documented flags, not yet run
against a live GCP project.
