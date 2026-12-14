#!/usr/bin/env bash
# Deploy the encoder to Google Cloud Run with an NVIDIA L4 GPU.
# Cloud Run autoscaling replaces the KEDA/HPA machinery: instances scale
# on request concurrency, scale to zero if MIN_INSTANCES=0.
#
# Required env:
#   PROJECT       GCP project id
#   IMAGE         pushed CUDA image, e.g. us-central1-docker.pkg.dev/PROJECT/enc/encoder:cuda
#   AUTH_TOKEN    bearer token clients must present
#   MODEL_URL     https URL of a tarball containing umt5-xxl/ weights
#                 (entrypoint downloads it on cold start), OR set
#                 MODEL_DIR to a path baked into the image / GCS volume
# Optional env:
#   REGION        default us-central1 (L4 regions: us-central1, us-east4,
#                 europe-west1, europe-west4, asia-southeast1)
#   SERVICE       default text-encoder
#   MIN_INSTANCES default 1 (0 = scale to zero; cold start = weight load)
#   MAX_INSTANCES default 8
#   CONCURRENCY   default 64 (encoder micro-batches internally; high
#                 concurrency lets one instance fill batches before
#                 Cloud Run adds another)
#   REDIS_HOST    Memorystore/Upstash host; unset = per-instance memory
#                 cache only (works, but no shared cache across replicas)
set -euo pipefail

: "${PROJECT:?set PROJECT}"
: "${IMAGE:?set IMAGE}"
: "${AUTH_TOKEN:?set AUTH_TOKEN}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-text-encoder}"
MIN_INSTANCES="${MIN_INSTANCES:-1}"
MAX_INSTANCES="${MAX_INSTANCES:-8}"
CONCURRENCY="${CONCURRENCY:-64}"

ENV_VARS="BACKEND=candle,DEVICE=cuda,MODEL_DIR=${MODEL_DIR:-/models/umt5-xxl},AUTH_TOKEN=${AUTH_TOKEN}"
if [ -n "${MODEL_URL:-}" ]; then
  ENV_VARS="${ENV_VARS},MODEL_URL=${MODEL_URL}"
fi
if [ -n "${REDIS_HOST:-}" ]; then
  ENV_VARS="${ENV_VARS},CACHE=redis,REDIS_HOST=${REDIS_HOST},REDIS_PORT=${REDIS_PORT:-6379}"
fi

# L4 requires >= 4 vCPU / 16 GiB and instance-based billing
# (--no-cpu-throttling). --no-gpu-zonal-redundancy roughly halves the GPU
# price; drop it if you need the 99.95% SLA.
gcloud run deploy "${SERVICE}" \
  --project "${PROJECT}" \
  --region "${REGION}" \
  --image "${IMAGE}" \
  --gpu 1 \
  --gpu-type nvidia-l4 \
  --no-cpu-throttling \
  --no-gpu-zonal-redundancy \
  --cpu 4 \
  --memory 16Gi \
  --port 8790 \
  --concurrency "${CONCURRENCY}" \
  --min-instances "${MIN_INSTANCES}" \
  --max-instances "${MAX_INSTANCES}" \
  --timeout 300 \
  --set-env-vars "${ENV_VARS}" \
  --allow-unauthenticated
# --allow-unauthenticated: the service enforces AUTH_TOKEN itself.
# Prefer IAM (--no-allow-unauthenticated) if all clients can mint
# Google identity tokens; DiT workers usually cannot.

echo "Deployed. Clients point at the service URL above;"
echo "health: curl <url>/health"
