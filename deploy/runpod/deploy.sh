#!/bin/bash
# Deploy the CUDA encoder image on RunPod.
#
# Required env:  AUTH_TOKEN          (long random secret; the RunPod HTTP
#                                     proxy URL is public, never run open)
# Optional env:  MODEL_URL           tarball URL for weights (or mount a
#                                     network volume at /models instead)
#                REDIS_HOST          reachable Redis; unset = CACHE=memory
#                REDIS_PORT          default 6379
#                GPU_TYPE            e.g. "NVIDIA GeForce RTX 4090"
#                IMAGE               default ghcr.io/zaitrarrio/text-encoder-rs:cuda-sm89
#                CONFIRM_CREATE=1    actually run runpodctl create (default:
#                                     print the steps and stop)
#
# Note: RunPod is migrating from the legacy API/runpodctl surface to a REST
# v2 API, and runpodctl flags have changed across versions. This script
# therefore verifies your account with runpodctl when present, prints the
# exact console path, and only attempts a CLI create when you explicitly
# opt in after checking `runpodctl create pod --help` on your version.
set -eu

IMAGE="${IMAGE:-ghcr.io/zaitrarrio/text-encoder-rs:cuda-sm89}"
GPU_TYPE="${GPU_TYPE:-NVIDIA GeForce RTX 4090}"
REDIS_PORT="${REDIS_PORT:-6379}"

if [ -z "${AUTH_TOKEN:-}" ]; then
    echo "error: AUTH_TOKEN is not set. Refusing to deploy an unauthenticated" >&2
    echo "encoder behind a public RunPod proxy URL. Generate one, e.g.:" >&2
    echo "  export AUTH_TOKEN=\$(openssl rand -hex 32)" >&2
    exit 1
fi

if [ -n "${REDIS_HOST:-}" ]; then
    CACHE_MODE="redis"
else
    CACHE_MODE="memory"
    echo "note: REDIS_HOST unset -> CACHE=memory (cache dies with the pod;"
    echo "      fine for a single pod, use shared Redis for a fleet)"
fi

echo "image:      $IMAGE"
echo "gpu:        $GPU_TYPE (any 24 GB card works: 4090 / 3090 / L4)"
echo "cache:      $CACHE_MODE${REDIS_HOST:+ @ $REDIS_HOST:$REDIS_PORT}"
echo "weights:    ${MODEL_URL:-<mount a network volume at /models>}"
echo "auth token: set (redacted)"
echo

if command -v runpodctl >/dev/null 2>&1; then
    echo "runpodctl found: $(command -v runpodctl)"
    echo "account check (runpodctl me):"
    runpodctl me || echo "  (could not verify; run 'runpodctl config' to set your API key)"
    echo
else
    echo "runpodctl not found; use the console steps below."
    echo
fi

cat <<EOF
Console deploy (exact steps):
  1. RunPod console -> Pods -> Deploy -> select a 24 GB GPU (RTX 4090 /
     RTX 3090 / L4) in a region near your DiT workers.
  2. Edit template / container image: $IMAGE
     (or import deploy/runpod/template.json under Templates first, then
     deploy from it; verify field names if the importer complains, the
     API surface is mid-migration to REST v2.)
  3. Container disk: 40 GB (image + ~11 GB weights). Optionally attach a
     network volume mounted at /models to skip re-downloading weights.
  4. Expose HTTP port: 8790
  5. Environment variables:
       BACKEND=candle  DEVICE=cuda  DTYPE=bf16  MODEL_DIR=/models
       MODEL_URL=<tarball url, if no volume>  ENCODER_ID=umt5-xxl@v1
       CACHE=$CACHE_MODE  REDIS_HOST=${REDIS_HOST:-}  REDIS_PORT=$REDIS_PORT
       AUTH_TOKEN=<your secret>  PORT=8790
  6. Deploy, wait for the pod to run, then:
       curl -s https://<pod-id>-8790.proxy.runpod.net/health
       curl -s -H "Authorization: Bearer \$AUTH_TOKEN" \\
         https://<pod-id>-8790.proxy.runpod.net/metrics
EOF

if [ "${CONFIRM_CREATE:-0}" = "1" ]; then
    if ! command -v runpodctl >/dev/null 2>&1; then
        echo "error: CONFIRM_CREATE=1 but runpodctl is not installed" >&2
        exit 1
    fi
    echo
    echo "CONFIRM_CREATE=1: attempting runpodctl create."
    echo "WARNING: flag names vary by runpodctl version; if this errors,"
    echo "check 'runpodctl create pod --help' and use the console steps."
    # AUTH_TOKEN travels via --env, visible in the local process list for
    # the duration of the call. Prefer the console if that matters.
    runpodctl create pod \
        --name text-encoder-rs \
        --imageName "$IMAGE" \
        --gpuType "$GPU_TYPE" \
        --containerDiskSize 40 \
        --ports "8790/http" \
        --env "BACKEND=candle" \
        --env "DEVICE=cuda" \
        --env "DTYPE=bf16" \
        --env "MODEL_DIR=/models" \
        --env "MODEL_URL=${MODEL_URL:-}" \
        --env "CACHE=$CACHE_MODE" \
        --env "REDIS_HOST=${REDIS_HOST:-}" \
        --env "REDIS_PORT=$REDIS_PORT" \
        --env "AUTH_TOKEN=$AUTH_TOKEN" \
        --env "PORT=8790"
    echo "created; find the pod id with: runpodctl get pod"
    echo "health: curl -s https://<pod-id>-8790.proxy.runpod.net/health"
fi
