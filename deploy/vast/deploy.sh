#!/bin/bash
# Deploy the CUDA encoder image on Vast.ai.
#
# Required env:  AUTH_TOKEN     long random secret (the mapped port is on a
#                               public IP; never run unauthenticated)
# Optional env:  OFFER_ID       offer id from search; unset = search only
#                CONFIRM_CREATE=1  actually create (default: search + print)
#                MODEL_URL      tarball URL for weights
#                REDIS_HOST     reachable Redis; unset = CACHE=memory
#                REDIS_PORT     default 6379
#                IMAGE          default ghcr.io/zaitrarrio/text-encoder-rs:cuda-sm89
#                DISK_GB        default 40 (image + ~11 GB weights)
#                MIN_GPU_RAM_GB default 24
#                MIN_RELIABILITY default 0.98
#                MIN_CUDA       default 12.0
#
# Requires the vastai CLI (pip install vastai) with your API key set
# (vastai set api-key <key>). Search-query field names occasionally change;
# if a search errors, check `vastai search offers --help`.
set -eu

IMAGE="${IMAGE:-ghcr.io/zaitrarrio/text-encoder-rs:cuda-sm89}"
DISK_GB="${DISK_GB:-40}"
REDIS_PORT="${REDIS_PORT:-6379}"
MIN_GPU_RAM_GB="${MIN_GPU_RAM_GB:-24}"
MIN_RELIABILITY="${MIN_RELIABILITY:-0.98}"
MIN_CUDA="${MIN_CUDA:-12.0}"

if [ -z "${AUTH_TOKEN:-}" ]; then
    echo "error: AUTH_TOKEN is not set. Refusing to deploy an unauthenticated" >&2
    echo "encoder on a public Vast IP. Generate one, e.g.:" >&2
    echo "  export AUTH_TOKEN=\$(openssl rand -hex 32)" >&2
    exit 1
fi

if ! command -v vastai >/dev/null 2>&1; then
    echo "error: vastai CLI not found. Install with: pip install vastai" >&2
    echo "then set your key: vastai set api-key <key>" >&2
    exit 1
fi

if [ -n "${REDIS_HOST:-}" ]; then
    CACHE_MODE="redis"
else
    CACHE_MODE="memory"
    echo "note: REDIS_HOST unset -> CACHE=memory. Run Redis near your DiT"
    echo "      workers (managed or your own box), not on this marketplace"
    echo "      host; co-locate only for single-box dev."
fi

echo "searching offers: gpu_ram>=${MIN_GPU_RAM_GB}GB reliability>=${MIN_RELIABILITY} cuda>=${MIN_CUDA}, cheapest first"
vastai search offers \
    "gpu_ram>=${MIN_GPU_RAM_GB} reliability>=${MIN_RELIABILITY} cuda_vers>=${MIN_CUDA} rentable=true" \
    -o "dph+"

if [ -z "${OFFER_ID:-}" ] || [ "${CONFIRM_CREATE:-0}" != "1" ]; then
    cat <<EOF

Search only (no instance created). To create:
  OFFER_ID=<id from the search above> CONFIRM_CREATE=1 $0

Pick a host with high reliability and bandwidth: first boot pulls the
image plus ~11 GB of weights, and a flaky host means re-downloading on a
new instance. Marketplace hosts can disappear; the encoder is stateless
apart from the cache, so treat the instance as replaceable.
EOF
    exit 0
fi

# Docker options string: port mapping + environment. AUTH_TOKEN is visible
# in the instance config on Vast; that is inherent to passing env this way.
DOCKER_OPTS="-p 8790:8790"
DOCKER_OPTS="$DOCKER_OPTS -e BACKEND=candle -e DEVICE=cuda -e DTYPE=bf16"
DOCKER_OPTS="$DOCKER_OPTS -e MODEL_DIR=/models -e MODEL_URL=${MODEL_URL:-}"
DOCKER_OPTS="$DOCKER_OPTS -e ENCODER_ID=umt5-xxl@v1"
DOCKER_OPTS="$DOCKER_OPTS -e CACHE=$CACHE_MODE -e REDIS_HOST=${REDIS_HOST:-} -e REDIS_PORT=$REDIS_PORT"
DOCKER_OPTS="$DOCKER_OPTS -e AUTH_TOKEN=$AUTH_TOKEN -e PORT=8790"

echo "creating instance from offer $OFFER_ID (image $IMAGE, disk ${DISK_GB}GB)"
vastai create instance "$OFFER_ID" \
    --image "$IMAGE" \
    --disk "$DISK_GB" \
    --env "$DOCKER_OPTS" \
    --onstart-cmd "echo text-encoder starting; weights download + model load can take minutes"

cat <<'EOF'

Instance requested. Find its public IP and mapped port for 8790:
  vastai show instances
  vastai show instance <instance-id>     # look for public_ipaddr + ports
  # or in the Vast console: Instances -> your instance -> IP & Port Info

Then verify (first boot = image pull + ~11 GB weight download + load):
  curl -s http://<public-ip>:<mapped-port>/health
  curl -s -H "Authorization: Bearer $AUTH_TOKEN" \
    http://<public-ip>:<mapped-port>/metrics

Destroy when done (billing runs until you do):
  vastai destroy instance <instance-id>
EOF
