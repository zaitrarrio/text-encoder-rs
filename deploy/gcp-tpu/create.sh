#!/bin/bash
# Create a GCP TPU VM running the encoder service (BACKEND=tpu).
#
# Required env:  AUTH_TOKEN          long random secret (8790 must never be
#                                     public and unauthenticated)
# Optional env:  NAME                default text-encoder-tpu
#                ZONE                default us-central2-b (v6e)
#                ACCELERATOR_TYPE    default v6e-1
#                                     (alternative: v5litepod-1 in us-west4-a)
#                RUNTIME_VERSION     default tpu-ubuntu2204-base
#                SPOT=1              request a Spot TPU (cheaper, preemptible)
#                FLEX_START=1        flex-start queued provisioning if your
#                                     project/zone supports it
#                MODEL_URL           tarball URL for TPU artifacts
#                REDIS_HOST          reachable Redis; unset = CACHE=memory
#                REDIS_PORT          default 6379
#                IMAGE               default ghcr.io/zaitrarrio/text-encoder-rs:tpu
#                CONFIRM_CREATE=1    actually create (default: print + stop)
#
# Quota: TPU quota is per-zone and per-chip-family and is NOT granted by
# default in most projects. Check first:
#   gcloud compute tpus accelerator-types list --zone "$ZONE"
#   gcloud compute tpus runtime-versions list --zone "$ZONE"
# and request quota in the console (IAM & Admin -> Quotas, filter "TPU")
# if creation fails with a quota error. Spot/flex-start use separate quota.
set -eu

NAME="${NAME:-text-encoder-tpu}"
ZONE="${ZONE:-us-central2-b}"
ACCELERATOR_TYPE="${ACCELERATOR_TYPE:-v6e-1}"
RUNTIME_VERSION="${RUNTIME_VERSION:-tpu-ubuntu2204-base}"
IMAGE="${IMAGE:-ghcr.io/zaitrarrio/text-encoder-rs:tpu}"
REDIS_PORT="${REDIS_PORT:-6379}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ -z "${AUTH_TOKEN:-}" ]; then
    echo "error: AUTH_TOKEN is not set. Refusing to create a TPU VM that" >&2
    echo "would serve 8790 unauthenticated. Generate one, e.g.:" >&2
    echo "  export AUTH_TOKEN=\$(openssl rand -hex 32)" >&2
    exit 1
fi

if ! command -v gcloud >/dev/null 2>&1; then
    echo "error: gcloud CLI not found (https://cloud.google.com/sdk/docs/install)" >&2
    exit 1
fi

if [ -n "${REDIS_HOST:-}" ]; then
    CACHE_MODE="redis"
else
    CACHE_MODE="memory"
fi

echo "name:        $NAME"
echo "zone:        $ZONE"
echo "accelerator: $ACCELERATOR_TYPE"
echo "runtime:     $RUNTIME_VERSION"
echo "image:       $IMAGE"
echo "cache:       $CACHE_MODE${REDIS_HOST:+ @ $REDIS_HOST:$REDIS_PORT}"
echo "spot:        ${SPOT:-0}   flex-start: ${FLEX_START:-0}"
echo
echo "COST WARNING: a TPU VM bills per hour from creation until deletion,"
echo "whether or not it serves traffic. Check current TPU pricing for"
echo "$ACCELERATOR_TYPE in $ZONE before confirming. Delete with:"
echo "  ./delete.sh    # or: gcloud compute tpus tpu-vm delete $NAME --zone $ZONE"
echo

if [ "${CONFIRM_CREATE:-0}" != "1" ]; then
    echo "dry run only. Re-run with CONFIRM_CREATE=1 to create."
    exit 0
fi

# AUTH_TOKEN and friends travel as instance metadata, readable by anyone
# with compute.instances.get on the project and by processes on the VM.
# Use a token scoped to this service; for stricter handling, fetch it from
# Secret Manager in the startup script instead.
METADATA="auth-token=$AUTH_TOKEN"
METADATA="$METADATA,encoder-image=$IMAGE"
METADATA="$METADATA,cache-mode=$CACHE_MODE"
METADATA="$METADATA,redis-host=${REDIS_HOST:-}"
METADATA="$METADATA,redis-port=$REDIS_PORT"
METADATA="$METADATA,model-url=${MODEL_URL:-}"

EXTRA_FLAGS=""
if [ "${SPOT:-0}" = "1" ]; then
    EXTRA_FLAGS="$EXTRA_FLAGS --spot"
fi
if [ "${FLEX_START:-0}" = "1" ]; then
    # Flex-start queues the request until capacity is available; flag name
    # and availability vary by zone/chip. If gcloud rejects it, drop
    # FLEX_START and use Spot or on-demand.
    EXTRA_FLAGS="$EXTRA_FLAGS --flex-start"
fi

# shellcheck disable=SC2086  # EXTRA_FLAGS is a deliberate flag list
gcloud compute tpus tpu-vm create "$NAME" \
    --zone "$ZONE" \
    --accelerator-type "$ACCELERATOR_TYPE" \
    --version "$RUNTIME_VERSION" \
    --metadata "$METADATA" \
    --metadata-from-file "startup-script=$SCRIPT_DIR/startup-script.sh" \
    $EXTRA_FLAGS

cat <<EOF

TPU VM created; the startup script installs Docker and starts the encoder.
First boot includes image pull + artifact download + PJRT load, so give
/health a few minutes. Find the VM address with:
  gcloud compute tpus tpu-vm describe $NAME --zone $ZONE \\
    --format='value(networkEndpoints[0].ipAddress)'

Firewall: 8790 is NOT opened by this script. Open it only to your DiT
worker network, never to the public internet, e.g.:
  gcloud compute firewall-rules create allow-encoder-8790 \\
    --network=<your-vpc> --direction=INGRESS --action=ALLOW \\
    --rules=tcp:8790 --source-ranges=<dit-worker-cidr> \\
    --target-tags=<tpu-vm-tag>

Verify from a DiT worker:
  curl -s http://<tpu-vm-ip>:8790/health
  curl -s -H "Authorization: Bearer \$AUTH_TOKEN" http://<tpu-vm-ip>:8790/metrics

Delete when done (billing runs until then):
  ./delete.sh
EOF
