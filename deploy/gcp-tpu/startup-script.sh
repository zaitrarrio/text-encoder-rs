#!/bin/bash
# TPU VM startup script (runs as root on boot via instance metadata).
# Installs Docker if needed, pulls the :tpu image, and runs the encoder
# with the host's libtpu.so bind-mounted and the accel devices passed in.
# Config comes from instance metadata set by create.sh:
#   auth-token, encoder-image, cache-mode, redis-host, redis-port, model-url
# Set metadata use-systemd=1 to run under a systemd unit instead of a
# plain `docker run --restart unless-stopped`.
set -eu

metadata() {
    # $1 = key, $2 = default
    value="$(curl -s -H 'Metadata-Flavor: Google' \
        "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1" \
        || true)"
    if [ -n "$value" ]; then
        printf '%s' "$value"
    else
        printf '%s' "${2:-}"
    fi
}

AUTH_TOKEN="$(metadata auth-token '')"
IMAGE="$(metadata encoder-image 'ghcr.io/zaitrarrio/text-encoder-rs:tpu')"
CACHE_MODE="$(metadata cache-mode 'memory')"
REDIS_HOST="$(metadata redis-host '')"
REDIS_PORT="$(metadata redis-port '6379')"
MODEL_URL="$(metadata model-url '')"
USE_SYSTEMD="$(metadata use-systemd '0')"

if [ -z "$AUTH_TOKEN" ]; then
    echo "startup: auth-token metadata missing; refusing to serve unauthenticated" >&2
    exit 1
fi
if [ ! -e /lib/libtpu.so ]; then
    echo "startup: /lib/libtpu.so not found; is this a TPU VM with the TPU runtime?" >&2
    exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
    apt-get update
    apt-get install -y docker.io
fi
systemctl enable --now docker || service docker start

docker pull "$IMAGE"

# Pass every accel device the host exposes (/dev/accel0 on single-chip).
DEVICE_ARGS=""
for dev in /dev/accel*; do
    if [ -e "$dev" ]; then
        DEVICE_ARGS="$DEVICE_ARGS --device $dev"
    fi
done
if [ -z "$DEVICE_ARGS" ]; then
    echo "startup: no /dev/accel* devices found" >&2
    exit 1
fi

mkdir -p /srv/tpu-artifacts

# Env file keeps the token out of the docker process list.
ENV_FILE=/etc/text-encoder.env
umask 077
cat > "$ENV_FILE" <<EOF
PORT=8790
BACKEND=tpu
PJRT_PLUGIN_PATH=/lib/libtpu.so
TPU_ARTIFACT_DIR=/artifacts
MODEL_URL=$MODEL_URL
CACHE=$CACHE_MODE
REDIS_HOST=$REDIS_HOST
REDIS_PORT=$REDIS_PORT
AUTH_TOKEN=$AUTH_TOKEN
EOF

# shellcheck disable=SC2086  # DEVICE_ARGS is a deliberate flag list
RUN_ARGS="--name text-encoder \
    $DEVICE_ARGS \
    -v /lib/libtpu.so:/lib/libtpu.so:ro \
    -v /srv/tpu-artifacts:/artifacts \
    -p 8790:8790 \
    --env-file $ENV_FILE"

if [ "$USE_SYSTEMD" = "1" ]; then
    cat > /etc/systemd/system/text-encoder.service <<EOF
[Unit]
Description=text-encoder-rs (TPU)
After=docker.service network-online.target
Requires=docker.service

[Service]
ExecStartPre=-/usr/bin/docker rm -f text-encoder
ExecStartPre=/usr/bin/docker pull $IMAGE
ExecStart=/usr/bin/docker run $RUN_ARGS $IMAGE
ExecStop=/usr/bin/docker stop text-encoder
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF
    systemctl daemon-reload
    systemctl enable --now text-encoder
else
    docker rm -f text-encoder >/dev/null 2>&1 || true
    # shellcheck disable=SC2086  # RUN_ARGS is a deliberate flag list
    docker run -d --restart unless-stopped $RUN_ARGS "$IMAGE"
fi

echo "startup: text-encoder starting; /health on :8790 once artifacts load"
