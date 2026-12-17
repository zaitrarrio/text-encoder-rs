#!/bin/sh
# Container entrypoint shared by the cpu/cuda/tpu images.
#
# Model weights / TPU artifacts are NOT baked into the images. Two ways to
# provide them:
#   1. Mount a volume at $MODEL_DIR (cuda/cpu) or $TPU_ARTIFACT_DIR (tpu).
#   2. Set MODEL_URL to a .tar / .tar.gz URL; if the target dir is empty the
#      archive is downloaded and extracted there on first start. Set
#      MODEL_URL_SHA256 to verify the archive before extracting.
#   3. Set WEIGHTS_PLAN_URL (the gateway's /_weights/plan/<encoder id>) and
#      WEIGHTS_TOKEN: the plan lists the encoder's R2 objects as
#      `URL SIZE DEST [sha256=HEX]` lines and weights-rs fetches them into
#      $MODEL_DIR (ranged, parallel, resumable, hashed where the plan has a
#      hash). Files already at their size are kept, so a warm worker
#      fetches nothing. The token goes as a header and is never printed.
set -eu

download_dir="${MODEL_DIR:-${TPU_ARTIFACT_DIR:-/models}}"

if [ -n "${MODEL_URL:-}" ]; then
    if [ -d "$download_dir" ] && [ -n "$(ls -A "$download_dir" 2>/dev/null)" ]; then
        echo "entrypoint: $download_dir not empty, skipping MODEL_URL download"
    else
        echo "entrypoint: downloading weights from MODEL_URL into $download_dir"
        mkdir -p "$download_dir"
        archive="$(mktemp /tmp/model-archive.XXXXXX)"
        trap 'rm -f "$archive"' EXIT INT TERM
        curl -fL --retry 3 -o "$archive" "$MODEL_URL"
        if [ -n "${MODEL_URL_SHA256:-}" ]; then
            echo "$MODEL_URL_SHA256  $archive" | sha256sum -c -
        fi
        tar -xf "$archive" -C "$download_dir"
        rm -f "$archive"
        trap - EXIT INT TERM
        echo "entrypoint: weights ready in $download_dir"
    fi
fi

if [ -n "${WEIGHTS_PLAN_URL:-}" ]; then
    : "${WEIGHTS_TOKEN:?WEIGHTS_PLAN_URL needs WEIGHTS_TOKEN}"
    mkdir -p "$download_dir"
    plan="$(mktemp /tmp/weights-plan.XXXXXX)"
    echo "entrypoint: fetching the weights plan for ${ENCODER_ID:-?}"
    curl -fsS --retry 5 --retry-all-errors -H "x-weights-token: $WEIGHTS_TOKEN" \
        -o "$plan" "$WEIGHTS_PLAN_URL"
    start=$(date +%s)
    # A presigned plan (R2 URLs) is its own authorization: the token goes
    # only to the gateway's /_weights/obj/ URLs.
    if grep -q '/_weights/obj/' "$plan"; then
        weights -j "${WEIGHTS_JOBS:-32}" -H "x-weights-token: $WEIGHTS_TOKEN" \
            plan "$plan" --root "$download_dir"
    else
        weights -j "${WEIGHTS_JOBS:-32}" plan "$plan" --root "$download_dir"
    fi
    rm -f "$plan"
    echo "entrypoint: weights ready in $download_dir after $(( $(date +%s) - start )) s"
fi

exec "$@"
