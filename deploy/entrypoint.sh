#!/bin/sh
# Container entrypoint shared by the cpu/cuda/tpu images.
#
# Model weights / TPU artifacts are NOT baked into the images. Two ways to
# provide them:
#   1. Mount a volume at $MODEL_DIR (cuda/cpu) or $TPU_ARTIFACT_DIR (tpu).
#   2. Set MODEL_URL to a .tar / .tar.gz URL; if the target dir is empty the
#      archive is downloaded and extracted there on first start. Set
#      MODEL_URL_SHA256 to verify the archive before extracting.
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

exec "$@"
