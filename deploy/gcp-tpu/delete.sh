#!/bin/bash
# Delete the encoder TPU VM. Billing stops at deletion; the embedding
# cache in Redis (if any) is unaffected, artifacts on the VM are lost.
#
# Env: NAME (default text-encoder-tpu), ZONE (default us-central2-b),
#      CONFIRM_DELETE=1 to skip the interactive prompt.
set -eu

NAME="${NAME:-text-encoder-tpu}"
ZONE="${ZONE:-us-central2-b}"

echo "about to DELETE TPU VM '$NAME' in $ZONE (stops hourly billing)."
if [ "${CONFIRM_DELETE:-0}" != "1" ]; then
    printf 'type the VM name to confirm: '
    read -r answer
    if [ "$answer" != "$NAME" ]; then
        echo "aborted"
        exit 1
    fi
fi

gcloud compute tpus tpu-vm delete "$NAME" --zone "$ZONE" --quiet
echo "deleted $NAME ($ZONE)"
