# GCP TPU deployment

Runs the `:tpu` image on a GCP TPU VM with `BACKEND=tpu` (PJRT). The
image does not contain `libtpu.so`; the startup script bind-mounts it
from the TPU VM host (`/lib/libtpu.so`) and passes the `/dev/accel*`
devices into the container.

## When TPU makes sense here

Text encoding is a small, batchable transformer forward — a good TPU
shape — but it is also only ~0.5 s of a multi-second generation. TPU
makes sense if you already have GCP quota/commitments, want the encoder
in the same VPC as GCP-hosted DiT workers, or are consolidating onto
TPU for the whole pipeline. If you just need an encoder box, a 24 GB
NVIDIA card on RunPod/Vast is simpler. See
[docs/DEPLOY.md](../../docs/DEPLOY.md) for the comparison.

## Prerequisites

- `gcloud` authenticated against a project with **TPU quota** in the
  target zone. Quota is per-zone and per-chip-family and is not granted
  by default in most projects; Spot and flex-start draw on separate
  quota. Request it under IAM & Admin → Quotas (filter "TPU").
- Check what the zone offers before creating:

  ```bash
  gcloud compute tpus accelerator-types list --zone us-central2-b
  gcloud compute tpus runtime-versions list --zone us-central2-b
  ```

- A published `:tpu` image (placeholder until then) and TPU artifacts
  reachable via `MODEL_URL` tarball, or pre-staged on the VM under
  `/srv/tpu-artifacts`.

## Create

Defaults: `v6e-1` in `us-central2-b`. Alternative single-chip:
`ACCELERATOR_TYPE=v5litepod-1 ZONE=us-west4-a`. Everything is
parameterized (`ZONE`, `ACCELERATOR_TYPE`, `RUNTIME_VERSION`, `NAME`,
`IMAGE`).

```bash
export AUTH_TOKEN="$(openssl rand -hex 32)"
export MODEL_URL="https://your-bucket.example/umt5-tpu-artifacts.tar.gz"
export REDIS_HOST="redis.internal.example"   # optional; unset = memory cache

./create.sh                    # dry run: prints config + cost warning
CONFIRM_CREATE=1 ./create.sh   # actually create
```

`SPOT=1` requests a Spot TPU (cheaper, preemptible — the encoder is
stateless apart from cache, so preemption just means re-create).
`FLEX_START=1` requests flex-start queued provisioning where supported.
Both need their own quota; flag availability varies by zone/chip.

**Cost warning:** a TPU VM bills hourly from creation until deletion,
idle or not. Check current pricing for your accelerator type and zone,
and delete when done:

```bash
./delete.sh
# or: gcloud compute tpus tpu-vm delete text-encoder-tpu --zone us-central2-b
```

## How it runs

`create.sh` passes config as instance metadata and installs
[`startup-script.sh`](startup-script.sh) as the VM startup script. On
boot it installs Docker if needed, pulls the image, writes
`/etc/text-encoder.env` (mode 600, keeps the token out of the process
list), and runs the container with:

- `--device /dev/accel*` for every accel device on the host
  (`--privileged` is the blunt fallback if device passing misbehaves)
- `-v /lib/libtpu.so:/lib/libtpu.so:ro`, `PJRT_PLUGIN_PATH=/lib/libtpu.so`
- artifacts volume at `/artifacts` (`TPU_ARTIFACT_DIR`), populated from
  `MODEL_URL` on first start if empty
- `-p 8790:8790`, `--restart unless-stopped`

Set metadata `use-systemd=1` to run under a `text-encoder.service`
systemd unit instead (same docker run, systemd supervision).

Note: `AUTH_TOKEN` in instance metadata is readable by anyone with
`compute.instances.get` on the project and by processes on the VM. Use a
service-scoped token; fetch from Secret Manager in the startup script if
that exposure matters.

## Firewall and security

`create.sh` does **not** open any firewall port. Open 8790 only to your
DiT worker network — never to the public internet, and never without
`AUTH_TOKEN` (the scripts refuse to run without one):

```bash
gcloud compute firewall-rules create allow-encoder-8790 \
  --network=<your-vpc> --direction=INGRESS --action=ALLOW \
  --rules=tcp:8790 --source-ranges=<dit-worker-cidr> \
  --target-tags=<tpu-vm-tag>
```

Redis should live near the DiT workers (same VPC/AZ); the TPU VM only
needs `REDIS_HOST` reachable for cache write-through on misses.

## Verify

```bash
gcloud compute tpus tpu-vm describe text-encoder-tpu --zone us-central2-b \
  --format='value(networkEndpoints[0].ipAddress)'
curl -s http://<tpu-vm-ip>:8790/health
curl -s -H "Authorization: Bearer $AUTH_TOKEN" http://<tpu-vm-ip>:8790/metrics
```

First boot includes image pull, artifact download, and PJRT load/compile;
give `/health` a few minutes. Debug with
`gcloud compute tpus tpu-vm ssh text-encoder-tpu --zone us-central2-b`
then `docker logs text-encoder` (or `journalctl -u text-encoder` under
systemd).

## Status

Untested against a live GCP project in the session that wrote these
files. Runtime-version names, flex-start availability, and quota all
vary by zone — verify with the `gcloud ... list` commands above.
