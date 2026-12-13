# Vast.ai deployment (NVIDIA, marketplace)

Runs the `:cuda` image on a rented marketplace GPU. Cheapest way to get a
24 GB card (RTX 3090/4090 class is plenty for UMT5-XXL bf16 + activations),
with marketplace trade-offs below.

## Deploy

Requires the `vastai` CLI (`pip install vastai`, then
`vastai set api-key <key>`).

```bash
export AUTH_TOKEN="$(openssl rand -hex 32)"
export MODEL_URL="https://your-bucket.example/umt5-xxl.tar.gz"
export REDIS_HOST="redis.your-infra.example"

./deploy.sh                                   # search offers only
OFFER_ID=<id> CONFIRM_CREATE=1 ./deploy.sh    # create the instance
```

The search filters `gpu_ram>=24`, `reliability>=0.98`, `cuda_vers>=12.0`,
rentable, cheapest first. `deploy.sh` refuses to run without
`AUTH_TOKEN` — the mapped port sits on a public IP.

Find the endpoint after creation:

```bash
vastai show instances
vastai show instance <instance-id>   # public_ipaddr + mapped port for 8790
curl -s http://<public-ip>:<mapped-port>/health
```

## Marketplace caveats

- **Host reliability varies.** A host can go offline or reclaim the
  machine. The encoder is stateless apart from the embedding cache, so
  treat the instance as replaceable: keep `MODEL_URL` reachable, expect
  to re-create on a new offer, and don't put anything irreplaceable on
  the box. Prefer high-reliability, high-bandwidth hosts over the
  absolute cheapest offer.
- **First boot is slow.** Image pull plus ~11 GB of weights over the
  host's network. Budget disk accordingly (`DISK_GB`, default 40) and
  check the host's download bandwidth in the offer before creating.
- **Env vars are visible in the instance config** on Vast, including
  `AUTH_TOKEN`. Use a token scoped to this service and rotate it when
  the instance is destroyed.
- **Billing runs until you destroy**: `vastai destroy instance <id>`.

## Redis placement

Run Redis **elsewhere** — managed Redis or your own box near the DiT
workers, who read it on every cache hit. The encoder only needs
`REDIS_HOST` reachable for write-through on misses, so it can sit on a
marketplace host far from the workers; hits bypass it entirely.
Co-locating Redis on the Vast box is only sensible for single-box dev,
and then the cache dies with the instance. With `REDIS_HOST` unset the
service uses `CACHE=memory`.

## Verify

```bash
curl -s http://<public-ip>:<mapped-port>/health
curl -s -H "Authorization: Bearer $AUTH_TOKEN" \
  http://<public-ip>:<mapped-port>/metrics
```

If `/health` doesn't come up after several minutes, check instance logs
in the Vast console (`vastai logs <instance-id>`): usual causes are a
bad `MODEL_URL`, missing tokenizer files, or `CACHE=redis` with an
unreachable `REDIS_HOST` (marketplace hosts have no private path to your
infra — Redis must be reachable over the public internet, ideally with
AUTH + TLS, or use `CACHE=memory`).

## Status

Untested against a live Vast account in the session that wrote these
files. The image reference is a placeholder until `:cuda` is published,
and `vastai` search-query field names occasionally change — check
`vastai search offers --help` if a search errors.
