# GKE (Autopilot + Pod snapshots) deployment

The scale-to-zero-without-the-cold-start target. Cloud Run has no
snapshots, so every cold instance reloads the 11 GB UMT5 weights; GKE
Pod snapshots checkpoint a warm pod's full state — CPU and GPU memory
included — to Cloud Storage, and new replicas restore from it instead
of starting fresh. Google's benchmarks put inference startup cuts at
up to ~89% (8B model in ~15 s, 70B in ~37 s); expect the encoder's
restore to land in that seconds-not-minutes class, but measure it on
your cluster before trusting scale-to-zero latency.

## Shape

- **Autopilot, one NVIDIA L4 (24 GB) per replica.** UMT5-XXL bf16 is
  11 GB, so L4 is the cheapest card that fits comfortably; everything
  above it is capacity an encoder replica can't use — scale out L4
  replicas instead. T4 (16 GB) technically holds the weights but
  leaves little room for batch activations and is much slower.
  GPU-state snapshots are supported on g2 (L4), a2 (A100), and
  a3-highgpu (H100) machine families — L4 is inside that set.
- **Idle base cost ≈ $0.** Cluster fee is $0.10/hr (~$73/mo) for
  Autopilot or Standard, and the $74.40/mo free-tier credit covers
  one zonal Autopilot (or Standard) cluster. No pods = no compute
  charge; GPU nodes exist only while replicas run. Watch-outs:
  regional Standard clusters aren't covered by the credit, Extended
  support versions jump to $0.60/hr, and snapshot storage in Cloud
  Storage plus any load balancer bill separately (small here).
- **Pods run under GKE Sandbox (gVisor)** — required for snapshots.
  Autopilot enables Sandbox + Workload Identity by default.
  Requires GKE ≥ 1.35.3-gke.1234000 (setup.sh uses the rapid channel).

## Setup

```bash
PROJECT=my-project AUTH_TOKEN=... ./deploy/gke/setup.sh   # dry run
PROJECT=my-project AUTH_TOKEN=... CONFIRM_CREATE=1 ./deploy/gke/setup.sh
```

That creates the cluster (`--enable-pod-snapshots`), the snapshot
bucket (same region, hierarchical namespace, soft delete off), IAM
for the `text-encoder` ServiceAccount, the auth secret, and applies
`deployment.yaml` + `snapshot.yaml`. Edit `deployment.yaml` first:
image, `MODEL_URL` (or baked/mounted weights), `REDIS_HOST`
(Memorystore on the VPC, or in-cluster Redis; plaintext RESP, private
network only).

## Warm, snapshot, then scale

Order matters — replicas created before a snapshot exists cold-start:

1. `replicas: 1` (as shipped). Wait for Ready: image pull + weight
   download/load + CUDA init, minutes.
2. Send one real encode so kernels and the CUDA allocator are warm,
   then let the pod go idle. Snapshot an idle pod: in-flight
   single-flight state and open Redis connections are part of the
   checkpoint, and every restored replica would inherit them.
3. Trigger the snapshot against that pod:

   ```bash
   POD=$(kubectl get pod -l app=text-encoder -o jsonpath='{.items[0].metadata.name}')
   kubectl apply -f - <<EOF
   apiVersion: podsnapshot.gke.io/v1
   kind: PodSnapshotManualTrigger
   metadata: { name: text-encoder-warm, namespace: default }
   spec: { targetPod: $POD }
   EOF
   kubectl get podsnapshots.podsnapshot.gke.io -w   # wait for Ready
   ```

4. Apply `../k8s/keda-scaledobject.yaml`. New replicas restore from
   the snapshot. Once restore latency is measured, drop
   `minReplicaCount` to 0 for true scale-to-zero; keep 1 if the
   first-request latency still matters.

Re-snapshot after any image, weights, or pod-spec change. Whole-pod
snapshot matching hashes the pod spec, so a changed spec doesn't
match the old snapshot — replicas cold-start until you trigger a new
one (a latency regression, not an error, which makes it easy to miss:
check `kubectl get podsnapshots` after deploys). Retention ages out
snapshots unused for 7 days.

## Security note

A whole-pod snapshot contains process memory — including the
`AUTH_TOKEN` and anything else resident. Treat the snapshot bucket
like a secret store: the IAM grant in setup.sh is scoped to the one
ServiceAccount and bucket; don't widen it, and rotate the token if
bucket access ever broadens.

## vs Cloud Run

Cloud Run (`../cloud-run/`) is simpler — no cluster, no KEDA, scales
on concurrency — but pays the weight load on every cold instance, so
it wants `min-instances=1` (~$764/mo always-on L4) for latency. GKE
here idles at ~$0 and restores warm, at the cost of running a cluster
and the snapshot workflow above. Bursty/low traffic favors GKE;
steady traffic favors whichever GPU hour is cheaper.

STATUS: manifests and script written from Google's documented flags
and CRDs, not yet run against a live GCP project. First live run
should verify: L4 quota in the region, snapshot Ready, restore
latency of a second replica, and an encode served by a restored pod.
