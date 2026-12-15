#!/usr/bin/env bash
# Set up the encoder on GKE Autopilot with Pod snapshots (L4 + gVisor).
# Creates: Autopilot cluster with --enable-pod-snapshots, snapshot
# bucket (hierarchical namespace, soft delete off), IAM for the
# text-encoder ServiceAccount, auth secret, deployment, snapshot
# storage config + policy. It does NOT take the snapshot or scale:
# warm the first replica, trigger the snapshot, confirm Ready, then
# apply deploy/k8s/keda-scaledobject.yaml (see README.md).
#
# DRY RUN by default: prints every command. Set CONFIRM_CREATE=1 to run.
#
# Required env:
#   PROJECT          GCP project id
#   AUTH_TOKEN       bearer token clients must present
# Optional env:
#   LOCATION         default us-central1 (must have L4 capacity/quota)
#   CLUSTER          default text-encoder
#   SNAPSHOT_BUCKET  default ${PROJECT}-text-encoder-snapshots
#   NAMESPACE        default default
set -euo pipefail
cd "$(dirname "$0")"

: "${PROJECT:?set PROJECT}"
: "${AUTH_TOKEN:?set AUTH_TOKEN}"
LOCATION="${LOCATION:-us-central1}"
CLUSTER="${CLUSTER:-text-encoder}"
SNAPSHOT_BUCKET="${SNAPSHOT_BUCKET:-${PROJECT}-text-encoder-snapshots}"
NAMESPACE="${NAMESPACE:-default}"
export SNAPSHOT_BUCKET

run() {
  if [ "${CONFIRM_CREATE:-}" = "1" ]; then
    echo "+ $*"
    "$@"
  else
    echo "would run: $*"
  fi
}

# Pod snapshots need GKE >= 1.35.3-gke.1234000; rapid channel tracks it.
# Idle cost: $0.10/hr cluster fee, covered by the $74.40/mo free-tier
# credit for one zonal Autopilot cluster. No pods = no compute charge;
# GPU nodes exist only while encoder replicas run.
run gcloud container clusters create-auto "${CLUSTER}" \
  --project "${PROJECT}" \
  --location "${LOCATION}" \
  --release-channel rapid \
  --enable-pod-snapshots

run gcloud container clusters get-credentials "${CLUSTER}" \
  --project "${PROJECT}" --location "${LOCATION}"

# Bucket must be same-region, hierarchical namespace (QPS), soft
# delete off (parallel composite upload temp objects).
run gcloud storage buckets create "gs://${SNAPSHOT_BUCKET}" \
  --project "${PROJECT}" \
  --location "${LOCATION}" \
  --uniform-bucket-level-access \
  --enable-hierarchical-namespace \
  --soft-delete-duration=0d

run kubectl create serviceaccount text-encoder --namespace "${NAMESPACE}" \
  --dry-run=client -o yaml

# Grant the pod's ServiceAccount snapshot read/write on the bucket.
if [ "${CONFIRM_CREATE:-}" = "1" ]; then
  PROJECT_NUMBER="$(gcloud projects describe "${PROJECT}" \
    --format='value(projectNumber)')"
else
  PROJECT_NUMBER="PROJECT_NUMBER"
fi
MEMBER="principal://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${PROJECT}.svc.id.goog/subject/ns/${NAMESPACE}/sa/text-encoder"
for ROLE in roles/storage.bucketViewer roles/storage.objectUser; do
  run gcloud storage buckets add-iam-policy-binding \
    "gs://${SNAPSHOT_BUCKET}" --member="${MEMBER}" --role="${ROLE}"
done

if [ "${CONFIRM_CREATE:-}" = "1" ]; then
  kubectl create secret generic text-encoder --namespace "${NAMESPACE}" \
    --from-literal=auth-token="${AUTH_TOKEN}" \
    --dry-run=client -o yaml | kubectl apply -f -
  kubectl apply --namespace "${NAMESPACE}" -f deployment.yaml
  envsubst < snapshot.yaml | kubectl apply --namespace "${NAMESPACE}" -f -
else
  echo "would run: kubectl create secret generic text-encoder (auth-token from AUTH_TOKEN)"
  echo "would run: kubectl apply -f deployment.yaml"
  echo "would run: envsubst < snapshot.yaml | kubectl apply -f -  (bucket ${SNAPSHOT_BUCKET})"
fi

cat <<'EOF'

Next, manually (README.md has the detail):
  1. Wait for the single replica to go Ready (cold start: weight load).
  2. Send one encode so CUDA kernels/allocator are warm, let it idle.
  3. Trigger the snapshot against that pod; wait for PodSnapshot Ready.
  4. Apply ../k8s/keda-scaledobject.yaml — new replicas restore from
     the snapshot instead of cold-starting. minReplicaCount can go to
     0 once restore latency is measured on your cluster.
EOF
