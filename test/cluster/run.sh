#!/usr/bin/env bash
# DynaGPU in a real cluster, without a GPU.
#
#   test/cluster/run.sh            create a kind cluster, test, delete it
#   KEEP=1 test/cluster/run.sh     leave the cluster up afterwards, to look around
#
# What is real: Kubernetes, the scheduler's DRA allocation, containerd and
# its NRI plug-in point, the Helm chart, the agent, the shim library.
# What is fake: the GPU. The apps talk to a fake NVIDIA driver, and a fake
# DRA driver publishes one GPU that does not exist.
#
# Needs docker, kind, kubectl and helm. kind must be new enough for the
# node image: Kubernetes 1.37 needs kind 0.32 or newer. Another kind binary
# can be given with KIND=/path/to/kind.
set -euo pipefail

KIND=${KIND:-kind}
CLUSTER=${CLUSTER:-dynagpu-e2e}
NODE_IMAGE=${NODE_IMAGE:-kindest/node:v1.37.0}
NS=dynagpu-system
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
KUBECONFIG=$(mktemp)
export KUBECONFIG
NODE=$CLUSTER-control-plane

# The fake app's first GPU context: its compute queue, as the fake driver
# names it, and the turn length CUDA would set by itself.
QUEUE=c1d00000/1030
OWN_TURN=2048

say()  { printf '\n== %s\n' "$*"; }
pass() { printf '   ok: %s\n' "$*"; }
fail() {
  printf '\nFAILED: %s\n' "$*" >&2
  echo "--- agent log" >&2
  kubectl -n $NS logs -l app.kubernetes.io/name=dynagpu-agent --tail=60 >&2 2>/dev/null || true
  echo "--- pods" >&2
  kubectl get pods -A -o wide >&2 2>/dev/null || true
  exit 1
}

cleanup() {
  if [ "${KEEP:-}" = 1 ]; then
    cp "$KUBECONFIG" "${TMPDIR:-/tmp}/$CLUSTER.kubeconfig"
    echo "cluster left up: export KUBECONFIG=${TMPDIR:-/tmp}/$CLUSTER.kubeconfig; delete it with: kind delete cluster --name $CLUSTER"
  else
    "$KIND" delete cluster --name "$CLUSTER" >/dev/null 2>&1 || true
  fi
  rm -f "$KUBECONFIG"
}
trap cleanup EXIT

# turn POD CONTAINER: the turn length, in µs, the fake driver holds for the
# app's compute queue. Empty when the app has not used the GPU yet.
turn() {
  kubectl exec "$1" -c "$2" -- cat /tmp/driver-state 2>/dev/null |
    awk -v q="$QUEUE" '$1 == "tsg" && $2 == q { sub("ts=", "", $4); print $4 }'
}

# expect_turn POD CONTAINER MICROSECONDS WHY: wait for that turn length.
expect_turn() {
  local got=
  for _ in $(seq 1 "${TRIES:-60}"); do
    got=$(turn "$1" "$2")
    if [ "$got" = "$3" ]; then pass "$1: $3 µs ($4)"; return; fi
    sleep 0.5
  done
  fail "$1 has turn '${got}' µs, want $3 ($4)"
}

# claim_condition POD: the agent's condition on the pod's claim, as
# "status reason message".
claim_condition() {
  local claim
  claim=$(kubectl get pod "$1" -o jsonpath='{.status.resourceClaimStatuses[0].resourceClaimName}')
  kubectl get resourceclaim "$claim" -o \
    jsonpath='{range .status.devices[*].conditions[?(@.type=="dynagpu.io/TimeShare")]}{.status} {.reason} {.message}{end}'
}

# expect_claim POD PATTERN WHY: wait for the pod's claim to say so.
expect_claim() {
  local got=
  for _ in $(seq 1 60); do
    got=$(claim_condition "$1" 2>/dev/null)
    if printf '%s' "$got" | grep -Eq "$2"; then pass "$1's claim: $got"; return; fi
    sleep 0.5
  done
  fail "$1's claim says '${got}', want $2 ($3)"
}

install_agent() {
  helm upgrade --install dynagpu "$ROOT/deploy/helm/dynagpu" -n $NS --create-namespace \
    --set image.repository=dynagpu-agent --set image.tag=e2e --set image.pullPolicy=Never \
    --set config.driverVersionPath=/var/lib/dynagpu/lib/driver-version \
    --set claimStatus.enabled=true --set 'claimStatus.drivers={gpu.fake.dynagpu.io}' >/dev/null
  kubectl -n $NS rollout status ds/dynagpu-agent --timeout=120s >/dev/null
}

say "images"
docker build -q -t dynagpu-agent:e2e --build-arg VERSION=e2e "$ROOT" >/dev/null
docker build -q -t dynagpu-e2e:e2e -f "$ROOT/test/cluster/Dockerfile" "$ROOT" >/dev/null
pass "built"

say "cluster $CLUSTER ($NODE_IMAGE)"
"$KIND" delete cluster --name "$CLUSTER" >/dev/null 2>&1 || true
if ! out=$("$KIND" create cluster --name "$CLUSTER" --image "$NODE_IMAGE" --wait 180s 2>&1); then
  printf '%s\n' "$out" | grep -E "^(ERROR|error)" >&2 || printf '%s\n' "$out" | tail -5 >&2
  echo "kind ($("$KIND" version)) could not create the cluster" >&2
  exit 1
fi
"$KIND" load docker-image --name "$CLUSTER" dynagpu-agent:e2e dynagpu-e2e:e2e >/dev/null 2>&1
docker exec "$NODE" test -S /var/run/nri/nri.sock || fail "the node's container runtime has NRI turned off"
# There is no NVIDIA driver on the node. The agent reads the driver's
# version from a file, so give it one that says a supported version.
docker exec "$NODE" sh -c 'mkdir -p /var/lib/dynagpu/lib && echo 610.57.04 > /var/lib/dynagpu/lib/driver-version'
pass "up, NRI is on"

say "fake DRA driver"
kubectl apply -f "$ROOT/test/cluster/dra-driver.yaml" >/dev/null
kubectl -n fake-dra rollout status ds/fake-dra-driver --timeout=120s >/dev/null
for _ in $(seq 1 60); do
  [ -n "$(kubectl get resourceslices -o name 2>/dev/null)" ] && break
  sleep 1
done
[ -n "$(kubectl get resourceslices -o name)" ] || fail "the fake DRA driver published no GPU"
pass "one fake GPU published"

say "DynaGPU, from the Helm chart"
install_agent
pass "agent running"

say "the README's example: 70% and 30%"
kubectl apply -f "$ROOT/test/cluster/apps.yaml" >/dev/null
kubectl wait pod/support-chatbot pod/weekly-report pod/no-gpu --for=condition=Ready --timeout=120s >/dev/null ||
  fail "the example pods did not start"
expect_turn support-chatbot server 11667 "70% of the GPU's time"
expect_turn weekly-report report 5000 "30% of the GPU's time"

say "what someone watching sees"
AGENT=$(kubectl -n $NS get pods -l app.kubernetes.io/name=dynagpu-agent -o jsonpath='{.items[0].metadata.name}')
# The driver has a turn a moment before the agent hears that it has.
view=
for _ in $(seq 1 20); do
  view=$(kubectl -n $NS exec "$AGENT" -- dgctl status 2>&1) && break
  sleep 0.5
done
printf '%s\n' "$view" | sed 's/^/   | /'
kubectl -n $NS exec "$AGENT" -- dgctl status >/dev/null 2>&1 || fail "dgctl status says something is not enforced"
printf '%s\n' "$view" | grep -Eq 'default/support-chatbot +server +support-chatbot-gpu-[a-z0-9]+ +[0-9]+ +70 +70\.0% .* ok$' ||
  fail "dgctl does not show the chatbot at 70%"
printf '%s\n' "$view" | grep -Eq 'default/weekly-report +report +weekly-report-gpu-[a-z0-9]+ +[0-9]+ +30 +30\.0% .* ok$' ||
  fail "dgctl does not show the report job at 30%"
metrics=$(kubectl get --raw "/api/v1/namespaces/$NS/pods/$AGENT:9494/proxy/metrics") || fail "the agent's /metrics cannot be read"
printf '%s\n' "$metrics" | grep -q '^dynagpu_enforcing 1$' || fail "metrics do not say the node is enforcing"
printf '%s\n' "$metrics" | grep -Eq '^dynagpu_queue_share\{.*namespace="default",.*pod="weekly-report"\} 30$' ||
  fail "metrics do not show the report job's share of 30"
printf '%s\n' "$metrics" | grep -Eq '^dynagpu_queue_enforced\{.*pod="support-chatbot"\} 1$' ||
  fail "metrics do not show the chatbot's turn as in force"
pass "dgctl and /metrics agree with the driver: 70 and 30, both in force"
[ "$(kubectl -n $NS get pod "$AGENT" -o jsonpath='{.status.containerStatuses[0].ready}')" = true ] ||
  fail "the agent pod is not ready"

say "what the claim's owner sees"
expect_claim support-chatbot '^True Enforced level full; share 70: a turn of 11\.667ms' "in the claim's own status"
expect_claim weekly-report '^True Enforced level full; share 30: a turn of 5ms' "in the claim's own status"
[ -n "$(kubectl get resourceclaim -o jsonpath='{.items[0].status.allocation.devices.results[0].device}')" ] ||
  fail "the claim's allocation was damaged"

say "what a GPU container got"
kubectl exec support-chatbot -c server -- sh -c \
  'test "$LD_PRELOAD" = /opt/dynagpu/lib/libdynagpu.so && test -S /run/dynagpu/agent.sock && test -r "$LD_PRELOAD"' ||
  fail "the GPU container does not have the helper, the socket and LD_PRELOAD"
pass "the helper library, the agent's socket, LD_PRELOAD"

say "what must be left alone"
expect_turn no-gpu app $OWN_TURN "a pod without a claim keeps its own turn"
if kubectl exec no-gpu -- sh -c 'test -n "$LD_PRELOAD" || test -e /opt/dynagpu || test -e /run/dynagpu' 2>/dev/null; then
  fail "the pod without a claim was changed"
fi
pass "no-gpu: no library, no mounts, no variables"
if kubectl exec support-chatbot -c sidecar -- sh -c 'test -n "$LD_PRELOAD" || test -e /opt/dynagpu' 2>/dev/null; then
  fail "the container that does not use the claim was changed"
fi
pass "support-chatbot/sidecar: unchanged, though its pod has a claim"

say "a container cannot damage what other containers use"
if kubectl exec support-chatbot -c server -- sh -c \
  'rm -f /run/dynagpu/agent.sock || touch /run/dynagpu/x || touch /opt/dynagpu/lib/x || echo x >> /opt/dynagpu/lib/libdynagpu.so' 2>/dev/null; then
  fail "a container could write to the mounted directories"
fi
pass "the mounts are read-only"

say "more GPU time asked for than the GPU has"
kubectl apply -f "$ROOT/test/cluster/greedy.yaml" >/dev/null
sleep 8
phase=$(kubectl get pod greedy -o jsonpath='{.status.phase}')
[ "$phase" = Pending ] || fail "a pod asking for 40% of a full GPU is $phase, want Pending"
pass "the scheduler keeps the pod waiting: 70 + 30 + 40 does not fit in 100"
kubectl delete -f "$ROOT/test/cluster/greedy.yaml" --wait=true >/dev/null

say "the agent goes away, and comes back"
helm uninstall dynagpu -n $NS --wait >/dev/null
TRIES=20 expect_turn support-chatbot server $OWN_TURN "agent gone: back on its own turn"
TRIES=20 expect_turn weekly-report report $OWN_TURN "agent gone: back on its own turn"
[ "$(kubectl get pod support-chatbot -o jsonpath='{.status.containerStatuses[?(@.name=="server")].restartCount}')" = 0 ] ||
  fail "the app was restarted"
install_agent
expect_turn support-chatbot server 11667 "agent back: share again, app not restarted"
expect_turn weekly-report report 5000 "agent back: share again, app not restarted"
expect_claim support-chatbot '^True Enforced .*share 70' "agent back: the claim says so again"

say "the container runtime restarts"
docker exec "$NODE" systemctl restart containerd
for _ in $(seq 1 60); do
  n=$(kubectl -n $NS logs -l app.kubernetes.io/name=dynagpu-agent --tail=-1 2>/dev/null | grep -c "connected to the container runtime" || true)
  [ "${n:-0}" -ge 2 ] && break
  sleep 1
done
[ "${n:-0}" -ge 2 ] || fail "the agent did not connect to the container runtime again"
pass "the agent connected to it again by itself"
expect_turn support-chatbot server 11667 "running apps keep their share meanwhile"
kubectl delete pod weekly-report --wait=true >/dev/null
kubectl apply -f "$ROOT/test/cluster/apps.yaml" >/dev/null
kubectl wait pod/weekly-report --for=condition=Ready --timeout=120s >/dev/null || fail "weekly-report did not start again"
expect_turn weekly-report report 5000 "a pod created after the restart still gets the helper"

say "a pod is deleted"
kubectl delete pod weekly-report --wait=true >/dev/null
expect_turn support-chatbot server 10000 "alone on the GPU: the whole 10 ms cycle"

say "the agent's own view"
kubectl -n $NS logs -l app.kubernetes.io/name=dynagpu-agent --tail=200 | grep -E "adding the shim|GPU share|connected to the container runtime" | tail -6 || true

printf '\nPASSED\n'
