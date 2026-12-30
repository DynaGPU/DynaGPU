# Installing DynaGPU on Kubernetes

_Written 2026-12-26, updated 2026-12-28. Covers Stage 5 of [the plan](plan.md) and the metrics of Stage 7. Tested in a kind cluster with a fake GPU, and once on a real H100 with k3s and the test's own DRA driver ([First Run of the Product on a Real GPU](real-gpu-run.md))._

## Summary

DynaGPU is one DaemonSet, the node agent, installed with a Helm chart. It reads how much GPU time each pod was granted from the pod's `ResourceClaim`, and adds its helper library to those pods as they start.

No image is published yet. Until the first release you build it yourself.

## What your cluster needs

| Need | Why |
| --- | --- |
| Kubernetes 1.36 or newer | DRA's consumable capacity, which lets several claims share one GPU, is on by default from there |
| containerd 2.0 or newer, or another runtime with NRI turned on | The agent adds the helper to containers through NRI |
| NVIDIA driver branch 535 to 620 on the GPU nodes | The branches the helper has been checked against |
| A DRA driver for your GPUs that publishes GPU time as capacity | See [What the DRA driver must publish](#what-the-dra-driver-must-publish) |

## Install

```bash
make image VERSION=0.1.0                       # builds dynagpu-agent:0.1.0
docker tag dynagpu-agent:0.1.0 registry.example.com/dynagpu-agent:0.1.0
docker push registry.example.com/dynagpu-agent:0.1.0

helm install dynagpu deploy/helm/dynagpu \
  --namespace dynagpu-system --create-namespace \
  --set image.repository=registry.example.com/dynagpu-agent \
  --set image.tag=0.1.0 \
  --set nodeSelector."nvidia\.com/gpu\.present"=true
```

Check that it works on each node. `dgctl`, in the agent's image, shows every GPU app on the node with its share and its turn:

```bash
kubectl -n dynagpu-system get pods -o wide            # one agent pod per GPU node
kubectl -n dynagpu-system exec <agent pod> -- dgctl status
```

It exits with 0 only if the node is enforcing and every app with a share has its turn. [Seeing What DynaGPU Is Doing](visibility.md) explains the output, the Prometheus metrics and the Grafana dashboard.

The log says the same in more detail:

```bash
kubectl -n dynagpu-system logs -l app.kubernetes.io/name=dynagpu-agent
```

| Log line | Meaning |
| --- | --- |
| `connected to the container runtime` | NRI works: new GPU pods get the helper |
| `adding the shim ... share=70` | A container with a share was created |
| `turn length set ... share=70` | An app is on the GPU and has its turn length |
| `NOT ENFORCING on this node` | No supported NVIDIA driver here. No pod is touched |
| `cannot reach the container runtime's NRI socket` | NRI is off in the runtime. New pods do not get the helper |

Pods that were already running when you installed DynaGPU are not changed. They get the helper when they are next created.

## Chart values

| Value | Default | Meaning |
| --- | --- | --- |
| `image.repository`, `image.tag` | `ghcr.io/dynagpu/dynagpu-agent`, the chart's version | The agent's image |
| `nodeSelector` | none | Which nodes run the agent. Set it to your GPU nodes |
| `tolerations` | tolerates the `nvidia.com/gpu` taint | |
| `config` | none | Extra keys for the agent's file, from [Running the Node Agent](agent.md#configuration-file): `cycle`, `minTurn`, `lease`, `capacityName`, `allowUntestedDriver`, `multiGPU` |
| `metrics.enabled`, `metrics.port` | `true`, `9494` | Serve metrics and status on this port of the agent's pod. More values in [Scraping](visibility.md#scraping) |
| `claimStatus.enabled`, `claimStatus.drivers` | `false`, none | Write whether each claim's share is in force into the claim's status, for GPUs of these DRA drivers. See [In the claim's status](visibility.md#in-the-claims-status) |
| `hostPaths.socketDir` | `/run/dynagpu` | Node directory for the agent's socket |
| `hostPaths.shimDir` | `/var/lib/dynagpu/lib` | Node directory for the helper library |
| `hostPaths.nriDir` | `/var/run/nri` | Node directory of the runtime's `nri.sock` |
| `resources` | 50m CPU, 64Mi requested; 256Mi limit | |
| `priorityClassName` | `system-node-critical` | |

### What the agent is allowed to do

- **In the cluster:** read pods, and read ResourceClaims. Nothing else, and it writes nothing. With `claimStatus.enabled` it may also patch the status of ResourceClaims, where it sets one condition.
- **On the network:** it serves read-only metrics and status on port 9494 of its pod, unless `metrics.enabled` is false. They show pod names, shares and turn lengths.
- **On the node:** it runs as root with every Linux capability dropped, not privileged, with a read-only root filesystem. It sees the node's process IDs (`hostPID`) and three node directories, the ones under `hostPaths`.

On nodes with SELinux in enforcing mode the agent may be refused access to those directories. That has not been tested.

## What the DRA driver must publish

DynaGPU does not allocate GPUs. Your DRA driver and the Kubernetes scheduler do. DynaGPU reads the result and enforces the time part of it. For that, the driver's `ResourceSlice` must describe each GPU like this:

```yaml
devices:
  - name: gpu-0
    allowMultipleAllocations: true     # several claims may share this GPU
    capacity:
      compute:                         # GPU time, in 100 parts
        value: "100"
        requestPolicy:
          default: "100"               # a claim that names no amount gets the whole GPU
          validRange: {min: "1", max: "100", step: "1"}
```

With that, the scheduler will not give away more than 100 on one GPU, and writes what each claim got into the claim. If your driver uses another name than `compute`, set `config.capacityName`.

`test/cluster/dradriver` is a complete driver that does exactly this for GPUs that do not exist. No DRA driver for real GPUs has been tried with DynaGPU yet.

## Try it without a GPU

```bash
make cluster-test
```

This creates a throwaway [kind](https://kind.sigs.k8s.io) cluster, installs the chart, runs the README's chatbot and report-job example with fake GPU apps, checks the result, and deletes the cluster. `KEEP=1 make cluster-test` leaves the cluster up so you can look around. It needs docker, kind, kubectl and helm.

| Real in this test | Fake in this test |
| --- | --- |
| Kubernetes and the scheduler's allocation | The GPU |
| containerd and NRI | The NVIDIA driver: the apps talk to a stand-in that records what it is told |
| The Helm chart, the agent, the helper library | The DRA driver: it publishes one GPU that does not exist |

So it proves the path from a claim to the driver call, and proves nothing about what a GPU then does.

## Remove

```bash
helm uninstall dynagpu -n dynagpu-system
```

Running GPU apps go back to the GPU's normal equal turns within about a second, and keep running. The helper stays loaded in them and does nothing. Two directories stay on each node and can be deleted: `/run/dynagpu` and `/var/lib/dynagpu`.
