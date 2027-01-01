# DynaGPU High-Level Design

_Written 2026-12-30, updated 2026-12-31 for hard limits. Describes the design as built through Stage 9 of [the plan](plan.md). Of Stage 6, hard limits are built; priority and GPU time accounting are not. The use cases and future features say for each item whether it works today._

## Summary

DynaGPU lets several apps share one NVIDIA GPU by time, with a share each: 70% for a chatbot, 30% for a batch job. It does this by setting how long each app's turn lasts in the GPU's own scheduler. It never sits in the path of the app's work.

It has three parts: a small helper library loaded into each GPU app, one agent per GPU server, and a plugin that adds the helper to containers as they start. On Kubernetes a share is asked for as `compute` capacity in a DRA `ResourceClaim`.

- **Built and run on a real GPU:** guaranteed shares, recovery when the agent dies, the Kubernetes path, status and metrics ([results](real-gpu-run.md)).
- **Built, not yet run on real GPUs:** switching an app on several GPUs together.
- **Built and run on a real GPU, 2026-12-31:** [hard limits](limits.md).
- **Built, not yet measured on a real GPU:** [priority](priority.md).
- **Not built:** measuring how much GPU time each app really got.

## Goals and non-goals

| Goal | How the design meets it |
| --- | --- |
| A share that holds for any kind of GPU work | The GPU measures the time itself, so bundled work (CUDA graphs) and long kernels count correctly |
| No cost per launch | The helper only watches a few setup calls. Kernel launches go straight to the driver |
| Crash isolation | Every app keeps its own GPU context. Nothing is shared between apps |
| No app changes | The helper is loaded with `LD_PRELOAD` by the container runtime |
| Safe failure | If the agent stops, every app is back on the GPU's normal turns within the lease (1 s), usually in under a millisecond |
| Other vendors later | The core speaks to GPUs through one interface with conformance tests |

Non-goals are listed in [What DynaGPU Is, and What It Is Not](scope.md). The main ones: it is not a security boundary, not a memory limiter, and not a GPU allocator.

## Architecture

```mermaid
flowchart TB
  subgraph K8s["Kubernetes (already in the cluster)"]
    API["API server<br/>pods, ResourceClaims"]
    RT["containerd + NRI"]
  end
  subgraph Node["GPU server"]
    subgraph Agent["dynagpu-agent (one per server)"]
      KW["claim watcher"]
      NRI["NRI plugin"]
      CORE["core: planner + engine"]
      BE["NVIDIA backend"]
      OBS["metrics, status,<br/>claim status"]
    end
    subgraph App1["app A"]
      S1["helper (shim)"]
    end
    subgraph App2["app B"]
      S2["helper (shim)"]
    end
    DRV["NVIDIA driver"]
    GPU["GPU scheduler"]
  end
  API --> KW
  RT --> NRI
  NRI -. "adds helper to container" .-> S1
  KW --> CORE
  CORE --> BE
  BE <-- "Unix socket" --> S1
  BE <-- "Unix socket" --> S2
  S1 -- "control calls" --> DRV
  S2 -- "control calls" --> DRV
  App1 == "GPU work, untouched" ==> DRV
  App2 == "GPU work, untouched" ==> DRV
  DRV --> GPU
  CORE --> OBS
  OBS --> API
```

### Why the helper lives inside the app

The driver only lets a process change the turn length of its own GPU queues. So the control call has to come from inside each app. The helper is that inside hand: it finds the app's queues as they are created, and makes control calls when the agent asks.

### Components

| Component | Language | Does | Where |
| --- | --- | --- | --- |
| Helper (shim) | C | Sees the app create its GPU queues, registers with the agent, sets turn length, pauses and resumes on request, lets go when the agent is gone | `shim/` |
| Core | Go | Turns shares into turn lengths per GPU, applies them, replans on every change, plans slots for multi-GPU apps | `pkg/core` |
| NVIDIA backend | Go | Speaks the helper protocol, checks the driver version, reports queues to the core | `pkg/backend/nvidia` |
| Fake backend | Go | The same interface with no GPU, for tests | `pkg/backend/fake` |
| Claim watcher | Go | Reads each pod's granted `compute` from its claim | `internal/kube` |
| NRI plugin | Go | Adds the helper and its settings to containers that have a share | `internal/nriplugin` |
| Status and metrics | Go | Prometheus metrics, a status endpoint, and a condition on each claim | `internal/status`, `internal/metrics` |
| `dgctl` | Go | Shows every app, its share, its turn and whether it is in force | `cmd/dgctl` |
| Helm chart | | One DaemonSet, RBAC, configuration | `deploy/helm/dynagpu` |

## Main flows

### An app starts

1. A pod with a claim for `compute: 70` is scheduled. The scheduler has already checked that the GPU has 70 left.
2. As the container is created, the NRI plugin adds the helper library and the agent's socket to it.
3. The app starts using the GPU. The helper sees the queue being created and registers with the agent.
4. The agent looks up the process's container, its pod and its claim, and finds the share.
5. The core plans the GPU: `turn = cycle × share ÷ total shares`, never below 5 ms.
6. The agent asks each helper on that GPU to set its turn. Each helper reads the value back from the driver.
7. Status, metrics and the claim's condition now say the share is in force.

### Something changes

An app starting, ending, or a claim changing triggers a new plan for that GPU only. Only turn lengths that changed are sent.

### The agent stops or dies

Each helper holds a lease the agent renews. When the connection closes, or the lease runs out, the helper resumes anything paused and gives the app back the turn it had. A new agent is found again by the helpers on their own; no app restarts.

### An app on several GPUs

A job with a process on each GPU needs all its GPUs at the same moment. With `"multiGPU": "align"` the agent divides time into slots and pauses and resumes apps so the job runs on all its GPUs in the same slots ([Apps That Use Several GPUs](multi-gpu.md)). Off by default.

## Interfaces

| Interface | Between | Form | Reference |
| --- | --- | --- | --- |
| Share request | User and Kubernetes | `compute` capacity, 1 to 100, in a `ResourceClaim` | [install](install.md#what-the-dra-driver-must-publish) |
| Share rules (no Kubernetes) | User and agent | JSON file | [agent](agent.md#share-rules) |
| Helper protocol | Helper and agent | Text messages over a Unix `SOCK_SEQPACKET` socket: `hello`, `welcome`, `groups`, `ts`, `pause`, `resume`, `hb` | [protocol](design/shim-protocol.md) |
| Backend | Core and a vendor's backend | Go interface: probe, watch queues, set turn, pause, resume, usage | [vendor design](design/vendor-backends.md), [conformance](conformance.md) |
| Driver | Helper and NVIDIA driver | Control calls on `/dev/nvidiactl`, undocumented, checked per driver branch | [support matrix](support-matrix.md) |
| Status | Agent and operator | `/status` JSON, Prometheus metrics, `dynagpu.io/TimeShare` condition on the claim | [visibility](visibility.md) |

## Design decisions

| Decision | Why | Cost |
| --- | --- | --- |
| Use the GPU's own scheduler | Correct for any workload; no per-launch cost | Depends on undocumented driver controls |
| Shares as turn lengths | Simple, and work-conserving: idle time goes to whoever is busy | An app that often waits for the GPU gives up its turn and gets less than its share ([measured](real-gpu-run.md#apps-that-wait)) |
| Helper inside each app | The driver allows nothing else | An app can remove it; not a security boundary |
| Lease in the helper | Apps recover even if the agent is killed | A paused app can run for up to the lease after a network-free failure |
| Switch off on unknown drivers | A wrong control call could hurt apps | New driver branches need checking before they are enforced |
| Read allocation, do not allocate | The scheduler and DRA driver already do it | Needs a DRA driver that publishes `compute` |
| Minimum turn 5 ms | Shorter turns lost 10–13% of throughput on an L40S | A small share waits longer for its turn |

## Failure handling

| Failure | What happens |
| --- | --- |
| Agent crashes | Helpers let go at once; apps run on normal turns. New agent picks them up |
| Helper cannot reach the agent | The app runs unmanaged; nothing is changed |
| Unsupported driver | The agent enforces nothing on that node and says so in the log, status and claim |
| A control call fails | The queue is reported as not in force; `dgctl status` exits non-zero |
| App forks | The child registers as its own process |
| Shares on a GPU add up to more than 100 | Turns are still in proportion; a warning is logged |

## Use cases

"Today" means it works with what is built. Shares were measured on a real GPU for apps that keep the GPU busy; see the limit in use case 3.

| # | Use case | What you set | Status |
| --- | --- | --- | --- |
| 1 | **Chatbot and nightly report on one GPU.** The chatbot stays fast while the report runs | Claims of 70 and 30 | Today |
| 2 | **Several small models on one GPU.** Three inference services that each need a fraction | Claims of 60, 30, 10 | Today. Measured 60.0 / 30.0 / 10.0 |
| 3 | **A training job next to a service.** Training loops that read a result every step wait for the GPU often | Shares, and a limit on the other apps | Today. With shares alone such an app can drop to an equal split; with the other app limited to its share it got 70.2% of 70 |
| 4 | **Batch job that uses the GPU when nobody else does.** Nightly work gets the whole GPU at night, a small share by day | A small share, such as 10 | Today. Idle time goes to whoever is busy |
| 5 | **Canary of a new model version.** The new version gets a little GPU time beside the old one | 90 and 10 | Today. Measured 90.0 / 10.0 |
| 6 | **One GPU split between teams.** Each team's pods get the team's part | Shares per claim | Today, per pod. Per-team totals need feature 11 |
| 7 | **Shared notebooks.** Several people explore on one GPU without one notebook starving the rest | Equal or weighted shares | Today for time. Memory is not limited by DynaGPU |
| 8 | **CI jobs with GPU tests** next to a long-running service | A small share for CI | Today |
| 9 | **A single workstation or server without Kubernetes** | Share rules in a JSON file | Today |
| 10 | **Servers that use CUDA graphs** (bundled work), where tools that count launches let the whole bundle through | Shares | Method measured with a test program. Not yet tried with vLLM or TensorRT-LLM |
| 11 | **Sharing without the crash risk of MPS.** One app crashing must not take the others down | Nothing extra | Today. Each app has its own context |
| 12 | **Multi-GPU training beside single-GPU apps** | `"multiGPU": "align"` | Built. Not yet run on real GPUs |
| 13 | **Seeing whether a share is really in force,** from the pod's own claim | `claimStatus.enabled` | Today |
| 14 | **Capping a tenant** so it cannot use more than it pays for, even on an idle GPU | A limit | Today. Limits of 5 to 80% held within 1 point on an H100 |
| 15 | **An urgent request jumps the queue.** A latency-critical service pauses the others for a moment | `priority: high`, and one call in the app per request | Built. The app must make the call; without it the neighbours only get shorter turns |
| 16 | **Charging back GPU time** to teams by what they used | Usage metrics | Needs feature 1 |
| 17 | **A lab or classroom.** Many students on a few GPUs, each with a small fair slice | Equal shares | Today, up to what fits in GPU memory. A 1/20 share waits up to 95 ms for a turn |
| 18 | **Upgrading or removing DynaGPU without touching apps** | `helm uninstall` or upgrade | Today. Apps keep running on normal turns |

## Possible future features

The first three are Stage 6 of the plan. The rest are ideas, in rough order of how much they would matter. Hard limits (2) and priority (3) are built.

| # | Feature | What it adds | Needs |
| --- | --- | --- | --- |
| 1 | **GPU time accounting** | How much GPU time each app really used, as metrics | A measuring method chosen on a real GPU |
| 2 | **Hard limits** | **Built** ([Hard Limits](limits.md)): the app runs only in a slot of its own in each round. Still open: giving its unused slot to others | 1, for the open part |
| 3 | **Priority** | **Built** ([Priority](priority.md)): the app says it has work with one call, and the others are paused. Still open: noticing work without the app's help | Pause and resume, which the helper already has |
| 4 | **Share correction for apps that wait** | Lengthen the turn of an app that keeps giving its turn up, until its measured time matches its share | 1. The biggest gap found on the real GPU |
| 5 | **Shortfall reporting** | `dgctl` and the claim say "got 50% of a 70% share", not just "turn in force" | 1 |
| 6 | **Jobs across several pods** | **Built** for pods on one node: the `dynagpu.io/group` annotation. Still open: across nodes | A way to name the group, such as a label |
| 7 | **A real DRA driver** | Work with NVIDIA's DRA driver once it publishes `compute`, or a small driver of our own | The driver's support for consumable capacity |
| 8 | **Admission check** | Refuse or warn about claims that cannot work: no memory request, shares over 100, a share on an unsupported node | A webhook or a validating policy |
| 9 | **Burst credits** | An app that used less than its share earlier may use more for a while | 1 |
| 10 | **Shares by time of day** | Batch gets 80% at night and 20% by day, without editing claims | A policy object |
| 11 | **Tenant quotas and reports** | Shares and usage added up per namespace or team | 1 |
| 12 | **Latency mode** | Shorter cycles for apps that need quick turns, longer for throughput apps | Measuring switch cost per GPU model |
| 13 | **Autoscaling signals** | "Time waiting for a turn" as a metric for HPA or KEDA to add replicas | 1 |
| 14 | **Tamper detection** | Notice an app that dropped the helper or raised its own turn, and report it | Reading turn lengths from outside the app |
| 15 | **Memory awareness** | Show GPU memory per app next to its share, and warn before apps no longer fit | A memory limiter stays a separate tool |
| 16 | **`dgctl top`** | A live view of GPU time per app, like `top` | 1 |
| 17 | **Other vendors' GPUs** | AMD or Intel backends behind the same core | A vendor control for turn length; conformance tests exist |
| 18 | **MIG and MPS side by side** | Time shares inside one MIG slice | Testing; unknown whether the controls behave the same |
| 19 | **CRI-O and SELinux support** | Run on OpenShift-style nodes | Testing, and an SELinux policy for the socket |
| 20 | **Automatic driver checks** | A job that runs the conformance tests on each new driver release and updates the tested list | Regular access to a GPU |
| 21 | **Parking idle apps** | Take a long-idle app off the GPU completely and bring it back on its first request | 3. GPU memory would still be held |

## Risks

| Risk | Effect | What limits it |
| --- | --- | --- |
| NVIDIA changes or removes the driver controls | Shares stop working on new drivers | The agent switches off on unknown branches; headers were identical across 15 versions from 535 to 620 |
| Apps that wait for the GPU | Shares not met, with no warning | Documented; features 4 and 5 |
| Tested on little hardware | Unknown behaviour on other GPUs | [Support matrix](support-matrix.md) says exactly what ran |
| Occasional slow control calls (7 of 13,576 over 50 ms) | A turn change is late now and then | Cause not yet found |
| An app removes the helper | That app gets normal turns | Not a security tool by design; feature 14 |

## Where to read more

- How to run it: [agent](agent.md), [install](install.md)
- What it shows: [visibility](visibility.md)
- What was measured: [first run on a real GPU](real-gpu-run.md), [spike results](../spike/results)
- What it is not: [scope](scope.md)
