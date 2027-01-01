# Running the Node Agent

_Written 2026-12-26, updated 2026-12-28. Covers the agent as of Stage 5 of [the plan](plan.md): shares only, from a file or from Kubernetes claims, plus the metrics and status of Stage 7. Tested against a fake driver, in a kind cluster with a fake GPU, and once on a real H100 ([First Run of the Product on a Real GPU](real-gpu-run.md))._

## Summary

`dynagpu-agent` runs once per GPU server. Apps that have the shim loaded connect to it; it works out each app's turn length from its share and has the shims apply it.

The shares come from a configuration file, or from the pods' resource claims in Kubernetes.

## Quick start on one machine

```bash
make build shim                      # bin/dynagpu-agent and shim/build/libdynagpu.so

sudo mkdir -p /run/dynagpu /etc/dynagpu
sudo cp examples/agent.json /etc/dynagpu/agent.json
sudo bin/dynagpu-agent               # reads /etc/dynagpu/agent.json

# In two other terminals: the same GPU, a 70/30 split
DYNAGPU_CLAIM=chatbot-gpu LD_PRELOAD=$PWD/shim/build/libdynagpu.so ./my-chatbot
DYNAGPU_CLAIM=report-gpu  LD_PRELOAD=$PWD/shim/build/libdynagpu.so ./my-report-job
```

The agent logs each app as it registers and each turn length it sets. With `"metricsAddr": "127.0.0.1:9494"` in the file, `bin/dgctl status` shows every app, its share and its turn ([Seeing What DynaGPU Is Doing](visibility.md)). Stop the agent and both apps go back to the GPU's normal equal turns within about a second.

## Configuration file

JSON. A key the agent does not know is an error, so a spelling mistake cannot be silently ignored. Check a file without starting anything:

```bash
bin/dynagpu-agent --config agent.json --check
```

| Key | Default | Meaning |
| --- | --- | --- |
| `shares` | required | The share rules, see below |
| `defaultShare` | `0` | Share for GPU apps that no rule selects. `0` leaves them alone |
| `socket` | `/run/dynagpu/agent.sock` | The socket shims connect to. Apps must be able to reach it |
| `lease` | `"1s"` | How long an app keeps its settings without hearing from the agent |
| `cycle` | `"10ms"` | Length of one round of turns, when no turn would be below `minTurn` |
| `minTurn` | `"5ms"` | The shortest turn given |
| `priorityTurn` | `"2ms"` | The shortest turn on a GPU that has a high-priority app, 1 ms to `minTurn`. See [Priority](priority.md) |
| `allowUntestedDriver` | `false` | Enforce on NVIDIA driver branches outside 535 to 620 |
| `driverVersionPath` | `/sys/module/nvidia/version` | Where to read the driver version |
| `metricsAddr` | none | Where to serve metrics and status, such as `"127.0.0.1:9494"`. Not served unless set. See [Seeing What DynaGPU Is Doing](visibility.md) |
| `multiGPU` | `"warn"` | What to do about an app with a share on several GPUs. `"warn"`: say so and let each GPU take turns on its own. `"align"`: switch the app on all its GPUs together. See [Apps That Use Several GPUs](multi-gpu.md) |
| `multiGPUWindow` | `"100ms"` | With `"align"`, how long one round of slots takes |
| `claimStatus` | `false` | Write whether each claim's share is in force into the claim's status. Needs `shareSource` `"kubernetes"` and permission to write there. See [In the claim's status](visibility.md#in-the-claims-status) |
| `shareSource` | `"file"` | `"file"`: the rules in `shares`. `"kubernetes"`: the pods' resource claims, see [On Kubernetes](#on-kubernetes) |

### Share rules

```json
"shares": [
  {"claim": "chatbot-gpu", "share": 70},
  {"pod": "1234-abcd", "container": "report", "share": 30}
]
```

- A rule selects an app when **every** selector it sets (`pod`, `container`, `claim`) equals the app's tag.
- Rules are tried in order and **the first match wins**, so put specific rules first.
- `share` is 1 to 100, a percentage of the GPU's time when the GPU is busy.
- `limit`, optional, is the most GPU time the app may have even when the GPU is idle: from the share to 100. See [Hard Limits](limits.md).
- `priority`, optional, is `"high"` for an app whose work should not wait. See [Priority](priority.md).
- The tags are what the app's environment says: `DYNAGPU_POD_UID`, `DYNAGPU_CONTAINER`, `DYNAGPU_CLAIM`. **An app can claim any tag it likes.** That is acceptable on one machine you control. With `shareSource` `"kubernetes"` the tags are not used at all.

### How shares become turns

`turn = cycle × share ÷ total of the shares on that GPU`, and if that makes the smallest turn shorter than `minTurn`, every turn is stretched so the smallest is exactly `minTurn`.

| Apps on the GPU | Turns |
| --- | --- |
| 70 and 30 | 11,667 µs and 5,000 µs |
| 90 and 10 | 45 ms and 5 ms |
| One app, any share | 10 ms |
| 80 and 60 | 6,667 µs and 5,000 µs, with a warning: the shares are over 100 |

Two things follow that are easy to miss:

- **Only apps the agent manages are in the plan.** An app with no rule (and `defaultShare` 0), or without the shim, keeps the GPU's default 2 ms turn and still takes its turns. It takes time away from the managed apps, so their split of the *whole* GPU is no longer what the rules say.
- **A small share means a long wait.** With 95 and 5, the small app waits up to 95 ms for its next turn; with 99 and 1, up to 495 ms.

## On Kubernetes

To install it in a cluster, see [Installing DynaGPU on Kubernetes](install.md). This section says what the agent does there.

With `"shareSource": "kubernetes"` there are no rules to write. A container's share is the `compute` capacity that the scheduler granted in its `ResourceClaim`:

```json
{"shareSource": "kubernetes"}
```

| Key | Default | Meaning |
| --- | --- | --- |
| `nodeName` | `$NODE_NAME` | This node's name. Only its pods are watched |
| `capacityName` | `"compute"` | The DRA capacity that holds the share of GPU time, 1 to 100. A driver-qualified name such as `gpu.example.com/compute` matches too |
| `injectShim` | `true` | Add the shim to new GPU containers through the container runtime's NRI socket |
| `nriSocket` | `/var/run/nri/nri.sock` | The runtime's NRI socket |
| `shimSource` | `/usr/lib/dynagpu/libdynagpu.so` | The shim library among the agent's own files |
| `shimHostDir` | `/var/lib/dynagpu/lib` | Where on the node the agent copies the library, for containers to mount |

`shares` and `defaultShare` are refused here: a rule that selects by tag would let an app pick its own share.

### What the agent needs from the node

- **The node's process IDs** (`hostPID: true` in a pod). Without them it cannot tell which process an app is, and leaves every app alone.
- **Three node directories under the same path as on the node:** the directory of `socket`, `shimHostDir`, and the directory of `nriSocket`.
- **NRI turned on in the container runtime.** containerd has it on by default from version 2.0; for other versions and runtimes, check their configuration.
- **Permission to read pods in all namespaces, and to read ResourceClaims.** With `claimStatus`, also to patch their status.

### What a container gets

A container whose claim holds a share is changed as it is created. Nothing else is touched:

| Change | Value |
| --- | --- |
| Read-only mount | `shimHostDir` at `/opt/dynagpu/lib` |
| Read-only mount | The socket's directory at `/run/dynagpu` |
| `LD_PRELOAD` | `/opt/dynagpu/lib/libdynagpu.so`, added after anything the image already preloads |
| `DYNAGPU_AGENT_SOCK` | `/run/dynagpu/agent.sock` |
| `DYNAGPU_POD_UID`, `DYNAGPU_CONTAINER`, `DYNAGPU_CLAIM` | Labels for the logs |

Containers that already run when the agent first starts cannot be changed. They get the shim the next time they are created.

### How an app is matched to its pod

1. The kernel says which process is on the other end of the socket.
2. That process's cgroup path, in `/proc/<pid>/cgroup`, holds its container ID. The app cannot change it.
3. The container runtime told the agent which pod and container that ID is. Failing that, the pod's status in the API server says so.
4. The pod's claim says how much GPU time the container was granted.

What the app says about itself is not used in any step.

### What is not enforced

| Case | Result |
| --- | --- |
| Container without a claim, or a claim without `compute` | Left alone |
| `compute` that is not a whole number from 1 to 100 | Left alone, with the reason in the log |
| One container, several GPUs with different shares | Left alone: telling a pod's GPUs apart is not built yet. The same share on every GPU works |
| App that drops `LD_PRELOAD`, is statically linked, or sets `DYNAGPU_DISABLE` | Runs with the GPU's default turns. DynaGPU [is not a security boundary](design/shim-protocol.md#known-limits) |
| Image built on musl (Alpine) | Not tested. The library is built for glibc, as CUDA images are, and is not expected to load |
| Pod created while the agent was down | Not given the shim until its container is created again |

## While it runs

| Signal | Effect |
| --- | --- |
| `SIGHUP` | Reads the file again and replans every GPU. Only the shares are reloaded; other keys need a restart. A file with an error is refused and the running shares stay. With shares from Kubernetes there is nothing to reload |
| `SIGUSR1` | Logs the current plan: every GPU, every app, its share, the turn it should have and the turn in force. `dgctl status` shows the same as a table |
| `SIGTERM`, `SIGINT` | Stops. Every app is back on normal turns before the agent exits |

Apps are never restarted for any of this. After an agent restart, the shims reconnect by themselves (within 2 seconds) and get their turns again.

## When things go wrong

| Situation | What the agent does |
| --- | --- |
| The NVIDIA driver is outside branches 535 to 620, or no driver is loaded | Logs `NOT ENFORCING on this node`, serves no socket, and stays running. No app is touched |
| Another agent already serves the socket | Refuses to start |
| The API server cannot be reached | Shares already known stay in force; new pods wait |
| The NRI socket is missing | Logs that new containers do **not** get the shim, and keeps trying. Apps that have the shim are still managed |
| A container is created before the agent has heard of its pod | Waits up to 1 s, then lets the container start unchanged and logs a warning |
| A turn length cannot be set | Logs it, shows it under `SIGUSR1`, and tries again after 1 s, doubling up to 30 s |
| The driver does not keep a turn length | The same. The shim puts the app's own turn back meanwhile |
| An app stops answering | Its shim is disconnected, which makes the shim undo everything |
| The shares on a GPU add up to more than 100 | Still splits in proportion, and warns |
| `metricsAddr` cannot be served | Logs it and keeps enforcing, without metrics and status |
| `claimStatus` is on and a claim cannot be written | Logs it, keeps enforcing, and tries again after 30 seconds |

## Not built yet

- Measured GPU time per app. [Hard limits](limits.md) and [priority](priority.md) are built.
- **Multi-GPU apps:** by default each GPU is planned by itself, and a job that needs all its GPUs at the same moment can run far below its share ([week 3, E11](../spike/results/week3.md#e11-nccl)). `"multiGPU": "align"` switches such a job on all its GPUs together, but that has not run on a real GPU yet: see [Apps That Use Several GPUs](multi-gpu.md).
