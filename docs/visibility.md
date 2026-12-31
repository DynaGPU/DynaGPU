# Seeing What DynaGPU Is Doing

_Written 2026-12-28, claim status added 2026-12-30. Covers Stage 7 of [the plan](plan.md): metrics, a dashboard, `dgctl` and the claim's status. Tested against a fake driver and in a kind cluster with a fake GPU. `dgctl` and the claim status also ran on a real H100 ([First Run of the Product on a Real GPU](real-gpu-run.md)); the dashboard has not been looked at in a real Grafana._

## Summary

The node agent can tell you what it is enforcing, in three forms that are made from the same state and so always agree:

- **`dgctl status`**, a table for people.
- **`/metrics`**, for Prometheus, with a ready-made Grafana dashboard.
- **`/status`**, the same as JSON.

A fourth form is for the owner of a pod, who has no access to the node: the agent can write whether a claim's share is in force into [the claim's own status](#in-the-claims-status). It is off by default, because it is the only thing that makes the agent write to the cluster.

All three show **what the agent set**: each app's share, the turn length the plan gives it, and whether that turn is in force. They do **not** yet show how much GPU time an app actually used. That needs per-app accounting, which comes with limits and priority ([Stage 6](plan.md)).

## Turning it on

The agent serves nothing until `metricsAddr` is set in its [configuration file](agent.md#configuration-file):

```json
{"metricsAddr": "127.0.0.1:9494"}
```

With the Helm chart it is on by default, on port 9494 of the agent's pod. Everything served is read-only, but it shows pod names, shares and turn lengths to anything that can reach the port. Limit that with a NetworkPolicy if it matters, or turn it off with `metrics.enabled=false`.

If the address cannot be served, for example because the port is taken, the agent says so in its log and **keeps enforcing**.

## `dgctl status`

On Kubernetes, `dgctl` is in the agent's image:

```bash
kubectl -n dynagpu-system exec <agent pod> -- dgctl status
```

On one machine, `make build` puts it in `bin/dgctl`.

```
Agent v0.1.0 on gpu-node-1, nvidia backend
Enforcing shares at level "full"

GPU GPU-b1028956-cfa2-0990-bf4a-5da9abb51763
  cycle 16.667ms, shares add up to 100
  POD                      CONTAINER  CLAIM        PID   SHARE  WHEN BUSY  TURN      IN FORCE  STATE
  default/support-chatbot  server     chatbot-gpu  4242  70     70.0%      11.667ms  11.667ms  ok
  default/weekly-report    report     report-gpu   4250  30     30.0%      5ms       5ms       ok
```

| Column | Meaning |
| --- | --- |
| `SHARE` | The share the app was given, from its claim or the configuration file |
| `WHEN BUSY` | The part of the GPU's time the app gets when every managed app on the GPU is busy. It gets more while others are idle |
| `TURN` | The turn length the plan gives the app |
| `IN FORCE` | The turn length the app has now. `own` is the app's own, as CUDA set it |
| `STATE` | `ok`; `being applied` or `being released` for a moment after a change; `FAILING` with the reason; or `left alone` with the reason, for an app that has the helper but no share |

Only apps that have the helper loaded are listed. On Kubernetes that is the containers whose claim holds a share; a GPU app without one is not seen at all.

With shares from Kubernetes, the pod, container and claim are the real ones: the agent finds them from the process's cgroup, not from what the app says. With shares from a file, they are the app's own tags.

| Flag | Meaning |
| --- | --- |
| `-addr host:port` | Where the agent serves its status. Default `$DYNAGPU_ADDR`, or `127.0.0.1:9494` |
| `-o json` | The report as JSON, the same as `/status` |
| `-watch 2s` | Show it again every 2 seconds |

| Exit status | Meaning |
| --- | --- |
| 0 | The agent enforces, and every managed app has the turn its share calls for |
| 1 | The node is not enforcing, or some managed app does not have its turn |
| 2 | The agent could not be reached, or the command was wrong |

That makes `dgctl status` usable as a check in a script.

`SIGUSR1` still makes the agent write the same plan to its log, for when the port is off.

## Metrics

Per node:

| Metric | Meaning |
| --- | --- |
| `dynagpu_enforcing` | 1 if the agent enforces shares on this node. 0 if it leaves every app alone, for example on an NVIDIA driver outside the checked range |
| `dynagpu_enforcement_level{level}` | How well shares are enforced: 4 `full`, 3 `duty-cycle`, 2 `priority-only`, 1 `partition`, 0 `none` ([what the levels mean](design/vendor-backends.md#how-to-handle-the-differences)) |
| `dynagpu_agent_info{version, backend, node}` | Always 1 |

Per GPU, with the label `gpu`:

| Metric | Meaning |
| --- | --- |
| `dynagpu_gpu_cycle_seconds` | How long one round of turns takes when every managed app is busy |
| `dynagpu_gpu_requested_share` | Sum of the shares of the managed apps. Over 100 means overcommitted |
| `dynagpu_gpu_overcommitted` | 1 if the shares add up to more than 100 |
| `dynagpu_gpu_queues{managed}` | App processes on the GPU, managed and not |
| `dynagpu_gpu_round_seconds` | How long one round of slots takes, on a GPU where [apps that use several GPUs](multi-gpu.md) are switched together. 0 elsewhere |

Per app process on a GPU, with the labels `gpu`, `namespace`, `pod`, `container`, `claim` and `pid`:

| Metric | Meaning |
| --- | --- |
| `dynagpu_queue_managed` | 1 if the app has a share that is enforced, 0 if it is left alone |
| `dynagpu_queue_share` | The share it was given, 1 to 100 |
| `dynagpu_queue_guaranteed_ratio` | The part of the GPU's time it gets when every managed app is busy, 0 to 1 |
| `dynagpu_queue_turn_seconds` | The turn length the plan gives it |
| `dynagpu_queue_applied_turn_seconds` | The turn length in force. 0 means the app's own |
| `dynagpu_queue_enforced` | 1 if the turn in force is the planned one |
| `dynagpu_queue_multi_gpu` | 1 if the app has a share on several GPUs |
| `dynagpu_queue_slot_seconds` | How long in each round the app is let on the GPU, on a GPU with slots. 0 elsewhere |

Counters, since the agent started:

| Metric | Meaning |
| --- | --- |
| `dynagpu_control_calls_total{op, result}` | Settings sent to apps. `op` is `set-timeslice`, `clear-timeslice`, or `pause` and `resume` for the slots of multi-GPU apps; `result` is `ok` or `error` |
| `dynagpu_control_call_duration_seconds{op}` | Histogram of how long an app took to apply a setting, as the agent saw it. Normally under a millisecond; a driver call can now and then take up to about 200 ms ([week 2, E8](../spike/results/week2.md)) |
| `dynagpu_queue_events_total{event}` | `added`: an app started using a GPU. `removed`: it stopped. `reset`: it dropped its settings because its safety lease ran out |

The usual `go_` and `process_` metrics about the agent itself are there too.

`pid` is the process ID on the node. It keeps two processes of one container apart, and it means a restarted app is a new series.

### Not published yet

The README names four metrics that need measured GPU time. They come with [Stage 6](plan.md):

| Metric | Needs |
| --- | --- |
| `dynagpu_gpu_time_seconds_total` | Per-app accounting |
| `dynagpu_throttled_seconds_total` | Per-app accounting. [Limits](limits.md) are built, and show as `dynagpu_queue_limit` and `dynagpu_queue_slot_seconds` |
| `dynagpu_preemptions_total` | Priority |
| `dynagpu_wait_seconds_total` | Per-app accounting |

### Alerts worth having

| Alert when | It means |
| --- | --- |
| `dynagpu_enforcing == 0` for some minutes | A GPU node where no share is enforced. `dgctl status` on it says why |
| `dynagpu_queue_enforced == 0` for more than a minute | An app's turn length is not being kept. `dgctl status` shows the driver's reason |
| `dynagpu_gpu_overcommitted == 1` | Shares over 100 on one GPU. The scheduler should not allow that; check the DRA driver's capacity |
| `increase(dynagpu_queue_events_total{event="reset"}[10m]) > 0` with no agent restart | Apps went a whole lease without hearing from the agent |

## Scraping

The chart gives the agent's pod a port named `metrics` and, unless `metrics.scrapeAnnotations` is false, the annotations `prometheus.io/scrape`, `prometheus.io/port` and `prometheus.io/path`.

With the Prometheus Operator, have the chart create a `PodMonitor` instead:

```bash
helm upgrade dynagpu deploy/helm/dynagpu -n dynagpu-system --reuse-values \
  --set metrics.podMonitor.enabled=true \
  --set metrics.podMonitor.labels.release=prometheus
```

| Value | Default | Meaning |
| --- | --- | --- |
| `metrics.enabled` | `true` | Serve `/metrics`, `/status` and `/healthz` |
| `metrics.port` | `9494` | The port |
| `metrics.scrapeAnnotations` | `true` | Add the `prometheus.io/*` annotations to the pod |
| `metrics.podMonitor.enabled` | `false` | Create a `PodMonitor`. Needs the Prometheus Operator's CRDs |
| `metrics.podMonitor.interval` | `15s` | How often to scrape |
| `metrics.podMonitor.labels` | none | Extra labels, for an operator that selects monitors by label |

The pod's readiness follows `/healthz`. There is no liveness probe on purpose: restarting the agent takes every app's share away for a moment.

## Dashboard

[`deploy/grafana/dynagpu.json`](../deploy/grafana/dynagpu.json) is a Grafana dashboard. Import it and pick your Prometheus data source.

| Row | Shows |
| --- | --- |
| Top | Nodes enforcing and not, managed apps, apps without their turn, overcommitted GPUs, lease resets |
| Apps | Every managed app with its share, what it gets when all are busy, its turn, and whether it is in force |
| Plan | Each app's guaranteed part of the GPU over time, and the share requested per GPU |
| Health | Time to apply a setting (p50 and p99), settings sent and refused, apps starting and stopping |

A test checks that every metric the dashboard asks for is one the agent publishes. The dashboard itself has not been loaded into a Grafana yet.

## `/status`

`GET /status` returns one JSON object, the same one `dgctl status -o json` prints:

```json
{
  "version": "v0.1.0",
  "node": "gpu-node-1",
  "backend": "nvidia",
  "enforcing": true,
  "level": "full",
  "gpus": [{
    "gpu": "GPU-b1028956-cfa2-0990-bf4a-5da9abb51763",
    "cycleMicros": 16667,
    "totalShare": 100,
    "queues": [{
      "process": 1, "pid": 4242,
      "namespace": "default", "pod": "support-chatbot", "container": "server", "claim": "chatbot-gpu",
      "managed": true, "share": 70, "wantMicros": 11667, "appliedMicros": 11667
    }]
  }]
}
```

When the node is not enforcing, `enforcing` is false and `reason` says why. A queue that is left alone has `reason`; one whose turn cannot be set has `error`. Fields may be added; none of this is a stable API before the first release.

## In the claim's status

With `claimStatus` on, the agent sets one condition, `dynagpu.io/TimeShare`, on the GPU of every claim on its node that holds a share. Anyone who can read the claim can read it:

```console
$ kubectl get resourceclaim support-chatbot-gpu-f8xkk -o jsonpath='{.status.devices[*].conditions}'
[{"type":"dynagpu.io/TimeShare","status":"True","reason":"Enforced",
  "message":"level full; share 70: a turn of 11.667ms in a cycle of 16.667ms on GPU-fake-0, 70.0% of its time when every app is busy", ...}]
```

| Status | Reason | Meaning |
| --- | --- | --- |
| `True` | `Enforced` | Every GPU process of the claim has the turn length its share calls for. The message has the level, the turn and the part of the GPU's time it comes to |
| `False` | `NotEnforced` | At least one process does not have its turn. The message says which turn it wants, which it has, and the error |
| `False` | `NodeNotEnforcing` | The agent enforces nothing on that node, for the reason in the message. The app runs with the GPU's default turns |
| `Unknown` | `NoAppConnected` | No GPU app of the claim is connected to the agent: it has not started using the GPU, has exited, or does not have the helper library |
| `Unknown` | `AgentStopped` | The agent stopped. It writes this on its way out, so a stale `True` is not left behind |

Things to know:

- **It says what the agent set, like everything else here.** `True` means the turn length is in force, not that the app measurably got its share.
- **A change shows within about 4 seconds.** The agent looks every 2 seconds and writes what two looks in a row found, so the moment between an app starting and its turn being set is not reported as a failure.
- **An agent that is killed cannot say so.** After a crash or a lost node the last condition stays until the agent is back. `lastTransitionTime` says how old it is.
- **Nothing else in the claim is touched.** The condition is applied under the field manager `dynagpu-agent`, next to whatever the GPU's own driver wrote there.

Turn it on with the chart, naming the DRA driver of your GPUs:

```bash
helm upgrade dynagpu deploy/helm/dynagpu -n dynagpu --reuse-values \
  --set claimStatus.enabled=true --set 'claimStatus.drivers={gpu.nvidia.com}'
```

That gives the agent two more permissions: `patch` on `resourceclaims/status`, and `associated-node:patch` on `resourceclaims/driver` for the drivers named. On clusters that check status writes per driver, the second limits the agent to those drivers' devices in claims allocated to its own node. On clusters that do not, the first lets it patch the status of any claim. If the permission is missing the agent logs `claim status NOT written` and keeps enforcing.

Without the chart, set `"claimStatus": true` in the agent's file; it needs `"shareSource": "kubernetes"`.

## Not built yet

- **Measured GPU time,** and the four metrics that need it (Stage 6).
