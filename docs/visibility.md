# Seeing What DynaGPU Is Doing

_Written 2026-12-28. Covers the first part of Stage 7 of [the plan](plan.md): metrics, a dashboard and `dgctl`. Tested against a fake driver and in a kind cluster with a fake GPU; not yet run on a real GPU._

## Summary

The node agent can tell you what it is enforcing, in three forms that are made from the same state and so always agree:

- **`dgctl status`**, a table for people.
- **`/metrics`**, for Prometheus, with a ready-made Grafana dashboard.
- **`/status`**, the same as JSON.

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

Per app process on a GPU, with the labels `gpu`, `namespace`, `pod`, `container`, `claim` and `pid`:

| Metric | Meaning |
| --- | --- |
| `dynagpu_queue_managed` | 1 if the app has a share that is enforced, 0 if it is left alone |
| `dynagpu_queue_share` | The share it was given, 1 to 100 |
| `dynagpu_queue_guaranteed_ratio` | The part of the GPU's time it gets when every managed app is busy, 0 to 1 |
| `dynagpu_queue_turn_seconds` | The turn length the plan gives it |
| `dynagpu_queue_applied_turn_seconds` | The turn length in force. 0 means the app's own |
| `dynagpu_queue_enforced` | 1 if the turn in force is the planned one |

Counters, since the agent started:

| Metric | Meaning |
| --- | --- |
| `dynagpu_control_calls_total{op, result}` | Settings sent to apps. `op` is `set-timeslice` or `clear-timeslice`; `result` is `ok` or `error` |
| `dynagpu_control_call_duration_seconds{op}` | Histogram of how long an app took to apply a setting, as the agent saw it. Normally under a millisecond; a driver call can now and then take up to about 200 ms ([week 2, E8](../spike/results/week2.md)) |
| `dynagpu_queue_events_total{event}` | `added`: an app started using a GPU. `removed`: it stopped. `reset`: it dropped its settings because its safety lease ran out |

The usual `go_` and `process_` metrics about the agent itself are there too.

`pid` is the process ID on the node. It keeps two processes of one container apart, and it means a restarted app is a new series.

### Not published yet

The README names four metrics that need measured GPU time. They come with [Stage 6](plan.md):

| Metric | Needs |
| --- | --- |
| `dynagpu_gpu_time_seconds_total` | Per-app accounting |
| `dynagpu_throttled_seconds_total` | Hard limits |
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

## Not built yet

- **Measured GPU time,** and the four metrics that need it (Stage 6).
- **The enforcement level in the claim's status,** so that it can be read with `kubectl` and no access to the node. It is the remaining item of Stage 7.
