# Apps That Use Several GPUs

_Written 2026-12-30. Covers Stage 8 of [the plan](plan.md). The scheduler is tested against a fake backend and, through the real helper library, against a fake driver with two GPUs. **This code has not run on a real GPU.** The method it uses was measured in the spike ([week 3, E11](../spike/results/week3.md#e11-nccl)), with a script in place of this code._

## Summary

A job with one process per GPU, such as distributed training with NCCL, only moves while it is on **all** its GPUs at the same moment. Each GPU's own scheduler takes turns on its own clock, so with shares alone such a job runs far below its share: in the spike, a 70% share on two GPUs gave **34.8%** of the job's speed. With both GPUs switched together it gave **69.8%**.

The node agent can now switch such an app on all its GPUs together. It is **off by default**, because it has not run on real hardware:

| `multiGPU` | What happens to an app with a share on several GPUs |
| --- | --- |
| `"warn"` (default) | Each GPU takes turns on its own, as before. The agent says so in its log, in `dgctl status` and in the claim's status |
| `"align"` | The agent pauses and resumes apps so that the app has all its GPUs in the same slots |

Apps on one GPU each are not affected by either setting, on GPUs that carry no multi-GPU app.

## Turning it on

In the agent's [configuration file](agent.md#configuration-file):

```json
{"multiGPU": "align", "multiGPUWindow": "100ms"}
```

With the Helm chart: `--set config.multiGPU=align`.

`multiGPUWindow` is how long one round of slots takes. The default, 100 ms, is what the spike measured. The shortest slot is 10 ms; a round with a smaller share in it takes longer than the window.

## What counts as one app

| Shares come from | Processes that are one app |
| --- | --- |
| Kubernetes claims | The processes of one container. Pods that carry the same `dynagpu.io/group` annotation, in one namespace, are one app together |
| The configuration file | The processes that name the same claim; without one, the same pod and container |

An app is treated as multi-GPU when it has a share on more than one GPU. Two processes of an app on the same GPU are not.

**A job spread over several pods is one app only if you say so.** One pod per GPU, as some MPI and training operators make, is seen as separate apps unless every pod of the job has the same annotation:

```yaml
metadata:
  annotations:
    dynagpu.io/group: "train-42"
```

Give the pods of a job the same share. Only pods on the same node are switched together: DynaGPU does not line up GPUs across nodes. This has been tested against a fake API server only.

## How the slots work

GPUs that multi-GPU apps tie together are scheduled as one set. In each round of a set:

- **Each multi-GPU app has a slot** as long as its share of the round. In its slot, every other app with a share is paused on the GPUs the app uses.
- **One more slot belongs to the apps that use one GPU.** It is as long as the busiest GPU's such apps need. In it every multi-GPU app is paused, and the others share each GPU by turn length, as on any GPU.
- **An app on one GPU also runs whenever the app that has the slot does not use its GPU.**
- **A multi-GPU app with no other app with a share on its GPUs needs no slots.** Nobody is paused.

The spike's case, a 70% job on two GPUs and a 30% app on each:

| Slot | Length | Running | Paused |
| --- | --- | --- | --- |
| The job's | 70 ms | The job, on both GPUs | The two 30% apps |
| The others' | 30 ms | The 30% app on each GPU | The job, on both GPUs |

Apps without a share are never paused. They take GPU time from whoever is running, as they do everywhere.

## What you see

```console
$ dgctl status
GPU GPU-0
  cycle 16.667ms, shares add up to 100
  apps that use several GPUs are switched on them together, in rounds of 100ms
  POD    CONTAINER  CLAIM      PID  SHARE  WHEN BUSY  TURN      IN FORCE  STATE
  train  rank       train-gpu  811  70     70.0%      11.667ms  11.667ms  ok, 70ms on all its GPUs at once
  other  app        other-gpu  902  30     30.0%      5ms       5ms       ok
```

With `"warn"`, the same app shows `turn ok, but its GPUs switch apart: see multiGPU`, and its claim's condition says that work needing all its GPUs at once can run far below the share.

Metrics: `dynagpu_queue_multi_gpu`, `dynagpu_queue_slot_seconds`, `dynagpu_gpu_round_seconds`, and the `pause` and `resume` values of `op` in `dynagpu_control_calls_total` and `dynagpu_control_call_duration_seconds`.

## Limits

- **Not run on a real GPU.** The fake driver shows that the right processes are paused and resumed at the right times. It cannot show the job's speed. That needs the NCCL test of the plan's item 44, on 2 GPUs, then 4 or more, and with NVLink.
- **Shares become slots, which are coarser than turns.** An app on a GPU with slots waits up to a whole slot of another app before it runs: tens of milliseconds, against the usual few. Do not put latency-sensitive apps on GPUs that carry a multi-GPU app.
- **Chained apps can get less than their share.** Slots in a set never overlap. If app X uses GPUs 0 and 1 and app Y uses GPUs 1 and 2, they tie all three GPUs together, and a third app on GPU 0 adds its own slot. When the slots stand for more than 100, every app in the set gets less in proportion. The agent warns, and `dgctl` shows it.
- **A slow driver call shifts a slot.** Pausing normally takes about 0.4 ms, but a control call can now and then take up to about 200 ms ([week 2](../spike/results/week2.md)). Calls for different apps do not wait for each other, so a slow one leaves that one app running or paused for longer, for that slot.
- **Pausing an app costs it nothing but time, as far as the spike saw:** 600 pause cycles of NCCL ranks with 0 errors. Longer runs are for the soak test.
- **Different shares on an app's GPUs** are not supported with Kubernetes claims: such a container is left alone, as before.

## What cannot leave an app paused

| If this happens | Then |
| --- | --- |
| The agent stops or dies | Each app's helper resumes it at once when the connection closes, or within the lease, 1 s by default |
| A resume call fails | It is tried again every 10 ms until it works or the app is gone |
| A pause call fails | The app runs through that slot. Logged |
| The last multi-GPU app leaves | Everything paused is resumed at once, and no more pauses are sent |
| An app's lease runs out | The app resumed itself; the agent takes that in and carries on with the next slot |
