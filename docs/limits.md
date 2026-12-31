# Hard Limits

_Written 2026-12-31. Covers items 34, 36 and part of 35 of Stage 6 of [the plan](plan.md). Tested against a fake driver and on one real H100, driver 615.71.10 (raw outputs: [`results/2026-12-31-h100-limits`](results/2026-12-31-h100-limits)). Priority (item 37) is not built, and GPU time is still not measured per app._

## Summary

A limit is the most GPU time an app may have, **even when the GPU is otherwise idle**. A share is what an app gets when the GPU is busy; without a limit it can use everything nobody else wants.

DynaGPU holds an app to its limit by pausing it: in every 100 ms the app runs in one slot of its own and is off the GPU for the rest. On an H100, limits of 5 to 80% came out within 1 point of what was asked.

A limit also fixes the split for [apps that wait for the GPU](real-gpu-run.md#apps-that-wait). Two PyTorch apps with shares of 70 and 30 got 50 / 50; with the smaller one limited to 30 they got 70.2 / 29.8.

## Setting a limit

In the configuration file, on the share rule:

```json
"shares": [
  {"claim": "chatbot-gpu", "share": 70},
  {"claim": "report-gpu", "share": 30, "limit": 30}
]
```

On Kubernetes, as an annotation on the pod:

```yaml
metadata:
  annotations:
    dynagpu.io/compute-limit: "30"
```

- The limit is 1 to 100 and **must be at least the share**. In the file a smaller value is an error. On a pod it is ignored, with a warning in the agent's log.
- The annotation applies to every container of the pod that has a share.
- The share still comes from the claim. A pod with no share has no limit either.
- `"multiGPUWindow"` sets the length of the round (default 100 ms). It has that name because [apps on several GPUs](multi-gpu.md) use the same rounds.

## How it works

A GPU with a limited app runs in rounds:

1. **Each limited app has a slot of its own.** In it, every other app that DynaGPU manages on that GPU is paused. Outside it, the limited app is paused.
2. **The apps without a limit share one slot,** the rest of the round. In it they take turns by their turn lengths, as on any GPU.
3. **If there is no app without a limit, the GPU idles** for the rest of the round.

How long a limited app's slot is:

| Its share | Its limit | Promised to others | Its slot | Why |
| --- | --- | --- | --- | --- |
| 40 | 40 | 0 | 40 ms | Alone: the limit |
| 30 | 30 | 70 | 30 ms | Share and limit are the same |
| 30 | 50 | 40 | 50 ms | 30 nobody was promised; it may take 20 of it |
| 30 | 50 | 70 | 30 ms | Everything is promised, so only its share |
| 5 | 5 | 0 | 10 ms of 200 ms | A slot is never under 10 ms; the round grows instead |

So a limit above the share lets the app use GPU time that **nobody was promised**. It does not let it use time another app was promised but is not using: DynaGPU cannot see that yet.

## What it costs

- **A limited app's unused slot is wasted.** If the app has nothing to do in its slot, the others are still paused. Give a limit to batch work that is always busy, not to a service that is mostly idle.
- **Everyone waits longer.** An app next to a limited one is off the GPU for the whole of that app's slot, tens of milliseconds, where plain shares would have it back in a few.
- **An app without the helper is not paused.** It keeps taking turns in the limited app's slot, so the limited app gets less than its slot. The limit still holds. Measured: an app limited to 30 next to an unmanaged busy app got 24.4%.

## Measured on an H100

`w1_busy` (back-to-back CUDA kernels), 20 s per run. "Got" is the app's kernels per second as a part of what it does alone (9,744/s).

| Case | Limit | Got |
| --- | --- | --- |
| Alone | 5 | 5.2% |
| Alone | 20 | 20.2% |
| Alone | 40 | 40.0% |
| Alone | 80 | 79.1% |
| Next to a busy app with share 80 | 20 | 19.9% (the other: 78.8%) |
| Next to a busy app with share 60 | 40 | 39.5% (the other: 59.5%) |
| Next to a busy app with share 20 | 80 | 79.2% (the other: 19.7%) |
| Two limited apps, nothing else | 20 and 30 | 20.1% and 29.3% |
| Share 30, limit 50, next to a share of 40 | 50 | 49.6% (the other: 49.3%) |

The plan asked for limits within 1 point on an H100. Every row is.

Unlike the spike's L40S runs, an app alone did **not** do more work than its limit. That run-up (up to +4.3 points) came from the L40S clocking higher when it is paused part of the time. It did not show on this H100. It has not been looked at again on an L40S.

### Apps that wait

Two PyTorch apps that wait for the GPU every 16 steps (`torch_matmul.py`), shares 70 and 30:

| Limits | Measured | Total, of one app alone |
| --- | --- | --- |
| None | 50.0% / 50.0% | 97% |
| Both limited to their share | 69.9% / 30.1% | 99% |
| Only the smaller one, to 30 | 70.2% / 29.8% | 99% |

Without a limit, each app gives up its turn whenever it waits, and the two end up alternating. In a slot of its own, an app that waits finds the GPU still its own when it comes back.

**So today's answer for an app that must get its share but waits for the GPU:** limit the *other* apps on the GPU to their shares.

### Soak

[The soak test](soak.md) now has a limited app among its apps. On the H100, with the agent killed at random:

| Run | Apps started | Agent killed or stopped | Result |
| --- | --- | --- | --- |
| 10 minutes | 3,318 | 1,346 | Pass. No driver error (Xid) |

On a real GPU the soak test cannot look inside the driver, so it checks what the agent reports and that every app recovers when the agent is gone. That a limited app is really paused and resumed is checked on the fake driver, and by the measurements above.

## What you see

`dgctl status`:

```text
GPU GPU-375ec08e-1519-6880-18ca-f7d8fa9748e6
  cycle 12.5ms, shares add up to 100
  apps with a limit run only in slots of their own, in rounds of 100ms
  POD  CONTAINER  CLAIM  PID    SHARE  WHEN BUSY  TURN   IN FORCE  STATE
  -    -          app1   13761  40     40.0%      5ms    5ms       ok, held to 40ms in every 100ms (limit 40%)
  -    -          app2   13762  60     60.0%      7.5ms  7.5ms     ok
```

- **Metrics:** `dynagpu_queue_limit` is the limit (0 for none). `dynagpu_queue_slot_seconds` and `dynagpu_gpu_round_seconds` are the slot and the round.
- **Claim status:** the message says `share 30, limit 30: runs for 30ms in every 100ms … and is paused for the rest`.
- **A limit that is not in force** shows as `LIMIT of 30% NOT ENFORCED`, `dgctl status` exits 1, and the claim's condition is `False`. This happens on a backend that cannot pause apps.

## Safety

A limit pauses apps, so the same rules hold as for [apps on several GPUs](multi-gpu.md#what-cannot-leave-an-app-paused): if the agent stops or is killed, every app is running again within the lease, usually in under a millisecond. The tests stop the agent while a limited app is paused and check exactly that.

## How GPU time is measured: it is not

The plan left open how to measure each app's GPU time (item 34). What the driver offers was looked at on the H100:

| Method | What it gives | Verdict |
| --- | --- | --- |
| Utilisation samples per process (what `nvidia-smi pmon` shows) | About 7 samples a second, each counted wholly for whichever process was on the GPU at that moment. A 70 / 30 split read 99 / 0, 84 / 14, 70 / 28 and 56 / 42 in successive seconds | Too coarse and too noisy to steer a 100 ms window |
| Process accounting | An average over the process's whole life | Useless for control |
| A counter of GPU time per queue | Not found in the driver's headers | — |

So limits do not measure anything. They work because **an app that is paused uses no GPU time**: its slot is the most it can have. That is exact and needs no feedback.

What this leaves out:

- **No "GPU time used" metric.**
- **No reuse of a limited app's idle slot.**
- **A limit above the share cannot borrow** what another app was promised and is not using.

## Not built

- **Priority** (item 37): pausing other apps the moment an urgent app has work.
- **Measured share top-up** (item 35): lengthening the turn of an app that waits. Limits on the other apps do the job today, at the cost above.
- **A limit per container.** The annotation is per pod.
- **Limits on several GPUs with different shares.**
- **The cluster test does not cover the annotation.** It is tested with a fake API server only.
