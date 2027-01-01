# DynaGPU: Shim and Agent Protocol

_Written 2026-12-26. Status: version 1, implemented in `shim/` and `pkg/shimproto`. Tested against a fake driver only; not yet run on a GPU._

## Summary

The node agent decides each app's turn length and when to pause it. The shim inside the app applies it, because the NVIDIA driver refuses these controls from any other process ([week 1, E2](../../spike/results/week1.md#e2-which-control-route-works)). This document defines how the two talk.

- **The shim connects to the agent**, over a Unix socket, and says which GPUs the app uses.
- **The agent sends commands:** set a turn length, pause, resume.
- **If the agent goes away or goes quiet, the shim undoes everything by itself.** The app returns to the GPU's normal equal turns.

## Transport

| Item | Value |
| --- | --- |
| Socket | Unix `SOCK_SEQPACKET`, created by the agent |
| Path | `/run/dynagpu/agent.sock`, or `DYNAGPU_AGENT_SOCK` in the app's environment |
| Who connects | The shim, when the app creates its first compute GPU queue. A process that never uses a GPU never connects |
| Message | One packet, plain ASCII, at most 511 bytes |

A message is a verb followed by `key=value` fields, separated by single spaces:

```
ts id=7 gpu=GPU-b1028956-cfa2-0990-bf4a-5da9abb51763 us=7000
```

Verbs, keys and values may only hold letters, digits and `. _ : / - + @`. A value is never empty. A key appears at most once, and a message has at most 12 fields. Anything else is malformed and is ignored by the receiver. Numbers are plain unsigned decimals.

A connection-based socket was chosen over the spike's per-process datagram sockets because both sides then learn at once when the other is gone: the agent sees an app exit, and the shim sees the agent die.

## Registering

```
shim   -> agent   hello v=1 pid=4242 shim=v0.1.0 pod=<uid> container=<name> claim=<name>
agent  -> shim    welcome v=1 lease_ms=1000
```

| Field | Meaning |
| --- | --- |
| `v` | Protocol version. This document is version 1 |
| `pid` | The app's process ID **as the app sees it**. Inside a container this is not the node's PID; the agent takes the real one from the socket (`SO_PEERCRED`) |
| `shim` | Shim build version, for logs |
| `pod`, `container`, `claim` | Optional tags, copied from `DYNAGPU_POD_UID`, `DYNAGPU_CONTAINER` and `DYNAGPU_CLAIM`, which the NRI plugin sets. Characters that cannot be sent become `_` |
| `lease_ms` | The lease, 100 to 60,000 ms. Outside that range, or missing, the shim uses 1,000 |

The tags come from the app's own environment, so they are labels for logs only. With shares from Kubernetes, the agent ignores them and finds the app's pod from the process's cgroup and what the container runtime recorded ([Running the Node Agent](../agent.md#how-an-app-is-matched-to-its-pod)).

If the agent will not serve this shim, it answers `bye reason=<word>` and closes. The shim then waits 30 seconds before trying again. If the agent does not answer within 1 second, or is not there at all, the shim retries after 100 ms, doubling up to 2 seconds.

## What the shim reports

```
shim -> agent   groups gpu=<uuid> n=<count>
shim -> agent   released reason=lease
shim -> agent   urgent ms=<milliseconds>
```

- **`groups`** says how many compute GPU queues (channel groups) the app has on one GPU. It is sent after registering and again whenever the number changes, including down to 0. `gpu` is the GPU's UUID as `nvidia-smi` shows it, or `unknown` if the shim could not find it out.
- **`released`** says the lease ran out and the shim has undone everything. The agent must send its settings again.
- **`urgent`** says the app has work that should not wait, for about that long (1 to 1,000 ms). It is sent when the app calls the shim's one exported function, `dynagpu_urgent`. The agent acts on it only for an app with priority ([Priority](../priority.md)). It has no reply. The shim leaves out a repeat that comes before half of the last time has gone by.

## Commands

Every command carries an `id` chosen by the agent, and gets exactly one reply with the same `id`. A command without an `id` is ignored.

| Command | Fields | What the shim does |
| --- | --- | --- |
| `ts` | `gpu`, `us` | Sets the turn length of every compute queue the app has on that GPU, 100 to 1,000,000 µs, then reads it back to check. `us=0` puts the app's own value back |
| `pause` | `gpu` | Disables every channel of those queues and preempts them off the GPU |
| `resume` | `gpu` | Enables them again |
| `hb` | none | Nothing. A heartbeat, to renew the lease |
| `dump` | none | Writes what the shim tracks to its log |

Replies:

```
ok  id=7 groups=1 us=412
err id=7 code=readback status=0xfffffff0 groups=0
```

| Field | Meaning |
| --- | --- |
| `groups` | How many queues the command now holds for. `ok groups=0` means the app has no queue on that GPU yet; the setting is kept and applied when one appears |
| `us` | Time the command took, in µs. Control calls can occasionally take 200 ms ([week 2](../../spike/results/week2.md)) |
| `code` | `bad-request` (missing or out-of-range field), `unknown` (verb not known), `driver` (the driver refused; `status` is its code), `readback` (the driver did not keep the turn length), `too-many-gpus` |

The turn length limits here are only a safety net. The 5 ms minimum turn is the planner's rule, not the shim's.

## Settings are kept per GPU, not per queue

The agent talks about GPUs. The shim keeps the last `ts` and `pause` state for each GPU and holds every compute queue on that GPU to it:

- **A new context gets the current settings by itself.** CUDA sets its own 2,048 µs turn on each new queue; the shim sees that call, remembers the value, and puts the agent's value back.
- **Channels added to a paused queue are paused too.**
- **Freed contexts are forgotten at once.** A pause that named a freed channel would be refused whole by the driver. This was the bug found in the [HAMi-core comparison](../../spike/results/hami-comparison.md).

Only the compute queue (engine type 1) is ever touched. Copy-engine queues run on their own runlists.

## Fail open

| If this happens | The shim does this |
| --- | --- |
| The agent's connection closes | Resumes every paused queue and restores every turn length at once, then reconnects |
| The agent is connected but silent for `lease_ms` while something is applied | The same, and sends `released reason=lease`. With nothing applied there is nothing to undo, so no lease runs |
| The driver does not keep a turn length (`readback`) | Puts the app's value back, reports the error, and does not retry until the next `ts` command |
| There is no agent | Nothing. The app runs with normal turns |
| A table inside the shim is full | The extra object is not tracked, and so is never changed. `dump` reports the count as `dropped` |
| The app forks | The child starts with nothing tracked and registers by itself if it uses a GPU |

Every message from the agent renews the lease. The agent should send a heartbeat a few times per lease, and keep the lease well above the 200 ms slow-call tail.

"The app's own value" is the turn length the app last set itself, or, if it never set one, the value read from the driver before the first change.

## Cost inside the app

The shim looks only at NVIDIA driver calls that create or free objects, and at `SET_TIMESLICE`. Kernel launches never pass through it. Driver frees take one uncontended lock; while the shim is sending a control call, a free or the creation of a tracked object waits for it.

## Known limits

- **Not a security boundary.** A hostile app can skip the shim or raise its own turn length.
- **An app that closes every file descriptor** (some daemonising code does) also closes the shim's socket. The agent sees the app as gone; the app keeps running with normal turns.
- **Fixed table sizes:** 64 queues, 64 channels per queue, 32 subdevices and 16 GPUs per process.
- **No usage reporting.** No usable way to measure each app's GPU time was found in the driver ([Hard Limits](../limits.md#how-gpu-time-is-measured-it-is-not)).
- **`urgent` was added without a new protocol version.** An agent from before it logs the message as unknown and carries on.

## Still to check on a GPU

Everything above passes against the fake driver in `shim/test/`. On real hardware these still need checking:

- [ ] The GPU UUID call (`NV2080_CTRL_CMD_GPU_GET_GID_INFO`) works from inside an app and matches `nvidia-smi`. It is new; the spike never used it.
- [ ] The spike tests E3, E5, E8 (10,000 pauses) and E10 (lease) pass with this shim instead of the spike shim.
- [ ] `cudaDeviceReset`, HAMi-core loaded at the same time, and a real multi-GPU app.
- [ ] One build works across drivers 535 to 620.

## Versions

A change that an old peer would misread needs a new `v`. New optional fields and new commands do not: unknown fields are ignored, and an unknown command gets `err code=unknown`.
