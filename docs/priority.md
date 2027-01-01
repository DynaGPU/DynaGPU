# Priority

_Written 2027-01-01. Covers item 37 of Stage 6 of [the plan](plan.md). Tested against a fake driver. **Not yet measured on a real GPU**: the latency numbers below are the spike's, from a script doing by hand what the agent now does._

## Summary

An app with high priority can have the other apps on its GPU paused while it works, so its requests do not wait for their turns.

DynaGPU cannot see work arrive at an app: a CUDA app sends work to the GPU without a system call, so nothing outside it can notice. **The app has to say so**, with one function call when a request comes in. That is the only change to an app that any DynaGPU feature asks for, and an app that does not make the call still gets something: shorter turns for its neighbours.

## Setting it

In the configuration file:

```json
"shares": [
  {"claim": "chatbot-gpu", "share": 70, "priority": "high"},
  {"claim": "report-gpu", "share": 30}
]
```

On Kubernetes, as an annotation on the pod:

```yaml
metadata:
  annotations:
    dynagpu.io/priority: "high"
```

There are two levels: `high`, and everything else. `normal` and `low` are accepted and mean the same as leaving it out.

## What high priority does

**1. Shorter turns on that GPU, with no change to the app.** A GPU with a high-priority app uses `priorityTurn` (default 2 ms) as its shortest turn, not `minTurn` (5 ms). With shares of 70 and 30 the turns are 7 ms and 3 ms, where they would be 11.667 ms and 5 ms. The high-priority app then waits at most 3 ms for its neighbour. The cost is more switching: the spike measured about 4% of throughput lost at 5 ms turns and 10–13% at 1 ms.

**2. The others are paused when the app says it has work.** The app calls `dynagpu_urgent(ms)`. Every app of lower priority that DynaGPU manages on its GPUs is paused within about a millisecond, and stays off until `ms` milliseconds have passed. Then they run again.

## The call

```c
int dynagpu_urgent(unsigned hold_ms);   // 0: the agent was told. -1: there is no agent
```

The function is in DynaGPU's helper library, which is already loaded into the app. Look it up at run time, so the app needs no header and runs unchanged where DynaGPU is not installed.

C or C++:

```c
#include <dlfcn.h>
static int (*urgent)(unsigned);
// once, at start:
urgent = (int (*)(unsigned))dlsym(RTLD_DEFAULT, "dynagpu_urgent");
// when a request arrives:
if (urgent) urgent(20);
```

Python:

```python
import ctypes
try:
    urgent = ctypes.CDLL(None).dynagpu_urgent
except AttributeError:
    urgent = lambda ms: -1          # DynaGPU is not here

def handle(request):
    urgent(20)                      # about how long a request takes, in ms
    ...
```

- **`hold_ms` is how long the work is expected to take,** 1 to 1,000. Too short, and the others come back in the middle of the request. Too long, and they are held off for nothing.
- **Call it for every request.** During a burst the helper sends the agent one message per half `hold_ms`, not one per call, and the others stay paused throughout: one pause per burst.
- **It never waits.** It sends one small message and returns. The request's own work can start at once; the others are off the GPU about a millisecond later.
- **From an app without high priority it does nothing.**

## What it overrides

- **Shares.** While the others are held off they get no GPU time. An app that calls `dynagpu_urgent` without pause can starve its neighbours. The agent allows one call to hold a GPU for at most 1 s, and nothing more: give high priority only to apps you trust to use it for real requests.
- **Limits of others.** A limited app is paused in the hold like any other, and loses that part of its slot.
- **Not its own limit.** A high-priority app that also has a [limit](limits.md) is still off the GPU outside its slot.
- **Not apps without the helper,** and not apps with equal priority. They keep taking turns.

## What to expect

From the spike, on an L40S, where a script paused two busy apps for each request of a third ([week 2, E6](../spike/results/week2.md#e6-priority-latency)):

| Case | p50 | p99 |
| --- | --- | --- |
| The app alone | 26 µs | 36 µs |
| The GPU's default 2 ms turns, two busy neighbours | 2.31 ms | 4.47 ms |
| Neighbours' turns cut to 1 ms | 1.25 ms | 2.33 ms |
| Neighbours paused for each request | 0.83 ms | 1.00 ms |

There the script waited for the pause before sending the work, so each request paid the pause (about 0.75 ms). The product does not wait, and keeps the neighbours paused through a burst, so requests after the first in a burst should see close to the "alone" figure. **That has not been measured.**

## What you see

- `dgctl status` shows `ok, high priority`, and `ok, high priority: the others are paused for it now` during a hold.
- `/status` has `priority` and `urgent` on each app.
- Metrics: `dynagpu_queue_priority` (1 for high), and `dynagpu_queue_events_total{event="urgent"}` counts the messages that reached the agent.

## Safety

Priority pauses apps, so the rules of [apps on several GPUs](multi-gpu.md#what-cannot-leave-an-app-paused) hold: a hold ends by itself when its time is up, and if the agent stops or is killed in the middle of one, every app is running again within the lease. The tests stop the agent during a hold and check that.

## Limits

- **The app must make the call.** Without it there are only the shorter turns.
- **A pause takes about 0.4 ms per app,** and several at once partly queue up in the driver. The first request of a burst waits for that.
- **Two levels only.**
- **The annotation is per pod,** and is tested against a fake API server only.
- **No record of how long each app was held off.** The README's `dynagpu_preemptions_total` is not published.
