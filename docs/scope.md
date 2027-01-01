# What DynaGPU Is, and What It Is Not

_Written 2026-12-30. Covers item 49 of [the plan](plan.md)._

## What it is

DynaGPU gives each app that shares an NVIDIA GPU on Kubernetes **an agreed part of the GPU's time**. It sets the length of each app's turn in the GPU's own scheduler, so the split holds however the app submits its work.

## What it is not

| It is not | What that means for you |
| --- | --- |
| **A security boundary** | An app that wants to can drop the helper library, or raise its own turn. DynaGPU is for apps that are not trying to cheat. Use separate GPUs, MIG or virtual machines between parties that do not trust each other |
| **A memory limiter** | A paused app keeps its GPU memory. Every app on a GPU must fit in its memory together, and one app can use it all. See below |
| **A GPU allocator or scheduler** | Your DRA driver and the Kubernetes scheduler decide which pod gets which GPU. DynaGPU reads the result |
| **A way to run more work on a GPU** | Apps take turns. Switching costs GPU time: about 4% at 5 ms turns on an L40S. Two apps that could have run side by side may get less done in total |
| **Priority without the app's help** | [Priority](priority.md) pauses the other apps when an urgent app says it has work. The app has to say so, with one function call; DynaGPU cannot see work arrive |
| **A measurement of GPU use, yet** | It shows what it set, not how much GPU time each app used |
| **Low-latency at any share** | An app waits for the other apps' turns. On a GPU with a multi-GPU app switched together, it can wait tens of milliseconds |
| **Tested widely on real GPUs** | The product has run on one H100 for one day. See [What DynaGPU Has Been Tested On](support-matrix.md) |
| **A guarantee for apps that wait for the GPU** | A share is a turn length. An app that often has nothing queued gives up the rest of its turn, and on a fast GPU can end up with an equal split whatever its share ([measured](real-gpu-run.md#apps-that-wait)). Limiting the other apps to their shares restores the split ([measured](limits.md#apps-that-wait)) |
| **For other vendors' GPUs** | Only NVIDIA has a backend. The core is vendor-neutral and has [conformance tests](conformance.md) for the next one |
| **Built on documented driver features** | It uses NVIDIA driver controls that are not officially documented. A driver update can break it; then it switches itself off on that node and says so |

## GPU memory

DynaGPU does not limit GPU memory and does not plan to. If you need memory limits, pair it with a tool that has them.

One pairing was measured in the spike, on an H100: **HAMi-core for memory and DynaGPU for time**, both loaded into the same app ([results](../spike/results/hami-comparison.md#using-both-hami-core-for-memory-dynagpu-for-time)).

| Check | Result |
| --- | --- |
| The memory limit, with DynaGPU also loaded | Held: the app saw 8 GiB and its eighth 1 GiB allocation failed |
| A 70/30 time split, with HAMi-core also loaded | 70.1% |
| 1,000 pause and resume cycles | Results identical |
| Both tools limiting GPU time at once | 61% in one run, 75% in another, for a 70% target |

So if you use both, **let only one of them limit GPU time**: give HAMi-core a memory limit and no core limit.

What that measurement does not cover: it used the spike's helper library, not the production one, and HAMi-core by itself, not HAMi's device plugin and scheduler. DynaGPU takes shares from DRA claims, which is not how HAMi hands out GPUs, so running the two in one cluster has not been worked out.
