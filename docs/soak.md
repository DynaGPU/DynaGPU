# Soak Test

_Written 2026-12-30. Covers the tool for item 48 of [the plan](plan.md). Run for 4 minutes at a time on a fake driver, and for 30 minutes on a real H100 ([First Run of the Product on a Real GPU](real-gpu-run.md)). **The plan's soak, days on a real GPU, has not been run,** and the cause of the slow driver calls has not been looked for: both need hardware._

## Summary

[`test/soak`](../test/soak/soak_test.go) runs the real agent binary while apps start, end and are killed at random, the configuration is reloaded, and the agent itself is killed and restarted. After every step it waits for things to settle and checks that the agent and the GPUs agree. It fails at the first step where they do not, and prints the seed so the run can be repeated.

Apps use the real helper library. Two of the app kinds have shares, one has none, and one is a job with a process on each of two GPUs, so the [multi-GPU slots](multi-gpu.md) run throughout.

## What is checked after every step

- The agent lists exactly the apps that are running.
- Every app with a share has the turn length its share calls for, and the driver holds that same turn.
- An app without a share has its own turn, and is never paused.
- The driver refused no call.
- An app's compute channels are all paused or all running, and its copy engine is never paused.
- **With the agent gone, within 2 s every app runs with its own turn.**

At the end every app leaves, and the agent must list none. If the agent was never restarted, it must have no more goroutines or open files than at the start.

## Results so far

On the fake driver, on a laptop, 4 minutes each:

| Run | Apps started | Apps killed | Agent killed or stopped | Control calls | Result |
| --- | --- | --- | --- | --- | --- |
| One agent throughout | 4,058 | 843 | 0 | 44,702 | Pass. Goroutines 13 to 14, open files 9 to 9, memory 28.3 to 33.1 MB |
| Agent killed at random | 3,081 | 658 | 919 | not counted across restarts | Pass |

No control call took over 50 ms. That says nothing about a real driver: the fake one answers at once.

The memory figure went up by 4.8 MB in the run with one agent. Four minutes is too short to tell a leak from the Go runtime settling; a long run has to show it.

On a real H100, driver 615.71.10, with a CUDA program as the app ([details](real-gpu-run.md#soak-test)):

| Run | Apps started | Agent killed or stopped | Control calls | Result |
| --- | --- | --- | --- | --- |
| 3 minutes, agent killed at random | 1,017 | 402 | not counted across restarts | Pass |
| 30 minutes, one agent throughout | 10,480 | 0 | 13,576, of which 7 over 50 ms | Pass. Goroutines 13 to 13, open files 9 to 9, memory 28.4 to 33.6 MB |
| 10 minutes, agent killed at random, with a [limited](limits.md) app among the apps | 3,318 | 1,346 | not counted across restarts | Pass |

## Running it

```bash
make soak            # 5 minutes on the fake driver
make soak SOAK=12h
```

| Variable | Meaning |
| --- | --- |
| `DYNAGPU_SOAK` | How long to run. The test is skipped without it |
| `DYNAGPU_SOAK_SEED` | Repeat a run. The seed is printed at the start |
| `DYNAGPU_SOAK_KEEP_AGENT` | Never stop the agent, so that a leak in it shows |
| `DYNAGPU_SOAK_APP` | A shell command that keeps one GPU busy until killed, for a real GPU. It gets `CUDA_VISIBLE_DEVICES` and the helper |
| `DYNAGPU_SOAK_SHIM` | The helper library for that command |
| `DYNAGPU_SOAK_GPUS` | How many GPUs to use. Default 2 |
| `DYNAGPU_AGENT_BIN` | The agent binary. Default `bin/dynagpu-agent` |

On a real GPU:

```bash
make build shim
DYNAGPU_SOAK=48h DYNAGPU_SOAK_KEEP_AGENT=1 \
DYNAGPU_SOAK_APP="python3 $PWD/spike/workloads/torch_matmul.py --seconds 1000000" \
DYNAGPU_SOAK_SHIM=$PWD/shim/build/libdynagpu.so \
go test -count=1 -timeout 0 -v ./test/soak
```

There the test cannot look inside the driver. It still checks that the agent lists the right apps and reports every turn as in force, and at the end it prints how many control calls took over 50 ms.

## What a real soak still has to answer

- **Does anything drift over days?** Memory in the agent and the helper, Xid errors, apps that hang.
- **Where do the slow calls come from?** In the spike a driver call now and then took 12 to 190 ms ([week 2](../spike/results/week2.md)). The agent's `dynagpu_control_call_duration_seconds` histogram will show how often; finding the cause needs tracing on a real driver.
- **Do results stay identical?** The spike checked checksums over 10,000 pauses. This test does not look at an app's results at all.
- **Several GPUs.** The real-GPU runs so far used one GPU, so the multi-GPU job never ran there.
