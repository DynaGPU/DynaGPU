# Backend Conformance Tests

_Written 2026-12-30. Covers item 46 of [the plan](plan.md). Run against the fake backend, against the NVIDIA backend on a fake driver, and on one real H100 ([First Run of the Product on a Real GPU](real-gpu-run.md)). The two-GPU test has not run on real GPUs._

## Summary

The core of DynaGPU talks to GPUs only through the `Backend` interface in [`pkg/core/backend.go`](../pkg/core/backend.go). The package [`pkg/conformance`](../pkg/conformance/conformance.go) is one set of tests for the promises that interface makes. Every backend runs the same tests, so a new vendor's backend can be checked before any of the core is trusted to it.

It checks **what a backend answers and what the GPU then holds**. It does not check how well shares come out on a real GPU: that is what the spike's measurements did, and what the first run on real hardware has to repeat.

## What is checked

| Test | The promise |
| --- | --- |
| `Probe` | The same answer every time. A backend that sets turn lengths says which lengths it takes |
| `QueuesComeAndGo` | An app that starts is reported once, with a GPU and a process number that is never used again. An app that ends is reported gone, and calls about it then fail with `ErrUnknownQueue`. Nothing is paused before the core asks |
| `GPUsHaveDifferentNames` | Apps on two GPUs are reported on two GPUs |
| `Timeslice` | A turn length is in force when the call returns, including the shortest and longest the backend says it takes. Clearing gives the app back the turn it had |
| `TimesliceOutOfRange` | A length outside the limits is refused, and nothing changes |
| `PauseAndResume` | In force when the call returns. Repeating either is not an error. A turn length set while paused holds after the resume. A backend that cannot pause says `ErrUnsupported` and pauses nothing |
| `OneAppDoesNotChangeAnother` | Settings on one app, and that app ending, leave another app as it was |
| `UnknownQueue` | Every call about a process that never was, or a GPU the process does not use, fails with `ErrUnknownQueue` |
| `Usage` | GPU time never shrinks. A backend that cannot measure it says `ErrUnsupported` |
| `CancelledCall` | A call whose context is cancelled returns at once, and the queue still works |
| `ManyCallsAtOnce` | Calls from many goroutines are safe, and the last word on each queue holds |
| `StopPutsEverythingBack` | Within 0.5 s of the backend stopping, a paused app with a changed turn runs again with its own turn |

## What it found

On its first run against the NVIDIA backend, `StopPutsEverythingBack` failed. The interface said that every queue is back to normal **when** the backend's `Run` returns. The NVIDIA backend closes its connections and returns; each app's helper then resets the app, a moment later. Paused apps were already running, but the turn length was still the agent's.

That is how the design is meant to work: an app must also recover when the agent is killed and can do nothing first. So the promise was written down as it really is, in `Backend.Run`: at once where the backend holds the settings, a moment later where the app's side does, and never as late as the safety lease. The test allows 0.5 s, half the default lease, so a backend that leaves the reset to the lease still fails.

## Running it

In CI and on any machine, with the fake driver:

```bash
make shim-test   # builds the helper library and the fake driver
DYNAGPU_E2E_DIR=$PWD/shim/build go test -race -run TestConformance ./pkg/backend/...
```

On a machine with NVIDIA GPUs, give it a command that keeps one GPU busy until it is killed:

```bash
make build shim
DYNAGPU_CONFORMANCE_APP="python3 $PWD/spike/workloads/torch_matmul.py --seconds 100000" \
DYNAGPU_CONFORMANCE_SHIM=$PWD/shim/build/libdynagpu.so \
DYNAGPU_CONFORMANCE_GPUS=2 \
go test -run TestConformance -v ./pkg/backend/nvidia
```

The command runs once per app, with `CUDA_VISIBLE_DEVICES` set to the GPU's number and the helper loaded. On a real GPU the tests cannot look at what the GPU holds, so they check only what the backend answers; the helper's own read-back of every setting is behind those answers.

## For a new backend

Add a test to the backend's package that calls `conformance.Run` with a way to make the backend and to start an app on it. [`pkg/backend/fake/conformance_test.go`](../pkg/backend/fake/conformance_test.go) is the shortest example. A backend passes before the core is pointed at it: this is the first step of the "test week" in [the vendor design](design/vendor-backends.md).

## Limits

- **No share accuracy.** Nothing here measures how much GPU time an app gets.
- **No lease test.** The safety lease is tested in the NVIDIA backend's own tests and in the helper's, not here, because how to cut an app off from its agent differs per vendor.
- **The real-GPU mode has run on one GPU only**, an H100 with a PyTorch app: 11 passed, and `GPUsHaveDifferentNames` was skipped.
- **The app's path must be a full path.** The test runs in the backend's package directory, not where you typed the command.
