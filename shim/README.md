# Shim

A small C library loaded into each GPU app with `LD_PRELOAD`. It learns the app's GPU queues, registers them with the node agent, and applies the turn lengths and pauses the agent asks for. The protocol is in [`docs/design/shim-protocol.md`](../docs/design/shim-protocol.md).

**Status:** passes its tests against a fake driver. **Not yet run on a real GPU.** Until it has been, the GPU tests in [`spike/`](../spike/README.md) keep using the spike shim.

## Layout

| Path | What it is |
| --- | --- |
| [`src/shim.c`](src/shim.c) | The `ioctl` hook: watches the app's driver calls |
| [`src/track.c`](src/track.c) | Which driver objects the app has (pure bookkeeping) |
| [`src/rm.c`](src/rm.c) | The driver calls the shim sends: turn length, pause, GPU UUID |
| [`src/link.c`](src/link.c) | The connection to the agent, and the lease |
| [`src/proto.c`](src/proto.c) | Message parsing |
| [`test/test_track.c`](test/test_track.c), [`test/test_proto.c`](test/test_proto.c) | Unit tests, built with address and undefined-behaviour checks |
| [`test/fakedrv.c`](test/fakedrv.c) | A fake NVIDIA driver, loaded after the shim |
| [`test/fakeapp.c`](test/fakeapp.c) | A fake app that makes the driver calls CUDA makes |
| [`test/e2e/`](test/e2e/e2e_test.go) | End-to-end tests in Go, playing the agent |

## Build and test

From the repository root:

```bash
make shim         # shim/build/libdynagpu.so
make shim-test    # unit and end-to-end tests, no GPU needed
```

Both need NVIDIA's `open-gpu-kernel-modules` headers; see [CONTRIBUTING.md](../CONTRIBUTING.md).

## Settings

| Variable | Meaning |
| --- | --- |
| `DYNAGPU_AGENT_SOCK` | The agent's socket. Default `/run/dynagpu/agent.sock` |
| `DYNAGPU_POD_UID`, `DYNAGPU_CONTAINER`, `DYNAGPU_CLAIM` | Tags sent to the agent |
| `DYNAGPU_LOG` | Log file; `%p` becomes the process ID. Default: no log |
| `DYNAGPU_DISABLE=1` | Load, but do nothing |
